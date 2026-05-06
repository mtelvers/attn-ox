(* AdamW optimizer.

   Standard Adam, plus *decoupled* weight decay (Loshchilov & Hutter):
     m  := β1 m + (1 - β1) g
     v  := β2 v + (1 - β2) g²
     m̂ := m / (1 - β1^t)
     v̂ := v / (1 - β2^t)
     p  := p − lr · ( m̂ / (√v̂ + ε) + wd · p )

   Decoupled means weight decay is applied directly to p, not folded into g
   (which is what the original Adam paper did). With AdamW the effective
   regularization stays the same regardless of gradient magnitudes.

   The optimizer holds state for every (param, grad) pair the model exposes.
   Call [step] after backward; pass the lr per-step (so the trainer can do
   warmup / schedules).
*)

type slot = {
  param : Tensor.t;
  grad : Tensor.t;
  m : Tensor.t;
  v : Tensor.t;
}

type t = {
  beta1 : float;
  beta2 : float;
  eps : float;
  weight_decay : float;
  mutable step_count : int;
  slots : slot array;
}

let create ~params ~weight_decay =
  let slots =
    List.map
      (fun (param, grad) ->
        let rows = param.Tensor.rows and cols = param.Tensor.cols in
        { param; grad; m = Tensor.create rows cols; v = Tensor.create rows cols })
      params
    |> Array.of_list
  in
  {
    beta1 = 0.9;
    beta2 = 0.999;
    eps = 1e-8;
    weight_decay;
    step_count = 0;
    slots;
  }

let step t ~lr =
  t.step_count <- t.step_count + 1;
  let bc1 = 1.0 -. (t.beta1 ** float_of_int t.step_count) in
  let bc2 = 1.0 -. (t.beta2 ** float_of_int t.step_count) in
  Array.iter
    (fun s ->
      let n = Array.length s.param.Tensor.data in
      for i = 0 to n - 1 do
        let g = s.grad.Tensor.data.(i) in
        let mi = (t.beta1 *. s.m.Tensor.data.(i)) +. ((1.0 -. t.beta1) *. g) in
        let vi =
          (t.beta2 *. s.v.Tensor.data.(i)) +. ((1.0 -. t.beta2) *. g *. g)
        in
        s.m.Tensor.data.(i) <- mi;
        s.v.Tensor.data.(i) <- vi;
        let m_hat = mi /. bc1 in
        let v_hat = vi /. bc2 in
        let p = s.param.Tensor.data.(i) in
        s.param.Tensor.data.(i) <-
          p
          -. lr
             *. ((m_hat /. (sqrt v_hat +. t.eps)) +. (t.weight_decay *. p))
      done)
    t.slots
