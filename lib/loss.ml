(* Softmax cross-entropy with per-position masking.

   Forward (over the L positions):
     For each row i: p_i = softmax(logits[i])
     loss = (1/M) Σ_{i ∈ masked} -log(p_i[target_i])
   where M is the number of masked positions.

   Backward (well-known identity that combines softmax + log + one-hot):
     d_logits[i] = (p_i - one_hot(target_i)) / M   if mask[i]
                 = 0                                 otherwise
*)

let forward_and_grad ~logits ~targets ~mask ~d_logits =
  let l = logits.Tensor.rows and v = logits.Tensor.cols in
  assert (Array.length targets = l);
  assert (Array.length mask = l);
  Tensor.zero_ d_logits;
  let m = Array.fold_left (fun acc b -> if b then acc + 1 else acc) 0 mask in
  let m_f = float_of_int (max m 1) in
  let total_loss = ref 0.0 in
  let probs = Array.make v 0.0 in
  for i = 0 to l - 1 do
    if mask.(i) then begin
      let off = i * v in
      let mx = ref neg_infinity in
      for j = 0 to v - 1 do
        if logits.Tensor.data.(off + j) > !mx then mx := logits.Tensor.data.(off + j)
      done;
      let sum = ref 0.0 in
      for j = 0 to v - 1 do
        let e = exp (logits.Tensor.data.(off + j) -. !mx) in
        probs.(j) <- e;
        sum := !sum +. e
      done;
      let inv = 1.0 /. !sum in
      for j = 0 to v - 1 do probs.(j) <- probs.(j) *. inv done;
      let t = targets.(i) in
      total_loss := !total_loss -. log (probs.(t) +. 1e-12);
      for j = 0 to v - 1 do
        let one_hot = if j = t then 1.0 else 0.0 in
        d_logits.Tensor.data.(off + j) <- (probs.(j) -. one_hot) /. m_f
      done
    end
  done;
  !total_loss /. m_f
