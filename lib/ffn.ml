(* Feed-forward network (position-wise).

   Forward:
     h_pre  = X @ W1            -- (L x d_ff)
     h_post = GELU(h_pre)
     Y      = h_post @ W2       -- (L x d_model)

   No biases (modern style; one less thing to debug). *)

type t = {
  d_model : int;
  d_ff : int;
  seq_len : int;

  w1 : Tensor.t;       (* d_model x d_ff *)
  w2 : Tensor.t;       (* d_ff x d_model *)
  w1_grad : Tensor.t;
  w2_grad : Tensor.t;

  cache_x : Tensor.t;        (* L x d_model *)
  cache_h_pre : Tensor.t;    (* L x d_ff, before GELU *)
  cache_h_post : Tensor.t;   (* L x d_ff, after GELU *)
}

let create ~d_model ~d_ff ~seq_len =
  {
    d_model; d_ff; seq_len;
    w1 = Tensor.init_linear ~fan_in:d_model ~rows:d_model ~cols:d_ff;
    w2 = Tensor.init_linear ~fan_in:d_ff ~rows:d_ff ~cols:d_model;
    w1_grad = Tensor.create d_model d_ff;
    w2_grad = Tensor.create d_ff d_model;
    cache_x = Tensor.create seq_len d_model;
    cache_h_pre = Tensor.create seq_len d_ff;
    cache_h_post = Tensor.create seq_len d_ff;
  }

(* GELU (tanh approximation) and its derivative. *)
let gelu_tanh_const = sqrt (2.0 /. Float.pi)

let gelu x =
  let inner = gelu_tanh_const *. (x +. 0.044715 *. x *. x *. x) in
  0.5 *. x *. (1.0 +. tanh inner)

(* d/dx GELU(x). Uses the same intermediate values as forward. *)
let gelu_prime x =
  let x2 = x *. x in
  let inner = gelu_tanh_const *. (x +. 0.044715 *. x *. x2) in
  let t = tanh inner in
  let sech2 = 1.0 -. t *. t in
  let dinner_dx = gelu_tanh_const *. (1.0 +. 3.0 *. 0.044715 *. x2) in
  0.5 *. (1.0 +. t) +. 0.5 *. x *. sech2 *. dinner_dx

let forward t ~x ~out =
  Tensor.copy_into ~src:x ~dst:t.cache_x;
  Ops.matmul ~a:x ~b:t.w1 ~c:t.cache_h_pre;
  let n = Array.length t.cache_h_pre.Tensor.data in
  for i = 0 to n - 1 do
    t.cache_h_post.Tensor.data.(i) <- gelu t.cache_h_pre.Tensor.data.(i)
  done;
  Ops.matmul ~a:t.cache_h_post ~b:t.w2 ~c:out

let backward t ~d_out ~d_in =
  Tensor.zero_ d_in;
  let l = t.seq_len in

  (* dW2 += h_post^T @ d_out;   d_h_post = d_out @ W2^T *)
  let d_h_post = Tensor.create l t.d_ff in
  Ops.accum_xt_y ~x:t.cache_h_post ~dy:d_out ~dw:t.w2_grad;
  Ops.accum_y_wt ~dy:d_out ~w:t.w2 ~dx:d_h_post;

  (* d_h_pre = d_h_post * GELU'(h_pre) *)
  let d_h_pre = Tensor.create l t.d_ff in
  let n = Array.length d_h_pre.Tensor.data in
  for i = 0 to n - 1 do
    d_h_pre.Tensor.data.(i) <-
      d_h_post.Tensor.data.(i) *. gelu_prime t.cache_h_pre.Tensor.data.(i)
  done;

  (* dW1 += X^T @ d_h_pre;   dX = d_h_pre @ W1^T *)
  Ops.accum_xt_y ~x:t.cache_x ~dy:d_h_pre ~dw:t.w1_grad;
  Ops.accum_y_wt ~dy:d_h_pre ~w:t.w1 ~dx:d_in

let zero_grads t =
  Tensor.zero_ t.w1_grad;
  Tensor.zero_ t.w2_grad

let params t = [(t.w1, t.w1_grad); (t.w2, t.w2_grad)]
