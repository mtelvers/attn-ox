(* The full model:

     ids  -> Embedding -> X
     X    -> Block     -> Y
     Y    -> Final LN  -> Y'
     logits = Y' @ E^T          -- output head, weight-tied to token embedding

   For the output head, dW for the token embedding gets a contribution from
   the output projection (in addition to the embedding lookup contribution),
   because the same weight matrix is used twice. We accumulate both into the
   single tok_grad tensor owned by Embedding. *)

type t = {
  vocab_size : int;
  d_model : int;
  seq_len : int;

  embed : Embedding.t;
  block : Transformer_block.t;
  final_ln : Layernorm.t;

  cache_x : Tensor.t;        (* embedding output *)
  cache_y : Tensor.t;        (* block output *)
  cache_y_norm : Tensor.t;   (* final LN output *)
  cache_logits : Tensor.t;   (* L x vocab_size *)
}

let create ~vocab_size ~seq_len ~d_model ~n_heads ~d_ff =
  {
    vocab_size; d_model; seq_len;
    embed = Embedding.create ~vocab_size ~seq_len ~d_model;
    block = Transformer_block.create ~d_model ~n_heads ~d_ff ~seq_len;
    final_ln = Layernorm.create ~dim:d_model ~seq_len;
    cache_x = Tensor.create seq_len d_model;
    cache_y = Tensor.create seq_len d_model;
    cache_y_norm = Tensor.create seq_len d_model;
    cache_logits = Tensor.create seq_len vocab_size;
  }

let forward t ~ids =
  Embedding.forward t.embed ~ids ~out:t.cache_x;
  Transformer_block.forward t.block ~x:t.cache_x ~out:t.cache_y;
  Layernorm.forward t.final_ln ~x:t.cache_y ~out:t.cache_y_norm;
  (* logits = Y' @ E^T:  (L x d_model) @ (vocab x d_model)^T = (L x vocab) *)
  let e = Embedding.tok_table t.embed in
  Ops.matmul_at_b_t ~a:t.cache_y_norm ~b:e ~c:t.cache_logits;
  t.cache_logits

(* Backward, given d_logits (shape L x vocab). Computed by training code from
   softmax-cross-entropy. *)
let backward t ~d_logits =
  let e = Embedding.tok_table t.embed in
  let de = Embedding.tok_grad_table t.embed in

  (* Output head: logits = Y' @ E^T
     dY'        = d_logits @ E
     dE        += d_logits^T @ Y'      -- weight tying contribution *)
  let d_y_norm = Tensor.create t.seq_len t.d_model in
  Ops.matmul ~a:d_logits ~b:e ~c:d_y_norm;
  Ops.accum_xt_y ~x:d_logits ~dy:t.cache_y_norm ~dw:de;

  let d_y = Tensor.create t.seq_len t.d_model in
  Layernorm.backward t.final_ln ~d_out:d_y_norm ~d_in:d_y;

  let d_x = Tensor.create t.seq_len t.d_model in
  Transformer_block.backward t.block ~d_out:d_y ~d_in:d_x;

  Embedding.backward t.embed ~d_out:d_x

let zero_grads t =
  Embedding.zero_grads t.embed;
  Transformer_block.zero_grads t.block;
  Layernorm.zero_grads t.final_ln

let params t =
  Embedding.params t.embed
  @ Transformer_block.params t.block
  @ Layernorm.params t.final_ln
