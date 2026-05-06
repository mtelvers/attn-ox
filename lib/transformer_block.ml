(* One pre-norm transformer block:

     X' = X + Attn(LN1(X))
     Y  = X' + FFN(LN2(X'))

   Pre-norm (LN inside the residual) trains more reliably than post-norm.
   We cache the inputs to each LN since backward needs to flow back through
   both the residual branch and the LN→sublayer branch. *)

type t = {
  ln1 : Layernorm.t;
  attn : Attention.t;
  ln2 : Layernorm.t;
  ffn : Ffn.t;

  d_model : int;
  seq_len : int;

  cache_x : Tensor.t;          (* input to the block *)
  cache_ln1_out : Tensor.t;    (* LN1 output, fed to attn *)
  cache_attn_out : Tensor.t;   (* attn output (before residual) *)
  cache_x_mid : Tensor.t;      (* X' = X + attn_out *)
  cache_ln2_out : Tensor.t;    (* LN2 output, fed to ffn *)
  cache_ffn_out : Tensor.t;    (* ffn output (before residual) *)
}

let create ~d_model ~n_heads ~d_ff ~seq_len =
  {
    ln1 = Layernorm.create ~dim:d_model ~seq_len;
    attn = Attention.create ~d_model ~n_heads ~seq_len;
    ln2 = Layernorm.create ~dim:d_model ~seq_len;
    ffn = Ffn.create ~d_model ~d_ff ~seq_len;
    d_model; seq_len;
    cache_x = Tensor.create seq_len d_model;
    cache_ln1_out = Tensor.create seq_len d_model;
    cache_attn_out = Tensor.create seq_len d_model;
    cache_x_mid = Tensor.create seq_len d_model;
    cache_ln2_out = Tensor.create seq_len d_model;
    cache_ffn_out = Tensor.create seq_len d_model;
  }

let forward t ~x ~out =
  Tensor.copy_into ~src:x ~dst:t.cache_x;
  Layernorm.forward t.ln1 ~x ~out:t.cache_ln1_out;
  Attention.forward t.attn ~x:t.cache_ln1_out ~out:t.cache_attn_out;
  (* X' = X + attn_out *)
  Tensor.copy_into ~src:x ~dst:t.cache_x_mid;
  Ops.add_inplace ~dst:t.cache_x_mid ~src:t.cache_attn_out;
  Layernorm.forward t.ln2 ~x:t.cache_x_mid ~out:t.cache_ln2_out;
  Ffn.forward t.ffn ~x:t.cache_ln2_out ~out:t.cache_ffn_out;
  (* Y = X' + ffn_out *)
  Tensor.copy_into ~src:t.cache_x_mid ~dst:out;
  Ops.add_inplace ~dst:out ~src:t.cache_ffn_out

(* Backward through:
     Y = X' + FFN(LN2(X'))         -> dX' (two paths) and grads for FFN, LN2
     X' = X + Attn(LN1(X))          -> dX  (two paths) and grads for Attn, LN1
*)
let backward t ~d_out ~d_in =
  let l = t.seq_len and d = t.d_model in

  (* d_ffn_out = d_out  (residual branch passes d_out through unchanged too). *)
  let d_ln2_out = Tensor.create l d in
  Ffn.backward t.ffn ~d_out ~d_in:d_ln2_out;

  let d_x_mid = Tensor.create l d in
  Layernorm.backward t.ln2 ~d_out:d_ln2_out ~d_in:d_x_mid;
  (* Add residual contribution: dX' += d_out *)
  Ops.add_inplace ~dst:d_x_mid ~src:d_out;

  (* Now d_x_mid is the gradient w.r.t. X'. Pass through attn branch. *)
  let d_ln1_out = Tensor.create l d in
  Attention.backward t.attn ~d_out:d_x_mid ~d_in:d_ln1_out;

  Layernorm.backward t.ln1 ~d_out:d_ln1_out ~d_in;
  (* Add residual contribution: dX += d_x_mid *)
  Ops.add_inplace ~dst:d_in ~src:d_x_mid

let zero_grads t =
  Layernorm.zero_grads t.ln1;
  Attention.zero_grads t.attn;
  Layernorm.zero_grads t.ln2;
  Ffn.zero_grads t.ffn

let params t =
  Layernorm.params t.ln1
  @ Attention.params t.attn
  @ Layernorm.params t.ln2
  @ Ffn.params t.ffn
