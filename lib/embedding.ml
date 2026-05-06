(* Token + positional embeddings.

   Maps a sequence of token ids to a sequence of d_model-dimensional vectors.
   At each position i, output is:
     out[i] = tok[ids[i]] + pos[i]

   Both tables are learned. The token table is also reused as the output
   projection (weight tying), wired up in model.ml. *)

type t = {
  vocab_size : int;
  seq_len : int;
  d_model : int;
  tok : Tensor.t;        (* (vocab_size, d_model) *)
  pos : Tensor.t;        (* (seq_len, d_model)   *)
  tok_grad : Tensor.t;
  pos_grad : Tensor.t;
  mutable last_ids : int array;
}

let create ~vocab_size ~seq_len ~d_model =
  let scale = 0.02 in (* GPT-style small init *)
  {
    vocab_size; seq_len; d_model;
    tok = Tensor.randn ~rows:vocab_size ~cols:d_model ~scale;
    pos = Tensor.randn ~rows:seq_len ~cols:d_model ~scale;
    tok_grad = Tensor.create vocab_size d_model;
    pos_grad = Tensor.create seq_len d_model;
    last_ids = [||];
  }

let forward t ~ids ~out =
  assert (Array.length ids = t.seq_len);
  t.last_ids <- ids;
  for i = 0 to t.seq_len - 1 do
    let id = ids.(i) in
    let off_out = i * t.d_model in
    let off_tok = id * t.d_model in
    let off_pos = i * t.d_model in
    for j = 0 to t.d_model - 1 do
      out.Tensor.data.(off_out + j) <-
        t.tok.Tensor.data.(off_tok + j) +. t.pos.Tensor.data.(off_pos + j)
    done
  done

let backward t ~d_out =
  for i = 0 to t.seq_len - 1 do
    let id = t.last_ids.(i) in
    let off_out = i * t.d_model in
    let off_tok = id * t.d_model in
    let off_pos = i * t.d_model in
    for j = 0 to t.d_model - 1 do
      let g = d_out.Tensor.data.(off_out + j) in
      t.tok_grad.Tensor.data.(off_tok + j) <-
        t.tok_grad.Tensor.data.(off_tok + j) +. g;
      t.pos_grad.Tensor.data.(off_pos + j) <-
        t.pos_grad.Tensor.data.(off_pos + j) +. g
    done
  done

let zero_grads t =
  Tensor.zero_ t.tok_grad;
  Tensor.zero_ t.pos_grad

let params t = [(t.tok, t.tok_grad); (t.pos, t.pos_grad)]

let tok_table t = t.tok
let tok_grad_table t = t.tok_grad
