(* Multi-head causal self-attention.

   Per head:
     Q_h = X @ W_q[h]   -- (L x head_dim)
     K_h = X @ W_k[h]
     V_h = X @ W_v[h]
     scores_h = Q_h @ K_h^T / sqrt(head_dim)   -- (L x L)
     mask scores_h: positions j > i set to -inf  (causal)
     probs_h = softmax(scores_h, axis=-1)
     out_h   = probs_h @ V_h                    -- (L x head_dim)

   Concatenate out_0, out_1, ... → (L x d_model), then:
     Y = out_concat @ W_o                       -- (L x d_model)

   Implementation note: rather than separate W_q[h] per head, we use a single
   W_q : (d_model x d_model) and view its columns in chunks of head_dim. Same
   for W_k, W_v. So Q = X @ W_q : (L x d_model), then "head h" is just the
   column slice [h*head_dim, (h+1)*head_dim) of Q.
*)

type t = {
  d_model : int;
  n_heads : int;
  head_dim : int;
  seq_len : int;

  w_q : Tensor.t;        (* d_model x d_model *)
  w_k : Tensor.t;
  w_v : Tensor.t;
  w_o : Tensor.t;

  w_q_grad : Tensor.t;
  w_k_grad : Tensor.t;
  w_v_grad : Tensor.t;
  w_o_grad : Tensor.t;

  (* Activations cached for backward. *)
  cache_x : Tensor.t;        (* L x d_model -- input *)
  cache_q : Tensor.t;        (* L x d_model *)
  cache_k : Tensor.t;
  cache_v : Tensor.t;
  cache_probs : Tensor.t array;  (* one (L x L) per head *)
  cache_concat : Tensor.t;       (* L x d_model -- concat of out_h before W_o *)
}

let create ~d_model ~n_heads ~seq_len =
  assert (d_model mod n_heads = 0);
  let head_dim = d_model / n_heads in
  let init () = Tensor.init_linear ~fan_in:d_model ~rows:d_model ~cols:d_model in
  {
    d_model; n_heads; head_dim; seq_len;
    w_q = init (); w_k = init (); w_v = init (); w_o = init ();
    w_q_grad = Tensor.create d_model d_model;
    w_k_grad = Tensor.create d_model d_model;
    w_v_grad = Tensor.create d_model d_model;
    w_o_grad = Tensor.create d_model d_model;
    cache_x = Tensor.create seq_len d_model;
    cache_q = Tensor.create seq_len d_model;
    cache_k = Tensor.create seq_len d_model;
    cache_v = Tensor.create seq_len d_model;
    cache_probs =
      Array.init n_heads (fun _ -> Tensor.create seq_len seq_len);
    cache_concat = Tensor.create seq_len d_model;
  }

(* Read column slice [c0, c0+head_dim) of row i in m, into out_row[0..head_dim). *)
let read_head_row m ~i ~c0 ~head_dim ~out_row =
  let off = i * m.Tensor.cols + c0 in
  for k = 0 to head_dim - 1 do
    out_row.(k) <- m.Tensor.data.(off + k)
  done

(* For a (L x d_model) tensor [m] viewed per head h with [head_dim] columns
   starting at column [c0 = h*head_dim], compute scores = Q_h @ K_h^T / sqrt(d).
   Result goes into [scores] (seq_len x seq_len). *)
let scores_for_head ~q ~k ~scores ~c0 ~head_dim =
  let l = q.Tensor.rows in
  let scale = 1.0 /. sqrt (float_of_int head_dim) in
  for i = 0 to l - 1 do
    for j = 0 to l - 1 do
      let acc = ref 0.0 in
      let off_q = i * q.Tensor.cols + c0 in
      let off_k = j * k.Tensor.cols + c0 in
      for p = 0 to head_dim - 1 do
        acc := !acc +. q.Tensor.data.(off_q + p) *. k.Tensor.data.(off_k + p)
      done;
      scores.Tensor.data.(i * l + j) <- !acc *. scale
    done
  done

(* concat_out[i, c0:c0+head_dim] = probs @ V_h [i, :]. *)
let weighted_v_for_head ~probs ~v ~concat ~c0 ~head_dim =
  let l = probs.Tensor.rows in
  for i = 0 to l - 1 do
    for p = 0 to head_dim - 1 do
      let acc = ref 0.0 in
      for j = 0 to l - 1 do
        acc := !acc
               +. probs.Tensor.data.(i * l + j)
                  *. v.Tensor.data.(j * v.Tensor.cols + c0 + p)
      done;
      concat.Tensor.data.(i * concat.Tensor.cols + c0 + p) <- !acc
    done
  done

let forward t ~x ~out =
  Tensor.copy_into ~src:x ~dst:t.cache_x;
  (* Q, K, V projections. *)
  Ops.matmul ~a:x ~b:t.w_q ~c:t.cache_q;
  Ops.matmul ~a:x ~b:t.w_k ~c:t.cache_k;
  Ops.matmul ~a:x ~b:t.w_v ~c:t.cache_v;
  (* Per-head: scores → mask → softmax → weighted V → concat. *)
  for h = 0 to t.n_heads - 1 do
    let c0 = h * t.head_dim in
    let scores = t.cache_probs.(h) in
    scores_for_head ~q:t.cache_q ~k:t.cache_k ~scores ~c0 ~head_dim:t.head_dim;
    Ops.apply_causal_mask scores;
    Ops.softmax_rows scores;
    weighted_v_for_head
      ~probs:scores ~v:t.cache_v ~concat:t.cache_concat ~c0 ~head_dim:t.head_dim
  done;
  (* Output projection. *)
  Ops.matmul ~a:t.cache_concat ~b:t.w_o ~c:out

(* Softmax-row backward, row by row.
   For row p of length L with masked entries (probs = 0 there):
     ds_j = p_j * (dp_j - Σ_k p_k * dp_k)
   Operates in-place: d_scores starts as d_probs and ends as d_scores. *)
let softmax_rows_backward ~probs ~d_probs_in_d_scores_out =
  let p = probs in
  let g = d_probs_in_d_scores_out in
  let l = p.Tensor.rows in
  for i = 0 to l - 1 do
    let off = i * l in
    let dot = ref 0.0 in
    for j = 0 to l - 1 do
      dot := !dot +. p.Tensor.data.(off + j) *. g.Tensor.data.(off + j)
    done;
    for j = 0 to l - 1 do
      g.Tensor.data.(off + j) <-
        p.Tensor.data.(off + j) *. (g.Tensor.data.(off + j) -. !dot)
    done
  done

let backward t ~d_out ~d_in =
  Tensor.zero_ d_in;
  let l = t.seq_len in

  (* dW_o += concat^T @ d_out;   d_concat = d_out @ W_o^T *)
  let d_concat = Tensor.create l t.d_model in
  Ops.accum_xt_y ~x:t.cache_concat ~dy:d_out ~dw:t.w_o_grad;
  Ops.accum_y_wt ~dy:d_out ~w:t.w_o ~dx:d_concat;

  (* Per-head backward: d_concat → d_probs → d_scores → dQ, dK, dV. *)
  let dQ = Tensor.create l t.d_model in
  let dK = Tensor.create l t.d_model in
  let dV = Tensor.create l t.d_model in
  let scale = 1.0 /. sqrt (float_of_int t.head_dim) in

  for h = 0 to t.n_heads - 1 do
    let c0 = h * t.head_dim in
    let probs = t.cache_probs.(h) in

    (* d_probs[i,j] = Σ_p d_concat[i, c0+p] * V[j, c0+p]
       dV[j, c0+p]  = Σ_i probs[i,j] * d_concat[i, c0+p] *)
    let d_probs = Tensor.create l l in
    for i = 0 to l - 1 do
      for j = 0 to l - 1 do
        let acc = ref 0.0 in
        let off_dc = i * t.d_model + c0 in
        let off_v = j * t.d_model + c0 in
        for p = 0 to t.head_dim - 1 do
          acc := !acc
                 +. d_concat.Tensor.data.(off_dc + p)
                    *. t.cache_v.Tensor.data.(off_v + p)
        done;
        d_probs.Tensor.data.(i * l + j) <- !acc
      done
    done;
    for j = 0 to l - 1 do
      for p = 0 to t.head_dim - 1 do
        let acc = ref 0.0 in
        for i = 0 to l - 1 do
          acc := !acc
                 +. probs.Tensor.data.(i * l + j)
                    *. d_concat.Tensor.data.(i * t.d_model + c0 + p)
        done;
        dV.Tensor.data.(j * t.d_model + c0 + p) <- !acc
      done
    done;

    (* d_scores from d_probs via softmax backward (in-place on d_probs). *)
    softmax_rows_backward ~probs ~d_probs_in_d_scores_out:d_probs;
    let d_scores = d_probs in
    (* Causal mask: positions j > i had probs = 0, so contributions are already 0. *)

    (* dQ[i, c0+p] = Σ_j d_scores[i,j] * K[j, c0+p] * scale
       dK[j, c0+p] = Σ_i d_scores[i,j] * Q[i, c0+p] * scale *)
    for i = 0 to l - 1 do
      for p = 0 to t.head_dim - 1 do
        let acc = ref 0.0 in
        for j = 0 to l - 1 do
          acc := !acc
                 +. d_scores.Tensor.data.(i * l + j)
                    *. t.cache_k.Tensor.data.(j * t.d_model + c0 + p)
        done;
        dQ.Tensor.data.(i * t.d_model + c0 + p) <- !acc *. scale
      done
    done;
    for j = 0 to l - 1 do
      for p = 0 to t.head_dim - 1 do
        let acc = ref 0.0 in
        for i = 0 to l - 1 do
          acc := !acc
                 +. d_scores.Tensor.data.(i * l + j)
                    *. t.cache_q.Tensor.data.(i * t.d_model + c0 + p)
        done;
        dK.Tensor.data.(j * t.d_model + c0 + p) <- !acc *. scale
      done
    done
  done;

  (* dW_q += X^T @ dQ;   dX += dQ @ W_q^T  (and same for k, v). *)
  Ops.accum_xt_y ~x:t.cache_x ~dy:dQ ~dw:t.w_q_grad;
  Ops.accum_y_wt ~dy:dQ ~w:t.w_q ~dx:d_in;
  Ops.accum_xt_y ~x:t.cache_x ~dy:dK ~dw:t.w_k_grad;
  Ops.accum_y_wt ~dy:dK ~w:t.w_k ~dx:d_in;
  Ops.accum_xt_y ~x:t.cache_x ~dy:dV ~dw:t.w_v_grad;
  Ops.accum_y_wt ~dy:dV ~w:t.w_v ~dx:d_in

let zero_grads t =
  Tensor.zero_ t.w_q_grad;
  Tensor.zero_ t.w_k_grad;
  Tensor.zero_ t.w_v_grad;
  Tensor.zero_ t.w_o_grad

let params t = [
  (t.w_q, t.w_q_grad);
  (t.w_k, t.w_k_grad);
  (t.w_v, t.w_v_grad);
  (t.w_o, t.w_o_grad);
]
