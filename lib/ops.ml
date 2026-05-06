(* Numerical primitives over Tensor.t. Hot kernels use AVX 256-bit vectors
   via Ocaml_simd_avx, processing 4 doubles per FMA instruction. Trailing
   elements that don't fill a 4-wide vector fall through to a scalar loop.
   All model shapes are multiples of 4, so tails are dead code there. *)

open Ocaml_simd_avx

(* %unbox_float / %box_float are zero-cost intrinsics that move a value
   between [float] and [float#] representations. *)
external f_of : float -> float# = "%unbox_float"
external f_to : float# -> float = "%box_float"

(* Horizontal sum of the 4 lanes of an AVX float64x4 vector. *)
let[@inline] hsum (v : Float64x4.t) : float =
  f_to (Float64x4.extract0 v)
  +. f_to (Float64x4.extract ~idx:#1L v)
  +. f_to (Float64x4.extract ~idx:#2L v)
  +. f_to (Float64x4.extract ~idx:#3L v)

(* C = A @ B.   A:(M x K), B:(K x N), C:(M x N).
   Loop order i,p,j with broadcast on a_ip and SIMD over j (B and C contiguous). *)
let matmul ~a ~b ~c =
  let open Tensor in
  assert (a.cols = b.rows);
  assert (a.rows = c.rows);
  assert (b.cols = c.cols);
  let m = a.rows and k = a.cols and n = b.cols in
  let ad = a.data and bd = b.data and cd = c.data in
  Array.fill cd 0 (m * n) 0.0;
  let nv = n / 4 * 4 in
  for i = 0 to m - 1 do
    let c_off = i * n in
    for p = 0 to k - 1 do
      let a_ip = ad.(i * k + p) in
      let av = Float64x4.set1 (f_of a_ip) in
      let b_off = p * n in
      let mutable j = 0 in
      while j < nv do
        let bv = Float64x4.Float_array.unsafe_get bd ~idx:(b_off + j) in
        let cv = Float64x4.Float_array.unsafe_get cd ~idx:(c_off + j) in
        Float64x4.Float_array.unsafe_set cd ~idx:(c_off + j)
          (Float64x4.mul_add av bv cv);
        j <- j + 4
      done;
      while j < n do
        cd.(c_off + j) <- cd.(c_off + j) +. (a_ip *. bd.(b_off + j));
        j <- j + 1
      done
    done
  done

(* C = A @ B^T.   A:(M x K), B:(N x K), C:(M x N).
   Inner over p is a dot-product of two contiguous rows; SIMD over p. *)
let matmul_at_b_t ~a ~b ~c =
  let open Tensor in
  assert (a.cols = b.cols);
  assert (a.rows = c.rows);
  assert (b.rows = c.cols);
  let m = a.rows and k = a.cols and n = b.rows in
  let ad = a.data and bd = b.data and cd = c.data in
  let kv = k / 4 * 4 in
  for i = 0 to m - 1 do
    let a_off = i * k in
    for j = 0 to n - 1 do
      let b_off = j * k in
      let mutable acc_v = Float64x4.zero () in
      let mutable p = 0 in
      while p < kv do
        let av = Float64x4.Float_array.unsafe_get ad ~idx:(a_off + p) in
        let bv = Float64x4.Float_array.unsafe_get bd ~idx:(b_off + p) in
        acc_v <- Float64x4.mul_add av bv acc_v;
        p <- p + 4
      done;
      let mutable acc = hsum acc_v in
      while p < k do
        acc <- acc +. (ad.(a_off + p) *. bd.(b_off + p));
        p <- p + 1
      done;
      cd.(i * n + j) <- acc
    done
  done

(* dW += X^T @ dY.   X:(L x M), dY:(L x N), dW:(M x N).
   Same shape as matmul i,p,j: i over L, a over M, b over N (contiguous). *)
let accum_xt_y ~x ~dy ~dw =
  let open Tensor in
  let l = x.rows and m = x.cols and n = dy.cols in
  let xd = x.data and yd = dy.data and wd = dw.data in
  let nv = n / 4 * 4 in
  for i = 0 to l - 1 do
    let x_off = i * m and y_off = i * n in
    for a = 0 to m - 1 do
      let xia = xd.(x_off + a) in
      let av = Float64x4.set1 (f_of xia) in
      let w_off = a * n in
      let mutable b = 0 in
      while b < nv do
        let yv = Float64x4.Float_array.unsafe_get yd ~idx:(y_off + b) in
        let wv = Float64x4.Float_array.unsafe_get wd ~idx:(w_off + b) in
        Float64x4.Float_array.unsafe_set wd ~idx:(w_off + b)
          (Float64x4.mul_add av yv wv);
        b <- b + 4
      done;
      while b < n do
        wd.(w_off + b) <- wd.(w_off + b) +. (xia *. yd.(y_off + b));
        b <- b + 1
      done
    done
  done

(* dX += dY @ W^T.   dY:(L x N), W:(M x N), dX:(L x M).
   Inner over b is a dot-product of two contiguous rows; SIMD over b. *)
let accum_y_wt ~dy ~w ~dx =
  let open Tensor in
  let l = dy.rows and m = w.rows and n = w.cols in
  let yd = dy.data and wd = w.data and xd = dx.data in
  let nv = n / 4 * 4 in
  for i = 0 to l - 1 do
    let y_off = i * n in
    for a = 0 to m - 1 do
      let w_off = a * n in
      let mutable acc_v = Float64x4.zero () in
      let mutable b = 0 in
      while b < nv do
        let yv = Float64x4.Float_array.unsafe_get yd ~idx:(y_off + b) in
        let wv = Float64x4.Float_array.unsafe_get wd ~idx:(w_off + b) in
        acc_v <- Float64x4.mul_add yv wv acc_v;
        b <- b + 4
      done;
      let mutable acc = hsum acc_v in
      while b < n do
        acc <- acc +. (yd.(y_off + b) *. wd.(w_off + b));
        b <- b + 1
      done;
      xd.(i * m + a) <- xd.(i * m + a) +. acc
    done
  done

(* dst <- dst + src, in place. *)
let add_inplace ~dst ~src =
  let open Tensor in
  assert (dst.rows = src.rows && dst.cols = src.cols);
  let n = Array.length dst.data in
  let dd = dst.data and sd = src.data in
  let nv = n / 4 * 4 in
  let mutable i = 0 in
  while i < nv do
    let dv = Float64x4.Float_array.unsafe_get dd ~idx:i in
    let sv = Float64x4.Float_array.unsafe_get sd ~idx:i in
    Float64x4.Float_array.unsafe_set dd ~idx:i (Float64x4.add dv sv);
    i <- i + 4
  done;
  while i < n do
    dd.(i) <- dd.(i) +. sd.(i);
    i <- i + 1
  done

(* In-place softmax along each row. Numerically stable (subtract max).
   Multi-pass with shared accumulators (max, sum, inv) — kept scalar; the
   exp() inside the inner loop dominates anyway. *)
let softmax_rows m =
  let open Tensor in
  for i = 0 to m.rows - 1 do
    let off = i * m.cols in
    let mutable mx = neg_infinity in
    for j = 0 to m.cols - 1 do
      let v = m.data.(off + j) in
      if v > mx then mx <- v
    done;
    let mutable sum = 0.0 in
    for j = 0 to m.cols - 1 do
      let e = exp (m.data.(off + j) -. mx) in
      m.data.(off + j) <- e;
      sum <- sum +. e
    done;
    let inv = 1.0 /. sum in
    for j = 0 to m.cols - 1 do
      m.data.(off + j) <- m.data.(off + j) *. inv
    done
  done

(* Apply causal mask: positions j > i set to -inf in each row. *)
let apply_causal_mask m =
  let open Tensor in
  assert (m.rows = m.cols);
  for i = 0 to m.rows - 1 do
    for j = i + 1 to m.cols - 1 do
      m.data.(i * m.cols + j) <- neg_infinity
    done
  done
