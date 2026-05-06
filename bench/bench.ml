(* Scalar-vs-SIMD microbenchmark for the matmul kernel.
   Verifies numerical agreement and times each variant. *)

open Attn_ox

(* The original textbook scalar kernel: i,j,p loop with a ref accumulator. *)
let scalar_matmul ~a ~b ~c =
  let open Tensor in
  let m = a.rows and k = a.cols and n = b.cols in
  let ad = a.data and bd = b.data and cd = c.data in
  for i = 0 to m - 1 do
    for j = 0 to n - 1 do
      let acc = ref 0.0 in
      for p = 0 to k - 1 do
        acc := !acc +. (ad.(i * k + p) *. bd.(p * n + j))
      done;
      cd.(i * n + j) <- !acc
    done
  done

let bench ~label ~iters f =
  (* Warmup *)
  for _ = 1 to 100 do f () done;
  let t0 = Sys.time () in
  for _ = 1 to iters do f () done;
  let t1 = Sys.time () in
  let elapsed = t1 -. t0 in
  Printf.printf "  %-8s %.3fs   (%.0f ns/call)\n" label elapsed
    (elapsed *. 1e9 /. float_of_int iters)

let max_abs_diff a b =
  let mx = ref 0.0 in
  Array.iter2
    (fun x y -> mx := Float.max !mx (Float.abs (x -. y)))
    a.Tensor.data b.Tensor.data;
  !mx

let run_one (m, k, n) iters =
  let a = Tensor.randn ~rows:m ~cols:k ~scale:0.1 in
  let b = Tensor.randn ~rows:k ~cols:n ~scale:0.1 in
  let c1 = Tensor.create m n in
  let c2 = Tensor.create m n in
  Printf.printf "=== matmul %dx%dx%d, %d iters ===\n" m k n iters;
  bench ~label:"scalar" ~iters (fun () -> scalar_matmul ~a ~b ~c:c1);
  bench ~label:"SIMD"   ~iters (fun () -> Ops.matmul ~a ~b ~c:c2);
  Printf.printf "  max abs diff: %.3e\n" (max_abs_diff c1 c2)

let () =
  (* Shapes that actually appear in the model:
     32x32x32: per-token QKV projection (seq_len rows, d_model x d_model),
               output projection of attention.
     8x32x16:  d_concat @ W_o final shape inside attention head merging.
     8x32x128: FFN's first matmul (seq_len x d_model x d_ff).
     8x128x32: FFN's second matmul. *)
  List.iter
    (fun (shape, iters) -> run_one shape iters)
    [
      ((32, 32, 32), 200_000);
      ((8, 32, 16), 200_000);
      ((8, 32, 128), 100_000);
      ((8, 128, 32), 100_000);
    ]
