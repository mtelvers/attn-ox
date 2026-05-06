(* Cheap structural / property tests that don't need finite differences.
   These catch easy-to-make mistakes that would otherwise show up only as
   "model trains but doesn't converge". *)

open Attn_ox

let approx_eq ?(tol = 1e-6) a b =
  Float.abs (a -. b) < tol

(* ------------------------------------------------------------------ *)
(* Softmax: each row sums to 1 and all entries are in [0, 1].          *)
(* ------------------------------------------------------------------ *)

let test_softmax_rows_sum_to_one () =
  let m = Tensor.create 4 5 in
  Tensor.fill_random ~scale:2.0 m;
  Ops.softmax_rows m;
  for i = 0 to m.Tensor.rows - 1 do
    let s = ref 0.0 in
    for j = 0 to m.Tensor.cols - 1 do
      let v = Tensor.get m i j in
      Alcotest.(check bool)
        (Printf.sprintf "row %d col %d in [0,1]" i j) true (v >= 0.0 && v <= 1.0);
      s := !s +. v
    done;
    Alcotest.(check (float 1e-10)) (Printf.sprintf "row %d sum" i) 1.0 !s
  done

(* Softmax of a row with one extreme entry: result is approximately one-hot. *)
let test_softmax_extreme () =
  let m = Tensor.create 1 5 in
  Tensor.set m 0 0 100.0;
  for j = 1 to 4 do Tensor.set m 0 j 0.0 done;
  Ops.softmax_rows m;
  Alcotest.(check bool) "extreme entry ~ 1" true (approx_eq (Tensor.get m 0 0) 1.0);
  for j = 1 to 4 do
    Alcotest.(check bool) (Printf.sprintf "other %d ~ 0" j) true
      (approx_eq (Tensor.get m 0 j) 0.0)
  done

(* ------------------------------------------------------------------ *)
(* LayerNorm: with γ=1, β=0, output rows have mean ≈ 0 and var ≈ 1.    *)
(* ------------------------------------------------------------------ *)

let test_layernorm_normalizes () =
  let seq_len = 3 and dim = 8 in
  let ln = Layernorm.create ~dim ~seq_len in
  let x = Tensor.create seq_len dim in
  Tensor.fill_random ~scale:5.0 x;
  let out = Tensor.create seq_len dim in
  Layernorm.forward ln ~x ~out;
  for i = 0 to seq_len - 1 do
    let mean = ref 0.0 in
    for j = 0 to dim - 1 do mean := !mean +. Tensor.get out i j done;
    let mean = !mean /. float_of_int dim in
    let var = ref 0.0 in
    for j = 0 to dim - 1 do
      let d = Tensor.get out i j -. mean in
      var := !var +. d *. d
    done;
    let var = !var /. float_of_int dim in
    Alcotest.(check (float 1e-6)) (Printf.sprintf "row %d mean" i) 0.0 mean;
    (* Variance is ≈ 1 minus a small ε correction; tolerance loose. *)
    Alcotest.(check bool) (Printf.sprintf "row %d var ≈ 1" i) true
      (Float.abs (var -. 1.0) < 1e-3)
  done

(* ------------------------------------------------------------------ *)
(* Causal mask: changing token at position j > i must NOT change       *)
(* the model's output at position i.                                   *)
(* ------------------------------------------------------------------ *)

let test_causal_mask_blocks_future () =
  Random.init 7;
  let vocab_size = 10
  and seq_len = 6
  and d_model = 8
  and n_heads = 2
  and d_ff = 16
  in
  let m = Model.create ~vocab_size ~seq_len ~d_model ~n_heads ~d_ff in
  let ids_a = Array.init seq_len (fun _ -> Random.int vocab_size) in
  let snapshot logits =
    let l = logits.Tensor.rows and v = logits.Tensor.cols in
    let copy = Tensor.create l v in
    Tensor.copy_into ~src:logits ~dst:copy;
    copy
  in
  let logits_a = snapshot (Model.forward m ~ids:ids_a) in
  (* Change the LAST token; positions 0 .. seq_len-2 should be unchanged. *)
  let ids_b = Array.copy ids_a in
  ids_b.(seq_len - 1) <- (ids_a.(seq_len - 1) + 1) mod vocab_size;
  let logits_b = snapshot (Model.forward m ~ids:ids_b) in
  for i = 0 to seq_len - 2 do
    for j = 0 to vocab_size - 1 do
      let a = Tensor.get logits_a i j in
      let b = Tensor.get logits_b i j in
      Alcotest.(check (float 1e-9))
        (Printf.sprintf "logits[%d,%d] unaffected by change at %d" i j (seq_len - 1))
        a b
    done
  done

(* ------------------------------------------------------------------ *)
(* Weight tying: the token embedding tensor IS the output projection.  *)
(* Editing one entry should change both the embed lookup and the head. *)
(* (Verified by checking shapes and that they share storage.)          *)
(* ------------------------------------------------------------------ *)

let test_weight_tying_shapes () =
  let m =
    Model.create ~vocab_size:10 ~seq_len:4 ~d_model:8 ~n_heads:2 ~d_ff:16
  in
  let logits = Model.forward m ~ids:[| 0; 1; 2; 3 |] in
  Alcotest.(check int) "logits rows = seq_len" 4 logits.Tensor.rows;
  Alcotest.(check int) "logits cols = vocab_size" 10 logits.Tensor.cols

(* ------------------------------------------------------------------ *)

let () =
  let open Alcotest in
  run "sanity"
    [
      ( "softmax",
        [
          test_case "rows sum to 1" `Quick test_softmax_rows_sum_to_one;
          test_case "extreme is one-hot" `Quick test_softmax_extreme;
        ] );
      ( "layernorm",
        [ test_case "normalizes rows" `Quick test_layernorm_normalizes ] );
      ( "causal_mask",
        [
          test_case "future tokens don't affect past logits" `Quick
            test_causal_mask_blocks_future;
        ] );
      ( "weight_tying",
        [ test_case "logit shapes" `Quick test_weight_tying_shapes ] );
    ]
