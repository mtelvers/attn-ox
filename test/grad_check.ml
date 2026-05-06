(* Finite-difference gradient checks for every block + full model.

   For each block we:
     1. Build with random parameters and random input x.
     2. Pick a random "upstream" gradient u (same shape as the block's output).
     3. Define loss = <output(x), u>. Then dL/d(output) = u exactly,
        so calling backward(u) yields the analytical gradients.
     4. For each parameter (and the input where applicable), perturb each
        entry by ±eps, recompute forward + loss, compare to the analytical
        gradient via two-sided finite differences.

   Tolerance: absolute < 1e-4 OR relative < 1e-3 — float64 + tanh/exp limits
   how tight we can go.
*)

open Attn_ox

let eps = 1e-5
let abs_tol = 1e-4
let rel_tol = 1e-3

let randomize ?scale t = Tensor.fill_random ?scale t

let dot a b =
  let acc = ref 0.0 in
  Array.iter2 (fun ai bi -> acc := !acc +. (ai *. bi)) a.Tensor.data b.Tensor.data;
  !acc

let close ~label ~analytic ~numeric =
  let abs_err = Float.abs (numeric -. analytic) in
  let rel_err = abs_err /. (Float.abs numeric +. 1e-10) in
  if abs_err > abs_tol && rel_err > rel_tol then
    Alcotest.failf
      "grad mismatch %s: analytic=%.6g numeric=%.6g abs=%.3g rel=%.3g"
      label analytic numeric abs_err rel_err

(* Check every entry of [param] against finite differences. [loss_fn] must
   recompute forward + return scalar loss with current parameter values. *)
let check_param ~name ~param ~grad ~loss_fn =
  let n = Array.length param.Tensor.data in
  for i = 0 to n - 1 do
    let saved = param.Tensor.data.(i) in
    param.Tensor.data.(i) <- saved +. eps;
    let lp = loss_fn () in
    param.Tensor.data.(i) <- saved -. eps;
    let lm = loss_fn () in
    param.Tensor.data.(i) <- saved;
    let numeric = (lp -. lm) /. (2.0 *. eps) in
    let analytic = grad.Tensor.data.(i) in
    close ~label:(Printf.sprintf "%s[%d]" name i) ~analytic ~numeric
  done

(* Subsample variant for big tensors (full-model test). *)
let check_param_subset ?(sample_n = 30) ~name ~param ~grad ~loss_fn () =
  let n = Array.length param.Tensor.data in
  let stride = max 1 (n / sample_n) in
  let i = ref 0 in
  while !i < n do
    let idx = !i in
    let saved = param.Tensor.data.(idx) in
    param.Tensor.data.(idx) <- saved +. eps;
    let lp = loss_fn () in
    param.Tensor.data.(idx) <- saved -. eps;
    let lm = loss_fn () in
    param.Tensor.data.(idx) <- saved;
    let numeric = (lp -. lm) /. (2.0 *. eps) in
    let analytic = grad.Tensor.data.(idx) in
    close ~label:(Printf.sprintf "%s[%d]" name idx) ~analytic ~numeric;
    i := !i + stride
  done

(* ------------------------------------------------------------------ *)
(* Per-block tests.                                                    *)
(* ------------------------------------------------------------------ *)

let test_loss_softmax_ce () =
  Random.init 42;
  let l = 4 and v = 6 in
  let logits = Tensor.create l v in
  randomize logits;
  let targets = Array.init l (fun _ -> Random.int v) in
  let mask = [| true; false; true; true |] in
  let d_logits = Tensor.create l v in
  let loss_fn () =
    Loss.forward_and_grad ~logits ~targets ~mask ~d_logits
  in
  let _ = loss_fn () in
  let analytic = Tensor.create l v in
  Tensor.copy_into ~src:d_logits ~dst:analytic;
  check_param ~name:"loss.logits" ~param:logits ~grad:analytic ~loss_fn

let test_embedding () =
  Random.init 1;
  let vocab_size = 8 and seq_len = 4 and d_model = 6 in
  let e = Embedding.create ~vocab_size ~seq_len ~d_model in
  let ids = Array.init seq_len (fun _ -> Random.int vocab_size) in
  let out = Tensor.create seq_len d_model in
  let upstream = Tensor.create seq_len d_model in
  randomize upstream;
  let loss_fn () =
    Embedding.forward e ~ids ~out;
    dot out upstream
  in
  Embedding.zero_grads e;
  Embedding.forward e ~ids ~out;
  Embedding.backward e ~d_out:upstream;
  List.iteri
    (fun idx (param, grad) ->
      check_param ~name:(Printf.sprintf "emb.p%d" idx) ~param ~grad ~loss_fn)
    (Embedding.params e)

let test_layernorm () =
  Random.init 2;
  let seq_len = 4 and dim = 6 in
  let ln = Layernorm.create ~dim ~seq_len in
  (* Perturb γ, β away from init so the test exercises non-trivial grads. *)
  List.iter (fun (p, _) -> randomize ~scale:0.3 p) (Layernorm.params ln);
  let x = Tensor.create seq_len dim in
  randomize x;
  let out = Tensor.create seq_len dim in
  let upstream = Tensor.create seq_len dim in
  randomize upstream;
  let loss_fn () =
    Layernorm.forward ln ~x ~out;
    dot out upstream
  in
  Layernorm.zero_grads ln;
  Layernorm.forward ln ~x ~out;
  let dx = Tensor.create seq_len dim in
  Layernorm.backward ln ~d_out:upstream ~d_in:dx;
  List.iteri
    (fun idx (param, grad) ->
      check_param ~name:(Printf.sprintf "ln.p%d" idx) ~param ~grad ~loss_fn)
    (Layernorm.params ln);
  check_param ~name:"ln.x" ~param:x ~grad:dx ~loss_fn

let test_attention () =
  Random.init 3;
  let seq_len = 4 and d_model = 8 and n_heads = 2 in
  let a = Attention.create ~d_model ~n_heads ~seq_len in
  let x = Tensor.create seq_len d_model in
  randomize x;
  let out = Tensor.create seq_len d_model in
  let upstream = Tensor.create seq_len d_model in
  randomize upstream;
  let loss_fn () =
    Attention.forward a ~x ~out;
    dot out upstream
  in
  Attention.zero_grads a;
  Attention.forward a ~x ~out;
  let dx = Tensor.create seq_len d_model in
  Attention.backward a ~d_out:upstream ~d_in:dx;
  List.iteri
    (fun idx (param, grad) ->
      check_param ~name:(Printf.sprintf "attn.p%d" idx) ~param ~grad ~loss_fn)
    (Attention.params a);
  check_param ~name:"attn.x" ~param:x ~grad:dx ~loss_fn

let test_ffn () =
  Random.init 4;
  let seq_len = 4 and d_model = 6 and d_ff = 12 in
  let f = Ffn.create ~d_model ~d_ff ~seq_len in
  let x = Tensor.create seq_len d_model in
  randomize x;
  let out = Tensor.create seq_len d_model in
  let upstream = Tensor.create seq_len d_model in
  randomize upstream;
  let loss_fn () =
    Ffn.forward f ~x ~out;
    dot out upstream
  in
  Ffn.zero_grads f;
  Ffn.forward f ~x ~out;
  let dx = Tensor.create seq_len d_model in
  Ffn.backward f ~d_out:upstream ~d_in:dx;
  List.iteri
    (fun idx (param, grad) ->
      check_param ~name:(Printf.sprintf "ffn.p%d" idx) ~param ~grad ~loss_fn)
    (Ffn.params f);
  check_param ~name:"ffn.x" ~param:x ~grad:dx ~loss_fn

let test_transformer_block () =
  Random.init 5;
  let seq_len = 4 and d_model = 8 and n_heads = 2 and d_ff = 16 in
  let blk = Transformer_block.create ~d_model ~n_heads ~d_ff ~seq_len in
  (* Perturb LN params away from init. *)
  List.iter
    (fun (p, _) -> randomize ~scale:0.2 p)
    (Transformer_block.params blk);
  let x = Tensor.create seq_len d_model in
  randomize x;
  let out = Tensor.create seq_len d_model in
  let upstream = Tensor.create seq_len d_model in
  randomize upstream;
  let loss_fn () =
    Transformer_block.forward blk ~x ~out;
    dot out upstream
  in
  Transformer_block.zero_grads blk;
  Transformer_block.forward blk ~x ~out;
  let dx = Tensor.create seq_len d_model in
  Transformer_block.backward blk ~d_out:upstream ~d_in:dx;
  List.iteri
    (fun idx (param, grad) ->
      check_param ~name:(Printf.sprintf "blk.p%d" idx) ~param ~grad ~loss_fn)
    (Transformer_block.params blk);
  check_param ~name:"blk.x" ~param:x ~grad:dx ~loss_fn

(* End-to-end: real cross-entropy loss back through the whole model. *)
let test_model_with_ce_loss () =
  Random.init 6;
  let vocab_size = 8
  and seq_len = 5
  and d_model = 8
  and n_heads = 2
  and d_ff = 16
  in
  let m = Model.create ~vocab_size ~seq_len ~d_model ~n_heads ~d_ff in
  (* LN γ/β are at init (1, 0); perturb so grads aren't trivial. *)
  List.iter (fun (p, _) -> randomize ~scale:0.1 p) (Model.params m);
  let ids = Array.init seq_len (fun _ -> Random.int vocab_size) in
  let targets = Array.init seq_len (fun _ -> Random.int vocab_size) in
  let mask = Array.init seq_len (fun i -> i >= 2) in
  let d_logits = Tensor.create seq_len vocab_size in
  let loss_fn () =
    let logits = Model.forward m ~ids in
    Loss.forward_and_grad ~logits ~targets ~mask ~d_logits
  in
  Model.zero_grads m;
  let _ = loss_fn () in
  Model.backward m ~d_logits;
  List.iteri
    (fun idx (param, grad) ->
      check_param_subset
        ~name:(Printf.sprintf "model.p%d" idx)
        ~param ~grad ~loss_fn ())
    (Model.params m)

let () =
  let open Alcotest in
  run "grad_check"
    [
      ( "loss",
        [ test_case "softmax-CE wrt logits" `Quick test_loss_softmax_ce ] );
      ("embedding", [ test_case "tok + pos" `Quick test_embedding ]);
      ("layernorm", [ test_case "γ, β, x" `Quick test_layernorm ]);
      ("attention", [ test_case "Wq Wk Wv Wo + x" `Quick test_attention ]);
      ("ffn", [ test_case "W1 W2 + x" `Quick test_ffn ]);
      ( "transformer_block",
        [ test_case "all params + x" `Quick test_transformer_block ] );
      ( "model",
        [
          test_case "full model + CE loss"
            `Quick test_model_with_ce_loss;
        ] );
    ]
