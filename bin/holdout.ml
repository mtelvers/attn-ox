(* Held-out experiment: train on a random subset of the (a, b) pairs and
   test on the rest. Tells us whether the model has *generalised* the rule
   a+b, or merely *memorised* the cases it saw. *)

open Attn_ox

let split_examples ~seed ~train_frac =
  let all = Array.copy (Data.all ()) in
  Random.init seed;
  (* Fisher-Yates shuffle. *)
  let n = Array.length all in
  for i = n - 1 downto 1 do
    let j = Random.int (i + 1) in
    let tmp = all.(i) in
    all.(i) <- all.(j);
    all.(j) <- tmp
  done;
  let n_train = int_of_float (float_of_int n *. train_frac) in
  let train = Array.sub all 0 n_train in
  let test = Array.sub all n_train (n - n_train) in
  (train, test)

let argmax_row logits ~row =
  let v = logits.Tensor.cols in
  let best = ref 0 and best_v = ref neg_infinity in
  for j = 0 to v - 1 do
    let x = Tensor.get logits row j in
    if x > !best_v then (best_v := x; best := j)
  done;
  !best

let evaluate model exs =
  let correct_digits = ref 0 in
  let correct_examples = ref 0 in
  Array.iter
    (fun ex ->
      let logits = Model.forward model ~ids:ex.Data.ids in
      let ok1 = argmax_row logits ~row:4 = ex.Data.targets.(4) in
      let ok2 = argmax_row logits ~row:5 = ex.Data.targets.(5) in
      if ok1 then incr correct_digits;
      if ok2 then incr correct_digits;
      if ok1 && ok2 then incr correct_examples)
    exs;
  let n = Array.length exs in
  let total_digits = 2 * n in
  ( float_of_int !correct_digits /. float_of_int total_digits,
    float_of_int !correct_examples /. float_of_int n )

let lr_at_step ~base_lr ~warmup_steps step =
  if step < warmup_steps then
    base_lr *. (float_of_int step /. float_of_int warmup_steps)
  else base_lr

let run_experiment ~train_frac ~split_seed ~train_seed =
  let cfg = Train.default_config in
  let cfg = { cfg with steps = 2000 } in
  let train_exs, test_exs =
    split_examples ~seed:split_seed ~train_frac
  in
  let n_train = Array.length train_exs in
  let n_test = Array.length test_exs in
  Printf.printf
    "\n────── train_frac = %.2f  (%d train, %d held-out) ──────\n%!"
    train_frac n_train n_test;

  Random.init train_seed;
  let model =
    Model.create ~vocab_size:cfg.vocab_size ~seq_len:cfg.seq_len
      ~d_model:cfg.d_model ~n_heads:cfg.n_heads ~d_ff:cfg.d_ff
  in
  let opt = Adam.create ~params:(Model.params model) ~weight_decay:cfg.weight_decay in
  let d_logits = Tensor.create cfg.seq_len cfg.vocab_size in
  let inv_b = 1.0 /. float_of_int cfg.batch_size in

  for step = 1 to cfg.steps do
    Model.zero_grads model;
    for _ = 1 to cfg.batch_size do
      let ex = train_exs.(Random.int n_train) in
      let logits = Model.forward model ~ids:ex.Data.ids in
      let _ =
        Loss.forward_and_grad ~logits ~targets:ex.Data.targets
          ~mask:ex.Data.mask ~d_logits
      in
      Model.backward model ~d_logits
    done;
    List.iter
      (fun (_, g) -> Tensor.scale_inplace g ~by:inv_b)
      (Model.params model);
    let lr = lr_at_step ~base_lr:cfg.base_lr ~warmup_steps:cfg.warmup_steps step in
    Adam.step opt ~lr;
    if step mod 200 = 0 then begin
      let train_da, train_ea = evaluate model train_exs in
      let test_da, test_ea = evaluate model test_exs in
      Printf.printf
        "  step %4d  train: digit=%.3f ex=%.3f   held-out: digit=%.3f ex=%.3f\n%!"
        step train_da train_ea test_da test_ea
    end
  done;

  let train_da, train_ea = evaluate model train_exs in
  let test_da, test_ea = evaluate model test_exs in
  Printf.printf
    "\n  final:  trained: digit=%.3f ex=%.3f   |   held-out: digit=%.3f ex=%.3f\n%!"
    train_da train_ea test_da test_ea;

  (* Show the held-out errors — the interesting cases. *)
  let errors = ref [] in
  Array.iter
    (fun ex ->
      let logits = Model.forward model ~ids:ex.Data.ids in
      let p1 = argmax_row logits ~row:4 in
      let p2 = argmax_row logits ~row:5 in
      let ok = p1 = ex.Data.targets.(4) && p2 = ex.Data.targets.(5) in
      if not ok then errors := (ex, p1, p2) :: !errors)
    test_exs;
  let errors = List.rev !errors in
  if errors <> [] then begin
    Printf.printf "  held-out errors (%d):\n" (List.length errors);
    List.iter
      (fun (ex, p1, p2) ->
        Printf.printf "    %d + %d = %d%d  (truth %d%d)\n" ex.Data.a ex.Data.b
          p1 p2 ex.Data.targets.(4) ex.Data.targets.(5))
      errors
  end else
    Printf.printf "  held-out errors: none — full generalisation\n"

let () =
  Printf.printf "Held-out generalisation test\n";
  let fracs = [ 0.5; 0.6; 0.7; 0.8; 0.9; 0.95 ] in
  List.iter
    (fun frac ->
      run_experiment ~train_frac:frac ~split_seed:42 ~train_seed:0)
    fracs
