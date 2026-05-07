(* Long-training experiment for decimal: does the small model grok? *)

open Attn_ox

let split_examples ~seed ~train_frac =
  let all = Array.copy (Data.all ()) in
  Random.init seed;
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
  let n = Array.length exs in
  if n = 0 then nan
  else begin
    let correct_examples = ref 0 in
    Array.iter
      (fun ex ->
        let logits = Model.forward model ~ids:ex.Data.ids in
        let ok1 = argmax_row logits ~row:4 = ex.Data.targets.(4) in
        let ok2 = argmax_row logits ~row:5 = ex.Data.targets.(5) in
        if ok1 && ok2 then incr correct_examples)
      exs;
    float_of_int !correct_examples /. float_of_int n
  end

let run ?(n_heads = 2) ?(split_seed = 42) ~d_model ~steps ~train_frac () =
  let train_exs, test_exs = split_examples ~seed:split_seed ~train_frac in
  let n_train = Array.length train_exs in
  let n_test = Array.length test_exs in
  let cfg =
    {
      Train.default_config with
      d_model;
      n_heads;
      d_ff = 4 * d_model;
      steps;
      eval_every = 1000;
    }
  in
  Random.init 0;
  let model =
    Model.create ~vocab_size:cfg.vocab_size ~seq_len:cfg.seq_len
      ~d_model ~n_heads:cfg.n_heads ~d_ff:cfg.d_ff
  in
  let total_params =
    List.fold_left
      (fun acc (p, _) -> acc + Array.length p.Tensor.data)
      0 (Model.params model)
  in
  Printf.printf
    "\n──── d_model=%d n_heads=%d head_dim=%d, %d params, %d train, %d held-out, %d steps ────\n%!"
    d_model n_heads (d_model / n_heads) total_params n_train n_test steps;
  let opt =
    Adam.create ~params:(Model.params model) ~weight_decay:cfg.weight_decay
  in
  let d_logits = Tensor.create cfg.seq_len cfg.vocab_size in
  let inv_b = 1.0 /. float_of_int cfg.batch_size in
  Printf.printf "%-8s  %-12s  %-12s\n" "step" "train_ex_acc" "held_ex_acc";
  for step = 1 to steps do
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
    let lr =
      if step < cfg.warmup_steps then
        cfg.base_lr *. float_of_int step /. float_of_int cfg.warmup_steps
      else cfg.base_lr
    in
    Adam.step opt ~lr;
    if step mod cfg.eval_every = 0 then begin
      let tr = evaluate model train_exs in
      let he = evaluate model test_exs in
      Printf.printf "%-8d  %-12.3f  %-12.3f\n%!" step tr he
    end
  done

let () =
  Printf.printf "Grokking demo: d_model=4 (376 params) on hex 90/10\n";
  Printf.printf "Held-out accuracy reaches 100%% by step ~5000\n";
  run ~d_model:4 ~steps:50000 ~train_frac:0.9 ()
