(* Training loop for single-digit addition.

   Each training step:
     1. zero gradients on the model
     2. for each example in the batch: forward → loss → backward (grads accumulate)
     3. divide gradients by batch_size (so the step uses the mean grad)
     4. AdamW step

   Eval: argmax over vocab at the answer positions; per-digit accuracy. *)

type config = {
  vocab_size : int;
  seq_len : int;
  d_model : int;
  n_heads : int;
  d_ff : int;
  steps : int;
  batch_size : int;
  base_lr : float;
  warmup_steps : int;
  weight_decay : float;
  eval_every : int;
}

type stats = {
  cfg : config;
  total_params : int;
  first_step_100pct : int option;
  final_loss : float;
  final_digit_acc : float;
  final_ex_acc : float;
  cpu_seconds : float;
}

let count_params model =
  List.fold_left
    (fun acc (p, _) -> acc + Array.length p.Tensor.data)
    0 (Model.params model)

let default_config : config = {
  vocab_size = Data.vocab_size;
  seq_len = Data.seq_len;
  d_model = 32;
  n_heads = 2;
  d_ff = 128;
  steps = 5000;
  batch_size = 16;
  base_lr = 1e-3;
  warmup_steps = 50;
  weight_decay = 0.01;
  eval_every = 250;
}

let argmax_row logits ~row =
  let v = logits.Tensor.cols in
  let best = ref 0 and best_v = ref neg_infinity in
  for j = 0 to v - 1 do
    let x = Tensor.get logits row j in
    if x > !best_v then (best_v := x; best := j)
  done;
  !best

(* Returns (per-digit accuracy, per-example accuracy). A digit is correct
   when both c1 and c2 match. *)
let evaluate model exs =
  let correct_digits = ref 0 and total_digits = ref 0 in
  let correct_examples = ref 0 in
  Array.iter
    (fun ex ->
      let logits = Model.forward model ~ids:ex.Data.ids in
      let ok1 = argmax_row logits ~row:4 = ex.Data.targets.(4) in
      let ok2 = argmax_row logits ~row:5 = ex.Data.targets.(5) in
      if ok1 then incr correct_digits;
      if ok2 then incr correct_digits;
      total_digits := !total_digits + 2;
      if ok1 && ok2 then incr correct_examples)
    exs;
  let n = Array.length exs in
  ( float_of_int !correct_digits /. float_of_int !total_digits,
    float_of_int !correct_examples /. float_of_int n )

let lr_at_step ~base_lr ~warmup_steps step =
  if step < warmup_steps then
    base_lr *. (float_of_int step /. float_of_int warmup_steps)
  else base_lr

let scale_grads model ~by =
  List.iter (fun (_, g) -> Tensor.scale_inplace g ~by) (Model.params model)

let run ?(cfg = default_config) ?(seed = 0) ?(verbose = true) () =
  Random.init seed;
  let model =
    Model.create ~vocab_size:cfg.vocab_size ~seq_len:cfg.seq_len
      ~d_model:cfg.d_model ~n_heads:cfg.n_heads ~d_ff:cfg.d_ff
  in
  let opt = Adam.create ~params:(Model.params model) ~weight_decay:cfg.weight_decay in
  let exs = Data.all () in
  let n_exs = Array.length exs in
  let d_logits = Tensor.create cfg.seq_len cfg.vocab_size in
  let inv_b = 1.0 /. float_of_int cfg.batch_size in
  let total_params = count_params model in
  let first_100 = ref None in

  if verbose then
    Printf.printf
      "attn-ox: d_model=%d heads=%d d_ff=%d  seq=%d vocab=%d  batch=%d lr=%g  params=%d\n%!"
      cfg.d_model cfg.n_heads cfg.d_ff cfg.seq_len cfg.vocab_size cfg.batch_size
      cfg.base_lr total_params;

  let t0 = Sys.time () in
  let last_loss = ref 0.0 in
  for step = 1 to cfg.steps do
    Model.zero_grads model;
    let batch_loss = ref 0.0 in
    for _ = 1 to cfg.batch_size do
      let ex = exs.(Random.int n_exs) in
      let logits = Model.forward model ~ids:ex.Data.ids in
      let loss =
        Loss.forward_and_grad ~logits ~targets:ex.Data.targets ~mask:ex.Data.mask
          ~d_logits
      in
      Model.backward model ~d_logits;
      batch_loss := !batch_loss +. loss
    done;
    scale_grads model ~by:inv_b;
    let lr = lr_at_step ~base_lr:cfg.base_lr ~warmup_steps:cfg.warmup_steps step in
    Adam.step opt ~lr;
    last_loss := !batch_loss *. inv_b;
    if step mod cfg.eval_every = 0 then begin
      let digit_acc, ex_acc = evaluate model exs in
      if !first_100 = None && ex_acc >= 1.0 then first_100 := Some step;
      if verbose then
        Printf.printf "step %4d  loss=%.4f  digit_acc=%.3f  ex_acc=%.3f\n%!" step
          !last_loss digit_acc ex_acc
    end
  done;
  let cpu_seconds = Sys.time () -. t0 in

  let digit_acc, ex_acc = evaluate model exs in
  if verbose then begin
    Printf.printf "\nfinal: digit_acc=%.3f  ex_acc=%.3f\n" digit_acc ex_acc;
    Printf.printf "\nsample predictions:\n";
    for _ = 0 to 9 do
      let ex = exs.(Random.int n_exs) in
      let logits = Model.forward model ~ids:ex.Data.ids in
      let p1 = argmax_row logits ~row:4 in
      let p2 = argmax_row logits ~row:5 in
      let ok = p1 = ex.Data.targets.(4) && p2 = ex.Data.targets.(5) in
      Printf.printf "  %x + %x = %x%x  (truth %x%x)  %s\n" ex.Data.a ex.Data.b
        p1 p2 ex.Data.targets.(4) ex.Data.targets.(5)
        (if ok then "OK" else "WRONG")
    done;
    Inspect.dump_example model (Data.make 8 10)
  end;
  {
    cfg;
    total_params;
    first_step_100pct = !first_100;
    final_loss = !last_loss;
    final_digit_acc = digit_acc;
    final_ex_acc = ex_acc;
    cpu_seconds;
  }
