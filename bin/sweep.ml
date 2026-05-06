(* Sweep d_model ∈ {32, 16, 8} on the same task with the same training budget.
   Each run keeps d_ff = 4 * d_model (the conventional ratio) and everything
   else identical. Reports first-step-to-100% accuracy, final accuracy, and
   CPU time. *)

open Attn_ox

let mk_cfg ~d_model ~steps =
  {
    Train.default_config with
    d_model;
    d_ff = 4 * d_model;
    steps;
  }

let print_row stats =
  let cfg = stats.Train.cfg in
  let first =
    match stats.first_step_100pct with
    | None -> "—"
    | Some s -> string_of_int s
  in
  Printf.printf "  d_model=%-3d d_ff=%-4d params=%-6d  cpu=%6.2fs  first_100%%=%-5s  final loss=%.4f  ex_acc=%.3f\n"
    cfg.d_model cfg.d_ff stats.total_params stats.cpu_seconds first
    stats.final_loss stats.final_ex_acc

let () =
  Printf.printf "sweeping d_model with d_ff = 4 * d_model, 2000 steps each, seed=0\n\n%!";
  let configs = [
    mk_cfg ~d_model:32 ~steps:2000;
    mk_cfg ~d_model:16 ~steps:2000;
    mk_cfg ~d_model:8  ~steps:2000;
  ] in
  let results = List.map (fun cfg ->
    Printf.printf "running d_model=%d ...\n%!" cfg.Train.d_model;
    Train.run ~cfg ~seed:0 ~verbose:false ()
  ) configs in
  Printf.printf "\nresults:\n";
  List.iter print_row results
