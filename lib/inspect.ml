(* Post-training inspection: dump what the model learned.

   For one chosen example, after a forward pass:
     - the input tokens
     - the top-3 predicted tokens at each answer position, with probabilities
     - the per-head attention probability matrices

   Reads activation caches that the forward pass populated. *)

let hex_digit n = Printf.sprintf "%x" n   (* 0..9 -> "0".."9", 10..15 -> "a".."f" *)

let token_label tok =
  if tok < Data.radix then hex_digit tok
  else if tok = Data.plus then "+"
  else if tok = Data.eq then "="
  else if tok = Data.bos then "BOS"
  else if tok = Data.pad then "PAD"
  else Printf.sprintf "?%d" tok

let position_label ex i =
  match i with
  | 0 -> "BOS"
  | 1 -> hex_digit ex.Data.a
  | 2 -> "+"
  | 3 -> hex_digit ex.Data.b
  | 4 -> "="
  | 5 -> "c1"
  | 6 -> "c2"
  | _ -> "PAD"

(* Top-3 predictions from a logit row, with softmax probabilities. *)
let top3_from_logits logits ~row =
  let v = logits.Tensor.cols in
  let probs = Array.make v 0.0 in
  let mx = ref neg_infinity in
  for j = 0 to v - 1 do
    let x = Tensor.get logits row j in
    if x > !mx then mx := x
  done;
  let sum = ref 0.0 in
  for j = 0 to v - 1 do
    let e = exp (Tensor.get logits row j -. !mx) in
    probs.(j) <- e;
    sum := !sum +. e
  done;
  let inv = 1.0 /. !sum in
  for j = 0 to v - 1 do probs.(j) <- probs.(j) *. inv done;
  let idx = Array.init v Fun.id in
  Array.sort (fun a b -> Float.compare probs.(b) probs.(a)) idx;
  [ idx.(0), probs.(idx.(0)); idx.(1), probs.(idx.(1)); idx.(2), probs.(idx.(2)) ]

let dump_attention_head ~head_idx ~probs ~ex ~seq_len =
  Printf.printf "\n  head %d  (rows attend to cols, causal mask hides upper triangle)\n"
    head_idx;
  Printf.printf "          ";
  for j = 0 to seq_len - 1 do
    Printf.printf " %5s" (position_label ex j)
  done;
  Printf.printf "\n";
  for i = 0 to seq_len - 1 do
    Printf.printf "    %5s " (position_label ex i);
    for j = 0 to seq_len - 1 do
      let p = Tensor.get probs i j in
      if j > i then Printf.printf "      ·"
      else if p < 0.005 then Printf.printf " %5.3f" p
      else Printf.printf " %5.3f" p
    done;
    Printf.printf "\n"
  done

(* Dump the full 8 × vocab_size softmax probability matrix. *)
let dump_full_probs ~logits ~ex =
  let seq_len = logits.Tensor.rows and v = logits.Tensor.cols in
  let probs = Tensor.create seq_len v in
  Tensor.copy_into ~src:logits ~dst:probs;
  Ops.softmax_rows probs;
  Printf.printf "\nfull output (8 × %d softmax probabilities):\n" v;
  Printf.printf "  position           ";
  for j = 0 to v - 1 do
    Printf.printf "%5s " (token_label j)
  done;
  Printf.printf "\n";
  for i = 0 to seq_len - 1 do
    Printf.printf "  pos %d (%-3s)        " i (position_label ex i);
    for j = 0 to v - 1 do
      let p = Tensor.get probs i j in
      if p < 0.005 then Printf.printf "%5s " "·"
      else Printf.printf "%5.2f " p
    done;
    Printf.printf "\n"
  done

let dump_example model (ex : Data.example) =
  let logits = Model.forward model ~ids:ex.Data.ids in
  let seq_len = ex.Data.ids |> Array.length in

  Printf.printf "\n────────── inspecting %x + %x ──────────\n" ex.Data.a ex.Data.b;
  Printf.printf "input ids  : ";
  Array.iter (fun t -> Printf.printf "%s " (token_label t)) ex.Data.ids;
  Printf.printf "\n";
  Printf.printf "positions  : ";
  for i = 0 to seq_len - 1 do
    Printf.printf "%s " (position_label ex i)
  done;
  Printf.printf "\n";

  Printf.printf "\ntop-3 predictions at the answer positions:\n";
  List.iter
    (fun row ->
      let pos = position_label ex row in
      let target = token_label ex.Data.targets.(row) in
      Printf.printf "  pos %d (%s, target=%s):" row pos target;
      List.iter
        (fun (tok, p) ->
          Printf.printf "  %s=%.3f" (token_label tok) p)
        (top3_from_logits logits ~row);
      Printf.printf "\n")
    [ 4; 5 ];

  dump_full_probs ~logits ~ex;

  let attn = model.Model.block.Transformer_block.attn in
  Printf.printf "\nattention probabilities at convergence:";
  for h = 0 to attn.Attention.n_heads - 1 do
    dump_attention_head
      ~head_idx:h
      ~probs:attn.Attention.cache_probs.(h)
      ~ex
      ~seq_len:attn.Attention.seq_len
  done
