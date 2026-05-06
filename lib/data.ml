(* Single-digit addition dataset.

   Sequence layout (length 8):
     position:   0    1   2   3   4   5    6    7
     token:     BOS  a   +   b   =   c1   c2   PAD

   At each position i the model produces a logit vector; in standard
   next-token prediction, position i's logits should match token (i+1).
   For this task we only care about positions 4 (predicts c1) and 5
   (predicts c2). Other positions are masked out of the loss.

   The answer c = a + b lies in [0, 18], so c1 ∈ {0, 1} and c2 ∈ [0, 9].
*)

let bos = 12
let plus = 10
let eq = 11
let pad = 14

let vocab_size = 16
let seq_len = 8

type example = {
  ids : int array;       (* length seq_len *)
  targets : int array;   (* length seq_len; only entries where mask=true matter *)
  mask : bool array;     (* length seq_len *)
  a : int;
  b : int;
}

let make a b =
  let c = a + b in
  let c1 = c / 10 in
  let c2 = c mod 10 in
  let ids = [| bos; a; plus; b; eq; c1; c2; pad |] in
  let targets = Array.make seq_len 0 in
  targets.(4) <- c1;
  targets.(5) <- c2;
  let mask = Array.make seq_len false in
  mask.(4) <- true;
  mask.(5) <- true;
  { ids; targets; mask; a; b }

(* All 100 distinct (a, b) examples. *)
let all () = Array.init 100 (fun k -> make (k / 10) (k mod 10))
