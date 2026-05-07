(* Single-hex-digit addition dataset.

   Sequence layout (length 8):
     position:   0    1   2   3   4   5    6    7
     token:     BOS  a   +   b   =   c1   c2   PAD

   At each position i the model produces a logit vector; we only care
   about positions 4 (predicts c1) and 5 (predicts c2). Other positions
   are masked out of the loss.

   The answer c = a + b with a, b ∈ [0, 15] lies in [0, 30], so c1 ∈
   [0, 1] and c2 ∈ [0, 15]. Both digits are hex.
*)

(* Vocab layout: digits 0..15 occupy token IDs 0..15, then specials. *)
let radix = 16
let plus = 16
let eq = 17
let bos = 18
let pad = 19

let vocab_size = 32   (* radix + 4 specials = 20, padded to a power of 2 *)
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
  let c1 = c / radix in
  let c2 = c mod radix in
  let ids = [| bos; a; plus; b; eq; c1; c2; pad |] in
  let targets = Array.make seq_len 0 in
  targets.(4) <- c1;
  targets.(5) <- c2;
  let mask = Array.make seq_len false in
  mask.(4) <- true;
  mask.(5) <- true;
  { ids; targets; mask; a; b }

(* All radix*radix = 256 distinct (a, b) examples. *)
let all () = Array.init (radix * radix) (fun k -> make (k / radix) (k mod radix))
