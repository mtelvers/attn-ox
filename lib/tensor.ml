(* Row-major dense matrices over float. *)

type t = {
  rows : int;
  cols : int;
  data : float array;
}

let create rows cols = { rows; cols; data = Array.make (rows * cols) 0.0 }

let zero_ m = Array.fill m.data 0 (Array.length m.data) 0.0

let copy_into ~src ~dst =
  Array.blit src.data 0 dst.data 0 (Array.length src.data)

let get m i j = m.data.(i * m.cols + j)
let set m i j v = m.data.(i * m.cols + j) <- v

let scale_inplace m ~by = Array.map_inplace (fun x -> x *. by) m.data

let fill_random ?(scale = 1.0) m =
  Array.map_inplace (fun _ -> (Random.float 2.0 -. 1.0) *. scale) m.data

let randn ~rows ~cols ~scale =
  let m = create rows cols in
  fill_random ~scale m;
  m

(* Xavier-style init: scale = 1/sqrt(fan_in). *)
let init_linear ~fan_in ~rows ~cols =
  let scale = 1.0 /. sqrt (float_of_int fan_in) in
  randn ~rows ~cols ~scale
