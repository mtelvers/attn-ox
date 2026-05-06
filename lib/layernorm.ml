(* LayerNorm.

   For each row x of the input (length [dim]):
     μ        = mean(x)
     σ        = sqrt(var(x) + ε)
     z        = (x - μ) / σ              -- normalized
     y        = γ ⊙ z + β                -- learned scale + shift

   γ and β are per-feature (length dim), shared across rows. *)

type t = {
  dim : int;
  seq_len : int;
  gamma : Tensor.t;       (* 1 x dim *)
  beta : Tensor.t;        (* 1 x dim *)
  gamma_grad : Tensor.t;
  beta_grad : Tensor.t;
  cache_inv_std : float array;  (* per row *)
  cache_z : Tensor.t;            (* seq_len x dim, the (x-μ)/σ values *)
}

let create ~dim ~seq_len =
  let gamma = Tensor.create 1 dim in
  let beta = Tensor.create 1 dim in
  Array.fill gamma.Tensor.data 0 dim 1.0;
  {
    dim; seq_len;
    gamma; beta;
    gamma_grad = Tensor.create 1 dim;
    beta_grad = Tensor.create 1 dim;
    cache_inv_std = Array.make seq_len 0.0;
    cache_z = Tensor.create seq_len dim;
  }

let forward t ~x ~out =
  let eps = 1e-5 in
  for i = 0 to t.seq_len - 1 do
    let off = i * t.dim in
    let mean = ref 0.0 in
    for j = 0 to t.dim - 1 do
      mean := !mean +. x.Tensor.data.(off + j)
    done;
    let mean = !mean /. float_of_int t.dim in
    let var = ref 0.0 in
    for j = 0 to t.dim - 1 do
      let d = x.Tensor.data.(off + j) -. mean in
      var := !var +. d *. d
    done;
    let var = !var /. float_of_int t.dim in
    let inv_std = 1.0 /. sqrt (var +. eps) in
    t.cache_inv_std.(i) <- inv_std;
    for j = 0 to t.dim - 1 do
      let z = (x.Tensor.data.(off + j) -. mean) *. inv_std in
      t.cache_z.Tensor.data.(off + j) <- z;
      out.Tensor.data.(off + j) <-
        z *. t.gamma.Tensor.data.(j) +. t.beta.Tensor.data.(j)
    done
  done

(* Standard LayerNorm backward.
   For row x with N = dim:
     dβ_j  +=  Σ_i dy_{i,j}
     dγ_j  +=  Σ_i dy_{i,j} * z_{i,j}
     dz_{i,j} = dy_{i,j} * γ_j
     dx_{i,k} = (1/σ_i) * (dz_{i,k} - mean(dz) - z_{i,k} * mean(dz * z))
   where the means inside dx are over j (the feature dim) for that row. *)
let backward t ~d_out ~d_in =
  let n = float_of_int t.dim in
  let dz = Array.make t.dim 0.0 in
  for i = 0 to t.seq_len - 1 do
    let off = i * t.dim in
    let inv_std = t.cache_inv_std.(i) in
    let mean_dz = ref 0.0 in
    let mean_dz_z = ref 0.0 in
    for j = 0 to t.dim - 1 do
      let dy = d_out.Tensor.data.(off + j) in
      let z = t.cache_z.Tensor.data.(off + j) in
      t.beta_grad.Tensor.data.(j) <- t.beta_grad.Tensor.data.(j) +. dy;
      t.gamma_grad.Tensor.data.(j) <- t.gamma_grad.Tensor.data.(j) +. dy *. z;
      let v = dy *. t.gamma.Tensor.data.(j) in
      dz.(j) <- v;
      mean_dz := !mean_dz +. v;
      mean_dz_z := !mean_dz_z +. v *. z
    done;
    let mean_dz = !mean_dz /. n in
    let mean_dz_z = !mean_dz_z /. n in
    for j = 0 to t.dim - 1 do
      let z = t.cache_z.Tensor.data.(off + j) in
      d_in.Tensor.data.(off + j) <-
        inv_std *. (dz.(j) -. mean_dz -. z *. mean_dz_z)
    done
  done

let zero_grads t =
  Tensor.zero_ t.gamma_grad;
  Tensor.zero_ t.beta_grad

let params t = [(t.gamma, t.gamma_grad); (t.beta, t.beta_grad)]
