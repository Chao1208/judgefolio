/-
JudgeFolio formalization: basic definitions (the notation of §3.1 and of the beginning of
Appendix A of the paper)
Paper: JudgeFolio.

Notation
* `mean x`, `var x`, `sd x`: the mean, the population variance, and the population standard
  deviation across judges (or across items).
* `zs x`: standardization `zs(x) = (x − x̄·1)/sd(x)`.
* `ic z μ`: information coefficient `IC(z) = (1/p) Σ_j z_j·zs(μ)_j`.
* `sharpe R`: the Sharpe of a sequence of per-item returns, Eq. (2).
* `port r w`: the per-item return of the portfolio when all votes are valid and the weights sum
  to 1, Eq. (1).
* `muOf r`, `covOf r`: the mean vector μ and the covariance matrix Σ across items.
* `srOf μ S w = wᵀμ / √(wᵀSw)`; `srSq μ S w = (wᵀμ)² / (wᵀSw)`.
* `simplex`: the weights are nonnegative and sum to 1 (Δ).
-/
import Mathlib

open Finset

noncomputable section

namespace JudgeFolio

section Moments

variable {ι : Type*} [Fintype ι]

/-- Mean. -/
def mean (x : ι → ℝ) : ℝ := (∑ j, x j) / (Fintype.card ι : ℝ)

/-- Population variance. -/
def var (x : ι → ℝ) : ℝ := mean fun j => (x j - mean x) ^ 2

/-- Population standard deviation. -/
def sd (x : ι → ℝ) : ℝ := Real.sqrt (var x)

/-- Standardization `zs(x) = (x − x̄)/sd(x)`. -/
def zs (x : ι → ℝ) : ι → ℝ := fun j => (x j - mean x) / sd x

/-- Population covariance. -/
def cov (x y : ι → ℝ) : ℝ := mean fun j => (x j - mean x) * (y j - mean y)

/-- Information coefficient: the cross-sectional correlation between the direction `z` and
`zs(μ)` (when `z` is standardized). -/
def ic (z μ : ι → ℝ) : ℝ := mean fun j => z j * zs μ j

/-- Sharpe: Eq. (2). -/
def sharpe (R : ι → ℝ) : ℝ := mean R / sd R

lemma card_pos_real [Nonempty ι] : (0 : ℝ) < (Fintype.card ι : ℝ) := by
  exact_mod_cast Fintype.card_pos

lemma mean_add (x y : ι → ℝ) : mean (fun j => x j + y j) = mean x + mean y := by
  simp [mean, Finset.sum_add_distrib, add_div]

lemma mean_sub (x y : ι → ℝ) : mean (fun j => x j - y j) = mean x - mean y := by
  simp [mean, Finset.sum_sub_distrib, sub_div]

lemma mean_const_mul (c : ℝ) (x : ι → ℝ) : mean (fun j => c * x j) = c * mean x := by
  simp [mean, ← Finset.mul_sum, mul_div_assoc]

lemma mean_mul_const (x : ι → ℝ) (c : ℝ) : mean (fun j => x j * c) = mean x * c := by
  simp [mean, ← Finset.sum_mul, div_mul_eq_mul_div]

lemma mean_const [Nonempty ι] (c : ℝ) : mean (fun _ : ι => c) = c := by
  have h := card_pos_real (ι := ι)
  simp only [mean, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

lemma sum_eq_card_mul_mean [Nonempty ι] (x : ι → ℝ) :
    ∑ j, x j = (Fintype.card ι : ℝ) * mean x := by
  have h := card_pos_real (ι := ι)
  simp only [mean]
  field_simp

lemma mean_sub_mean [Nonempty ι] (x : ι → ℝ) : mean (fun j => x j - mean x) = 0 := by
  rw [mean_sub, mean_const]; ring

lemma sum_sub_mean [Nonempty ι] (x : ι → ℝ) : ∑ j, (x j - mean x) = 0 := by
  rw [sum_eq_card_mul_mean, mean_sub_mean, mul_zero]

lemma mean_nonneg {x : ι → ℝ} (h : ∀ j, 0 ≤ x j) : 0 ≤ mean x :=
  div_nonneg (Finset.sum_nonneg fun j _ => h j) (Nat.cast_nonneg _)

lemma var_nonneg (x : ι → ℝ) : 0 ≤ var x := mean_nonneg fun _ => sq_nonneg _

lemma var_eq [Nonempty ι] (x : ι → ℝ) : var x = mean (fun j => x j ^ 2) - mean x ^ 2 := by
  have h : (fun j => (x j - mean x) ^ 2)
      = fun j => (x j ^ 2 - (2 * mean x) * x j) + mean x ^ 2 := by
    funext j; ring
  rw [var, h, mean_add, mean_sub, mean_const_mul, mean_const]; ring

lemma sd_nonneg (x : ι → ℝ) : 0 ≤ sd x := Real.sqrt_nonneg _

lemma sd_sq (x : ι → ℝ) : sd x ^ 2 = var x := Real.sq_sqrt (var_nonneg x)

lemma sd_mul_self (x : ι → ℝ) : sd x * sd x = var x := Real.mul_self_sqrt (var_nonneg x)

/-- If the standard deviation is 0, every component equals the mean. -/
lemma eq_mean_of_sd_eq_zero [Nonempty ι] {x : ι → ℝ} (h : sd x = 0) (j : ι) : x j = mean x := by
  have hv : var x = 0 := by rw [← sd_sq, h]; ring
  have hc := card_pos_real (ι := ι)
  have hs : ∑ j, (x j - mean x) ^ 2 = 0 := by
    have : (∑ j, (x j - mean x) ^ 2) / (Fintype.card ι : ℝ) = 0 := hv
    rcases div_eq_zero_iff.mp this with h0 | h0
    · exact h0
    · exact absurd h0 hc.ne'
  have hj := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j - mean x))).mp hs j
    (Finset.mem_univ j)
  have : x j - mean x = 0 := by simpa using hj
  linarith

/-- `x = x̄·1 + sd(x)·zs(x)`; this also holds when the standard deviation is 0. -/
lemma decomp [Nonempty ι] (x : ι → ℝ) (j : ι) : x j = mean x + sd x * zs x j := by
  by_cases h : sd x = 0
  · rw [h, zero_mul, add_zero]; exact eq_mean_of_sd_eq_zero h j
  · simp only [zs]; field_simp; ring

lemma sum_zs [Nonempty ι] (x : ι → ℝ) : ∑ j, zs x j = 0 := by
  simp only [zs]
  rw [← Finset.sum_div, sum_sub_mean, zero_div]

lemma mean_zs [Nonempty ι] (x : ι → ℝ) : mean (zs x) = 0 := by
  simp [mean, sum_zs]

/-- The mean square of a standardized vector is 1, i.e. `‖zs(x)‖² = p` (when `sd(x) ≠ 0`). -/
lemma mean_zs_sq {x : ι → ℝ} (h : sd x ≠ 0) : mean (fun j => zs x j ^ 2) = 1 := by
  have h1 : (fun j => zs x j ^ 2) = fun j => (x j - mean x) ^ 2 * (1 / sd x ^ 2) := by
    funext j; simp only [zs]; field_simp
  rw [h1, mean_mul_const, ← var, ← sd_sq]
  field_simp

/-- `(1/p) Σ_j x_j·zs(x)_j = sd(x)`. -/
lemma mean_mul_zs_self [Nonempty ι] (x : ι → ℝ) : mean (fun j => x j * zs x j) = sd x := by
  by_cases h : sd x = 0
  · have : (fun j => x j * zs x j) = fun _ => (0 : ℝ) := by
      funext j; simp [zs, h]
    rw [this, mean_const, h]
  · have h1 : (fun j => x j * zs x j)
        = fun j => ((x j - mean x) ^ 2 + mean x * (x j - mean x)) * (1 / sd x) := by
      funext j; simp only [zs]; field_simp; ring
    rw [h1, mean_mul_const, mean_add, mean_const_mul, mean_sub_mean, ← var, ← sd_sq]
    field_simp
    ring

/-- `(1/p) Σ_j z_j·μ_j = sd(μ)·IC(z)`, provided `Σ_j z_j = 0`. -/
lemma mean_mul_eq_sd_mul_ic [Nonempty ι] (z μ : ι → ℝ) (hz : ∑ j, z j = 0) :
    mean (fun j => z j * μ j) = sd μ * ic z μ := by
  have h1 : (fun j => z j * μ j) = fun j => mean μ * z j + sd μ * (z j * zs μ j) := by
    funext j
    have := decomp μ j
    calc z j * μ j = z j * (mean μ + sd μ * zs μ j) := by rw [← this]
      _ = mean μ * z j + sd μ * (z j * zs μ j) := by ring
  have h2 : mean z = 0 := by simp [mean, hz]
  rw [h1, mean_add, mean_const_mul, mean_const_mul, h2, ic]; ring

end Moments

section Portfolio

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Inner product `xᵀy`. -/
def dot (x y : J → ℝ) : ℝ := ∑ j, x j * y j

/-- Bilinear form `xᵀSy`. -/
def bil (S : J → J → ℝ) (x y : J → ℝ) : ℝ := ∑ j, ∑ l, x j * S j l * y l

/-- Matrix-vector product `Sx`. -/
def mulV (S : J → J → ℝ) (x : J → ℝ) : J → ℝ := fun j => ∑ l, S j l * x l

/-- Per-item return of the portfolio, `R_i(w) = Σ_j w_j r_ij` (Eq. (1) when all votes are valid
and the weights sum to 1). -/
def port (r : I → J → ℝ) (w : J → ℝ) : I → ℝ := fun i => ∑ j, w j * r i j

/-- Mean vector μ across items. -/
def muOf (r : I → J → ℝ) : J → ℝ := fun j => mean fun i => r i j

/-- Covariance matrix Σ across items. -/
def covOf (r : I → J → ℝ) : J → J → ℝ := fun j l => cov (fun i => r i j) (fun i => r i l)

/-- `SR(w) = wᵀμ / √(wᵀSw)`. -/
def srOf (μ : J → ℝ) (S : J → J → ℝ) (w : J → ℝ) : ℝ := dot w μ / Real.sqrt (bil S w w)

/-- `SR(w)² = (wᵀμ)² / (wᵀSw)`. -/
def srSq (μ : J → ℝ) (S : J → J → ℝ) (w : J → ℝ) : ℝ := dot w μ ^ 2 / bil S w w

/-- The simplex Δ: the weights are nonnegative and sum to 1. -/
def simplex (J : Type*) [Fintype J] : Set (J → ℝ) := {w | (∀ j, 0 ≤ w j) ∧ ∑ j, w j = 1}

/-- Equal weights `w_EQ = 1/p`. -/
def wEQ (J : Type*) [Fintype J] : J → ℝ := fun _ => 1 / (Fintype.card J : ℝ)

lemma bil_eq_dot_mulV (S : J → J → ℝ) (x y : J → ℝ) : bil S x y = dot x (mulV S y) := by
  simp only [bil, dot, mulV, Finset.mul_sum, mul_assoc]

lemma dot_comm (x y : J → ℝ) : dot x y = dot y x := by
  simp only [dot, mul_comm]

lemma dot_add_left (x y z : J → ℝ) : dot (fun j => x j + y j) z = dot x z + dot y z := by
  simp only [dot, add_mul, Finset.sum_add_distrib]

lemma dot_smul_left (c : ℝ) (x z : J → ℝ) : dot (fun j => c * x j) z = c * dot x z := by
  simp only [dot, Finset.mul_sum, mul_assoc]

lemma bil_add_left (S : J → J → ℝ) (x y z : J → ℝ) :
    bil S (fun j => x j + y j) z = bil S x z + bil S y z := by
  simp only [bil, add_mul, Finset.sum_add_distrib]

lemma bil_add_right (S : J → J → ℝ) (x y z : J → ℝ) :
    bil S x (fun j => y j + z j) = bil S x y + bil S x z := by
  simp only [bil, mul_add, Finset.sum_add_distrib]

lemma bil_smul_left (S : J → J → ℝ) (c : ℝ) (x y : J → ℝ) :
    bil S (fun j => c * x j) y = c * bil S x y := by
  simp only [bil, Finset.mul_sum, mul_assoc]

lemma bil_smul_right (S : J → J → ℝ) (c : ℝ) (x y : J → ℝ) :
    bil S x (fun j => c * y j) = c * bil S x y := by
  simp only [bil, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
  ring

lemma bil_comm {S : J → J → ℝ} (hS : ∀ j l, S j l = S l j) (x y : J → ℝ) :
    bil S x y = bil S y x := by
  simp only [bil]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
  rw [hS l j]; ring

/-- When all votes are valid, the mean across items of the portfolio return is `wᵀμ`. -/
theorem mean_port (r : I → J → ℝ) (w : J → ℝ) : mean (port r w) = dot w (muOf r) := by
  simp only [mean, port, dot, muOf]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.mul_sum, mul_div_assoc]

/-- When all votes are valid, the variance across items of the portfolio return is `wᵀΣw`. -/
theorem var_port (r : I → J → ℝ) (w : J → ℝ) : var (port r w) = bil (covOf r) w w := by
  have h1 : ∀ i, port r w i - mean (port r w) = ∑ j, w j * (r i j - muOf r j) := by
    intro i
    rw [mean_port]
    simp only [port, dot, ← Finset.sum_sub_distrib, mul_sub]
  have h2 : ∀ i, (port r w i - mean (port r w)) ^ 2
      = ∑ j, ∑ l, w j * w l * ((r i j - muOf r j) * (r i l - muOf r l)) := by
    intro i
    rw [h1 i, sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    ring
  simp only [var, bil, covOf, cov]
  simp only [h2]
  simp only [mean, muOf]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [← Finset.mul_sum]
  ring

/-- §3.1: when all votes are valid, `SR(w) = wᵀμ / √(wᵀΣw)`. -/
theorem sharpe_port (r : I → J → ℝ) (w : J → ℝ) :
    sharpe (port r w) = srOf (muOf r) (covOf r) w := by
  simp only [sharpe, sd, srOf, mean_port, var_port]

/-- `SR(w)² = srSq` (when the denominator is nonnegative). -/
lemma srOf_sq {μ : J → ℝ} {S : J → J → ℝ} {w : J → ℝ} (h : 0 ≤ bil S w w) :
    srOf μ S w ^ 2 = srSq μ S w := by
  simp only [srOf, srSq, div_pow, Real.sq_sqrt h]

end Portfolio

end JudgeFolio
