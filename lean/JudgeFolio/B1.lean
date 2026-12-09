/-
JudgeFolio formalization: Eq. (B.1): the truncated tilt of Eq. (13) is a tangency portfolio
(Appendix B.1, "Tilt strength of JudgeFolio-1")
Paper: JudgeFolio, Appendix B.1.

Statement in the paper: given a standardized direction `z` and a strength `λ > 0`, consider the
mean `m·1 + s_λ·z` (`m > 0`) and a covariance with equal variances and correlation `ρ`. By
Proposition 2, its long-only tangency portfolio is `w_j ∝ max(m + s_λ z_j − θ, 0)`, which equals
`w ∝ max(1 + λz, 0)` when `(m − θ)/s_λ = 1/λ`. Substituting into the cutoff equation gives
Eq. (B.1):
`m/s_λ = 1/λ + ρ/(1−ρ)·Σ_j max(z_j + 1/λ, 0)`.
The right-hand side is positive, so `s_λ` is uniquely determined; hence Eq. (13) is the tangency
portfolio under the mean `m·1 + s_λ·z` and the covariance with equal variances and a constant
correlation, and `ρ` changes only the scale `s_λ` that corresponds to `λ`, not the weights.

What is formalized
* `b1_cutoff`: with `s_λ` taken from Eq. (B.1), `θ = m − s_λ/λ` satisfies the cutoff equation.
* `b1_necessary`: conversely, if `θ = m − s/λ` satisfies the cutoff equation, then `m/s` must
  equal the right-hand side of Eq. (B.1) (`s_λ` is unique).
* `eq13_isTangency`, `eq13_unique`: the weights of Eq. (13),
  `max(1 + λz_j, 0)/Σ_l max(1 + λz_l, 0)`, are the unique long-only tangency portfolio under
  `(m·1 + s_λ·z, Σ)`; this holds for every `ρ ∈ [0, 1)` and `σ² > 0`, and the weights themselves
  do not involve `ρ`.
Only `Σ_j z_j = 0` is used here; `‖z‖² = p` is not needed.
-/
import JudgeFolio.Prop2

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section B1

variable {J : Type*} [Fintype J]

/-- Right-hand side of Eq. (B.1): `1/λ + ρ/(1−ρ)·Σ_j max(z_j + 1/λ, 0)`. -/
def b1Rhs (ρ lam : ℝ) (z : J → ℝ) : ℝ := 1 / lam + ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0

/-- The scale `s_λ` corresponding to the tilt strength `λ`: solved from Eq. (B.1),
`m/s_λ = b1Rhs`. -/
def sLam (m ρ lam : ℝ) (z : J → ℝ) : ℝ := m / b1Rhs ρ lam z

lemma b1Rhs_pos {ρ lam : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam) (z : J → ℝ) :
    0 < b1Rhs ρ lam z := by
  have h1 : 0 < 1 / lam := one_div_pos.mpr hlam
  have h2 : 0 ≤ ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0 :=
    mul_nonneg (div_nonneg hρ0 (by linarith)) (Finset.sum_nonneg fun j _ => le_max_right _ _)
  simp only [b1Rhs]
  linarith

lemma sLam_pos {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam)
    (z : J → ℝ) : 0 < sLam m ρ lam z :=
  div_pos hm (b1Rhs_pos hρ0 hρ1 hlam z)

/-- Eq. (B.1): `m/s_λ = 1/λ + ρ/(1−ρ)·Σ_j max(z_j + 1/λ, 0)`. -/
theorem b1_eq {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam)
    (z : J → ℝ) : m / sLam m ρ lam z = 1 / lam + ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0 := by
  have hR := b1Rhs_pos hρ0 hρ1 hlam z
  have h : m / (m / b1Rhs ρ lam z) = b1Rhs ρ lam z := by
    field_simp
  simp only [sLam]
  rw [h]
  rfl

/-- If `s > 0` and `λ > 0`, then
`max(s·z_j + s/λ, 0) = s·max(z_j + 1/λ, 0) = (s/λ)·max(1 + λz_j, 0)`. -/
lemma max_scale {s lam : ℝ} (hs : 0 < s) (hlam : 0 < lam) (x : ℝ) :
    max (s * x + s / lam) 0 = s * max (x + 1 / lam) 0
      ∧ max (s * x + s / lam) 0 = s / lam * max (1 + lam * x) 0 := by
  constructor
  · rw [mul_max_of_nonneg _ _ hs.le, mul_zero]
    congr 1
    ring
  · rw [mul_max_of_nonneg _ _ (div_pos hs hlam).le, mul_zero]
    congr 1
    field_simp
    ring

/-- With `s_λ` taken from Eq. (B.1), `θ = m − s_λ/λ` satisfies the cutoff equation for the mean
`m·1 + s_λ·z`. -/
theorem b1_cutoff {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam)
    (z : J → ℝ) :
    IsCutoffCC ρ (fun j => m + sLam m ρ lam z * z j) (m - sLam m ρ lam z / lam) := by
  have hs := sLam_pos hm hρ0 hρ1 hlam z
  have hR := b1Rhs_pos hρ0 hρ1 hlam z
  have hterm : ∀ j, max (m + sLam m ρ lam z * z j - (m - sLam m ρ lam z / lam)) 0
      = sLam m ρ lam z * max (z j + 1 / lam) 0 := by
    intro j
    rw [← (max_scale hs hlam (z j)).1]
    congr 1
    ring
  have hsR : sLam m ρ lam z * b1Rhs ρ lam z = m := div_mul_cancel₀ m hR.ne'
  simp only [IsCutoffCC, hterm, ← Finset.mul_sum]
  simp only [b1Rhs] at hsR
  linear_combination -hsR

/-- Conversely: if `s > 0` and `θ = m − s/λ` satisfies the cutoff equation for the mean
`m·1 + s·z`, then `m/s` equals the right-hand side of Eq. (B.1). -/
theorem b1_necessary {m s ρ lam : ℝ} (hs : 0 < s) (hlam : 0 < lam) (z : J → ℝ)
    (h : IsCutoffCC ρ (fun j => m + s * z j) (m - s / lam)) :
    m / s = 1 / lam + ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0 := by
  have hterm : ∀ j, max (m + s * z j - (m - s / lam)) 0 = s * max (z j + 1 / lam) 0 := by
    intro j
    rw [← (max_scale hs hlam (z j)).1]
    congr 1
    ring
  simp only [IsCutoffCC, hterm, ← Finset.mul_sum] at h
  rw [div_eq_iff hs.ne']
  have : s / lam = 1 / lam * s := by ring
  linear_combination h + this

/-- The truncated weights, once normalized, are exactly Eq. (13). -/
lemma nrm_cut_eq_truncTilt {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hlam : 0 < lam) (z : J → ℝ) :
    nrm (fun j => max (m + sLam m ρ lam z * z j - (m - sLam m ρ lam z / lam)) 0)
      = nrm (truncTilt lam z) := by
  have hs := sLam_pos hm hρ0 hρ1 hlam z
  have h : (fun j => max (m + sLam m ρ lam z * z j - (m - sLam m ρ lam z / lam)) 0)
      = fun j => sLam m ρ lam z / lam * truncTilt lam z j := by
    funext j
    simp only [truncTilt]
    rw [← (max_scale hs hlam (z j)).2]
    congr 1
    ring
  rw [h, nrm_smul (div_pos hs hlam).ne']

/-- If `Σ_j z_j = 0` and `m > 0`, then at least one judge has a positive mean. -/
lemma exists_pos_of_mean_pos [Nonempty J] {m s : ℝ} (hm : 0 < m) {z : J → ℝ}
    (hz : ∑ j, z j = 0) : ∃ j, 0 < m + s * z j := by
  by_contra hall
  simp only [not_exists, not_lt] at hall
  have h1 : ∑ j, (m + s * z j) ≤ 0 := Finset.sum_nonpos fun j _ => hall j
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hz, mul_zero, add_zero, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul] at h1
  have := mul_pos (card_pos_real (ι := J)) hm
  linarith

/-- The weights of Eq. (13), `max(1 + λz_j, 0)/Σ_l max(1 + λz_l, 0)`, are the long-only tangency
portfolio under the mean `m·1 + s_λ·z` and the covariance with equal variances and a constant
correlation; this holds for every `ρ ∈ [0, 1)`, and the weights do not involve `ρ`. -/
theorem eq13_isTangency [Nonempty J] {σ2 m ρ lam : ℝ} (hσ : 0 < σ2) (hm : 0 < m)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam) {z : J → ℝ} (hz : ∑ j, z j = 0) :
    IsTangency (fun j => m + sLam m ρ lam z * z j) (ccov σ2 ρ) (nrm (truncTilt lam z)) := by
  have h := prop2_cc hσ hρ0 hρ1 (b1_cutoff hm hρ0 hρ1 hlam z) (exists_pos_of_mean_pos hm hz)
  rw [nrm_cut_eq_truncTilt hm hρ0 hρ1 hlam z] at h
  exact h

/-- It is the unique long-only tangency portfolio. -/
theorem eq13_unique [Nonempty J] {σ2 m ρ lam : ℝ} (hσ : 0 < σ2) (hm : 0 < m)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam) {z : J → ℝ} (hz : ∑ j, z j = 0) {w : J → ℝ}
    (hw : IsTangency (fun j => m + sLam m ρ lam z * z j) (ccov σ2 ρ) w) :
    w = nrm (truncTilt lam z) := by
  have h := prop2_cc_unique hσ hρ0 hρ1 (b1_cutoff hm hρ0 hρ1 hlam z)
    (exists_pos_of_mean_pos hm hz) hw
  rw [nrm_cut_eq_truncTilt hm hρ0 hρ1 hlam z] at h
  exact h

end B1

end JudgeFolio
