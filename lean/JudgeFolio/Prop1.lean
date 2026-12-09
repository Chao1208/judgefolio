/-
JudgeFolio formalization: Proposition 1 (tangency portfolio = equal weights + linear tilt;
§3.2 of the paper, Appendix A.2, Eq. (A.2))
Paper: JudgeFolio.

Statement in the paper: `Σ = σ²[(1−ρ)I + ρ·11ᵀ]`, `0 ≤ ρ < 1`, `μ̄ > 0`. Without the
nonnegativity constraint, the tangency portfolio `w* ∝ Σ⁻¹μ` is
`w* = (1/p)[1 + λ*·zs(μ)]`, `λ* = σ_μ(1−ρ+pρ) / (μ̄(1−ρ))`.

What is formalized
* `prop1_mulV`: `Σw* = c·μ`, `c = σ²(1−ρ+pρ)/(p·μ̄) > 0`, that is, `w* ∝ Σ⁻¹μ`;
  `prop1_sum`: the components of `w*` sum to 1.
* `prop1_optimal`: `w*` maximizes the Sharpe ratio over all weight vectors (Cauchy–Schwarz).
* `srSq_tangency`, `srSq_wEQ`: the two lines of Eq. (A.2); `prop1_gain`: their difference
  `pσ_μ²/[σ²(1−ρ)]`;
  `prop1_gain_le`: for any weights (in particular long-only weights) the gain in squared Sharpe
  ratio over equal weights is at most this.
* `prop1_quad`: the quadratic-form version of the first line of Eq. (A.2): when `Σu = μ`, `uᵀμ`
  (that is, `μᵀΣ⁻¹μ`) equals the same closed form.
* `mulV_ccov_injective`, `prop1_sum_pos`: `Σ` is injective; when `Σu = μ`, `1ᵀu > 0`. The literal
  form `Σ⁻¹μ/(1ᵀΣ⁻¹μ) = w*` is `prop1_nrm_eq` in `Prop2.lean` (it uses `nrm_smul` from there).

The necessity direction of "equality holds if and only if `w ∝ Σ⁻¹μ`" in the proof in
Appendix A.2 is not formalized.

-/
import JudgeFolio.Tangency

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section Tilt

variable {J : Type*} [Fintype J] [Nonempty J]

/-- Weights on the tilt line: `w(λ) = (1 + λ·z)/p`. -/
def tilt (lam : ℝ) (z : J → ℝ) : J → ℝ := fun j => (1 + lam * z j) / (Fintype.card J : ℝ)

/-- Tilt strength of Proposition 1: `λ* = σ_μ(1−ρ+pρ) / (μ̄(1−ρ))`. -/
def lamStar (μ : J → ℝ) (ρ : ℝ) : ℝ :=
  sd μ * (1 - ρ + (Fintype.card J : ℝ) * ρ) / (mean μ * (1 - ρ))

omit [Nonempty J] in
lemma mulV_smul (S : J → J → ℝ) (c : ℝ) (x : J → ℝ) (j : J) :
    mulV S (fun l => c * x l) j = c * mulV S x j := by
  simp only [mulV, Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  ring

omit [Nonempty J] in
lemma srOf_neg (μ : J → ℝ) (S : J → J → ℝ) (w : J → ℝ) :
    srOf μ S (fun j => -w j) = -srOf μ S w := by
  have h1 : dot (fun j => -w j) μ = -dot w μ := by
    simp [dot, Finset.sum_neg_distrib]
  have h2 : bil S (fun j => -w j) (fun j => -w j) = bil S w w := by
    simp [bil]
  simp only [srOf, h1, h2, neg_div]

omit [Nonempty J] in
/-- The squared Sharpe ratio is also maximal at the unconstrained optimum (for `w` of any sign). -/
theorem srSq_le_of_mulV_eq {μ : J → ℝ} {S : J → J → ℝ} (hS : IsSymm S) (hP : IsPSD S)
    {u : J → ℝ} (hSu : ∀ j, mulV S u j = μ j) (w : J → ℝ) : srSq μ S w ≤ srSq μ S u := by
  rw [← srOf_sq (hP w), ← srOf_sq (hP u)]
  have h1 := srOf_le_of_mulV_eq hS hP hSu w
  have h2 := srOf_le_of_mulV_eq hS hP hSu (fun j => -w j)
  rw [srOf_neg] at h2
  exact sq_le_sq' (by linarith) h1

lemma D_pos {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) : 0 < 1 - ρ + (Fintype.card J : ℝ) * ρ := by
  have hp := card_pos_real (ι := J)
  have h1 : 0 < 1 - ρ := by linarith
  have h2 : 0 ≤ (Fintype.card J : ℝ) * ρ := mul_nonneg hp.le hρ0
  linarith

/-- The weights on the tilt line sum to 1 (`Σ_j z_j = 0`). -/
lemma sum_tilt (lam : ℝ) {z : J → ℝ} (hz : ∑ j, z j = 0) : ∑ j, tilt lam z j = 1 := by
  have hp := card_pos_real (ι := J)
  simp only [tilt]
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hz]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, mul_zero, add_zero]
  exact div_self hp.ne'

omit [Nonempty J] in
/-- `w(λ)ᵀμ = μ̄ + λ·(1/p)Σ_j z_j μ_j`. -/
lemma dot_tilt (lam : ℝ) (z μ : J → ℝ) :
    dot (tilt lam z) μ = mean μ + lam * mean (fun j => z j * μ j) := by
  have h : ∀ j, tilt lam z j * μ j
      = (μ j + lam * (z j * μ j)) / (Fintype.card J : ℝ) := by
    intro j
    simp only [tilt]
    ring
  simp only [dot, h, mean]
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- Under equal correlation,
`w(λ)ᵀΣw(λ) = (σ²/p)[(1−ρ+pρ) + (1−ρ)λ²·mean(z²)]` (`Σ_j z_j = 0`). -/
lemma bil_ccov_tilt (σ2 ρ lam : ℝ) {z : J → ℝ} (hz : ∑ j, z j = 0) :
    bil (ccov σ2 ρ) (tilt lam z) (tilt lam z)
      = σ2 / (Fintype.card J : ℝ)
        * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2 * mean (fun j => z j ^ 2)) := by
  have hp := card_pos_real (ι := J)
  have hdot : dot (tilt lam z) (tilt lam z)
      = (1 + lam ^ 2 * mean (fun j => z j ^ 2)) / (Fintype.card J : ℝ) := by
    have h : ∀ j, tilt lam z j * tilt lam z j
        = (1 + 2 * lam * z j + lam ^ 2 * z j ^ 2) / (Fintype.card J : ℝ) ^ 2 := by
      intro j
      simp only [tilt]
      ring
    simp only [dot, h, mean]
    rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.mul_sum, hz]
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, mul_zero, add_zero]
    field_simp
  rw [bil_ccov, sum_tilt lam hz, hdot]
  field_simp
  ring

omit [Nonempty J] in
lemma wEQ_eq_tilt : wEQ J = tilt 0 (fun _ => 0) := by
  funext j
  simp [wEQ, tilt]

end Tilt

section Prop1

variable {J : Type*} [Fintype J] [Nonempty J]

/-- Proposition 1: `Σw* = c·μ`, `c = σ²(1−ρ+pρ)/(p·μ̄)`, that is, `w* ∝ Σ⁻¹μ`. -/
theorem prop1_mulV (σ2 : ℝ) {ρ : ℝ} (hρ1 : ρ < 1) {μ : J → ℝ} (hμ : 0 < mean μ) (j : J) :
    mulV (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) j
      = σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ) * μ j := by
  have hp := card_pos_real (ι := J)
  have h1 : (1 - ρ) ≠ 0 := (sub_pos.mpr hρ1).ne'
  rw [mulV_ccov, sum_tilt _ (sum_zs μ)]
  conv_rhs => rw [decomp μ j]
  simp only [tilt, lamStar]
  field_simp
  ring

/-- Proposition 1: the components of `w*` sum to 1. -/
theorem prop1_sum (μ : J → ℝ) (ρ : ℝ) : ∑ j, tilt (lamStar μ ρ) (zs μ) j = 1 :=
  sum_tilt _ (sum_zs μ)

/-- The proportionality constant is positive. -/
lemma prop1_const_pos {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) :
    0 < σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ) :=
  div_pos (mul_pos hσ (D_pos hρ0 hρ1)) (mul_pos card_pos_real hμ)

/-- After division by the proportionality constant, `w*` satisfies `Σu = μ`. -/
lemma prop1_scaled {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) (j : J) :
    mulV (ccov σ2 ρ)
        (fun l => (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ))⁻¹
          * tilt (lamStar μ ρ) (zs μ) l) j = μ j := by
  rw [mulV_smul, prop1_mulV σ2 hρ1 hμ j]
  exact inv_mul_cancel_left₀ (prop1_const_pos hσ hρ0 hρ1 hμ).ne' _

/-- Proposition 1: `w* = (1/p)[1 + λ*·zs(μ)]` maximizes the Sharpe ratio over all weight
vectors. -/
theorem prop1_optimal {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) (w : J → ℝ) :
    srOf μ (ccov σ2 ρ) w ≤ srOf μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) := by
  have h := srOf_le_of_mulV_eq (ccov_symm σ2 ρ) (ccov_psd hσ.le hρ0 hρ1.le)
    (prop1_scaled hσ hρ0 hρ1 hμ) w
  rwa [srOf_smul (inv_pos.mpr (prop1_const_pos hσ hρ0 hρ1 hμ))] at h

/-- `w*ᵀμ = μ̄ + λ*·σ_μ`. -/
lemma dot_tangency (μ : J → ℝ) (ρ : ℝ) :
    dot (tilt (lamStar μ ρ) (zs μ)) μ = mean μ + lamStar μ ρ * sd μ := by
  rw [dot_tilt]
  have h : (fun j => zs μ j * μ j) = fun j => μ j * zs μ j := by
    funext j
    ring
  rw [h, mean_mul_zs_self]

lemma lamStar_nonneg {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ} (hμ : 0 < mean μ) :
    0 ≤ lamStar μ ρ :=
  div_nonneg (mul_nonneg (sd_nonneg μ) (D_pos hρ0 hρ1).le) (mul_pos hμ (by linarith)).le

/-- Eq. (A.2), first line: `SR(w*)² = μᵀΣ⁻¹μ = [pσ_μ² + pμ̄²(1−ρ)/(1−ρ+pρ)] / [σ²(1−ρ)]`. -/
theorem srSq_tangency {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ))
      = 1 / (σ2 * (1 - ρ))
        * ((Fintype.card J : ℝ) * sd μ ^ 2
          + (Fintype.card J : ℝ) * mean μ ^ 2 * (1 - ρ)
            / (1 - ρ + (Fintype.card J : ℝ) * ρ)) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  have h1 : (1 - ρ) ≠ 0 := (sub_pos.mpr hρ1).ne'
  have hc := prop1_const_pos (J := J) hσ hρ0 hρ1 hμ
  have hdot := dot_tangency μ ρ
  have hx : 0 < dot (tilt (lamStar μ ρ) (zs μ)) μ := by
    rw [hdot]
    have := mul_nonneg (lamStar_nonneg hρ0 hρ1 hμ) (sd_nonneg μ)
    linarith
  have hbil : bil (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) (tilt (lamStar μ ρ) (zs μ))
      = σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ)
        * dot (tilt (lamStar μ ρ) (zs μ)) μ := by
    rw [bil_eq_dot_mulV]
    have hm : mulV (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ))
        = fun j => σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ)
          * μ j := funext (prop1_mulV σ2 hρ1 hμ)
    rw [hm, dot_smul_right]
  have hred : srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ))
      = dot (tilt (lamStar μ ρ) (zs μ)) μ
        / (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ)) := by
    rw [srSq, hbil, pow_two, mul_div_mul_right _ _ hx.ne']
  rw [hred, hdot]
  simp only [lamStar]
  field_simp
  ring

/-- Eq. (A.2), second line: `SR(w_EQ)² = pμ̄² / [σ²(1−ρ+pρ)]`. -/
theorem srSq_wEQ {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (μ : J → ℝ) :
    srSq μ (ccov σ2 ρ) (wEQ J)
      = (Fintype.card J : ℝ) * mean μ ^ 2 / (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ)) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  rw [wEQ_eq_tilt, srSq, dot_tilt, bil_ccov_tilt σ2 ρ 0 (z := fun _ : J => (0 : ℝ)) (by simp)]
  simp only [zero_mul, add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    mul_zero]
  field_simp

/-- Appendix A.2: the gain in squared Sharpe ratio of the tangency portfolio over equal weights is
`pσ_μ² / [σ²(1−ρ)]`. -/
theorem prop1_gain {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) - srSq μ (ccov σ2 ρ) (wEQ J)
      = (Fintype.card J : ℝ) * sd μ ^ 2 / (σ2 * (1 - ρ)) := by
  have hD := D_pos (J := J) hρ0 hρ1
  have h1 : (1 - ρ) ≠ 0 := (sub_pos.mpr hρ1).ne'
  rw [srSq_tangency hσ hρ0 hρ1 hμ, srSq_wEQ hσ hρ0 hρ1 μ]
  field_simp
  ring

/-- Appendix A.2: for any weight vector (in particular long-only weights) the gain in squared
Sharpe ratio over equal weights is at most `pσ_μ² / [σ²(1−ρ)]`. -/
theorem prop1_gain_le {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) (w : J → ℝ) :
    srSq μ (ccov σ2 ρ) w - srSq μ (ccov σ2 ρ) (wEQ J)
      ≤ (Fintype.card J : ℝ) * sd μ ^ 2 / (σ2 * (1 - ρ)) := by
  have hS := ccov_symm (J := J) σ2 ρ
  have hP := ccov_psd (J := J) hσ.le hρ0 hρ1.le
  have h := srSq_le_of_mulV_eq hS hP (prop1_scaled hσ hρ0 hρ1 hμ) w
  have hsc : srSq μ (ccov σ2 ρ)
      (fun l => (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ))⁻¹
        * tilt (lamStar μ ρ) (zs μ) l)
      = srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) := by
    rw [← srOf_sq (hP _), ← srOf_sq (hP _),
      srOf_smul (inv_pos.mpr (prop1_const_pos hσ hρ0 hρ1 hμ))]
  rw [hsc] at h
  have := prop1_gain hσ hρ0 hρ1 hμ
  linarith

/-! The next three results put Proposition 1 and Eq. (A.2) in the literal form of the paper (the
inverse matrix is not defined; `u = Σ⁻¹μ` is written as `Σu = μ`). -/

/-- Quadratic-form version of the first line of Eq. (A.2): when `Σu = μ`,
`uᵀμ = μᵀΣ⁻¹μ = [pσ_μ² + pμ̄²(1−ρ)/(1−ρ+pρ)] / [σ²(1−ρ)]`. -/
theorem prop1_quad {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) {u : J → ℝ} (hu : ∀ j, mulV (ccov σ2 ρ) u j = μ j) :
    dot u μ
      = 1 / (σ2 * (1 - ρ))
        * ((Fintype.card J : ℝ) * sd μ ^ 2
          + (Fintype.card J : ℝ) * mean μ ^ 2 * (1 - ρ)
            / (1 - ρ + (Fintype.card J : ℝ) * ρ)) := by
  have hS := ccov_symm (J := J) σ2 ρ
  have hP := ccov_psd (J := J) hσ.le hρ0 hρ1.le
  -- `u` and `w*/c` both satisfy `Σ· = μ`, and each maximizes the squared Sharpe ratio,
  -- so their squared Sharpe ratios are equal
  have h1 := srSq_le_of_mulV_eq hS hP hu
    (fun l => (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ))⁻¹
      * tilt (lamStar μ ρ) (zs μ) l)
  have h2 := srSq_le_of_mulV_eq hS hP (prop1_scaled hσ hρ0 hρ1 hμ) u
  have hsc : srSq μ (ccov σ2 ρ)
      (fun l => (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ))⁻¹
        * tilt (lamStar μ ρ) (zs μ) l)
      = srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) := by
    rw [← srOf_sq (hP _), ← srOf_sq (hP _),
      srOf_smul (inv_pos.mpr (prop1_const_pos hσ hρ0 hρ1 hμ))]
  -- `srSq(u) = (uᵀμ)²/(uᵀΣu) = uᵀμ`
  have hb : bil (ccov σ2 ρ) u u = dot u μ := by
    rw [bil_eq_dot_mulV]
    congr 1
    funext j
    exact hu j
  have hsq : srSq μ (ccov σ2 ρ) u = dot u μ := by
    rw [srSq, hb, sq, mul_self_div_self]
  rw [← hsq, ← srSq_tangency hσ hρ0 hρ1 hμ]
  rw [hsc] at h1 h2
  exact le_antisymm h2 h1

/-- The equal-variance, equal-correlation covariance (`σ² > 0`, `0 ≤ ρ < 1`) is injective:
`Σu = Σu'` implies `u = u'`. -/
theorem mulV_ccov_injective {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {u u' : J → ℝ}
    (h : ∀ j, mulV (ccov σ2 ρ) u j = mulV (ccov σ2 ρ) u' j) : u = u' := by
  have hD := D_pos (J := J) hρ0 hρ1
  have h1 : ∀ j, (1 - ρ) * (u j - u' j) + ρ * (∑ l, u l - ∑ l, u' l) = 0 := by
    intro j
    have h0 := h j
    rw [mulV_ccov, mulV_ccov] at h0
    have h2 : σ2 * ((1 - ρ) * (u j - u' j) + ρ * (∑ l, u l - ∑ l, u' l)) = 0 := by
      linear_combination h0
    rcases mul_eq_zero.mp h2 with h3 | h3
    · exact absurd h3 hσ.ne'
    · exact h3
  have hsum : ∑ l, u l - ∑ l, u' l = 0 := by
    have h2 : ∑ j, ((1 - ρ) * (u j - u' j) + ρ * (∑ l, u l - ∑ l, u' l)) = 0 :=
      Finset.sum_eq_zero fun j _ => h1 j
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul] at h2
    have h3 : (1 - ρ + (Fintype.card J : ℝ) * ρ) * (∑ l, u l - ∑ l, u' l) = 0 := by
      linear_combination h2
    rcases mul_eq_zero.mp h3 with h4 | h4
    · exact absurd h4 hD.ne'
    · exact h4
  funext j
  have h5 := h1 j
  rw [hsum, mul_zero, add_zero] at h5
  rcases mul_eq_zero.mp h5 with h6 | h6
  · exact absurd h6 (by linarith)
  · linarith

/-- `1ᵀΣ⁻¹μ > 0`: when `Σu = μ`, `Σ_l u_l > 0`, so normalization does not flip the sign. -/
theorem prop1_sum_pos {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) {u : J → ℝ} (hu : ∀ j, mulV (ccov σ2 ρ) u j = μ j) :
    0 < ∑ l, u l := by
  have hcpos := prop1_const_pos (J := J) hσ hρ0 hρ1 hμ
  have hu0 : u = fun l =>
      (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ))⁻¹
        * tilt (lamStar μ ρ) (zs μ) l :=
    mulV_ccov_injective hσ hρ0 hρ1 fun j => by
      rw [hu j]
      exact (prop1_scaled hσ hρ0 hρ1 hμ j).symm
  rw [hu0, ← Finset.mul_sum, prop1_sum, mul_one]
  exact inv_pos.mpr hcpos

end Prop1

end JudgeFolio
