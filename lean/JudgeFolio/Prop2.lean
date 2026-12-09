/-
JudgeFolio formalization: Proposition 2 (nonnegative weights = truncation at zero;
§3.2 of the paper, Appendix A.2)
Paper: JudgeFolio.

Statement in the paper: `Σ` has equal variances and a constant correlation, `0 ≤ ρ < 1`. With
nonnegative weights the tangency portfolio is
`w_j ∝ max(μ_j − θ, 0)`, where the cutoff rate `θ` is uniquely determined by
`θ = ρ/(1−ρ)·Σ_j max(μ_j − θ, 0)`;
when `θ < μ̄` it equals the truncated tilt `w ∝ max(1 + λ·zs(μ), 0)`, `λ = σ_μ/(μ̄ − θ)`.
Appendix A.2 first proves, under the single-factor covariance `Σ = σ_f²·ℓℓᵀ + diag(d)`
(`ℓ > 0`, `d > 0`):
`w_j ∝ max(μ_j − θℓ_j, 0)/d_j`, `θ = σ_f²·Σ_j ℓ_j·max(μ_j − θℓ_j, 0)/d_j`.
The proof in Appendix A.2 assumes that at least one `μ_j > 0`; the theorems on the tangency
portfolio here carry the same hypothesis.

What is formalized
* `cutoffGap_strictMono`, `cutoff_unique`, `cutoff_exists`: the root of the cutoff equation exists
  and is unique.
* `prop2_sf`: under the single-factor covariance the truncated weights are the long-only tangency
  portfolio (sufficiency of the KKT conditions); `prop2_sf_unique`: it is unique.
  Besides `∃ j, μ_j > 0`, these two only use `d > 0`, `σ_f² ≥ 0` and that `θ` satisfies the
  cutoff equation; `ℓ > 0` is used only in the existence and uniqueness of the cutoff rate.
* `prop2_cc`, `prop2_cc_unique`: the constant-correlation special case.
* `prop2_tilt`: when `θ < μ̄` it equals the truncated tilt.
* `prop2`: combines the above into one statement.

The remark in the paper that "when `θ ≥ μ̄` this portfolio lies on the tilt line only in
degenerate cases" is not formalized.

`prop1_nrm_eq` at the end of the file belongs to Proposition 1 (a `u` with `Σu = μ`, once
normalized, is `w*`).
-/
import JudgeFolio.Prop1

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section Cutoff

variable {J : Type*} [Fintype J]

/-- Cutoff equation: `θ = σ_f²·Σ_j ℓ_j·max(μ_j − θℓ_j, 0)/d_j`. -/
def IsCutoff (σf2 : ℝ) (ℓ d μ : J → ℝ) (θ : ℝ) : Prop :=
  θ = σf2 * ∑ j, ℓ j * max (μ j - θ * ℓ j) 0 / d j

/-- Left side minus right side of the cutoff equation. -/
def cutoffGap (σf2 : ℝ) (ℓ d μ : J → ℝ) (θ : ℝ) : ℝ :=
  θ - σf2 * ∑ j, ℓ j * max (μ j - θ * ℓ j) 0 / d j

/-- The unnormalized truncated weights `u_j = max(μ_j − θℓ_j, 0)/d_j`. -/
def cutW (ℓ d μ : J → ℝ) (θ : ℝ) : J → ℝ := fun j => max (μ j - θ * ℓ j) 0 / d j

lemma isCutoff_iff_gap {σf2 : ℝ} {ℓ d μ : J → ℝ} {θ : ℝ} :
    IsCutoff σf2 ℓ d μ θ ↔ cutoffGap σf2 ℓ d μ θ = 0 := by
  simp only [IsCutoff, cutoffGap]
  constructor <;> intro h <;> linarith

/-- The left side minus the right side of the cutoff equation is strictly increasing in
`θ`. -/
theorem cutoffGap_strictMono {σf2 : ℝ} {ℓ d : J → ℝ} (hσ : 0 ≤ σf2) (hℓ : ∀ j, 0 < ℓ j)
    (hd : ∀ j, 0 < d j) (μ : J → ℝ) : StrictMono (cutoffGap σf2 ℓ d μ) := by
  intro θ1 θ2 h
  simp only [cutoffGap]
  have hsum : ∑ j, ℓ j * max (μ j - θ2 * ℓ j) 0 / d j
      ≤ ∑ j, ℓ j * max (μ j - θ1 * ℓ j) 0 / d j := by
    refine Finset.sum_le_sum fun j _ => ?_
    refine div_le_div_of_nonneg_right ?_ (hd j).le
    refine mul_le_mul_of_nonneg_left ?_ (hℓ j).le
    refine max_le_max ?_ le_rfl
    have := mul_lt_mul_of_pos_right h (hℓ j)
    linarith
  have := mul_le_mul_of_nonneg_left hsum hσ
  linarith

/-- The cutoff is unique. -/
theorem cutoff_unique {σf2 : ℝ} {ℓ d μ : J → ℝ} (hσ : 0 ≤ σf2) (hℓ : ∀ j, 0 < ℓ j)
    (hd : ∀ j, 0 < d j) {θ1 θ2 : ℝ} (h1 : IsCutoff σf2 ℓ d μ θ1) (h2 : IsCutoff σf2 ℓ d μ θ2) :
    θ1 = θ2 :=
  (cutoffGap_strictMono hσ hℓ hd μ).injective
    ((isCutoff_iff_gap.mp h1).trans (isCutoff_iff_gap.mp h2).symm)

lemma continuous_cutoffGap (σf2 : ℝ) (ℓ d μ : J → ℝ) : Continuous (cutoffGap σf2 ℓ d μ) := by
  unfold cutoffGap
  fun_prop

/-- The cutoff exists (and is nonnegative). -/
theorem cutoff_exists {σf2 : ℝ} {ℓ d : J → ℝ} (hσ : 0 ≤ σf2) (hℓ : ∀ j, 0 < ℓ j)
    (hd : ∀ j, 0 < d j) (μ : J → ℝ) : ∃ θ, 0 ≤ θ ∧ IsCutoff σf2 ℓ d μ θ := by
  -- upper bound M: μ_j − M·ℓ_j ≤ 0 for all j
  set M : ℝ := ∑ j, |μ j| / ℓ j with hM
  have hterm : ∀ j, 0 ≤ |μ j| / ℓ j := fun j => div_nonneg (abs_nonneg _) (hℓ j).le
  have hM0 : 0 ≤ M := Finset.sum_nonneg fun j _ => hterm j
  have hMj : ∀ j, μ j - M * ℓ j ≤ 0 := by
    intro j
    have h1 : |μ j| / ℓ j ≤ M :=
      Finset.single_le_sum (fun i _ => hterm i) (Finset.mem_univ j)
    have h2 : |μ j| ≤ M * ℓ j := (div_le_iff₀ (hℓ j)).mp h1
    have := le_abs_self (μ j)
    linarith
  have hg0 : cutoffGap σf2 ℓ d μ 0 ≤ 0 := by
    simp only [cutoffGap, zero_sub, neg_nonpos]
    refine mul_nonneg hσ (Finset.sum_nonneg fun j _ => ?_)
    exact div_nonneg (mul_nonneg (hℓ j).le (le_max_right _ _)) (hd j).le
  have hgM : 0 ≤ cutoffGap σf2 ℓ d μ M := by
    have hz : ∑ j, ℓ j * max (μ j - M * ℓ j) 0 / d j = 0 := by
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [max_eq_right (hMj j), mul_zero, zero_div]
    simp only [cutoffGap, hz, mul_zero, sub_zero]
    exact hM0
  have hivt := intermediate_value_Icc hM0 (continuous_cutoffGap σf2 ℓ d μ).continuousOn
  obtain ⟨θ, hθ, hθ0⟩ := hivt ⟨hg0, hgM⟩
  exact ⟨θ, hθ.1, isCutoff_iff_gap.mpr hθ0⟩

omit [Fintype J] in
lemma cutW_nonneg {ℓ d : J → ℝ} (hd : ∀ j, 0 < d j) (μ : J → ℝ) (θ : ℝ) (j : J) :
    0 ≤ cutW ℓ d μ θ j :=
  div_nonneg (le_max_right _ _) (hd j).le

/-- When at least one `μ_j > 0`, the truncated weights have a positive sum. -/
lemma sum_cutW_pos {σf2 : ℝ} {ℓ d μ : J → ℝ} (hd : ∀ j, 0 < d j) {θ : ℝ}
    (hθ : IsCutoff σf2 ℓ d μ θ) (hpos : ∃ j, 0 < μ j) : 0 < ∑ j, cutW ℓ d μ θ j := by
  by_contra hneg
  have hsum0 : ∑ j, cutW ℓ d μ θ j = 0 :=
    le_antisymm (not_lt.mp hneg) (Finset.sum_nonneg fun j _ => cutW_nonneg hd μ θ j)
  have hall : ∀ j, cutW ℓ d μ θ j = 0 := fun j =>
    (Finset.sum_eq_zero_iff_of_nonneg fun j _ => cutW_nonneg hd μ θ j).mp hsum0 j
      (Finset.mem_univ j)
  have hmax : ∀ j, max (μ j - θ * ℓ j) 0 = 0 := by
    intro j
    have := hall j
    simp only [cutW] at this
    rcases div_eq_zero_iff.mp this with h | h
    · exact h
    · exact absurd h (hd j).ne'
  have hθ0 : θ = 0 := by
    have hz : ∑ j, ℓ j * max (μ j - θ * ℓ j) 0 / d j = 0 :=
      Finset.sum_eq_zero fun j _ => by rw [hmax j, mul_zero, zero_div]
    have := hθ
    simp only [IsCutoff, hz, mul_zero] at this
    exact this
  obtain ⟨j, hj⟩ := hpos
  have := hmax j
  rw [hθ0, zero_mul, sub_zero] at this
  have h2 := le_max_left (μ j) 0
  linarith

/-- The KKT conditions: `Σu = μ + δ`, `δ_j = max(θℓ_j − μ_j, 0)`. -/
lemma mulV_sfcov_cutW {σf2 : ℝ} {ℓ d μ : J → ℝ} (hd : ∀ j, 0 < d j) {θ : ℝ}
    (hθ : IsCutoff σf2 ℓ d μ θ) (j : J) :
    mulV (sfcov σf2 ℓ d) (cutW ℓ d μ θ) j = μ j + max (θ * ℓ j - μ j) 0 := by
  have hdot : σf2 * dot ℓ (cutW ℓ d μ θ) = θ := by
    have h : dot ℓ (cutW ℓ d μ θ) = ∑ j, ℓ j * max (μ j - θ * ℓ j) 0 / d j := by
      simp only [dot, cutW, mul_div_assoc]
    rw [h]
    exact hθ.symm
  have hdj : d j * cutW ℓ d μ θ j = max (μ j - θ * ℓ j) 0 := by
    simp only [cutW]
    exact mul_div_cancel₀ _ (hd j).ne'
  rw [mulV_sfcov, hdj]
  have h1 : σf2 * ℓ j * dot ℓ (cutW ℓ d μ θ) = θ * ℓ j := by
    rw [mul_right_comm, hdot]
  rw [h1]
  rcases le_total (μ j) (θ * ℓ j) with h | h
  · rw [max_eq_right (by linarith), max_eq_left (by linarith)]
    ring
  · rw [max_eq_left (by linarith), max_eq_right (by linarith)]
    ring

lemma dot_cutW_slack {ℓ d μ : J → ℝ} (θ : ℝ) :
    dot (cutW ℓ d μ θ) (fun j => max (θ * ℓ j - μ j) 0) = 0 := by
  refine Finset.sum_eq_zero fun j _ => ?_
  simp only [cutW]
  rcases le_total (μ j) (θ * ℓ j) with h | h
  · rw [max_eq_right (by linarith : μ j - θ * ℓ j ≤ 0), zero_div, zero_mul]
  · rw [max_eq_right (by linarith : θ * ℓ j - μ j ≤ 0), mul_zero]

/-- Proposition 2 (single-factor covariance): `w_j ∝ max(μ_j − θℓ_j, 0)/d_j` is the long-only
tangency portfolio. -/
theorem prop2_sf {σf2 : ℝ} {ℓ d μ : J → ℝ} (hσ : 0 ≤ σf2)
    (hd : ∀ j, 0 < d j) {θ : ℝ} (hθ : IsCutoff σf2 ℓ d μ θ) (hpos : ∃ j, 0 < μ j) :
    IsTangency μ (sfcov σf2 ℓ d) (nrm (cutW ℓ d μ θ)) :=
  isTangency_nrm_of_kkt (sfcov_symm σf2 ℓ d) (sfcov_psd hσ fun j => (hd j).le)
    (cutW_nonneg hd μ θ) (sum_cutW_pos hd hθ hpos) (fun _ => le_max_right _ _)
    (mulV_sfcov_cutW hd hθ) (dot_cutW_slack θ)

/-- The Sharpe at the truncated weights is positive. -/
lemma srOf_cutW_pos {σf2 : ℝ} {ℓ d μ : J → ℝ} (hσ : 0 ≤ σf2)
    (hd : ∀ j, 0 < d j) {θ : ℝ} (hθ : IsCutoff σf2 ℓ d μ θ) (hpos : ∃ j, 0 < μ j) :
    0 < srOf μ (sfcov σf2 ℓ d) (nrm (cutW ℓ d μ θ)) := by
  have hs := sum_cutW_pos hd hθ hpos
  rw [srOf_nrm hs, srOf_eq_sqrt_of_kkt (mulV_sfcov_cutW hd hθ) (dot_cutW_slack θ)]
  refine Real.sqrt_pos.mpr (sfcov_pd hσ hd _ ?_)
  intro h0
  rw [h0] at hs
  simp at hs

/-- Proposition 2 (single-factor covariance): the long-only tangency portfolio is unique and
equals the truncated weights. -/
theorem prop2_sf_unique [Nonempty J] {σf2 : ℝ} {ℓ d μ : J → ℝ} (hσ : 0 ≤ σf2)
    (hd : ∀ j, 0 < d j) {θ : ℝ} (hθ : IsCutoff σf2 ℓ d μ θ)
    (hpos : ∃ j, 0 < μ j) {w : J → ℝ} (hw : IsTangency μ (sfcov σf2 ℓ d) w) :
    w = nrm (cutW ℓ d μ θ) :=
  (tangency_unique (sfcov_symm σf2 ℓ d) (sfcov_pd hσ hd) (prop2_sf hσ hd hθ hpos) hw
    (srOf_cutW_pos hσ hd hθ hpos)).symm

end Cutoff

/-! ## The constant-correlation special case and the truncated tilt -/

section ConstCorr

variable {J : Type*} [Fintype J]

/-- Normalization is invariant under nonzero multiples. -/
lemma nrm_smul {c : ℝ} (hc : c ≠ 0) (u : J → ℝ) : nrm (fun j => c * u j) = nrm u := by
  funext j
  simp only [nrm, ← Finset.mul_sum]
  by_cases hs : ∑ l, u l = 0
  · simp [hs]
  · field_simp

/-- The cutoff equation under constant correlation: `θ = ρ/(1−ρ)·Σ_j max(μ_j − θ, 0)`. -/
def IsCutoffCC (ρ : ℝ) (μ : J → ℝ) (θ : ℝ) : Prop :=
  θ = ρ / (1 - ρ) * ∑ j, max (μ j - θ) 0

lemma isCutoffCC_iff {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ1 : ρ < 1) (μ : J → ℝ) (θ : ℝ) :
    IsCutoffCC ρ μ θ
      ↔ IsCutoff (σ2 * ρ) (fun _ => 1) (fun _ => σ2 * (1 - ρ)) μ θ := by
  have h1 : (1 - ρ) ≠ 0 := (sub_pos.mpr hρ1).ne'
  have h : σ2 * ρ * ∑ j, (1 : ℝ) * max (μ j - θ * 1) 0 / (σ2 * (1 - ρ))
      = ρ / (1 - ρ) * ∑ j, max (μ j - θ) 0 := by
    simp only [one_mul, mul_one]
    rw [← Finset.sum_div]
    field_simp
  simp only [IsCutoffCC, IsCutoff, h]

lemma nrm_cutW_cc {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ1 : ρ < 1) (μ : J → ℝ) (θ : ℝ) :
    nrm (cutW (fun _ => 1) (fun _ => σ2 * (1 - ρ)) μ θ) = nrm (fun j => max (μ j - θ) 0) := by
  have hc : (σ2 * (1 - ρ))⁻¹ ≠ 0 := inv_ne_zero (mul_pos hσ (sub_pos.mpr hρ1)).ne'
  rw [← nrm_smul hc (fun j => max (μ j - θ) 0)]
  congr 1
  funext j
  simp only [cutW, mul_one, div_eq_inv_mul]

/-- Under constant correlation the cutoff is unique. -/
theorem cutoffCC_unique {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ} {θ1 θ2 : ℝ}
    (h1 : IsCutoffCC ρ μ θ1) (h2 : IsCutoffCC ρ μ θ2) : θ1 = θ2 :=
  cutoff_unique (σf2 := 1 * ρ) (mul_nonneg zero_le_one hρ0) (fun _ => zero_lt_one)
    (fun _ => mul_pos zero_lt_one (sub_pos.mpr hρ1))
    ((isCutoffCC_iff zero_lt_one hρ1 μ θ1).mp h1) ((isCutoffCC_iff zero_lt_one hρ1 μ θ2).mp h2)

/-- Under constant correlation the cutoff exists. -/
theorem cutoffCC_exists {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (μ : J → ℝ) :
    ∃ θ, 0 ≤ θ ∧ IsCutoffCC ρ μ θ := by
  obtain ⟨θ, h0, hθ⟩ := cutoff_exists (σf2 := 1 * ρ) (ℓ := fun _ : J => (1 : ℝ))
    (d := fun _ : J => 1 * (1 - ρ)) (mul_nonneg zero_le_one hρ0) (fun _ => zero_lt_one)
    (fun _ => mul_pos zero_lt_one (sub_pos.mpr hρ1)) μ
  exact ⟨θ, h0, (isCutoffCC_iff zero_lt_one hρ1 μ θ).mpr hθ⟩

/-- Proposition 2 (constant correlation): `w_j ∝ max(μ_j − θ, 0)` is the long-only tangency
portfolio. -/
theorem prop2_cc {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ} {θ : ℝ}
    (hθ : IsCutoffCC ρ μ θ) (hpos : ∃ j, 0 < μ j) :
    IsTangency μ (ccov σ2 ρ) (nrm (fun j => max (μ j - θ) 0)) := by
  have h := prop2_sf (σf2 := σ2 * ρ) (ℓ := fun _ : J => (1 : ℝ))
    (d := fun _ : J => σ2 * (1 - ρ)) (mul_nonneg hσ.le hρ0)
    (fun _ => mul_pos hσ (sub_pos.mpr hρ1)) ((isCutoffCC_iff hσ hρ1 μ θ).mp hθ) hpos
  rw [nrm_cutW_cc hσ hρ1, ← ccov_eq_sfcov] at h
  exact h

/-- Proposition 2 (constant correlation): the long-only tangency portfolio is unique. -/
theorem prop2_cc_unique [Nonempty J] {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    {μ : J → ℝ} {θ : ℝ} (hθ : IsCutoffCC ρ μ θ) (hpos : ∃ j, 0 < μ j) {w : J → ℝ}
    (hw : IsTangency μ (ccov σ2 ρ) w) : w = nrm (fun j => max (μ j - θ) 0) := by
  rw [ccov_eq_sfcov] at hw
  have h := prop2_sf_unique (σf2 := σ2 * ρ) (ℓ := fun _ : J => (1 : ℝ))
    (d := fun _ : J => σ2 * (1 - ρ)) (mul_nonneg hσ.le hρ0)
    (fun _ => mul_pos hσ (sub_pos.mpr hρ1)) ((isCutoffCC_iff hσ hρ1 μ θ).mp hθ) hpos hw
  rw [nrm_cutW_cc hσ hρ1] at h
  exact h

/-- The unnormalized weights of the truncated tilt, `max(1 + λ·z_j, 0)` (the numerator of
Eq. (13)). -/
def truncTilt (lam : ℝ) (z : J → ℝ) : J → ℝ := fun j => max (1 + lam * z j) 0

/-- Second half of Proposition 2: when `θ < μ̄`, `max(μ_j − θ, 0)` after normalization equals
the truncated tilt with `λ = σ_μ/(μ̄ − θ)`. -/
theorem prop2_tilt [Nonempty J] {μ : J → ℝ} {θ : ℝ} (hθ : θ < mean μ) :
    nrm (fun j => max (μ j - θ) 0) = nrm (truncTilt (sd μ / (mean μ - θ)) (zs μ)) := by
  have hc : 0 < mean μ - θ := sub_pos.mpr hθ
  have h : (fun j => max (μ j - θ) 0)
      = fun j => (mean μ - θ) * truncTilt (sd μ / (mean μ - θ)) (zs μ) j := by
    funext j
    have h1 : 1 + sd μ / (mean μ - θ) * zs μ j = (μ j - θ) / (mean μ - θ) := by
      conv_rhs => rw [decomp μ j]
      field_simp
      ring
    have h2 : max ((μ j - θ) / (mean μ - θ)) 0 = max (μ j - θ) 0 / (mean μ - θ) := by
      rw [← max_div_div_right hc.le, zero_div]
    simp only [truncTilt]
    rw [h1, h2, mul_div_cancel₀ _ hc.ne']
  rw [h, nrm_smul hc.ne']

/-- Proposition 2: the cutoff exists and is unique; `w_j ∝ max(μ_j − θ, 0)` is the unique
long-only tangency portfolio; when `θ < μ̄` it is the truncated tilt
`w ∝ max(1 + λ·zs(μ), 0)` with `λ = σ_μ/(μ̄ − θ)`. -/
theorem prop2 [Nonempty J] {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hpos : ∃ j, 0 < μ j) :
    ∃! θ, IsCutoffCC ρ μ θ
      ∧ (∀ w, IsTangency μ (ccov σ2 ρ) w ↔ w = nrm (fun j => max (μ j - θ) 0))
      ∧ (θ < mean μ → nrm (fun j => max (μ j - θ) 0)
          = nrm (truncTilt (sd μ / (mean μ - θ)) (zs μ))) := by
  obtain ⟨θ, _, hθ⟩ := cutoffCC_exists hρ0 hρ1 μ
  refine ⟨θ, ⟨hθ, fun w => ⟨fun hw => prop2_cc_unique hσ hρ0 hρ1 hθ hpos hw, fun hw => ?_⟩,
    fun h => prop2_tilt h⟩, fun θ' h' => cutoffCC_unique hρ0 hρ1 h'.1 hθ⟩
  rw [hw]
  exact prop2_cc hσ hρ0 hρ1 hθ hpos

end ConstCorr

section Prop1Literal

variable {J : Type*} [Fintype J] [Nonempty J]

/-- The literal form of Proposition 1: when `Σu = μ` (`u = Σ⁻¹μ`),
`u / Σ_l u_l = (1/p)[1 + λ*·zs(μ)]`. -/
theorem prop1_nrm_eq {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ : J → ℝ}
    (hμ : 0 < mean μ) {u : J → ℝ} (hu : ∀ j, mulV (ccov σ2 ρ) u j = μ j) :
    nrm u = tilt (lamStar μ ρ) (zs μ) := by
  have hcpos := prop1_const_pos (J := J) hσ hρ0 hρ1 hμ
  have hu0 : u = fun l =>
      (σ2 * (1 - ρ + (Fintype.card J : ℝ) * ρ) / ((Fintype.card J : ℝ) * mean μ))⁻¹
        * tilt (lamStar μ ρ) (zs μ) l :=
    mulV_ccov_injective hσ hρ0 hρ1 fun j => by
      rw [hu j]
      exact (prop1_scaled hσ hρ0 hρ1 hμ j).symm
  rw [hu0, nrm_smul (inv_pos.mpr hcpos).ne']
  funext j
  simp only [nrm, prop1_sum, div_one]

end Prop1Literal

end JudgeFolio
