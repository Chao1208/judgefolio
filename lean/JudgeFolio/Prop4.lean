/-
JudgeFolio formalization: Proposition 4 (tangency portfolio under the posterior mean;
Appendix A.4, Eqs. (A.7), (A.8), (A.9))
Paper: JudgeFolio.

Statement in the paper (all votes valid, `μ̄ > 0`):
(i) Let `Σ` be given. For any `w ∈ Δ`, `E[SR(w) | μ̂, ĝ] = wᵀE[μ | μ̂, ĝ] / √(wᵀΣw)`.
    Under (A1) with the triples `(z*_j, u_j, ξ_j)` independent across judges,
    `E[μ | μ̂, ĝ] = μ̃`, so the weights of Eq. (10) with `Σ̃ = Σ` maximize the posterior expected
    Sharpe over `Δ`.
(ii) Let `Σ` have equal variances and a constant correlation, let `z` be standardized, and let
    `IC(z) = a > 0`. On the line `w(λ) = (1 + λz)/p` the Sharpe is maximal at `λ_opt = a·λ*`,
    and `SR(w(λ_opt))² − SR(w_EQ)² = a²·pσ_μ²/[σ²(1−ρ)]`, the `a²` fraction of the gain of the
    tangency portfolio of Proposition 1 over equal weights.
    For `z = zs(μ̃)` and `a = IC(μ̃)`, the unconstrained tangency portfolio under `(μ̃, Σ)` is
    exactly this point (by Proposition 3 (ii), with population moments across judges); when
    `a·λ* ≤ λ_c = 1/max_j(−z_j)` it is also the long-only tangency portfolio.

What is formalized
* `prop4_i`: the conditional expectation is linear in `μ`, so
  `E[SR(w) | m] = SR(w; E[μ | m], Σ)` holds a.e. (for any sub-σ-algebra `m`).
  "The maximizer of the posterior expected Sharpe is the long-only tangency portfolio under
  `(E[μ | m], Σ)`" follows directly from this by the definition of `IsTangency`.
  For a single judge, `E[μ_j | μ̂_j, ĝ_j] = μ̃_j` is in `Prop3.lean` (`NormalModel.condExp_mu`);
  for several judges with the triples `(z*_j, u_j, ξ_j)` independent across judges,
  `E[μ_j | μ̂, ĝ of all judges] = μ̃_j` is in `Prop4Post.lean`.
* `srSq_tilt`: Eq. (A.7). `prop4_ii_opt`: the Sharpe is maximal at `λ_opt = a·λ*`.
  `prop4_ii_gain`: Eq. (A.8); `prop4_ii_gain_frac`: it is `a²` times the gain of Proposition 1.
* `prop4_ii_posterior`, `prop4_ii_longonly`: when `μ̃` has cross-sectional mean `μ̄` and standard
  deviation `a·σ_μ` (Proposition 3 (ii)), the unconstrained tangency portfolio under `(μ̃, Σ)`
  is the tilt along `zs(μ̃)` with strength `a·λ*`; when its weights are nonnegative it is also
  the long-only tangency portfolio.
  `tilt_nonneg_of_le_lamC`: the weights are nonnegative when `λ ≤ λ_c`. `prop4_ii_combined`:
  assembles these into the sentence of the paper (with `z = zs(μ̃)`, `a = IC(z)`). The
  "cross-sectional mean and standard deviation of `μ̃`" are a hypothesis here, not a conclusion.
* `tilt_neg_ic_lt`: under constant correlation, when `IC(z) < 0`, every `λ > 0` on the line `w(λ)`
  is strictly worse than equal weights (the last sentence of §3.7 in the main text).
* `sharpe_tilt_hasDerivAt`: Eq. (A.9), the derivative of `SR(w(λ))` at `λ = 0` under a general
  covariance (the first-order coefficient; the remainder is `o(λ)`, and the `O(λ²)` written in
  the paper is not proved).
-/
import JudgeFolio.Prop2

open Finset

open Classical

noncomputable section

namespace JudgeFolio

/-! ## Proposition 4 (i) -/

section PosteriorSharpe

open MeasureTheory

variable {J : Type*} [Fintype J] {Ω : Type*} {m m0 : MeasurableSpace Ω} {P : Measure Ω}

/-- Proposition 4 (i): when `Σ` is given the Sharpe is linear in `μ`, so
`E[SR(w) | m] = wᵀE[μ | m] / √(wᵀΣw)` holds a.e. -/
theorem prop4_i (S : J → J → ℝ) (w : J → ℝ) (μ : Ω → J → ℝ)
    (hint : ∀ j, Integrable (fun ω => μ ω j) P) :
    P[fun ω => srOf (μ ω) S w | m]
      =ᵐ[P] fun ω => srOf (fun j => P[fun ω' => μ ω' j | m] ω) S w := by
  have h1 : (fun ω => srOf (μ ω) S w)
      = ∑ j, (w j / Real.sqrt (bil S w w)) • (fun ω => μ ω j) := by
    funext ω
    simp only [srOf, dot, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [h1]
  refine (condExp_finsetSum (fun j _ => (hint j).smul _) m).trans ?_
  have h2 : ∀ᵐ ω ∂P, ∀ j,
      P[(w j / Real.sqrt (bil S w w)) • (fun ω => μ ω j) | m] ω
        = ((w j / Real.sqrt (bil S w w)) • P[fun ω => μ ω j | m]) ω :=
    ae_all_iff.mpr fun j => condExp_smul _ _ _
  filter_upwards [h2] with ω hω
  simp only [Finset.sum_apply, hω, Pi.smul_apply, smul_eq_mul, srOf, dot, Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

end PosteriorSharpe

/-! ## Proposition 4 (ii) -/

section Prop4ii

variable {J : Type*} [Fintype J] [Nonempty J]

/-- A standardized direction: `Σ_j z_j = 0`, `‖z‖² = p`. -/
def IsStd (z : J → ℝ) : Prop := ∑ j, z j = 0 ∧ mean (fun j => z j ^ 2) = 1

/-- `zs(x)` is standardized (`sd(x) ≠ 0`). -/
lemma isStd_zs {x : J → ℝ} (h : sd x ≠ 0) : IsStd (zs x) := ⟨sum_zs x, mean_zs_sq h⟩

/-- `w(λ)ᵀμ = μ̄ + λ·σ_μ·IC(z)`. -/
lemma dot_tilt_ic (lam : ℝ) {z : J → ℝ} (hz : ∑ j, z j = 0) (μ : J → ℝ) :
    dot (tilt lam z) μ = mean μ + lam * (sd μ * ic z μ) := by
  rw [dot_tilt, mean_mul_eq_sd_mul_ic z μ hz]

/-- Eq. (A.7): `SR(w(λ))² = (p/σ²)·(μ̄ + aσ_μλ)² / [(1−ρ+pρ) + (1−ρ)λ²]`. -/
theorem srSq_tilt {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) (μ : J → ℝ) (lam : ℝ) :
    srSq μ (ccov σ2 ρ) (tilt lam z)
      = (Fintype.card J : ℝ) / σ2
        * ((mean μ + ic z μ * sd μ * lam) ^ 2
          / ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2)) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  have hQ : 0 < (1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2 := by
    have : 0 ≤ (1 - ρ) * lam ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
    linarith
  have hQ' := hQ.ne'
  rw [srSq, dot_tilt_ic _ hz.1, bil_ccov_tilt σ2 ρ lam hz.1, hz.2, mul_one]
  field_simp

/-- The squared Sharpe at any point of the tilt line is at most
`(p/σ²)[μ̄²/(1−ρ+pρ) + a²σ_μ²/(1−ρ)]`. -/
lemma srSq_tilt_le {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) (μ : J → ℝ) (lam : ℝ) :
    srSq μ (ccov σ2 ρ) (tilt lam z)
      ≤ (Fintype.card J : ℝ) / σ2
        * (mean μ ^ 2 / (1 - ρ + (Fintype.card J : ℝ) * ρ)
          + (ic z μ * sd μ) ^ 2 / (1 - ρ)) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  have hE : 0 < 1 - ρ := by linarith
  have hQ : 0 < (1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2 := by
    have : 0 ≤ (1 - ρ) * lam ^ 2 := mul_nonneg hE.le (sq_nonneg _)
    linarith
  rw [srSq_tilt hσ hρ0 hρ1 hz]
  refine mul_le_mul_of_nonneg_left ?_ (div_nonneg hp.le hσ.le)
  rw [div_le_iff₀ hQ]
  have key : (mean μ ^ 2 / (1 - ρ + (Fintype.card J : ℝ) * ρ) + (ic z μ * sd μ) ^ 2 / (1 - ρ))
        * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2)
      = (mean μ + ic z μ * sd μ * lam) ^ 2
        + (mean μ * (1 - ρ) * lam - ic z μ * sd μ * (1 - ρ + (Fintype.card J : ℝ) * ρ)) ^ 2
          / ((1 - ρ + (Fintype.card J : ℝ) * ρ) * (1 - ρ)) := by
    field_simp
    ring
  rw [key]
  have := div_nonneg (sq_nonneg (mean μ * (1 - ρ) * lam
    - ic z μ * sd μ * (1 - ρ + (Fintype.card J : ℝ) * ρ))) (mul_pos hD hE).le
  linarith

/-- The squared Sharpe at `λ_opt = a·λ*`: `(p/σ²)[μ̄²/(1−ρ+pρ) + a²σ_μ²/(1−ρ)]` (the first
equality of Eq. (A.8)). -/
theorem srSq_tilt_opt {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z)
      = (Fintype.card J : ℝ) / σ2
        * (mean μ ^ 2 / (1 - ρ + (Fintype.card J : ℝ) * ρ)
          + (ic z μ * sd μ) ^ 2 / (1 - ρ)) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  have hE : 0 < 1 - ρ := by linarith
  have hQ : 0 < (1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * (ic z μ * lamStar μ ρ) ^ 2 := by
    have : 0 ≤ (1 - ρ) * (ic z μ * lamStar μ ρ) ^ 2 := mul_nonneg hE.le (sq_nonneg _)
    linarith
  rw [srSq_tilt hσ hρ0 hρ1 hz]
  congr 1
  rw [div_eq_iff hQ.ne']
  simp only [lamStar]
  field_simp

/-- Proposition 4 (ii): on the line `w(λ) = (1 + λz)/p` the Sharpe is maximal at
`λ_opt = a·λ*`. -/
theorem prop4_ii_opt {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) (ha : 0 < ic z μ) (lam : ℝ) :
    srOf μ (ccov σ2 ρ) (tilt lam z) ≤ srOf μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) := by
  have hP := ccov_psd (J := J) hσ.le hρ0 hρ1.le
  have h1 : srOf μ (ccov σ2 ρ) (tilt lam z) ^ 2
      ≤ srOf μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) ^ 2 := by
    rw [srOf_sq (hP _), srOf_sq (hP _), srSq_tilt_opt hσ hρ0 hρ1 hz hμ]
    exact srSq_tilt_le hσ hρ0 hρ1 hz μ lam
  have h2 : 0 ≤ srOf μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) := by
    simp only [srOf]
    refine div_nonneg ?_ (Real.sqrt_nonneg _)
    rw [dot_tilt_ic _ hz.1]
    have h3 : 0 ≤ ic z μ * lamStar μ ρ * (sd μ * ic z μ) :=
      mul_nonneg (mul_nonneg ha.le (lamStar_nonneg hρ0 hρ1 hμ)) (mul_nonneg (sd_nonneg μ) ha.le)
    linarith
  exact (le_abs_self _).trans (abs_le_of_sq_le_sq h1 h2)

/-- Eq. (A.8): `SR(w(λ_opt))² − SR(w_EQ)² = a²·pσ_μ²/[σ²(1−ρ)]`. -/
theorem prop4_ii_gain {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) - srSq μ (ccov σ2 ρ) (wEQ J)
      = ic z μ ^ 2 * ((Fintype.card J : ℝ) * sd μ ^ 2 / (σ2 * (1 - ρ))) := by
  have hD := D_pos (J := J) hρ0 hρ1
  have h1 : (1 - ρ) ≠ 0 := (sub_pos.mpr hρ1).ne'
  rw [srSq_tilt_opt hσ hρ0 hρ1 hz hμ, srSq_wEQ hσ hρ0 hρ1 μ]
  field_simp
  ring

/-- Proposition 4 (ii): this gain is `a²` times the gain of the tangency portfolio of
Proposition 1 over equal weights. -/
theorem prop4_ii_gain_frac {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) - srSq μ (ccov σ2 ρ) (wEQ J)
      = ic z μ ^ 2
        * (srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) - srSq μ (ccov σ2 ρ) (wEQ J)) := by
  rw [prop4_ii_gain hσ hρ0 hρ1 hz hμ, prop1_gain hσ hρ0 hρ1 hμ]

omit [Nonempty J] in
/-- When `μ̃` has cross-sectional mean `μ̄` and standard deviation `a·σ_μ`,
`λ*(μ̃) = a·λ*(μ)`. -/
lemma lamStar_posterior {μ μt : J → ℝ} {a : ℝ} (hmean : mean μt = mean μ)
    (hsd : sd μt = a * sd μ) (ρ : ℝ) : lamStar μt ρ = a * lamStar μ ρ := by
  simp only [lamStar, hmean, hsd]
  ring

/-- Proposition 4 (ii): when `μ̃` has cross-sectional mean `μ̄` and standard deviation `a·σ_μ`
(Proposition 3 (ii)), the unconstrained tangency portfolio under `(μ̃, Σ)` is the tilt along
`zs(μ̃)` with strength `a·λ*`. -/
theorem prop4_ii_posterior {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    {μ μt : J → ℝ} {a : ℝ} (hμ : 0 < mean μ) (hmean : mean μt = mean μ)
    (hsd : sd μt = a * sd μ) (w : J → ℝ) :
    srOf μt (ccov σ2 ρ) w ≤ srOf μt (ccov σ2 ρ) (tilt (a * lamStar μ ρ) (zs μt)) := by
  rw [← lamStar_posterior hmean hsd]
  exact prop1_optimal hσ hρ0 hρ1 (by rw [hmean]; exact hμ) w

/-- Proposition 4 (ii): when the weights of this point are nonnegative, it is also the
long-only tangency portfolio under `(μ̃, Σ)`. -/
theorem prop4_ii_longonly {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    {μ μt : J → ℝ} {a : ℝ} (hμ : 0 < mean μ) (hmean : mean μt = mean μ)
    (hsd : sd μt = a * sd μ) (hnn : ∀ j, 0 ≤ 1 + a * lamStar μ ρ * zs μt j) :
    IsTangency μt (ccov σ2 ρ) (tilt (a * lamStar μ ρ) (zs μt)) := by
  refine ⟨⟨fun j => div_nonneg (hnn j) card_pos_real.le, sum_tilt _ (sum_zs μt)⟩, fun w _ => ?_⟩
  exact prop4_ii_posterior hσ hρ0 hρ1 hμ hmean hsd w

/-- The tilt strength at which truncation starts, `λ_c = 1/max_j(−z_j)`. -/
def lamC (z : J → ℝ) : ℝ := 1 / Finset.univ.sup' Finset.univ_nonempty (fun j => -z j)

/-- A standardized direction has at least one negative component. -/
lemma sup_neg_pos {z : J → ℝ} (hz : IsStd z) :
    0 < Finset.univ.sup' Finset.univ_nonempty (fun j => -z j) := by
  by_contra hneg
  have hle : ∀ j, 0 ≤ z j := by
    intro j
    have h1 : -z j ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => -z j) :=
      Finset.le_sup' (fun j => -z j) (Finset.mem_univ j)
    linarith [not_lt.mp hneg]
  have hall : ∀ j, z j = 0 := fun j =>
    (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hle j).mp hz.1 j (Finset.mem_univ j)
  have h2 := hz.2
  simp [hall, mean] at h2

/-- When `0 ≤ λ ≤ λ_c` the weights on the tilt line are nonnegative (no judge is
truncated). -/
theorem tilt_nonneg_of_le_lamC {z : J → ℝ} (hz : IsStd z) {lam : ℝ} (h0 : 0 ≤ lam)
    (h : lam ≤ lamC z) (j : J) : 0 ≤ tilt lam z j := by
  have hM := sup_neg_pos hz
  have h1 : -z j ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => -z j) :=
    Finset.le_sup' (fun j => -z j) (Finset.mem_univ j)
  have h2 : lam * Finset.univ.sup' Finset.univ_nonempty (fun j => -z j) ≤ 1 := by
    rw [lamC, le_div_iff₀ hM] at h
    exact h
  have h3 := mul_le_mul_of_nonneg_left h1 h0
  refine div_nonneg ?_ card_pos_real.le
  linarith

omit [Nonempty J] in
/-- If `IC(z) ≠ 0`, then `σ_μ > 0`. -/
lemma sd_pos_of_ic_ne_zero {z μ : J → ℝ} (h : ic z μ ≠ 0) : 0 < sd μ := by
  rcases (sd_nonneg μ).eq_or_lt with h0 | hpos
  · exfalso
    apply h
    have hz : ∀ j, zs μ j = 0 := fun j => by simp [zs, ← h0]
    simp [ic, hz, mean]
  · exact hpos

/-- **The combined statement of the second half of Proposition 4 (ii)** (as written in the
paper): take `z = zs(μ̃)` and `a = IC(z) > 0`, let `μ̃` have cross-sectional mean `μ̄` and standard
deviation `a·σ_μ` (the conclusion of Proposition 3 (ii), a hypothesis here), and let
`a·λ* ≤ λ_c`. Then `w(a·λ*)` is the long-only tangency portfolio under `(μ̃, Σ)`, and it is the
point of the line `w(λ)` that maximizes the true Sharpe. -/
theorem prop4_ii_combined {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {μ μt : J → ℝ}
    (hμ : 0 < mean μ) (hmean : mean μt = mean μ) (ha : 0 < ic (zs μt) μ)
    (hsd : sd μt = ic (zs μt) μ * sd μ)
    (hle : ic (zs μt) μ * lamStar μ ρ ≤ lamC (zs μt)) :
    IsTangency μt (ccov σ2 ρ) (tilt (ic (zs μt) μ * lamStar μ ρ) (zs μt))
      ∧ ∀ lam, srOf μ (ccov σ2 ρ) (tilt lam (zs μt))
          ≤ srOf μ (ccov σ2 ρ) (tilt (ic (zs μt) μ * lamStar μ ρ) (zs μt)) := by
  have hsdμ : 0 < sd μ := sd_pos_of_ic_ne_zero ha.ne'
  have hsdt : sd μt ≠ 0 := by rw [hsd]; exact (mul_pos ha hsdμ).ne'
  have hstd : IsStd (zs μt) := isStd_zs hsdt
  have h0 : 0 ≤ ic (zs μt) μ * lamStar μ ρ := mul_nonneg ha.le (lamStar_nonneg hρ0 hρ1 hμ)
  refine ⟨prop4_ii_longonly hσ hρ0 hρ1 hμ hmean hsd fun j => ?_,
    fun lam => prop4_ii_opt hσ hρ0 hρ1 hstd hμ ha lam⟩
  have h := tilt_nonneg_of_le_lamC hstd h0 hle j
  have hp := card_pos_real (ι := J)
  simp only [tilt] at h
  by_contra hneg
  have : (1 + ic (zs μt) μ * lamStar μ ρ * zs μt j) / (Fintype.card J : ℝ) < 0 :=
    div_neg_of_neg_of_pos (not_le.mp hneg) hp
  linarith

/-- The remark in Appendix A.4 and §3.7 of the main text: under constant correlation, for a tilt
along a direction negatively correlated with true skill (`IC(z) < 0`), the Sharpe at every
`λ > 0` on the line `w(λ)` is strictly below that of equal weights. -/
theorem tilt_neg_ic_lt {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) (ha : ic z μ < 0) {lam : ℝ} (hlam : 0 < lam) :
    srOf μ (ccov σ2 ρ) (tilt lam z) < srOf μ (ccov σ2 ρ) (wEQ J) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  have hE : 0 < 1 - ρ := by linarith
  have hsd := sd_pos_of_ic_ne_zero ha.ne
  have hc : 0 < σ2 / (Fintype.card J : ℝ) := div_pos hσ hp
  -- equal weights
  have hEQ : srOf μ (ccov σ2 ρ) (wEQ J)
      = mean μ / Real.sqrt (σ2 / (Fintype.card J : ℝ) * (1 - ρ + (Fintype.card J : ℝ) * ρ)) := by
    rw [wEQ_eq_tilt]
    simp only [srOf]
    rw [dot_tilt, bil_ccov_tilt σ2 ρ 0 (z := fun _ : J => (0 : ℝ)) (by simp)]
    simp
  -- the tilt
  have hT : srOf μ (ccov σ2 ρ) (tilt lam z)
      = (mean μ + lam * (sd μ * ic z μ))
        / Real.sqrt (σ2 / (Fintype.card J : ℝ)
          * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2)) := by
    simp only [srOf]
    rw [dot_tilt_ic _ hz.1, bil_ccov_tilt σ2 ρ lam hz.1, hz.2, mul_one]
  rw [hEQ, hT]
  have hQ0 : 0 < σ2 / (Fintype.card J : ℝ) * (1 - ρ + (Fintype.card J : ℝ) * ρ) :=
    mul_pos hc hD
  have hlt : σ2 / (Fintype.card J : ℝ) * (1 - ρ + (Fintype.card J : ℝ) * ρ)
      < σ2 / (Fintype.card J : ℝ)
        * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2) := by
    have : 0 < (1 - ρ) * lam ^ 2 := mul_pos hE (pow_pos hlam 2)
    exact mul_lt_mul_of_pos_left (by linarith) hc
  have hs0 := Real.sqrt_pos.mpr hQ0
  have hs1 := Real.sqrt_lt_sqrt hQ0.le hlt
  have hN : mean μ + lam * (sd μ * ic z μ) < mean μ := by
    have : lam * (sd μ * ic z μ) < 0 := mul_neg_of_pos_of_neg hlam (mul_neg_of_pos_of_neg hsd ha)
    linarith
  have hEQpos : 0 < mean μ
      / Real.sqrt (σ2 / (Fintype.card J : ℝ) * (1 - ρ + (Fintype.card J : ℝ) * ρ)) :=
    div_pos hμ hs0
  rcases le_or_gt (mean μ + lam * (sd μ * ic z μ)) 0 with hneg | hposN
  · have := div_nonpos_of_nonpos_of_nonneg hneg (Real.sqrt_nonneg
      (σ2 / (Fintype.card J : ℝ) * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2)))
    linarith
  · calc (mean μ + lam * (sd μ * ic z μ))
          / Real.sqrt (σ2 / (Fintype.card J : ℝ)
            * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2))
        < mean μ / Real.sqrt (σ2 / (Fintype.card J : ℝ)
            * ((1 - ρ + (Fintype.card J : ℝ) * ρ) + (1 - ρ) * lam ^ 2)) :=
          div_lt_div_of_pos_right hN (hs0.trans hs1)
      _ < mean μ
          / Real.sqrt (σ2 / (Fintype.card J : ℝ) * (1 - ρ + (Fintype.card J : ℝ) * ρ)) :=
          div_lt_div_of_pos_left hμ hs0 hs1

end Prop4ii

/-! ## Eq. (A.9): first-order expansion under a general covariance -/

section FirstOrder

variable {J : Type*} [Fintype J] [Nonempty J]

omit [Nonempty J] in
/-- Under a general covariance,
`w(λ)ᵀΣw(λ) = [1ᵀΣ1 + 2λ·1ᵀΣz + λ²·zᵀΣz]/p²`. -/
lemma bil_tilt {S : J → J → ℝ} (hS : IsSymm S) (lam : ℝ) (z : J → ℝ) :
    bil S (tilt lam z) (tilt lam z)
      = (bil S (fun _ => 1) (fun _ => 1) + 2 * lam * bil S (fun _ => 1) z
          + lam ^ 2 * bil S z z) / (Fintype.card J : ℝ) ^ 2 := by
  have h : tilt lam z = fun j => (Fintype.card J : ℝ)⁻¹ * (fun _ : J => (1 : ℝ)) j
      + (lam * (Fintype.card J : ℝ)⁻¹) * z j := by
    funext j
    simp only [tilt]
    ring
  rw [h, bil_lin_comb hS]
  ring

/-- Eq. (A.9): the derivative of `SR(w(λ))` at `λ = 0` is
`(1/σ_EQ)·[σ_μ·IC(z) − μ̄·1ᵀΣz/1ᵀΣ1]`, where `σ_EQ² = 1ᵀΣ1/p²` is the across-item variance of
the return of the equal-weight portfolio. -/
theorem sharpe_tilt_hasDerivAt {S : J → J → ℝ} (hS : IsSymm S)
    (hEQ : 0 < bil S (fun _ => 1) (fun _ => 1)) {z : J → ℝ} (hz : ∑ j, z j = 0) (μ : J → ℝ) :
    HasDerivAt (fun lam : ℝ => srOf μ S (tilt lam z))
      (1 / Real.sqrt (bil S (wEQ J) (wEQ J))
        * (sd μ * ic z μ
          - mean μ * (bil S (fun _ => 1) z / bil S (fun _ => 1) (fun _ => 1)))) 0 := by
  have hp := card_pos_real (ι := J)
  set q0 := bil S (fun _ : J => (1 : ℝ)) (fun _ => 1) with hq0
  set q1 := bil S (fun _ : J => (1 : ℝ)) z with hq1
  set q2 := bil S z z with hq2
  set p := (Fintype.card J : ℝ) with hpdef
  have hfun : (fun lam : ℝ => srOf μ S (tilt lam z))
      = fun lam => (mean μ + lam * (sd μ * ic z μ))
        / Real.sqrt ((q0 + 2 * lam * q1 + lam ^ 2 * q2) / p ^ 2) := by
    funext lam
    simp only [srOf]
    rw [dot_tilt_ic _ hz, bil_tilt hS]
  have hEQw : bil S (wEQ J) (wEQ J) = q0 / p ^ 2 := by
    rw [wEQ_eq_tilt, bil_tilt hS]
    simp
    rfl
  rw [hfun, hEQw]
  have hN : HasDerivAt (fun lam : ℝ => mean μ + lam * (sd μ * ic z μ)) (sd μ * ic z μ) 0 :=
    (hasDerivAt_mul_const (sd μ * ic z μ)).const_add (mean μ)
  have hQ : HasDerivAt (fun lam : ℝ => (q0 + 2 * lam * q1 + lam ^ 2 * q2) / p ^ 2)
      (2 * q1 / p ^ 2) 0 := by
    have h1 : HasDerivAt (fun lam : ℝ => q0 + 2 * lam * q1 + lam ^ 2 * q2)
        (2 * q1 + 2 * (0 : ℝ) ^ 1 * q2) 0 := by
      have ha : HasDerivAt (fun lam : ℝ => 2 * lam * q1) (2 * q1) 0 := by
        have := (hasDerivAt_mul_const (2 * q1) (x := (0 : ℝ)))
        convert this using 1
        funext lam
        ring
      have hb : HasDerivAt (fun lam : ℝ => lam ^ 2 * q2) (2 * (0 : ℝ) ^ 1 * q2) 0 := by
        have := (hasDerivAt_pow 2 (0 : ℝ)).mul_const q2
        simpa using this
      exact (ha.const_add q0).add hb
    have h2 := h1.div_const (p ^ 2)
    simpa using h2
  have hQ0 : (q0 + 2 * (0 : ℝ) * q1 + (0 : ℝ) ^ 2 * q2) / p ^ 2 ≠ 0 := by
    have : 0 < q0 / p ^ 2 := div_pos hEQ (by positivity)
    simpa using this.ne'
  have hsq := hQ.sqrt hQ0
  have hsq0 : Real.sqrt ((q0 + 2 * (0 : ℝ) * q1 + (0 : ℝ) ^ 2 * q2) / p ^ 2) ≠ 0 := by
    have : 0 < q0 / p ^ 2 := div_pos hEQ (by positivity)
    have h3 := Real.sqrt_pos.mpr this
    simpa using h3.ne'
  have hdiv := hN.div hsq hsq0
  convert hdiv using 1
  have hpos : 0 < q0 / p ^ 2 := div_pos hEQ (by positivity)
  have hs : 0 < Real.sqrt (q0 / p ^ 2) := Real.sqrt_pos.mpr hpos
  have hss : Real.sqrt (q0 / p ^ 2) ^ 2 = q0 / p ^ 2 := Real.sq_sqrt hpos.le
  simp only [mul_zero, zero_mul, add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow]
  have hq0' : q0 ≠ 0 := hEQ.ne'
  field_simp
  rw [hss]
  field_simp

end FirstOrder

end JudgeFolio
