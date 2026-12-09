/-
JudgeFolio formalization: the algebraic part of Corollary 2 and Proposition 3 (iii)
(Appendix A.3: Eq. (A.4), the right side of Eq. (A.5), the ratio of coefficients in Eq. (A.6))
Paper: JudgeFolio, Appendix A.3.

This file contains only identities and inequalities over the reals. The step "the IC of the
combined direction equals `icComb a b γ`" (the left side of Eq. (A.5)) is a second-moment
computation for random variables and is in `Prop3.lean`.
The proportionality relations of Corollary 2 (iii) are stated directly as
`gammaK_abs_mul_sqrt_tendsto` and `gammaK_abs_mul_tendsto`.

-/
import JudgeFolio.PostDefs

noncomputable section

namespace JudgeFolio

/-! ## Auxiliary lemmas (all `private`, not exported, to avoid name clashes with other
files) -/

/-- `0 < ψ_k`. -/
private lemma psi_pos {κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) : 0 < psi k κ0 :=
  div_pos hk (by linarith)

/-- `ψ_k < 1`. -/
private lemma psi_lt_one {κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) : psi k κ0 < 1 := by
  unfold psi
  rw [div_lt_one (by linarith)]
  linarith

/-- `0 < √ψ_k`. -/
private lemma sqrt_psi_pos {κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) : 0 < Real.sqrt (psi k κ0) :=
  Real.sqrt_pos.2 (psi_pos hκ hk)

/-- `√ψ_k < 1`. -/
private lemma sqrt_psi_lt_one {κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) : Real.sqrt (psi k κ0) < 1 := by
  have h := Real.sqrt_lt_sqrt (psi_pos hκ hk).le (psi_lt_one hκ hk)
  rwa [Real.sqrt_one] at h

/-- If `0 < a < 1` and `b² < 1`, then `1 − a²b² > 0`. -/
private lemma one_sub_sq_mul_sq_pos {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) :
    0 < 1 - a ^ 2 * b ^ 2 := by
  have ha2 : a ^ 2 < 1 := by nlinarith
  nlinarith [mul_nonneg (sq_nonneg a) (sub_nonneg.2 hb.le)]

/-- The quantity under the square root in `icComb` is positive:
`1 + γ² + 2γab = (γ + ab)² + (1 − a²b²)`. -/
private lemma icComb_den_pos {a b : ℝ} (hQ : 0 < 1 - a ^ 2 * b ^ 2) (γ : ℝ) :
    0 < 1 + γ ^ 2 + 2 * γ * a * b := by
  nlinarith [sq_nonneg (γ + a * b)]

/-- `IC(z(γ))² = (a + γb)² / (1 + γ² + 2γab)`. -/
private lemma icComb_sq {a b γ : ℝ} (hD : 0 < 1 + γ ^ 2 + 2 * γ * a * b) :
    icComb a b γ ^ 2 = (a + γ * b) ^ 2 / (1 + γ ^ 2 + 2 * γ * a * b) := by
  unfold icComb
  rw [div_pow, Real.sq_sqrt hD.le]

/-- The key identity: the square of the maximum minus `IC(z(γ))²` is a perfect square divided
by a positive number. -/
private lemma icComb_sq_gap {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) (γ : ℝ) :
    (a ^ 2 + b ^ 2 - 2 * a ^ 2 * b ^ 2) / (1 - a ^ 2 * b ^ 2) - icComb a b γ ^ 2
      = (γ * (a * (1 - b ^ 2)) - b * (1 - a ^ 2)) ^ 2
          / ((1 - a ^ 2 * b ^ 2) * (1 + γ ^ 2 + 2 * γ * a * b)) := by
  have hQ := one_sub_sq_mul_sq_pos ha0 ha1 hb
  have hD := icComb_den_pos hQ γ
  rw [icComb_sq hD, div_sub_div _ _ hQ.ne' hD.ne']
  congr 1
  ring

/-- `γ*·a(1−b²) = b(1−a²)`. -/
private lemma gammaStar_mul {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) :
    gammaStar a b * (a * (1 - b ^ 2)) = b * (1 - a ^ 2) := by
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have h1a : 0 < 1 - a ^ 2 := by nlinarith
  unfold gammaStar
  field_simp

/-- `IC(z(γ*))² = (a² + b² − 2a²b²)/(1 − a²b²)`. -/
private lemma icComb_gammaStar_sq {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) :
    icComb a b (gammaStar a b) ^ 2
      = (a ^ 2 + b ^ 2 - 2 * a ^ 2 * b ^ 2) / (1 - a ^ 2 * b ^ 2) := by
  have h := icComb_sq_gap ha0 ha1 hb (gammaStar a b)
  rw [gammaStar_mul ha0 ha1 hb, sub_self, zero_pow two_ne_zero, zero_div] at h
  linarith

/-- The IC of the optimal combined direction is positive (the proof of
`icComb_gammaStar_pos`, placed here so that `icComb_le` can use it). -/
private lemma icComb_gammaStar_pos_aux {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) :
    0 < icComb a b (gammaStar a b) := by
  have hQ := one_sub_sq_mul_sq_pos ha0 ha1 hb
  have hD := icComb_den_pos hQ (gammaStar a b)
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have h1a : 0 < 1 - a ^ 2 := by nlinarith
  have hgb : gammaStar a b * b = b ^ 2 * (1 - a ^ 2) / (a * (1 - b ^ 2)) := by
    unfold gammaStar
    field_simp
  have hnn : 0 ≤ gammaStar a b * b := by
    rw [hgb]
    exact div_nonneg (mul_nonneg (sq_nonneg b) h1a.le) (mul_pos ha0 h1b).le
  unfold icComb
  exact div_pos (by linarith) (Real.sqrt_pos.2 hD)

/-- Under (A2) the prior weight is `v/(v + v₀) = κ₀/(κ₀ + k(1−b²))`. -/
private lemma prior_weight_aux {s b κ0 k : ℝ} (hs : 0 < s) (hb : b ^ 2 < 1) (hκ : 0 < κ0) (hk : 0 < k) :
    (κ0 * s ^ 2 / k) / (κ0 * s ^ 2 / k + s ^ 2 * (1 - b ^ 2))
      = κ0 / (κ0 + k * (1 - b ^ 2)) := by
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have hden : 0 < κ0 + k * (1 - b ^ 2) := add_pos hκ (mul_pos hk h1b)
  have h : κ0 * s ^ 2 / k + s ^ 2 * (1 - b ^ 2) = s ^ 2 * (κ0 + k * (1 - b ^ 2)) / k := by
    field_simp
  rw [h]
  field_simp

/-- When `k > 0`, `|γ(k)| = |b/(1−b²)| · κ₀/√(k(k+κ₀))`. -/
private lemma abs_gammaK {b κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) :
    |gammaK b κ0 k| = |b / (1 - b ^ 2)| * (κ0 / Real.sqrt (k * (k + κ0))) := by
  unfold gammaK
  rw [abs_mul, abs_of_pos (div_pos hκ (Real.sqrt_pos.2 (mul_pos hk (by linarith))))]

/-! ## Proposition 3 (i): the prior weight -/

/-- Eq. (8) written as a weighted average: the weight of the prior mean is `v/(v + v₀)`. -/
theorem postMean_eq_weighted {v v0 : ℝ} (hv : 0 < v) (hv0 : 0 < v0) (muhat mu0 : ℝ) :
    postMean muhat mu0 v v0 = (1 - v / (v + v0)) * muhat + v / (v + v0) * mu0 := by
  unfold postMean
  have hvv : v + v0 ≠ 0 := by positivity
  field_simp
  ring

/-! ## Corollary 2 (i): the direction of the posterior mean, Eq. (A.4) -/

/-- Corollary 2 (i): under (A2), with `v = κ₀s²/k`, `μ̂_j − m = s√(1+κ₀/k)·z_S,j` and
`μ⁰_j = m + s·b·ĝ_j`, we have `μ̃_j − m = C·(z_S,j + γ(k)·ĝ_j)`, where the constant `C > 0` is
the same for all judges. -/
theorem cor2_i {m s b κ0 k : ℝ} (hs : 0 < s) (hb : b ^ 2 < 1) (hκ : 0 < κ0) (hk : 0 < k) :
    ∃ C : ℝ, 0 < C ∧ ∀ zS g : ℝ,
      postMean (m + s * Real.sqrt (1 + κ0 / k) * zS) (m + s * b * g)
          (κ0 * s ^ 2 / k) (s ^ 2 * (1 - b ^ 2)) - m
        = C * (zS + gammaK b κ0 k * g) := by
  have hkk : 0 < k + κ0 := by linarith
  have h1b : 0 < 1 - b ^ 2 := by linarith
  obtain ⟨q, hqdef⟩ : ∃ q : ℝ, q = Real.sqrt (k * (k + κ0)) := ⟨_, rfl⟩
  have hq : 0 < q := by rw [hqdef]; exact Real.sqrt_pos.2 (mul_pos hk hkk)
  have hq2 : q ^ 2 = k * (k + κ0) := by rw [hqdef]; exact Real.sq_sqrt (mul_pos hk hkk).le
  have hsq : Real.sqrt (1 + κ0 / k) = q / k := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (div_pos hq hk).le]
    have h : q / k * (q / k) = q ^ 2 / k ^ 2 := by
      rw [div_mul_div_comm, ← sq, ← sq]
    rw [h, hq2]
    field_simp
  have hden : 0 < κ0 + k * (1 - b ^ 2) := add_pos hκ (mul_pos hk h1b)
  have hv : 0 < κ0 * s ^ 2 / k := by positivity
  have hv0 : 0 < s ^ 2 * (1 - b ^ 2) := mul_pos (by positivity) h1b
  refine ⟨(1 - b ^ 2) * s * q / (κ0 + k * (1 - b ^ 2)),
    div_pos (mul_pos (mul_pos h1b hs) hq) hden, ?_⟩
  intro zS g
  rw [postMean_eq_weighted hv hv0, prior_weight_aux hs hb hκ hk, hsq]
  unfold gammaK
  rw [← hqdef]
  field_simp
  ring

/-! ## Corollary 2 (ii): `γ(k)` maximizes the IC of the combined direction, and it is the
unique maximizer -/

/-- When `a = √ψ_k`, `γ* = γ(k)`. -/
theorem gammaStar_eq_gammaK {b κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) :
    gammaStar (Real.sqrt (psi k κ0)) b = gammaK b κ0 k := by
  have hkk : 0 < k + κ0 := by linarith
  obtain ⟨q, hqdef⟩ : ∃ q : ℝ, q = Real.sqrt (k * (k + κ0)) := ⟨_, rfl⟩
  have hq : 0 < q := by rw [hqdef]; exact Real.sqrt_pos.2 (mul_pos hk hkk)
  have hq2 : q ^ 2 = k * (k + κ0) := by rw [hqdef]; exact Real.sq_sqrt (mul_pos hk hkk).le
  have ha : Real.sqrt (psi k κ0) = q / (k + κ0) := by
    unfold psi
    rw [Real.sqrt_eq_iff_mul_self_eq (div_pos hk hkk).le (div_pos hq hkk).le]
    have h : q / (k + κ0) * (q / (k + κ0)) = q ^ 2 / (k + κ0) ^ 2 := by
      rw [div_mul_div_comm, ← sq, ← sq]
    rw [h, hq2]
    field_simp
  unfold gammaStar gammaK
  rw [ha, ← hqdef]
  have h1 : 1 - (q / (k + κ0)) ^ 2 = κ0 / (k + κ0) := by
    rw [div_pow, hq2]
    field_simp
    ring
  have h2 : q / (k + κ0) / (κ0 / (k + κ0)) = q / κ0 := by
    field_simp
  rw [h1, h2, div_div_eq_mul_div, mul_div_assoc]

/-- Corollary 2 (ii): `IC(z(γ)) ≤ IC(z(γ*))`. -/
theorem icComb_le {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) (γ : ℝ) :
    icComb a b γ ≤ icComb a b (gammaStar a b) := by
  have hQ := one_sub_sq_mul_sq_pos ha0 ha1 hb
  have hD := icComb_den_pos hQ γ
  have hg := icComb_sq_gap ha0 ha1 hb γ
  have hsq : icComb a b γ ^ 2 ≤ icComb a b (gammaStar a b) ^ 2 := by
    rw [icComb_gammaStar_sq ha0 ha1 hb]
    have h0 : 0 ≤ (γ * (a * (1 - b ^ 2)) - b * (1 - a ^ 2)) ^ 2
        / ((1 - a ^ 2 * b ^ 2) * (1 + γ ^ 2 + 2 * γ * a * b)) :=
      div_nonneg (sq_nonneg _) (mul_pos hQ hD).le
    linarith
  exact (le_abs_self _).trans (abs_le_of_sq_le_sq hsq (icComb_gammaStar_pos_aux ha0 ha1 hb).le)

/-- Corollary 2 (ii): the maximizer is unique. -/
theorem icComb_eq_iff {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) (γ : ℝ) :
    icComb a b γ = icComb a b (gammaStar a b) ↔ γ = gammaStar a b := by
  have hQ := one_sub_sq_mul_sq_pos ha0 ha1 hb
  have hD := icComb_den_pos hQ γ
  have h1b : 0 < 1 - b ^ 2 := by linarith
  constructor
  · intro h
    have hg := icComb_sq_gap ha0 ha1 hb γ
    rw [h, icComb_gammaStar_sq ha0 ha1 hb, sub_self] at hg
    have h0 : (γ * (a * (1 - b ^ 2)) - b * (1 - a ^ 2)) ^ 2 = 0 := by
      rcases div_eq_zero_iff.1 hg.symm with h' | h'
      · exact h'
      · exact absurd h' (mul_pos hQ hD).ne'
    have h1 : γ * (a * (1 - b ^ 2)) = b * (1 - a ^ 2) := by
      have h2 := (pow_eq_zero_iff (two_ne_zero)).1 h0
      linarith
    rw [← gammaStar_mul ha0 ha1 hb] at h1
    exact mul_right_cancel₀ (mul_pos ha0 h1b).ne' h1
  · intro h
    rw [h]

/-- Corollary 2 (ii) written in terms of the number of labeled items: `γ(k)` is the unique
maximizer. -/
theorem cor2_ii {b κ0 k : ℝ} (hb : b ^ 2 < 1) (hκ : 0 < κ0) (hk : 0 < k) (γ : ℝ) :
    icComb (Real.sqrt (psi k κ0)) b γ ≤ icComb (Real.sqrt (psi k κ0)) b (gammaK b κ0 k)
      ∧ (icComb (Real.sqrt (psi k κ0)) b γ = icComb (Real.sqrt (psi k κ0)) b (gammaK b κ0 k)
          ↔ γ = gammaK b κ0 k) := by
  have ha0 := sqrt_psi_pos hκ hk
  have ha1 := sqrt_psi_lt_one hκ hk
  rw [← gammaStar_eq_gammaK hκ hk]
  exact ⟨icComb_le ha0 ha1 hb γ, icComb_eq_iff ha0 ha1 hb γ⟩

/-! ## Proposition 3 (iii): precisions add, and the IC is the maximum over all linear
combinations -/

/-- The IC of the optimal combined direction is positive. -/
theorem icComb_gammaStar_pos {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) :
    0 < icComb a b (gammaStar a b) :=
  icComb_gammaStar_pos_aux ha0 ha1 hb

/-- Proposition 3 (iii): `P(IC(μ̃)) = P(a) + P(b)`. -/
theorem prec_icComb_gammaStar {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) :
    prec (icComb a b (gammaStar a b)) = prec a + prec b := by
  have hQ := one_sub_sq_mul_sq_pos ha0 ha1 hb
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have h1a : 0 < 1 - a ^ 2 := by nlinarith
  unfold prec
  rw [icComb_gammaStar_sq ha0 ha1 hb]
  have h1 : 1 - (a ^ 2 + b ^ 2 - 2 * a ^ 2 * b ^ 2) / (1 - a ^ 2 * b ^ 2)
      = (1 - a ^ 2) * (1 - b ^ 2) / (1 - a ^ 2 * b ^ 2) := by
    field_simp
    ring
  rw [h1]
  field_simp
  ring

/-- Proposition 3 (iii): among all linear combinations of `μ̂` and `ĝ`, the optimal combined
direction has the largest IC. -/
theorem icLin_le {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb : b ^ 2 < 1) (c1 c2 : ℝ) :
    icLin a b c1 c2 ≤ icComb a b (gammaStar a b) := by
  have hQ := one_sub_sq_mul_sq_pos ha0 ha1 hb
  have hpos := icComb_gammaStar_pos_aux ha0 ha1 hb
  by_cases hD : 0 < c1 ^ 2 + c2 ^ 2 + 2 * c1 * c2 * a * b
  · have hsq : icLin a b c1 c2 ^ 2 ≤ icComb a b (gammaStar a b) ^ 2 := by
      rw [icComb_gammaStar_sq ha0 ha1 hb]
      unfold icLin
      rw [div_pow, Real.sq_sqrt hD.le, div_le_div_iff₀ hD hQ]
      nlinarith [sq_nonneg (c2 * (a * (1 - b ^ 2)) - c1 * (b * (1 - a ^ 2)))]
    exact (le_abs_self _).trans (abs_le_of_sq_le_sq hsq hpos.le)
  · unfold icLin
    rw [Real.sqrt_eq_zero_of_nonpos (not_lt.1 hD), div_zero]
    exact hpos.le

/-- Proposition 3 (iii): under (A2) the prior weight is `v/(v + v₀) = κ_m/(k + κ_m)`. -/
theorem prior_weight_eq {s b κ0 k : ℝ} (hs : 0 < s) (hb : b ^ 2 < 1) (hκ : 0 < κ0) (hk : 0 < k) :
    (κ0 * s ^ 2 / k) / (κ0 * s ^ 2 / k + s ^ 2 * (1 - b ^ 2))
      = kappaM κ0 b / (k + kappaM κ0 b) := by
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have hden : 0 < κ0 + k * (1 - b ^ 2) := add_pos hκ (mul_pos hk h1b)
  have h2 : k + kappaM κ0 b = (κ0 + k * (1 - b ^ 2)) / (1 - b ^ 2) := by
    unfold kappaM
    field_simp
    ring
  rw [prior_weight_aux hs hb hκ hk, h2]
  unfold kappaM
  field_simp

/-- Proposition 3 (iii): the prior weight is decreasing in `k`. -/
theorem prior_weight_strictAnti {b κ0 : ℝ} (hb : b ^ 2 < 1) (hκ : 0 < κ0) :
    StrictAntiOn (fun k : ℝ => kappaM κ0 b / (k + kappaM κ0 b)) (Set.Ioi 0) := by
  have hκm : 0 < kappaM κ0 b := div_pos hκ (by linarith)
  intro x hx y hy hxy
  simp only [Set.mem_Ioi] at hx hy
  exact div_lt_div_of_pos_left hκm (by linarith) (by linarith)

/-! ## Corollary 2 (iii): `|γ(k)|` is decreasing, and its elasticity -/

/-- Corollary 2 (iii): when `b ≠ 0`, `|γ(k)|` is strictly decreasing in `k`. -/
theorem gammaK_abs_strictAnti {b κ0 : ℝ} (hb0 : b ≠ 0) (hb : b ^ 2 < 1) (hκ : 0 < κ0) :
    StrictAntiOn (fun k : ℝ => |gammaK b κ0 k|) (Set.Ioi 0) := by
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have hB : 0 < |b / (1 - b ^ 2)| := abs_pos.2 (div_ne_zero hb0 h1b.ne')
  intro x hx y hy hxy
  simp only [Set.mem_Ioi] at hx hy
  show |gammaK b κ0 y| < |gammaK b κ0 x|
  rw [abs_gammaK hκ hx, abs_gammaK hκ hy]
  have hx' : 0 < x * (x + κ0) := mul_pos hx (by linarith)
  refine mul_lt_mul_of_pos_left ?_ hB
  refine div_lt_div_of_pos_left hκ (Real.sqrt_pos.2 hx') ?_
  refine Real.sqrt_lt_sqrt hx'.le ?_
  nlinarith [mul_pos (sub_pos.2 hxy) (add_pos hx hy), mul_pos (sub_pos.2 hxy) hκ]

/-- Corollary 2 (iii): the elasticity `−d ln|γ| / d ln k = (1 + ψ_k)/2` (the derivative is
taken with respect to `t = ln k`). -/
theorem gammaK_elasticity {b κ0 k : ℝ} (hb0 : b ≠ 0) (hb : b ^ 2 < 1) (hκ : 0 < κ0) (hk : 0 < k) :
    HasDerivAt (fun t : ℝ => Real.log |gammaK b κ0 (Real.exp t)|)
      (-((1 + psi k κ0) / 2)) (Real.log k) := by
  have h1b : 0 < 1 - b ^ 2 := by linarith
  have hB : |b / (1 - b ^ 2)| ≠ 0 := (abs_pos.2 (div_ne_zero hb0 h1b.ne')).ne'
  have hfun : (fun t : ℝ => Real.log |gammaK b κ0 (Real.exp t)|)
      = fun t : ℝ => Real.log |b / (1 - b ^ 2)| + Real.log κ0 - t / 2
          - 1 / 2 * Real.log (Real.exp t + κ0) := by
    funext t
    have het := Real.exp_pos t
    have hpos : 0 < Real.exp t + κ0 := by linarith
    have hs : 0 < Real.sqrt (Real.exp t * (Real.exp t + κ0)) :=
      Real.sqrt_pos.2 (mul_pos het hpos)
    rw [abs_gammaK hκ het, Real.log_mul hB (div_pos hκ hs).ne', Real.log_div hκ.ne' hs.ne',
      Real.log_sqrt (mul_pos het hpos).le, Real.log_mul het.ne' hpos.ne', Real.log_exp]
    ring
  rw [hfun]
  have hk' : Real.exp (Real.log k) = k := Real.exp_log hk
  have hkk : k + κ0 ≠ 0 := by positivity
  have hne : Real.exp (Real.log k) + κ0 ≠ 0 := by rw [hk']; exact hkk
  have h1 : HasDerivAt (fun t : ℝ => Real.log (Real.exp t + κ0))
      (Real.exp (Real.log k) / (Real.exp (Real.log k) + κ0)) (Real.log k) :=
    ((Real.hasDerivAt_exp _).add_const κ0).log hne
  have h2 : HasDerivAt (fun t : ℝ => 1 / 2 * Real.log (Real.exp t + κ0))
      (1 / 2 * (Real.exp (Real.log k) / (Real.exp (Real.log k) + κ0))) (Real.log k) :=
    h1.const_mul (1 / 2 : ℝ)
  have h3 : HasDerivAt (fun t : ℝ => t / 2) (1 / 2) (Real.log k) :=
    (hasDerivAt_id _).div_const 2
  have h4 : HasDerivAt (fun t : ℝ => Real.log |b / (1 - b ^ 2)| + Real.log κ0 - t / 2)
      (-(1 / 2)) (Real.log k) :=
    h3.const_sub _
  have h5 : HasDerivAt (fun t : ℝ => Real.log |b / (1 - b ^ 2)| + Real.log κ0 - t / 2
        - 1 / 2 * Real.log (Real.exp t + κ0))
      (-(1 / 2) - 1 / 2 * (Real.exp (Real.log k) / (Real.exp (Real.log k) + κ0))) (Real.log k) :=
    h4.sub h2
  have hd : -((1 + psi k κ0) / 2)
      = -(1 / 2) - 1 / 2 * (Real.exp (Real.log k) / (Real.exp (Real.log k) + κ0)) := by
    rw [hk']
    unfold psi
    ring
  rw [hd]
  exact h5

/-- Corollary 2 (iii): the elasticity lies in `(1/2, 1)`. -/
theorem elasticity_mem {κ0 k : ℝ} (hκ : 0 < κ0) (hk : 0 < k) :
    1 / 2 < (1 + psi k κ0) / 2 ∧ (1 + psi k κ0) / 2 < 1 := by
  have h0 := psi_pos hκ hk
  have h1 := psi_lt_one hκ hk
  constructor <;> linarith

/-- Corollary 2 (iii): `ψ_k → 0` as `k → 0⁺` (the elasticity tends to 1/2,
`|γ| ∝ k^{-1/2}`). -/
theorem psi_tendsto_zero {κ0 : ℝ} (hκ : 0 < κ0) :
    Filter.Tendsto (fun k : ℝ => psi k κ0) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
  have hc : ContinuousAt (fun k : ℝ => psi k κ0) 0 := by
    have hne : (0 : ℝ) + κ0 ≠ 0 := by rw [zero_add]; exact hκ.ne'
    unfold psi
    exact continuousAt_id.div (continuousAt_id.add continuousAt_const) hne
  have h0 : psi 0 κ0 = 0 := by simp [psi]
  have ht := hc.tendsto
  rw [h0] at ht
  exact ht.mono_left nhdsWithin_le_nhds

/-- Corollary 2 (iii): `ψ_k → 1` as `k → ∞` (the elasticity tends to 1, `|γ| ∝ k^{-1}`). -/
theorem psi_tendsto_one {κ0 : ℝ} (hκ : 0 < κ0) :
    Filter.Tendsto (fun k : ℝ => psi k κ0) Filter.atTop (nhds 1) := by
  have h1 : Filter.Tendsto (fun k : ℝ => κ0 / (k + κ0)) Filter.atTop (nhds 0) :=
    tendsto_const_nhds.div_atTop (Filter.tendsto_atTop_add_const_right _ _ Filter.tendsto_id)
  have h2 : Filter.Tendsto (fun k : ℝ => 1 - κ0 / (k + κ0)) Filter.atTop (nhds 1) := by
    simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub h1
  refine h2.congr' ?_
  filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with k hk
  have hkk : k + κ0 ≠ 0 := by positivity
  unfold psi
  field_simp
  ring

/-- Corollary 2 (iii), "`|γ| ∝ k^{-1/2}` for small `k`": `|γ(k)|·√k → |b/(1−b²)|·√κ₀` as
`k → 0⁺`. -/
theorem gammaK_abs_mul_sqrt_tendsto (b : ℝ) {κ0 : ℝ} (hκ : 0 < κ0) :
    Filter.Tendsto (fun k : ℝ => |gammaK b κ0 k| * Real.sqrt k) (nhdsWithin 0 (Set.Ioi 0))
      (nhds (|b / (1 - b ^ 2)| * Real.sqrt κ0)) := by
  have hc : ContinuousAt (fun k : ℝ => |b / (1 - b ^ 2)| * (κ0 / Real.sqrt (k + κ0))) 0 := by
    have hne : Real.sqrt ((0 : ℝ) + κ0) ≠ 0 := by
      rw [zero_add]; exact (Real.sqrt_pos.2 hκ).ne'
    exact continuousAt_const.mul
      (continuousAt_const.div (Real.continuous_sqrt.continuousAt.comp
        (continuousAt_id.add continuousAt_const)) hne)
  have h0 : |b / (1 - b ^ 2)| * (κ0 / Real.sqrt ((0 : ℝ) + κ0))
      = |b / (1 - b ^ 2)| * Real.sqrt κ0 := by
    rw [zero_add, Real.div_sqrt]
  have ht := (hc.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ))))
  rw [h0] at ht
  refine ht.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with k hk
  have hk0 : (0 : ℝ) < k := hk
  have hkk : 0 < k + κ0 := by linarith
  simp only [gammaK]
  rw [abs_mul, abs_of_pos (div_pos hκ (Real.sqrt_pos.2 (mul_pos hk0 hkk))),
    Real.sqrt_mul hk0.le]
  have h1 := (Real.sqrt_pos.2 hk0).ne'
  have h2 := (Real.sqrt_pos.2 hkk).ne'
  field_simp

/-- Corollary 2 (iii), "`|γ| ∝ k^{-1}` for large `k`": `|γ(k)|·k → |b/(1−b²)|·κ₀` as
`k → ∞`. -/
theorem gammaK_abs_mul_tendsto (b : ℝ) {κ0 : ℝ} (hκ : 0 < κ0) :
    Filter.Tendsto (fun k : ℝ => |gammaK b κ0 k| * k) Filter.atTop
      (nhds (|b / (1 - b ^ 2)| * κ0)) := by
  have h1 := (Real.continuous_sqrt.tendsto 1).comp (psi_tendsto_one hκ)
  have h2 : Filter.Tendsto (fun k : ℝ => |b / (1 - b ^ 2)| * κ0 * Real.sqrt (psi k κ0))
      Filter.atTop (nhds (|b / (1 - b ^ 2)| * κ0 * Real.sqrt 1)) := h1.const_mul _
  rw [Real.sqrt_one, mul_one] at h2
  refine h2.congr' ?_
  filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with k hk
  have hkk : 0 < k + κ0 := by linarith
  simp only [gammaK, psi]
  rw [abs_mul, abs_of_pos (div_pos hκ (Real.sqrt_pos.2 (mul_pos hk hkk))), Real.sqrt_mul hk.le,
    Real.sqrt_div hk.le]
  have h3 := (Real.sqrt_pos.2 hk).ne'
  have h4 := (Real.sqrt_pos.2 hkk).ne'
  have h5 : Real.sqrt k * Real.sqrt k = k := Real.mul_self_sqrt hk.le
  field_simp
  rw [Real.sq_sqrt hk.le]

end JudgeFolio
