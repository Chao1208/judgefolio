/-
JudgeFolio formalization: general tools for the tangency portfolio (used by the results of §3.2
and Appendix A.2 of the paper)
Paper: JudgeFolio.

Contents
* `bil_cauchy_schwarz`: the Cauchy–Schwarz inequality for a symmetric positive semidefinite
  bilinear form (the paragraph "tangency portfolio without the nonnegativity constraint" of
  Appendix A.2).
* `srOf_le_of_kkt`: sufficiency of the KKT conditions. If `Σu = μ + δ` and `δᵀu = 0`, then
  `SR(w) ≤ SR(u)` for every `w` with `wᵀδ ≥ 0` (in particular, when `δ ≥ 0`, for every `w ≥ 0`).
  Taking `δ = 0` gives the unconstrained case `u ∝ Σ⁻¹μ`.
* `IsTangency`: the arg max of Eqs. (3) and (10) (the long-only tangency portfolio).
* `tangency_unique`: when `Σ` is positive definite and the maximal Sharpe is positive, the
  long-only tangency portfolio is unique (used by Corollary 1).
* `exists_isTangency`: when `Σ` is positive definite, the long-only tangency portfolio exists
  (`isCompact_simplex`: `Δ` is compact).
* `ccov`, `sfcov`: the covariance with equal variances and a constant correlation, the
  single-factor covariance, and their matrix-vector products and quadratic forms.

In Lean `x / 0 = 0`: when `wᵀΣw = 0`, `srOf μ S w = 0`. This does not happen when `Σ` is
positive definite and `w ≠ 0`.
-/
import JudgeFolio.Basic

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section General

variable {J : Type*} [Fintype J]

/-- Symmetric. -/
def IsSymm (S : J → J → ℝ) : Prop := ∀ j l, S j l = S l j

/-- Positive semidefinite: `xᵀSx ≥ 0`. -/
def IsPSD (S : J → J → ℝ) : Prop := ∀ x : J → ℝ, 0 ≤ bil S x x

/-- Positive definite: `xᵀSx > 0` when `x ≠ 0`. -/
def IsPD (S : J → J → ℝ) : Prop := ∀ x : J → ℝ, x ≠ 0 → 0 < bil S x x

lemma bil_zero_left (S : J → J → ℝ) (y : J → ℝ) : bil S (fun _ => 0) y = 0 := by
  simp [bil]

lemma IsPD.isPSD {S : J → J → ℝ} (h : IsPD S) : IsPSD S := by
  intro x
  by_cases hx : x = 0
  · subst hx
    exact (bil_zero_left S _).ge
  · exact (h x hx).le

lemma dot_add_right (x y z : J → ℝ) : dot x (fun j => y j + z j) = dot x y + dot x z := by
  simp only [dot, mul_add, Finset.sum_add_distrib]

lemma dot_smul_right (c : ℝ) (x z : J → ℝ) : dot x (fun j => c * z j) = c * dot x z := by
  simp only [dot, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- Expansion of `(x + t·y)ᵀS(x + t·y)`. -/
lemma bil_add_smul_self {S : J → J → ℝ} (hS : IsSymm S) (x y : J → ℝ) (t : ℝ) :
    bil S (fun j => x j + t * y j) (fun j => x j + t * y j)
      = bil S x x + 2 * t * bil S x y + t * t * bil S y y := by
  have h1 : bil S (fun j => x j + t * y j) (fun j => x j + t * y j)
      = bil S x x + t * bil S x y + t * bil S y x + t * t * bil S y y := by
    simp only [bil, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    ring
  rw [h1, bil_comm hS y x]
  ring

/-- Expansion of `(c₁x + c₂y)ᵀS(c₁x + c₂y)`. -/
lemma bil_lin_comb {S : J → J → ℝ} (hS : IsSymm S) (c1 c2 : ℝ) (x y : J → ℝ) :
    bil S (fun j => c1 * x j + c2 * y j) (fun j => c1 * x j + c2 * y j)
      = c1 ^ 2 * bil S x x + 2 * c1 * c2 * bil S x y + c2 ^ 2 * bil S y y := by
  have h1 : bil S (fun j => c1 * x j + c2 * y j) (fun j => c1 * x j + c2 * y j)
      = c1 ^ 2 * bil S x x + c1 * c2 * bil S x y + c1 * c2 * bil S y x + c2 ^ 2 * bil S y y := by
    simp only [bil, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    ring
  rw [h1, bil_comm hS y x]
  ring

/-- `SR(w)²·(wᵀSw) = (wᵀμ)²`. -/
lemma sq_srOf_mul {μ : J → ℝ} {S : J → J → ℝ} {w : J → ℝ} (hA : 0 < bil S w w) :
    srOf μ S w ^ 2 * bil S w w = dot w μ ^ 2 := by
  rw [srOf_sq hA.le, srSq]
  field_simp

/-- The Cauchy–Schwarz inequality for a symmetric positive semidefinite bilinear form:
`(xᵀSy)² ≤ (xᵀSx)(yᵀSy)`. -/
theorem bil_cauchy_schwarz {S : J → J → ℝ} (hS : IsSymm S) (hP : IsPSD S) (x y : J → ℝ) :
    bil S x y ^ 2 ≤ bil S x x * bil S y y := by
  have key : ∀ t : ℝ, 0 ≤ bil S y y * (t * t) + 2 * bil S x y * t + bil S x x := by
    intro t
    have h := hP (fun j => x j + t * y j)
    rw [bil_add_smul_self hS] at h
    linarith
  have hd := discrim_le_zero key
  simp only [discrim] at hd
  nlinarith [hd]

/-- Sufficiency of the KKT conditions: if `Σu = μ + δ` and `uᵀδ = 0`, then `SR(w) ≤ SR(u)`
for every `w` with `wᵀδ ≥ 0`. -/
theorem srOf_le_of_kkt {μ : J → ℝ} {S : J → J → ℝ} (hS : IsSymm S) (hP : IsPSD S)
    {u δ : J → ℝ} (hSu : ∀ j, mulV S u j = μ j + δ j) (hcomp : dot u δ = 0)
    {w : J → ℝ} (hw : 0 ≤ dot w δ) : srOf μ S w ≤ srOf μ S u := by
  have hSu' : mulV S u = fun j => μ j + δ j := funext hSu
  have huu : bil S u u = dot u μ := by
    rw [bil_eq_dot_mulV, hSu', dot_add_right, hcomp, add_zero]
  have hwu : bil S w u = dot w μ + dot w δ := by
    rw [bil_eq_dot_mulV, hSu', dot_add_right]
  have hB : 0 ≤ bil S u u := hP u
  have hA : 0 ≤ bil S w w := hP w
  have hu : srOf μ S u = Real.sqrt (bil S u u) := by
    simp only [srOf, ← huu]
    exact Real.div_sqrt
  rw [hu]
  simp only [srOf]
  rcases hA.eq_or_lt with h0 | hpos
  · rw [← h0]
    simp [Real.sqrt_nonneg]
  · rw [div_le_iff₀ (Real.sqrt_pos.mpr hpos), ← Real.sqrt_mul hB]
    have hcs := bil_cauchy_schwarz hS hP w u
    have h1 : |bil S w u| ≤ Real.sqrt (bil S u u * bil S w w) :=
      Real.abs_le_sqrt (by nlinarith)
    have h2 := le_abs_self (bil S w u)
    linarith

/-- At a KKT point, `SR(u) = √(uᵀSu)`. -/
lemma srOf_eq_sqrt_of_kkt {μ : J → ℝ} {S : J → J → ℝ} {u δ : J → ℝ}
    (hSu : ∀ j, mulV S u j = μ j + δ j) (hcomp : dot u δ = 0) :
    srOf μ S u = Real.sqrt (bil S u u) := by
  have hSu' : mulV S u = fun j => μ j + δ j := funext hSu
  have huu : bil S u u = dot u μ := by
    rw [bil_eq_dot_mulV, hSu', dot_add_right, hcomp, add_zero]
  simp only [srOf, ← huu]
  exact Real.div_sqrt

/-- The unconstrained case: when `Σu = μ`, `u` maximizes the Sharpe over all `w`
(`u ∝ Σ⁻¹μ`). -/
theorem srOf_le_of_mulV_eq {μ : J → ℝ} {S : J → J → ℝ} (hS : IsSymm S) (hP : IsPSD S)
    {u : J → ℝ} (hSu : ∀ j, mulV S u j = μ j) (w : J → ℝ) : srOf μ S w ≤ srOf μ S u := by
  refine srOf_le_of_kkt (δ := fun _ => 0) hS hP (fun j => by simp [hSu j]) ?_ ?_
  · simp [dot]
  · simp [dot]

/-- The Sharpe is invariant under positive multiples of the weights. -/
lemma srOf_smul {μ : J → ℝ} {S : J → J → ℝ} {c : ℝ} (hc : 0 < c) (w : J → ℝ) :
    srOf μ S (fun j => c * w j) = srOf μ S w := by
  simp only [srOf]
  rw [dot_smul_left, bil_smul_left, bil_smul_right]
  have h : Real.sqrt (c * (c * bil S w w)) = c * Real.sqrt (bil S w w) := by
    rw [← mul_assoc, Real.sqrt_mul (mul_self_nonneg c), Real.sqrt_mul_self hc.le]
  rw [h, mul_div_mul_left _ _ hc.ne']

/-- Normalization: divide by the sum of the components. -/
def nrm (u : J → ℝ) : J → ℝ := fun j => u j / ∑ l, u l

lemma nrm_mem_simplex {u : J → ℝ} (hu : ∀ j, 0 ≤ u j) (hs : 0 < ∑ j, u j) :
    nrm u ∈ simplex J := by
  refine ⟨fun j => div_nonneg (hu j) hs.le, ?_⟩
  simp only [nrm]
  rw [← Finset.sum_div, div_self hs.ne']

lemma srOf_nrm {μ : J → ℝ} {S : J → J → ℝ} {u : J → ℝ} (hs : 0 < ∑ j, u j) :
    srOf μ S (nrm u) = srOf μ S u := by
  have h : nrm u = fun j => (∑ l, u l)⁻¹ * u j := by
    funext j
    simp [nrm, div_eq_inv_mul]
  rw [h, srOf_smul (inv_pos.mpr hs)]

/-- The long-only tangency portfolio: the arg max of Eqs. (3) and (10). -/
def IsTangency (μ : J → ℝ) (S : J → J → ℝ) (w : J → ℝ) : Prop :=
  w ∈ simplex J ∧ ∀ w' ∈ simplex J, srOf μ S w' ≤ srOf μ S w

/-- A KKT point, after normalization, is a long-only tangency portfolio. -/
theorem isTangency_nrm_of_kkt {μ : J → ℝ} {S : J → J → ℝ} (hS : IsSymm S) (hP : IsPSD S)
    {u δ : J → ℝ} (hu : ∀ j, 0 ≤ u j) (hs : 0 < ∑ j, u j) (hδ : ∀ j, 0 ≤ δ j)
    (hSu : ∀ j, mulV S u j = μ j + δ j) (hcomp : dot u δ = 0) : IsTangency μ S (nrm u) := by
  refine ⟨nrm_mem_simplex hu hs, fun w' hw' => ?_⟩
  rw [srOf_nrm hs]
  exact srOf_le_of_kkt hS hP hSu hcomp
    (Finset.sum_nonneg fun j _ => mul_nonneg (hw'.1 j) (hδ j))

lemma ne_zero_of_mem_simplex [Nonempty J] {w : J → ℝ} (hw : w ∈ simplex J) : w ≠ 0 := by
  intro h
  have := hw.2
  simp [h] at this

/-- When `Σ` is positive definite and the maximal Sharpe is positive, the long-only tangency
portfolio is unique (used in the proof of Corollary 1 in Appendix A.5). -/
theorem tangency_unique [Nonempty J] {μ : J → ℝ} {S : J → J → ℝ} (hS : IsSymm S) (hP : IsPD S)
    {w w' : J → ℝ} (h : IsTangency μ S w) (h' : IsTangency μ S w') (hpos : 0 < srOf μ S w) :
    w = w' := by
  have hPS := hP.isPSD
  have hs_eq : srOf μ S w' = srOf μ S w := le_antisymm (h.2 w' h'.1) (h'.2 w h.1)
  set s := srOf μ S w with hs
  have hA : 0 < bil S w w := hP w (ne_zero_of_mem_simplex h.1)
  have hA' : 0 < bil S w' w' := hP w' (ne_zero_of_mem_simplex h'.1)
  set a := dot w μ with ha_def
  set a' := dot w' μ with ha'_def
  -- the numerator is positive
  have ha : 0 < a := by
    by_contra hneg
    have : srOf μ S w ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg (not_lt.mp hneg) (Real.sqrt_nonneg _)
    linarith
  have ha' : 0 < a' := by
    by_contra hneg
    have : srOf μ S w' ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg (not_lt.mp hneg) (Real.sqrt_nonneg _)
    linarith
  -- s² · A = a²
  have hsA : s ^ 2 * bil S w w = a ^ 2 := sq_srOf_mul hA
  have hsA' : s ^ 2 * bil S w' w' = a' ^ 2 := by
    rw [← hs_eq]
    exact sq_srOf_mul hA'
  -- the combination v = a'·w + a·w'
  set v : J → ℝ := fun j => a' * w j + a * w' j with hv
  have hvnn : ∀ j, 0 ≤ v j := fun j =>
    add_nonneg (mul_nonneg ha'.le (h.1.1 j)) (mul_nonneg ha.le (h'.1.1 j))
  have hvsum : ∑ j, v j = a' + a := by
    simp only [hv, Finset.sum_add_distrib, ← Finset.mul_sum, h.1.2, h'.1.2, mul_one]
  have hvpos : 0 < ∑ j, v j := by rw [hvsum]; linarith
  have hvle : srOf μ S v ≤ s := by
    have := h.2 (nrm v) (nrm_mem_simplex hvnn hvpos)
    rwa [srOf_nrm hvpos] at this
  have hvdot : dot v μ = 2 * a * a' := by
    have : dot v μ = a' * dot w μ + a * dot w' μ := by
      simp only [hv]
      rw [dot_add_left, dot_smul_left, dot_smul_left]
    rw [this]
    ring
  set X := bil S w w' with hX
  have hvv : bil S v v = a' ^ 2 * bil S w w + 2 * a * a' * X + a ^ 2 * bil S w' w' := by
    rw [hv, bil_lin_comb hS a' a w w']
    ring
  have hvne : v ≠ 0 := by
    intro h0
    rw [h0] at hvpos
    simp at hvpos
  have hQ : 0 < bil S v v := hP v hvne
  have hv0 : 0 ≤ srOf μ S v := by
    simp only [srOf]
    rw [hvdot]
    exact div_nonneg (by positivity) (Real.sqrt_nonneg _)
  have hsq : srOf μ S v ^ 2 ≤ s ^ 2 := pow_le_pow_left₀ hv0 hvle 2
  rw [srOf_sq hQ.le, srSq, hvdot, div_le_iff₀ hQ] at hsq
  -- hence a·a' ≤ s²·X
  have hkey : a * a' ≤ s ^ 2 * X := by
    have h1 : s ^ 2 * bil S v v = 2 * a ^ 2 * a' ^ 2 + 2 * a * a' * (s ^ 2 * X) := by
      rw [hvv]
      linear_combination a' ^ 2 * hsA + a ^ 2 * hsA'
    have h2 : 0 < 2 * a * a' := by positivity
    nlinarith
  -- the difference d = a'·w − a·w'
  set d : J → ℝ := fun j => a' * w j + (-a) * w' j with hd
  have hdd : bil S d d = a' ^ 2 * bil S w w - 2 * a * a' * X + a ^ 2 * bil S w' w' := by
    rw [hd, bil_lin_comb hS a' (-a) w w']
    ring
  have hspos : 0 < s ^ 2 := by positivity
  have hdle : s ^ 2 * bil S d d ≤ 0 := by
    have h1 : s ^ 2 * bil S d d = 2 * a ^ 2 * a' ^ 2 - 2 * a * a' * (s ^ 2 * X) := by
      rw [hdd]
      linear_combination a' ^ 2 * hsA + a ^ 2 * hsA'
    have h2 : 0 < 2 * a * a' := by positivity
    nlinarith
  have hd0 : d = 0 := by
    by_contra hne
    have := hP d hne
    nlinarith
  have hpt : ∀ j, a' * w j = a * w' j := by
    intro j
    have := congrFun hd0 j
    simp only [hd, Pi.zero_apply] at this
    linarith
  have haa : a' = a := by
    have h1 : ∑ j, a' * w j = ∑ j, a * w' j := Finset.sum_congr rfl fun j _ => hpt j
    rw [← Finset.mul_sum, ← Finset.mul_sum, h.1.2, h'.1.2] at h1
    linarith
  funext j
  have := hpt j
  rw [haa] at this
  exact mul_left_cancel₀ ha.ne' this

/-- The equal-weight portfolio lies in `Δ`. -/
lemma wEQ_mem_simplex [Nonempty J] : wEQ J ∈ simplex J := by
  refine ⟨fun j => ?_, ?_⟩
  · simp only [wEQ]; positivity
  · have hp := card_pos_real (ι := J)
    simp only [wEQ, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp

/-- `Δ` is compact (closed, and contained in `[0, 1]^p`). -/
lemma isCompact_simplex : IsCompact (simplex J) := by
  have hcl : IsClosed (simplex J) := by
    have h1 : IsClosed (⋂ j, {w : J → ℝ | 0 ≤ w j}) :=
      isClosed_iInter fun j => isClosed_le continuous_const (continuous_apply j)
    have h2 : IsClosed {w : J → ℝ | ∑ j, w j = 1} := isClosed_eq (by fun_prop) continuous_const
    have e : simplex J = (⋂ j, {w : J → ℝ | 0 ≤ w j}) ∩ {w : J → ℝ | ∑ j, w j = 1} := by
      ext w
      simp [simplex]
    rw [e]
    exact h1.inter h2
  refine (isCompact_Icc (a := (0 : J → ℝ)) (b := 1)).of_isClosed_subset hcl fun w hw => ?_
  exact ⟨fun j => hw.1 j, fun j =>
    (Finset.single_le_sum (fun i _ => hw.1 i) (Finset.mem_univ j)).trans hw.2.le⟩

/-- When `Σ` is positive definite, a long-only tangency portfolio exists for every `μ` (a
continuous function attains its maximum on the compact set `Δ`). So the hypothesis "for each
`ω` take the tangency portfolio under `(μ̃(ω), Σ)`" in Proposition 4 (i) can always be met
pointwise; that `w*` is measurable in the data is a separate hypothesis of
`MultiNormalModel.posterior_sharpe_max_rule`. -/
theorem exists_isTangency [Nonempty J] (μ : J → ℝ) {S : J → J → ℝ} (hP : IsPD S) :
    ∃ w, IsTangency μ S w := by
  have hd : Continuous (fun w : J → ℝ => dot w μ) := by simp only [dot]; fun_prop
  have hb : Continuous (fun w : J → ℝ => Real.sqrt (bil S w w)) := by simp only [bil]; fun_prop
  have hcont : ContinuousOn (srOf μ S) (simplex J) := by
    have hfun : srOf μ S = fun w => dot w μ / Real.sqrt (bil S w w) := rfl
    rw [hfun]
    exact hd.continuousOn.div hb.continuousOn fun w hw =>
      (Real.sqrt_pos.2 (hP w (ne_zero_of_mem_simplex hw))).ne'
  obtain ⟨w, hw, hmax⟩ := isCompact_simplex.exists_isMaxOn ⟨wEQ J, wEQ_mem_simplex⟩ hcont
  exact ⟨w, hw, fun w' hw' => hmax hw'⟩

end General

/-! ## The constant-correlation covariance and the single-factor covariance -/

section Covariances

variable {J : Type*} [Fintype J]

/-- The single-factor covariance `Σ = σ_f²·ℓℓᵀ + diag(d)`. -/
def sfcov (σf2 : ℝ) (ℓ d : J → ℝ) : J → J → ℝ :=
  fun j l => σf2 * ℓ j * ℓ l + if j = l then d j else 0

/-- The covariance with equal variances and a constant correlation, `Σ = σ²[(1−ρ)I + ρ·11ᵀ]`. -/
def ccov (σ2 ρ : ℝ) : J → J → ℝ :=
  fun j l => σ2 * ((1 - ρ) * (if j = l then 1 else 0) + ρ)

omit [Fintype J] in
/-- Constant correlation is a special case of the single-factor covariance: `ℓ = 1`,
`σ_f² = σ²ρ`, `d_j = σ²(1−ρ)`. -/
lemma ccov_eq_sfcov (σ2 ρ : ℝ) :
    (ccov σ2 ρ : J → J → ℝ) = sfcov (σ2 * ρ) (fun _ => 1) (fun _ => σ2 * (1 - ρ)) := by
  funext j l
  simp only [ccov, sfcov]
  split_ifs <;> ring

omit [Fintype J] in
lemma sfcov_symm (σf2 : ℝ) (ℓ d : J → ℝ) : IsSymm (sfcov σf2 ℓ d) := by
  intro j l
  simp only [sfcov]
  by_cases h : j = l
  · subst h; ring
  · have h' : ¬ l = j := fun e => h e.symm
    simp only [h, h', ite_false]
    ring

lemma mulV_sfcov (σf2 : ℝ) (ℓ d x : J → ℝ) (j : J) :
    mulV (sfcov σf2 ℓ d) x j = σf2 * ℓ j * dot ℓ x + d j * x j := by
  simp only [mulV, sfcov, dot, add_mul, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun l _ => ?_
    ring
  · simp [Finset.sum_ite_eq]

lemma bil_sfcov (σf2 : ℝ) (ℓ d x y : J → ℝ) :
    bil (sfcov σf2 ℓ d) x y = σf2 * dot ℓ x * dot ℓ y + ∑ j, d j * x j * y j := by
  rw [bil_eq_dot_mulV]
  simp only [dot, mulV_sfcov, mul_add, Finset.sum_add_distrib]
  congr 1
  · simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    ring
  · refine Finset.sum_congr rfl fun j _ => ?_
    ring

lemma sfcov_psd {σf2 : ℝ} {ℓ d : J → ℝ} (hσ : 0 ≤ σf2) (hd : ∀ j, 0 ≤ d j) :
    IsPSD (sfcov σf2 ℓ d) := by
  intro x
  rw [bil_sfcov]
  have h1 : 0 ≤ σf2 * dot ℓ x * dot ℓ x := by
    rw [mul_assoc]
    exact mul_nonneg hσ (mul_self_nonneg _)
  have h2 : 0 ≤ ∑ j, d j * x j * x j := Finset.sum_nonneg fun j _ => by
    rw [mul_assoc]
    exact mul_nonneg (hd j) (mul_self_nonneg _)
  linarith

lemma sfcov_pd {σf2 : ℝ} {ℓ d : J → ℝ} (hσ : 0 ≤ σf2) (hd : ∀ j, 0 < d j) :
    IsPD (sfcov σf2 ℓ d) := by
  intro x hx
  rw [bil_sfcov]
  have h1 : 0 ≤ σf2 * dot ℓ x * dot ℓ x := by
    rw [mul_assoc]
    exact mul_nonneg hσ (mul_self_nonneg _)
  have h2 : 0 < ∑ j, d j * x j * x j := by
    obtain ⟨j0, hj0⟩ : ∃ j, x j ≠ 0 := by
      by_contra hall
      simp only [not_exists, not_not] at hall
      exact hx (funext hall)
    refine Finset.sum_pos' (fun j _ => ?_) ⟨j0, Finset.mem_univ _, ?_⟩
    · rw [mul_assoc]
      exact mul_nonneg (hd j).le (mul_self_nonneg _)
    · rw [mul_assoc]
      exact mul_pos (hd j0) (mul_self_pos.mpr hj0)
  linarith

omit [Fintype J] in
lemma ccov_symm (σ2 ρ : ℝ) : IsSymm (ccov σ2 ρ : J → J → ℝ) := by
  rw [ccov_eq_sfcov]
  exact sfcov_symm _ _ _

lemma ccov_psd {σ2 ρ : ℝ} (hσ : 0 ≤ σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    IsPSD (ccov σ2 ρ : J → J → ℝ) := by
  rw [ccov_eq_sfcov]
  exact sfcov_psd (mul_nonneg hσ hρ0) fun _ => mul_nonneg hσ (by linarith)

lemma ccov_pd {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) :
    IsPD (ccov σ2 ρ : J → J → ℝ) := by
  rw [ccov_eq_sfcov]
  exact sfcov_pd (mul_nonneg hσ.le hρ0) fun _ => mul_pos hσ (by linarith)

/-- `(Σx)_j = σ²[(1−ρ)x_j + ρ·Σ_l x_l]`. -/
lemma mulV_ccov (σ2 ρ : ℝ) (x : J → ℝ) (j : J) :
    mulV (ccov σ2 ρ) x j = σ2 * ((1 - ρ) * x j + ρ * ∑ l, x l) := by
  rw [ccov_eq_sfcov, mulV_sfcov]
  simp only [dot, one_mul]
  ring

/-- `xᵀΣy = σ²[(1−ρ)·xᵀy + ρ·(Σx)(Σy)]`. -/
lemma bil_ccov (σ2 ρ : ℝ) (x y : J → ℝ) :
    bil (ccov σ2 ρ) x y = σ2 * ((1 - ρ) * dot x y + ρ * (∑ j, x j) * ∑ j, y j) := by
  rw [bil_eq_dot_mulV]
  have h : ∀ j, x j * mulV (ccov σ2 ρ) y j
      = σ2 * (1 - ρ) * (x j * y j) + σ2 * ρ * (∑ l, y l) * x j := by
    intro j
    rw [mulV_ccov]
    ring
  simp only [dot, h, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

end Covariances

end JudgeFolio
