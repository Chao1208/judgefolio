/-
JudgeFolio formalization: Lemma 1 (Sharpe and the error rate of the weighted majority vote;
Appendix A.1, Eq. (A.1))
Paper: JudgeFolio, Appendix A.1.

Notation
* On one item: `s c` is the weighted share of valid votes received by label `c`, `y` is the
  gold label, `χ_i = s y`, and `itemRet s y = χ_i − 1/K_i` is the per-item return of the
  portfolio `R_i(w)` of Eq. (1) (see `portRet_eq_itemRet`).
* `errProb s y`: the error probability `ε_i` of the weighted majority vote on this item; ties
  are broken uniformly at random among the labels with the highest share.
* On a dataset: `R i` and `ε i` are the return and the error probability of each item, and
  `mean ε` is the error rate `ε`.
* The section "The full statement of Lemma 1" at the end of the file: `dataRet` and `dataErr`
  are the `R_i(w)` of Eq. (1) and the error probability of the weighted majority vote;
  `lemma1_i_full`, `lemma1_ii_full`, `lemma1_ii_binary_full`, `lemma1_iii_eq_full`,
  `lemma1_iii_full` are the full statements of the paper.
  Hypothesis: on every item the weights of the valid votes have a positive sum (otherwise the
  denominator of Eq. (1) is 0). The current version of the paper writes this condition in the
  lemma; earlier versions omit it.
-/
import JudgeFolio.Basic

open Finset

open Classical

noncomputable section

namespace JudgeFolio

/-! ## One item: the weighted majority vote -/

section Item

variable {L : Type*} [Fintype L]

/-- A share vector: nonnegative with sum 1. -/
def IsShare (s : L → ℝ) : Prop := (∀ c, 0 ≤ s c) ∧ ∑ c, s c = 1

/-- The set of labels with the highest share. -/
def topSet (s : L → ℝ) : Finset L := univ.filter fun c => ∀ c', s c' ≤ s c

/-- The error probability `ε_i` of the weighted majority vote: `1 − 1/|top|` when the gold
label is in the top set (ties broken uniformly at random), and 1 otherwise. -/
def errProb (s : L → ℝ) (y : L) : ℝ :=
  if y ∈ topSet s then 1 - 1 / ((topSet s).card : ℝ) else 1

/-- The portfolio return on one item, `R_i = χ_i − 1/K_i`. -/
def itemRet (s : L → ℝ) (y : L) : ℝ := s y - 1 / (Fintype.card L : ℝ)

/-- `ε_i ≥ 0`. -/
private lemma errProb_nonneg (s : L → ℝ) (y : L) : 0 ≤ errProb s y := by
  unfold errProb
  split_ifs with hy
  · have h1 : (1 : ℝ) ≤ ((topSet s).card : ℝ) := by
      exact_mod_cast Finset.card_pos.mpr ⟨y, hy⟩
    have h2 : 1 / ((topSet s).card : ℝ) ≤ 1 := by
      rw [div_le_one (by linarith)]; exact h1
    linarith
  · exact zero_le_one

/-- `ε_i ≤ 1`. -/
private lemma errProb_le_one (s : L → ℝ) (y : L) : errProb s y ≤ 1 := by
  unfold errProb
  split_ifs with hy
  · have h1 : (0 : ℝ) ≤ 1 / ((topSet s).card : ℝ) := by positivity
    linarith
  · exact le_refl _

/-- The lower bound of Lemma 1 (i): `𝟙[R_i < 0] ≤ ε_i`. -/
theorem lemma1_i_lower {s : L → ℝ} (hs : IsShare s) (y : L) :
    (if itemRet s y < 0 then (1 : ℝ) else 0) ≤ errProb s y := by
  split_ifs with h
  · -- If `χ_i < 1/K_i` the gold label cannot be a top label: else every share is ≤ `χ_i`, sum < 1.
    have hy : y ∉ topSet s := by
      intro hy
      have hy' : ∀ c', s c' ≤ s y := by simpa [topSet] using hy
      have hK : (0 : ℝ) < (Fintype.card L : ℝ) := by
        have : Nonempty L := ⟨y⟩
        exact_mod_cast Fintype.card_pos
      have hsum : (∑ c, s c) ≤ ∑ _c : L, s y := Finset.sum_le_sum fun c _ => hy' c
      rw [hs.2] at hsum
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at hsum
      unfold itemRet at h
      have h1 : 1 / (Fintype.card L : ℝ) ≤ s y := by
        rw [div_le_iff₀ hK]; linarith
      linarith
    rw [errProb, ite_eq_right hy]
  · exact errProb_nonneg s y

/-- The upper bound of Lemma 1 (i): `ε_i ≤ 𝟙[R_i ≤ 1/2 − 1/K_i]`. -/
theorem lemma1_i_upper {s : L → ℝ} (hs : IsShare s) (y : L) :
    errProb s y ≤ if itemRet s y ≤ 1 / 2 - 1 / (Fintype.card L : ℝ) then (1 : ℝ) else 0 := by
  split_ifs with h
  · exact errProb_le_one s y
  · -- If `χ_i > 1/2` every other label has share below `1/2`; the top set is the gold label alone.
    have hy : 1 / 2 < s y := by
      unfold itemRet at h
      linarith [not_le.mp h]
    have hother : ∀ c, c ≠ y → s c < 1 / 2 := by
      intro c hc
      have h1 : s y + s c ≤ ∑ c, s c := by
        have h2 := Finset.sum_le_sum_of_subset_of_nonneg (f := s)
          (Finset.subset_univ ({y, c} : Finset L)) (fun i _ _ => hs.1 i)
        rwa [Finset.sum_pair hc.symm] at h2
      rw [hs.2] at h1
      linarith
    have htop : topSet s = {y} := by
      ext c
      simp only [topSet, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
      constructor
      · intro hc
        by_contra hne
        have h1 := hc y
        have h2 := hother c hne
        linarith
      · intro hcy c'
        rw [hcy]
        by_cases hc' : c' = y
        · rw [hc']
        · have h1 := hother c' hc'
          linarith
    have hyin : y ∈ topSet s := by rw [htop]; exact Finset.mem_singleton_self y
    rw [errProb, ite_eq_left hyin, htop, Finset.card_singleton]
    norm_num

/-- In the binary case `ε_i = 𝟙[R_i < 0] + ½·𝟙[R_i = 0]` (the first step of the proof of
Lemma 1 (iii)). -/
theorem errProb_binary {s : L → ℝ} (hs : IsShare s) (hK : Fintype.card L = 2) (y : L) :
    errProb s y
      = (if itemRet s y < 0 then (1 : ℝ) else 0) + (if itemRet s y = 0 then 1 / 2 else 0) := by
  -- Take the other label `y'`; `univ = {y, y'}`.
  obtain ⟨y', hne, huniv⟩ : ∃ y', y' ≠ y ∧ (univ : Finset L) = {y, y'} := by
    rw [← Finset.card_univ] at hK
    obtain ⟨a, b, hab, hu⟩ := Finset.card_eq_two.mp hK
    have hy : y ∈ ({a, b} : Finset L) := hu ▸ Finset.mem_univ y
    rcases Finset.mem_insert.mp hy with h | h
    · exact ⟨b, by rw [h]; exact hab.symm, by rw [h]; exact hu⟩
    · have h' := Finset.mem_singleton.mp h
      exact ⟨a, by rw [h']; exact hab, by rw [h', Finset.pair_comm]; exact hu⟩
  have hsum : s y + s y' = 1 := by
    have h1 := hs.2
    rwa [huniv, Finset.sum_pair hne.symm] at h1
  have hmem : ∀ c : L, c = y ∨ c = y' := by
    intro c
    have h1 : c ∈ ({y, y'} : Finset L) := huniv ▸ Finset.mem_univ c
    simpa using h1
  have hKr : (Fintype.card L : ℝ) = 2 := by rw [hK]; norm_num
  unfold itemRet
  rw [hKr]
  rcases lt_trichotomy (s y) (1 / 2) with hlt | heq | hgt
  · -- `χ_i < 1/2`: the other label has the higher share; the vote is wrong.
    have hy : y ∉ topSet s := by
      intro hy
      have hy' : ∀ c', s c' ≤ s y := by simpa [topSet] using hy
      have h1 := hy' y'
      linarith
    have h1 : s y - 1 / 2 < 0 := by linarith
    rw [errProb, ite_eq_right hy, ite_eq_left h1, ite_eq_right h1.ne]
    norm_num
  · -- `χ_i = 1/2`: the two labels tie; the error probability is 1/2.
    have hy' : s y' = 1 / 2 := by linarith
    have htop : topSet s = {y, y'} := by
      ext c
      simp only [topSet, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
        Finset.mem_singleton]
      constructor
      · intro _; exact hmem c
      · intro hc c'
        rcases hc with h | h <;> rcases hmem c' with h' | h' <;> rw [h, h'] <;> linarith
    have hyin : y ∈ topSet s := by rw [htop]; exact Finset.mem_insert_self y _
    have hcard : (topSet s).card = 2 := by rw [htop, Finset.card_pair hne.symm]
    have h1 : ¬ (s y - 1 / 2 < 0) := by linarith
    have h2 : s y - 1 / 2 = 0 := by linarith
    rw [errProb, ite_eq_left hyin, hcard, ite_eq_right h1, ite_eq_left h2]
    norm_num
  · -- `χ_i > 1/2`: the gold label is the unique top label; the vote is right.
    have htop : topSet s = {y} := by
      ext c
      simp only [topSet, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
      constructor
      · intro hc
        rcases hmem c with h | h
        · exact h
        · have h1 := hc y
          rw [h] at h1
          linarith
      · intro h c'
        rw [h]
        rcases hmem c' with h' | h'
        · rw [h']
        · rw [h']; linarith
    have hyin : y ∈ topSet s := by rw [htop]; exact Finset.mem_singleton_self y
    have h1 : ¬ (s y - 1 / 2 < 0) := by linarith
    have h2 : ¬ (s y - 1 / 2 = 0) := by intro h; linarith
    rw [errProb, ite_eq_left hyin, htop, Finset.card_singleton, ite_eq_right h1, ite_eq_right h2]
    norm_num

end Item

/-! ## Shares and Eq. (1) -/

section Votes

variable {L : Type*} [Fintype L] {J : Type*} [Fintype J]

/-- The weighted share of valid votes of label `c`:
`Σ_j w_j M_j 𝟙[V_j = c] / Σ_j w_j M_j`. -/
def share (w M : J → ℝ) (V : J → L) (c : L) : ℝ :=
  (∑ j, w j * M j * (if V j = c then (1 : ℝ) else 0)) / ∑ j, w j * M j

/-- Eq. (1): the excess return of judge `j` on this item,
`r_ij = M_ij (𝟙[V_ij = y_i] − 1/K_i)`. -/
def judgeRet (M : J → ℝ) (V : J → L) (y : L) (j : J) : ℝ :=
  M j * ((if V j = y then (1 : ℝ) else 0) - 1 / (Fintype.card L : ℝ))

/-- Eq. (1): the per-item return of the portfolio,
`R_i(w) = Σ_j w_j r_ij / Σ_j w_j M_ij`. -/
def portRet (w M : J → ℝ) (V : J → L) (y : L) : ℝ :=
  (∑ j, w j * judgeRet M V y j) / ∑ j, w j * M j

/-- The shares are nonnegative and sum to 1 (when the weights of the valid votes have a
positive sum). -/
theorem share_isShare {w M : J → ℝ} (V : J → L) (hw : ∀ j, 0 ≤ w j) (hM : ∀ j, 0 ≤ M j)
    (hpos : 0 < ∑ j, w j * M j) : IsShare (share w M V) := by
  constructor
  · intro c
    unfold share
    refine div_nonneg (Finset.sum_nonneg fun j _ => ?_) hpos.le
    have h1 := mul_nonneg (hw j) (hM j)
    split_ifs
    · rw [mul_one]; exact h1
    · rw [mul_zero]
  · unfold share
    rw [← Finset.sum_div, Finset.sum_comm]
    have h1 : ∀ j, ∑ c, w j * M j * (if V j = c then (1 : ℝ) else 0) = w j * M j := by
      intro j
      rw [← Finset.mul_sum, Finset.sum_ite_eq]
      simp
    simp only [h1]
    exact div_self hpos.ne'

/-- The `R_i(w)` of Eq. (1) equals the share of the gold label minus `1/K_i`. -/
theorem portRet_eq_itemRet {w M : J → ℝ} (V : J → L) (y : L) (hpos : 0 < ∑ j, w j * M j) :
    portRet w M V y = itemRet (share w M V) y := by
  unfold portRet itemRet share judgeRet
  have hD := hpos.ne'
  have h1 : ∑ j, w j * (M j * ((if V j = y then (1 : ℝ) else 0) - 1 / (Fintype.card L : ℝ)))
      = ∑ j, w j * M j * (if V j = y then (1 : ℝ) else 0)
        - (∑ j, w j * M j) * (1 / (Fintype.card L : ℝ)) := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [h1, sub_div, mul_div_cancel_left₀ _ hD]

end Votes

/-! ## Dataset: Lemma 1 (ii) and (iii) -/

section Dataset

variable {I : Type*} [Fintype I] [Nonempty I]

/-- The fraction of items that satisfy `P`. -/
def frac (P : I → Prop) : ℝ := mean fun i => if P i then (1 : ℝ) else 0

omit [Nonempty I] in
/-- Monotonicity of the mean: a pointwise bound gives a bound on the means. -/
private lemma mean_le_mean {x y : I → ℝ} (h : ∀ i, x i ≤ y i) : mean x ≤ mean y := by
  unfold mean
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg _)

/-- Eq. (A.1): the one-sided Chebyshev (Cantelli) inequality, which holds exactly for the
empirical distribution. -/
theorem cantelli_empirical (x : I → ℝ) {h : ℝ} (hh : h < mean x) :
    frac (fun i => x i ≤ h) ≤ var x / (var x + (mean x - h) ^ 2) := by
  have hv : 0 ≤ var x := var_nonneg x
  have hvdef : mean (fun j => (x j - mean x) ^ 2) = var x := rfl
  generalize var x = v at hv hvdef ⊢
  generalize ht : mean x - h = t
  have htpos : 0 < t := by rw [← ht]; linarith
  have hD : 0 < t ^ 2 + v := by positivity
  have hD' : v + t ^ 2 ≠ 0 := by rw [add_comm]; exact hD.ne'
  -- Pointwise: `𝟙[x_i ≤ h] ≤ ((x̄ − x_i)·t + v)² / (t² + v)²`, expanded in powers of `x_i − x̄`.
  have hmean : mean (fun i => ((t ^ 2 * (x i - mean x) ^ 2 - (2 * t * v) * (x i - mean x))
      + v ^ 2) * (1 / (t ^ 2 + v) ^ 2)) = v / (v + t ^ 2) := by
    rw [mean_mul_const, mean_add, mean_sub, mean_const_mul, mean_const_mul, mean_const,
      mean_sub_mean, hvdef]
    field_simp
    ring
  rw [← hmean]
  unfold frac
  refine mean_le_mean fun i => ?_
  have e : (t ^ 2 * (x i - mean x) ^ 2 - (2 * t * v) * (x i - mean x)) + v ^ 2
      = ((mean x - x i) * t + v) ^ 2 := by ring
  rw [e, mul_one_div]
  split_ifs with hi
  · rw [one_le_div (by positivity)]
    have h1 : t ≤ mean x - x i := by rw [← ht]; linarith
    have h2 : t ^ 2 + v ≤ (mean x - x i) * t + v := by nlinarith
    exact pow_le_pow_left₀ hD.le h2 2
  · positivity

/-- Lemma 1 (ii): `c i = 1/2 − 1/K_i`, and `h` is any upper bound of them (taking `max_i`
gives the `h` of the paper). If `μ_R > h`, then `ε ≤ σ_R² / [σ_R² + (μ_R − h)²]`. -/
theorem lemma1_ii (R ε c : I → ℝ) (hub : ∀ i, ε i ≤ if R i ≤ c i then (1 : ℝ) else 0)
    {h : ℝ} (hc : ∀ i, c i ≤ h) (hh : h < mean R) :
    mean ε ≤ sd R ^ 2 / (sd R ^ 2 + (mean R - h) ^ 2) := by
  rw [sd_sq]
  refine le_trans ?_ (cantelli_empirical R hh)
  unfold frac
  refine mean_le_mean fun i => le_trans (hub i) ?_
  by_cases h1 : R i ≤ c i
  · have h2 : R i ≤ h := le_trans h1 (hc i)
    rw [ite_eq_left h1, ite_eq_left h2]
  · rw [ite_eq_right h1]
    split_ifs
    · exact zero_le_one
    · exact le_refl _

/-- The binary case of Lemma 1 (ii): if `μ_R > 0`, then `ε ≤ 1/(1 + SR²)`.
When `σ_R = 0`, the definition `sharpe` evaluates to 0 by the convention `x / 0 = 0`, the right
side is 1, and this statement is trivial; the `ε = 0` that the paper needs in that case is given
by the general case `lemma1_ii` (whose right side is 0). -/
theorem lemma1_ii_binary (R ε : I → ℝ) (hub : ∀ i, ε i ≤ if R i ≤ 0 then (1 : ℝ) else 0)
    (hpos : 0 < mean R) : mean ε ≤ 1 / (1 + sharpe R ^ 2) := by
  have h := lemma1_ii R ε (fun _ => 0) hub (h := 0) (fun _ => le_refl _) hpos
  rw [sub_zero] at h
  rcases (sd_nonneg R).eq_or_lt with h0 | h0
  · -- `σ_R = 0`: the left side is at most 0 and the right side is positive.
    rw [← h0] at h
    have h1 : (0 : ℝ) ^ 2 / (0 ^ 2 + mean R ^ 2) = 0 := by norm_num
    rw [h1] at h
    have h2 : 0 < 1 / (1 + sharpe R ^ 2) := by positivity
    linarith
  · have hne : sd R ≠ 0 := h0.ne'
    have e : sd R ^ 2 / (sd R ^ 2 + mean R ^ 2) = 1 / (1 + sharpe R ^ 2) := by
      unfold sharpe
      field_simp
    rw [← e]
    exact h

/-- `G(x) = Pr(Z < x) + ½·Pr(Z = x)`. -/
def Gfun (Z : I → ℝ) (x : ℝ) : ℝ :=
  frac (fun i => Z i < x) + 1 / 2 * frac (fun i => Z i = x)

omit [Nonempty I] in
/-- `G` is nondecreasing. -/
theorem Gfun_mono (Z : I → ℝ) : Monotone (Gfun Z) := by
  intro x1 x2 hx
  rcases hx.eq_or_lt with heq | hlt
  · rw [heq]
  · show Gfun Z x1 ≤ Gfun Z x2
    unfold Gfun frac
    rw [← mean_const_mul, ← mean_const_mul, ← mean_add, ← mean_add]
    refine mean_le_mean fun i => ?_
    split_ifs <;> linarith

omit [Nonempty I] in
/-- The equality of Lemma 1 (iii): in the binary case
`ε = Pr(Z < −SR) + ½·Pr(Z = −SR)`, where `Z = zs(R)` is the standardized return. -/
theorem lemma1_iii_eq (R ε : I → ℝ)
    (hε : ∀ i, ε i = (if R i < 0 then (1 : ℝ) else 0) + (if R i = 0 then 1 / 2 else 0))
    (hsd : 0 < sd R) : mean ε = Gfun (zs R) (-sharpe R) := by
  unfold Gfun frac
  rw [← mean_const_mul, ← mean_add]
  congr 1
  funext i
  rw [hε i]
  have h1 : zs R i < -sharpe R ↔ R i < 0 := by
    unfold zs sharpe
    rw [← neg_div, div_lt_div_iff_of_pos_right hsd]
    constructor <;> intro h <;> linarith
  have h2 : zs R i = -sharpe R ↔ R i = 0 := by
    unfold zs sharpe
    rw [← neg_div, div_left_inj₀ hsd.ne']
    constructor <;> intro h <;> linarith
  simp only [h1, h2]
  split_ifs <;> norm_num

omit [Nonempty I] in
/-- The fraction "less than x" equals the sum of the fractions of the values that are less
than x (`T` is a finite set containing all the values). -/
private lemma frac_lt_eq_sum (Z : I → ℝ) (T : Finset ℝ) (hT : ∀ i, Z i ∈ T) (x : ℝ) :
    frac (fun i => Z i < x) = ∑ v ∈ T.filter (fun v => v < x), frac (fun i => Z i = v) := by
  unfold frac mean
  rw [← Finset.sum_div, Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  beta_reduce
  by_cases hx : Z i < x
  · have hmem : Z i ∈ T.filter (fun v => v < x) := Finset.mem_filter.mpr ⟨hT i, hx⟩
    rw [ite_eq_left hx, Finset.sum_eq_single_of_mem (Z i) hmem (fun b _ hb => ite_eq_right (Ne.symm hb)),
      ite_eq_left rfl]
  · rw [ite_eq_right hx]
    symm
    refine Finset.sum_eq_zero fun v hv => ite_eq_right ?_
    intro h
    exact hx (h ▸ (Finset.mem_filter.mp hv).2)

omit [Nonempty I] in
/-- If two sequences have the same fraction at every value (the same empirical
distribution), then they have the same fraction "less than x". -/
theorem frac_lt_eq_of_pmf_eq {I' : Type*} [Fintype I'] (Z : I → ℝ) (Z' : I' → ℝ)
    (hpmf : ∀ v, frac (fun i => Z i = v) = frac (fun i => Z' i = v)) (x : ℝ) :
    frac (fun i => Z i < x) = frac (fun i => Z' i < x) := by
  let T : Finset ℝ := Finset.image Z univ ∪ Finset.image Z' univ
  have hT : ∀ i, Z i ∈ T := fun i =>
    Finset.mem_union_left _ (Finset.mem_image_of_mem Z (Finset.mem_univ i))
  have hT' : ∀ i, Z' i ∈ T := fun i =>
    Finset.mem_union_right _ (Finset.mem_image_of_mem Z' (Finset.mem_univ i))
  rw [frac_lt_eq_sum Z T hT x, frac_lt_eq_sum Z' T hT' x]
  exact Finset.sum_congr rfl fun v _ => hpmf v

omit [Nonempty I] in
/-- Lemma 1 (iii): in the binary case, if the standardized returns `Z` of two weight vectors
have the same distribution across items, then the one with the higher Sharpe has an error rate
no larger. -/
theorem lemma1_iii {I' : Type*} [Fintype I'] (R ε : I → ℝ) (R' ε' : I' → ℝ)
    (hε : ∀ i, ε i = (if R i < 0 then (1 : ℝ) else 0) + (if R i = 0 then 1 / 2 else 0))
    (hε' : ∀ i, ε' i = (if R' i < 0 then (1 : ℝ) else 0) + (if R' i = 0 then 1 / 2 else 0))
    (hsd : 0 < sd R) (hsd' : 0 < sd R')
    (hdist : ∀ v, frac (fun i => zs R i = v) = frac (fun i => zs R' i = v))
    (hSR : sharpe R ≤ sharpe R') : mean ε' ≤ mean ε := by
  rw [lemma1_iii_eq R ε hε hsd, lemma1_iii_eq R' ε' hε' hsd']
  -- The distributions agree, so `G` is the same; then use the monotonicity of `G`.
  have hG : Gfun (zs R) (-sharpe R) = Gfun (zs R') (-sharpe R) := by
    unfold Gfun
    rw [frac_lt_eq_of_pmf_eq (zs R) (zs R') hdist, hdist]
  rw [hG]
  exact Gfun_mono (zs R') (neg_le_neg hSR)

end Dataset

/-! ## The full statement of Lemma 1: joining the layers "one item", "shares", "dataset"

In the statements above, (ii) and (iii) are stated for arbitrary sequences `R` and `ε`, and the
conclusion of (i) is passed in as a hypothesis. Here the full statements of the paper are written
for the `R_i(w)` of Eq. (1) (`dataRet`) and the error probability of the weighted majority vote
(`dataErr`); the label set `L i` may differ from item to item.
As in the lemma of the paper, on every item the weights of the valid votes are assumed to have a
positive sum (otherwise the denominator of Eq. (1) is 0). The weights and the validity indicators
are only required to be nonnegative: the weights need not sum to 1, and `M` need not take values
in `{0, 1}`. -/

section Full

variable {I : Type*} [Fintype I] [Nonempty I] {J : Type*} [Fintype J]
variable (L : I → Type*) [∀ i, Fintype (L i)]

/-- The `R_i(w)` of Eq. (1) of the paper (invalid votes are allowed, through `M`). -/
def dataRet (w : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i) : I → ℝ :=
  fun i => portRet w (M i) (V i) (y i)

/-- The error probability of the weighted majority vote on item `i`. -/
def dataErr (w : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i) : I → ℝ :=
  fun i => errProb (share w (M i) (V i)) (y i)

omit [Fintype I] [Nonempty I] in
/-- **Lemma 1 (i), full statement**: for the `R_i(w)` of Eq. (1) and the error probability
`ε_i(w)` of the weighted majority vote, `𝟙[R_i < 0] ≤ ε_i ≤ 𝟙[R_i ≤ 1/2 − 1/K_i]`. -/
theorem lemma1_i_full (w : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i)
    (hw : ∀ j, 0 ≤ w j) (hM : ∀ i j, 0 ≤ M i j) (hpos : ∀ i, 0 < ∑ j, w j * M i j) (i : I) :
    (if dataRet L w M V y i < 0 then (1 : ℝ) else 0) ≤ dataErr L w M V y i
      ∧ dataErr L w M V y i
        ≤ (if dataRet L w M V y i ≤ 1 / 2 - 1 / (Fintype.card (L i) : ℝ) then (1 : ℝ) else 0) := by
  unfold dataRet dataErr
  rw [portRet_eq_itemRet (V i) (y i) (hpos i)]
  exact ⟨lemma1_i_lower (share_isShare (V i) hw (hM i) (hpos i)) (y i),
    lemma1_i_upper (share_isShare (V i) hw (hM i) (hpos i)) (y i)⟩

/-- **Lemma 1 (ii), full statement** (general case): if `h ≥ max_i (1/2 − 1/K_i)` and
`μ_R > h`, then `ε(w) ≤ σ_R²/(σ_R² + (μ_R − h)²)`. -/
theorem lemma1_ii_full (w : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i)
    (hw : ∀ j, 0 ≤ w j) (hM : ∀ i j, 0 ≤ M i j) (hpos : ∀ i, 0 < ∑ j, w j * M i j)
    {h : ℝ} (hc : ∀ i, 1 / 2 - 1 / (Fintype.card (L i) : ℝ) ≤ h)
    (hh : h < mean (dataRet L w M V y)) :
    mean (dataErr L w M V y)
      ≤ sd (dataRet L w M V y) ^ 2 / (sd (dataRet L w M V y) ^ 2 + (mean (dataRet L w M V y) - h) ^ 2) :=
  lemma1_ii (dataRet L w M V y) (dataErr L w M V y) (fun i => 1 / 2 - 1 / (Fintype.card (L i) : ℝ))
    (fun i => (lemma1_i_full L w M V y hw hM hpos i).2) hc hh

/-- **Lemma 1 (ii), full statement** (binary case): if `μ_R > 0`, then
`ε(w) ≤ 1/(1 + SR(w)²)`. When `σ_R = 0` this is the trivial `ε ≤ 1`, as for `lemma1_ii_binary`;
in that case `lemma1_ii_full` with `h = 0` gives `ε ≤ 0`. -/
theorem lemma1_ii_binary_full (w : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i)
    (hw : ∀ j, 0 ≤ w j) (hM : ∀ i j, 0 ≤ M i j) (hpos : ∀ i, 0 < ∑ j, w j * M i j)
    (hK : ∀ i, Fintype.card (L i) = 2) (hmu : 0 < mean (dataRet L w M V y)) :
    mean (dataErr L w M V y) ≤ 1 / (1 + sharpe (dataRet L w M V y) ^ 2) := by
  refine lemma1_ii_binary (dataRet L w M V y) (dataErr L w M V y) (fun i => ?_) hmu
  have h := (lemma1_i_full L w M V y hw hM hpos i).2
  have e : (1 : ℝ) / 2 - 1 / (Fintype.card (L i) : ℝ) = 0 := by rw [hK i]; norm_num
  rwa [e] at h

omit [Nonempty I] in
/-- **The equality of Lemma 1 (iii), full statement** (binary case):
`ε(w) = G_w(−SR(w))`. -/
theorem lemma1_iii_eq_full (w : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i)
    (hw : ∀ j, 0 ≤ w j) (hM : ∀ i j, 0 ≤ M i j) (hpos : ∀ i, 0 < ∑ j, w j * M i j)
    (hK : ∀ i, Fintype.card (L i) = 2) (hsd : 0 < sd (dataRet L w M V y)) :
    mean (dataErr L w M V y) = Gfun (zs (dataRet L w M V y)) (-sharpe (dataRet L w M V y)) := by
  refine lemma1_iii_eq (dataRet L w M V y) (dataErr L w M V y) (fun i => ?_) hsd
  unfold dataRet dataErr
  rw [portRet_eq_itemRet (V i) (y i) (hpos i)]
  exact errProb_binary (share_isShare (V i) hw (hM i) (hpos i)) (hK i) (y i)

omit [Nonempty I] in
/-- **The comparison of Lemma 1 (iii), full statement** (binary case): for two weight vectors on
the same dataset whose standardized returns have the same distribution across items, the one
with the higher Sharpe has an error rate no larger. -/
theorem lemma1_iii_full (w w' : J → ℝ) (M : I → J → ℝ) (V : ∀ i, J → L i) (y : ∀ i, L i)
    (hw : ∀ j, 0 ≤ w j) (hw' : ∀ j, 0 ≤ w' j) (hM : ∀ i j, 0 ≤ M i j)
    (hpos : ∀ i, 0 < ∑ j, w j * M i j) (hpos' : ∀ i, 0 < ∑ j, w' j * M i j)
    (hK : ∀ i, Fintype.card (L i) = 2)
    (hsd : 0 < sd (dataRet L w M V y)) (hsd' : 0 < sd (dataRet L w' M V y))
    (hdist : ∀ v, frac (fun i => zs (dataRet L w M V y) i = v)
      = frac (fun i => zs (dataRet L w' M V y) i = v))
    (hSR : sharpe (dataRet L w M V y) ≤ sharpe (dataRet L w' M V y)) :
    mean (dataErr L w' M V y) ≤ mean (dataErr L w M V y) := by
  refine lemma1_iii (dataRet L w M V y) (dataErr L w M V y) (dataRet L w' M V y) (dataErr L w' M V y)
    (fun i => ?_) (fun i => ?_) hsd hsd' hdist hSR
  · unfold dataRet dataErr
    rw [portRet_eq_itemRet (V i) (y i) (hpos i)]
    exact errProb_binary (share_isShare (V i) hw (hM i) (hpos i)) (hK i) (y i)
  · unfold dataRet dataErr
    rw [portRet_eq_itemRet (V i) (y i) (hpos' i)]
    exact errProb_binary (share_isShare (V i) hw' (hM i) (hpos' i)) (hK i) (y i)

end Full

end JudgeFolio
