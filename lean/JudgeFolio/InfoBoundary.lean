/-
JudgeFolio formalization: the information boundary with no labeled items (Appendix A.5,
Eq. (A.10); §3.7 of the main text)
Paper: JudgeFolio, Appendix A.5.

Construction: the judges are split into two groups A and B (`g j = true` means group A). On
every item all judges of group A vote `VA i` and all judges of group B vote `VB i`; all votes
are valid. The gold label of model 1 is `VA` and the gold label of model 2 is `VB`. The vote
matrix is the same under both models, so a weighting rule that depends only on the votes gives
the same weights `w` under both models; the theorems are therefore stated for a fixed vote
matrix and an arbitrary `w`. `q` is the fraction of items on which the two groups vote the
same, and `σ_q = √(q(1−q))`.

Compared with the statement in the paper: the paper says "there exist two models with identical
vote distributions" and has a probabilistic setting (`V^A`, `V^B` independent and uniform).
Here the two models are the same vote matrix paired with two sets of gold labels, and the
probabilistic layer is not formalized; the existential form is `info_boundary_exists`.
`info_boundary` assumes `W_A, W_B > 0` (the current version of the paper writes this in the
statement; earlier versions have it only in the proof): when one group has weight 0, the
portfolio return of the other group is constant under one of the models, and the definition
`sharpe` evaluates to 0 by the convention `x / 0 = 0`.
The section "Link to the statement in the paper": `portRet_eq_port` links Eq. (1) with its
denominator, as in `Lemma1.lean`, to the `port (ret V y) w` used here, which has no denominator.
-/
import JudgeFolio.Lemma1

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section InfoBoundary

variable {I J L : Type*} [Fintype I] [Nonempty I] [Fintype J] [Fintype L]

/-- The excess return of judge `j` on item `i` when all votes are valid,
`𝟙[V_ij = y_i] − 1/K`. -/
def ret (V : I → J → L) (y : I → L) : I → J → ℝ :=
  fun i j => (if V i j = y i then (1 : ℝ) else 0) - 1 / (Fintype.card L : ℝ)

/-- The vote matrix of the two groups: every judge in group A votes `VA`, every judge in
group B votes `VB`. -/
def twoGroupVotes (g : J → Bool) (VA VB : I → L) : I → J → L :=
  fun i j => if g j then VA i else VB i

/-- The total weight `W_A` of group A. -/
def WA (g : J → Bool) (w : J → ℝ) : ℝ := ∑ j, if g j then w j else 0

/-- The total weight `W_B` of group B. -/
def WB (g : J → Bool) (w : J → ℝ) : ℝ := ∑ j, if g j then 0 else w j

/-- The fraction `q` of items on which the two groups vote the same. -/
def agreeFrac (VA VB : I → L) : ℝ := mean fun i => if VA i = VB i then (1 : ℝ) else 0

/-! ### Auxiliary lemmas -/

omit [Fintype J] [Fintype L] in
/-- The mean of `c + d·a_i` is `c + d·ā` (for any `a`; below it is applied to an indicator
`a_i ∈ {0,1}`). -/
lemma mean_affine_ind (a : I → ℝ) (c d : ℝ) :
    mean (fun i => c + d * a i) = c + d * mean a := by
  rw [mean_add, mean_const, mean_const_mul]

omit [Fintype J] [Fintype L] in
/-- The variance of `c + d·a_i` (`a_i ∈ {0,1}`) is `d²·(ā − ā²)`. -/
lemma var_affine_ind {a : I → ℝ} (ha : ∀ i, a i = 0 ∨ a i = 1) (c d : ℝ) :
    var (fun i => c + d * a i) = d ^ 2 * (mean a - mean a ^ 2) := by
  have h : (fun i => (c + d * a i) ^ 2) = fun i => (c ^ 2 + (2 * c * d) * a i) + d ^ 2 * a i := by
    funext i
    rcases ha i with h | h <;> rw [h] <;> ring
  rw [var_eq, mean_affine_ind, h, mean_add, mean_add, mean_const, mean_const_mul, mean_const_mul]
  ring

omit [Fintype J] [Fintype L] in
/-- The standard deviation of `c + d·a_i` (`a_i ∈ {0,1}`, `d ≥ 0`) is
`d·√(ā(1 − ā))`. -/
lemma sd_affine_ind {a : I → ℝ} (ha : ∀ i, a i = 0 ∨ a i = 1) (c : ℝ) {d : ℝ} (hd : 0 ≤ d) :
    sd (fun i => c + d * a i) = d * Real.sqrt (mean a * (1 - mean a)) := by
  rw [sd, var_affine_ind ha, show mean a - mean a ^ 2 = mean a * (1 - mean a) by ring,
    Real.sqrt_mul (sq_nonneg d), Real.sqrt_sq hd]

omit [Fintype J] [Fintype L] in
/-- The Sharpe of `c + d·a_i` (`a_i ∈ {0,1}`, `d ≥ 0`). -/
lemma sharpe_affine_ind {a : I → ℝ} (ha : ∀ i, a i = 0 ∨ a i = 1) (c : ℝ) {d : ℝ} (hd : 0 ≤ d) :
    sharpe (fun i => c + d * a i) = (c + d * mean a) / (d * Real.sqrt (mean a * (1 - mean a))) := by
  rw [sharpe, mean_affine_ind, sd_affine_ind ha c hd]

omit [Fintype I] [Nonempty I] [Fintype J] [Fintype L] in
/-- The indicator that the two groups vote the same takes only the values 0 and 1. -/
lemma agree_ind (VA VB : I → L) (i : I) :
    (if VA i = VB i then (1 : ℝ) else 0) = 0 ∨ (if VA i = VB i then (1 : ℝ) else 0) = 1 := by
  by_cases h : VA i = VB i <;> simp [h]

omit [Fintype I] [Nonempty I] in
/-- The per-item return of the portfolio under model 1:
`[W_A(1−1/K) − W_B/K] + W_B·𝟙[V^A_i = V^B_i]`. -/
lemma port_model1 (g : J → Bool) (VA VB : I → L) (w : J → ℝ) :
    port (ret (twoGroupVotes g VA VB) VA) w
      = fun i => (WA g w * (1 - 1 / (Fintype.card L : ℝ)) - WB g w / (Fintype.card L : ℝ))
          + WB g w * (if VA i = VB i then (1 : ℝ) else 0) := by
  funext i
  simp only [port, ret, twoGroupVotes, WA, WB, Finset.sum_mul, Finset.sum_div]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hg : g j = true
  · simp only [hg, ite_true]
    ring
  · simp only [hg, Bool.false_eq_true, ite_false, eq_comm (a := VB i) (b := VA i)]
    ring

omit [Fintype I] [Nonempty I] in
/-- The per-item return of the portfolio under model 2:
`[W_B(1−1/K) − W_A/K] + W_A·𝟙[V^A_i = V^B_i]`. -/
lemma port_model2 (g : J → Bool) (VA VB : I → L) (w : J → ℝ) :
    port (ret (twoGroupVotes g VA VB) VB) w
      = fun i => (WB g w * (1 - 1 / (Fintype.card L : ℝ)) - WA g w / (Fintype.card L : ℝ))
          + WA g w * (if VA i = VB i then (1 : ℝ) else 0) := by
  funext i
  simp only [port, ret, twoGroupVotes, WA, WB, Finset.sum_mul, Finset.sum_div]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hg : g j = true
  · simp only [hg, ite_true]
    ring
  · simp only [hg, Bool.false_eq_true, ite_false, ite_true]
    ring

/-! ### Eq. (A.10) -/

/-- The first line of Eq. (A.10): the Sharpe under model 1 (gold label = `VA`).

Compared with the statement in the paper, two hypotheses that are not needed are dropped:
`w ∈ simplex J` (the Sharpe is invariant under rescaling of the weights, and the formula
depends on `w` only through `W_A` and `W_B`) and `0 < q < 1` (when `σ_q = 0` both sides are 0
by the Lean convention `x / 0 = 0`). -/
theorem sr_model1 (g : J → Bool) (VA VB : I → L) {w : J → ℝ} (hWB : 0 < WB g w) :
    sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
      = (WA g w * (1 - 1 / (Fintype.card L : ℝ))
          + WB g w * (agreeFrac VA VB - 1 / (Fintype.card L : ℝ)))
        / (WB g w * Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))) := by
  rw [port_model1, sharpe_affine_ind (agree_ind VA VB) _ hWB.le, agreeFrac]
  congr 1
  ring

/-- The second line of Eq. (A.10): the Sharpe under model 2 (gold label = `VB`).

Compared with the statement in the paper, two hypotheses that are not needed are dropped:
`w ∈ simplex J` and `0 < q < 1` (for the same reasons as in `sr_model1`). -/
theorem sr_model2 (g : J → Bool) (VA VB : I → L) {w : J → ℝ} (hWA : 0 < WA g w) :
    sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
      = (WB g w * (1 - 1 / (Fintype.card L : ℝ))
          + WA g w * (agreeFrac VA VB - 1 / (Fintype.card L : ℝ)))
        / (WA g w * Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))) := by
  rw [port_model2, sharpe_affine_ind (agree_ind VA VB) _ hWA.le, agreeFrac]
  congr 1
  ring

omit [Fintype I] [Nonempty I] [Fintype L] in
/-- When the two groups have the same size, equal weights give `W_A = W_B = 1/2`. -/
theorem WA_wEQ (g : J → Bool) [Nonempty J]
    (hbal : (univ.filter fun j => g j = true).card = (univ.filter fun j => g j = false).card) :
    WA g (wEQ J) = 1 / 2 ∧ WB g (wEQ J) = 1 / 2 := by
  have hp := card_pos_real (ι := J)
  have htot : ((univ.filter fun j => g j = true).card : ℝ)
      + ((univ.filter fun j => g j = false).card : ℝ) = (Fintype.card J : ℝ) := by
    have h := Finset.card_filter_add_card_filter_not (s := (univ : Finset J)) (fun j => g j = true)
    simp only [Bool.not_eq_true, Finset.card_univ] at h
    exact_mod_cast h
  have hA : WA g (wEQ J)
      = ((univ.filter fun j => g j = true).card : ℝ) / (Fintype.card J : ℝ) := by
    simp only [WA, wEQ, Finset.sum_ite, Finset.sum_const, nsmul_eq_mul]
    ring
  have hB : WB g (wEQ J)
      = ((univ.filter fun j => g j = false).card : ℝ) / (Fintype.card J : ℝ) := by
    simp only [WB, wEQ, Finset.sum_ite, Finset.sum_const, nsmul_eq_mul, Bool.not_eq_true]
    ring
  have hbal' : ((univ.filter fun j => g j = true).card : ℝ)
      = ((univ.filter fun j => g j = false).card : ℝ) := by exact_mod_cast hbal
  constructor
  · rw [hA, div_eq_iff hp.ne']
    linarith
  · rw [hB, div_eq_iff hp.ne']
    linarith

/-- The third line of Eq. (A.10): when the two groups have the same size, equal weights have
the same Sharpe under both models, equal to `[(1 − 1/K) + (q − 1/K)] / σ_q`.

Compared with the statement in the paper, the hypothesis `0 < q < 1`, which is not needed, is
dropped (when `σ_q = 0` both sides are 0). -/
theorem sr_eq_both (g : J → Bool) (VA VB : I → L) [Nonempty J]
    (hbal : (univ.filter fun j => g j = true).card = (univ.filter fun j => g j = false).card) :
    sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ J))
        = ((1 - 1 / (Fintype.card L : ℝ)) + (agreeFrac VA VB - 1 / (Fintype.card L : ℝ)))
          / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))
      ∧ sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ J))
        = ((1 - 1 / (Fintype.card L : ℝ)) + (agreeFrac VA VB - 1 / (Fintype.card L : ℝ)))
          / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB)) := by
  obtain ⟨hA, hB⟩ := WA_wEQ g hbal
  have key : ∀ x s : ℝ, ((1 : ℝ) / 2 * (1 - x) + 1 / 2 * (agreeFrac VA VB - x)) / (1 / 2 * s)
      = ((1 - x) + (agreeFrac VA VB - x)) / s := by
    intro x s
    rw [← mul_add, mul_div_mul_left _ _ (by norm_num : (1 : ℝ) / 2 ≠ 0)]
  constructor
  · rw [sr_model1 g VA VB (by rw [hB]; norm_num), hA, hB]
    exact key _ _
  · rw [sr_model2 g VA VB (by rw [hA]; norm_num), hA, hB]
    exact key _ _

/-- The Sharpe difference relative to equal weights under the two models:
`SR_1(w) − SR(w_EQ) = (1−1/K)/σ_q · (W_A/W_B − 1)` and
`SR_2(w) − SR(w_EQ) = (1−1/K)/σ_q · (W_B/W_A − 1)`.

Compared with the statement in the paper, the hypotheses `w ∈ simplex J` and `0 < q < 1`, which
are not needed, are dropped (for the same reasons as in `sr_model1`). -/
theorem sr_diff (g : J → Bool) (VA VB : I → L) [Nonempty J] {w : J → ℝ}
    (hWA : 0 < WA g w) (hWB : 0 < WB g w)
    (hbal : (univ.filter fun j => g j = true).card = (univ.filter fun j => g j = false).card) :
    sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
        - sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ J))
        = (1 - 1 / (Fintype.card L : ℝ)) / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))
          * (WA g w / WB g w - 1)
      ∧ sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
        - sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ J))
        = (1 - 1 / (Fintype.card L : ℝ)) / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))
          * (WB g w / WA g w - 1) := by
  obtain ⟨hE1, hE2⟩ := sr_eq_both g VA VB hbal
  rw [sr_model1 g VA VB hWB, sr_model2 g VA VB hWA, hE1, hE2]
  have hA := hWA.ne'
  have hB := hWB.ne'
  by_cases hs : Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB)) = 0
  · simp [hs]
  · constructor <;> (field_simp; ring)

/-- The information boundary: `K ≥ 2`, the two groups have the same size, `0 < q < 1`,
`W_A, W_B > 0`. Any weight vector is strictly better than equal weights under at most one model;
if it is strictly better than equal weights under one model, it is strictly worse than equal
weights under the other; when `W_A = W_B` its Sharpe equals that of equal weights under both
models.

Compared with the statement in the paper, the hypothesis `w ∈ simplex J`, which is not needed,
is dropped (the conclusion depends on `w` only through `W_A` and `W_B`; whether the weights are
nonnegative or sum to 1 does not matter). -/
theorem info_boundary (g : J → Bool) (VA VB : I → L) [Nonempty J] {w : J → ℝ}
    (hWA : 0 < WA g w) (hWB : 0 < WB g w)
    (hbal : (univ.filter fun j => g j = true).card = (univ.filter fun j => g j = false).card)
    (hK : 2 ≤ Fintype.card L) (hq0 : 0 < agreeFrac VA VB) (hq1 : agreeFrac VA VB < 1) :
    (sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ J))
        < sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
      → sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
        < sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ J)))
    ∧ (sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ J))
        < sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
      → sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
        < sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ J)))
    ∧ (WA g w = WB g w
      → sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
          = sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ J))
        ∧ sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
          = sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ J))) := by
  obtain ⟨h1, h2⟩ := sr_diff g VA VB hWA hWB hbal
  have hs : 0 < Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB)) :=
    Real.sqrt_pos.mpr (mul_pos hq0 (by linarith))
  have hK' : (0 : ℝ) < 1 - 1 / (Fintype.card L : ℝ) := by
    have h2K : (2 : ℝ) ≤ (Fintype.card L : ℝ) := by exact_mod_cast hK
    have : 1 / (Fintype.card L : ℝ) < 1 := by
      rw [div_lt_one (by linarith)]
      linarith
    linarith
  have hc : 0 < (1 - 1 / (Fintype.card L : ℝ))
      / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB)) := div_pos hK' hs
  -- the signs of the two differences are determined by `W_A − W_B` and `W_B − W_A`
  have hAB : 0 < WA g w / WB g w - 1 ↔ WB g w < WA g w := by
    rw [sub_pos, one_lt_div hWB]
  have hBA : 0 < WB g w / WA g w - 1 ↔ WA g w < WB g w := by
    rw [sub_pos, one_lt_div hWA]
  have hAB' : WA g w / WB g w - 1 < 0 ↔ WA g w < WB g w := by
    rw [sub_neg, div_lt_one hWB]
  have hBA' : WB g w / WA g w - 1 < 0 ↔ WB g w < WA g w := by
    rw [sub_neg, div_lt_one hWA]
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · have hpos : 0 < WA g w / WB g w - 1 := by
      have : 0 < (1 - 1 / (Fintype.card L : ℝ))
          / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB)) * (WA g w / WB g w - 1) := by
        rw [← h1]; linarith
      exact (mul_pos_iff_of_pos_left hc).mp this
    have hneg : WB g w / WA g w - 1 < 0 := hBA'.mpr (hAB.mp hpos)
    have := mul_neg_of_pos_of_neg hc hneg
    rw [← h2] at this
    linarith
  · have hpos : 0 < WB g w / WA g w - 1 := by
      have : 0 < (1 - 1 / (Fintype.card L : ℝ))
          / Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB)) * (WB g w / WA g w - 1) := by
        rw [← h2]; linarith
      exact (mul_pos_iff_of_pos_left hc).mp this
    have hneg : WA g w / WB g w - 1 < 0 := hAB'.mpr (hBA.mp hpos)
    have := mul_neg_of_pos_of_neg hc hneg
    rw [← h1] at this
    linarith
  · have e1 : WA g w / WB g w - 1 = 0 := by rw [h, div_self hWB.ne', sub_self]
    have e2 : WB g w / WA g w - 1 = 0 := by rw [← h, div_self hWA.ne', sub_self]
    rw [e1, mul_zero] at h1
    rw [e2, mul_zero] at h2
    exact ⟨by linarith, by linarith⟩

/-- The statement for a weighting rule `rule` that depends only on the vote matrix: on the
same vote matrix it uses the same weights in both models, so it cannot be strictly better than
equal weights under both models.

Compared with the statement in the paper, the hypothesis
`rule (twoGroupVotes g VA VB) ∈ simplex J`, which is not needed, is dropped (for the same reason
as in `info_boundary`). -/
theorem no_vote_only_rule_beats_both (rule : (I → J → L) → J → ℝ) (g : J → Bool)
    (VA VB : I → L) [Nonempty J]
    (hWA : 0 < WA g (rule (twoGroupVotes g VA VB)))
    (hWB : 0 < WB g (rule (twoGroupVotes g VA VB)))
    (hbal : (univ.filter fun j => g j = true).card = (univ.filter fun j => g j = false).card)
    (hK : 2 ≤ Fintype.card L) (hq0 : 0 < agreeFrac VA VB) (hq1 : agreeFrac VA VB < 1) :
    ¬ (sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ J))
          < sharpe (port (ret (twoGroupVotes g VA VB) VA) (rule (twoGroupVotes g VA VB)))
        ∧ sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ J))
          < sharpe (port (ret (twoGroupVotes g VA VB) VB) (rule (twoGroupVotes g VA VB)))) := by
  rintro ⟨hA, hB⟩
  have h := (info_boundary g VA VB hWA hWB hbal hK hq0 hq1).1 hA
  exact lt_asymm hB h

end InfoBoundary

/-! ## Link to the statement in the paper -/

section Link

variable {I J L : Type*} [Fintype I] [Fintype J] [Fintype L]

/-- When all votes are valid, the denominator of Eq. (1) is `Σ_j w_j = 1`. -/
theorem portRet_full (w : J → ℝ) (V : J → L) (y : L) (hw : ∑ j, w j = 1) :
    portRet w (fun _ => 1) V y = ∑ j, w j * judgeRet (fun _ => 1) V y j := by
  simp [portRet, hw]

omit [Fintype I] [Fintype J] in
theorem ret_eq_judgeRet (V : I → J → L) (y : I → L) (i : I) (j : J) :
    ret V y i j = judgeRet (fun _ => 1) (V i) (y i) j := by
  simp [ret, judgeRet]

omit [Fintype I] in
/-- When all votes are valid and `w ∈ Δ`, the `R_i(w)` of the paper is
`port (ret V y) w i`. -/
theorem portRet_eq_port (w : J → ℝ) (V : I → J → L) (y : I → L) (hw : w ∈ simplex J) (i : I) :
    portRet w (fun _ => 1) (V i) (y i) = port (ret V y) w i := by
  rw [portRet_full w (V i) (y i) hw.2]
  simp [port, ret_eq_judgeRet]

end Link

section Existence

/-- `q < 1` already implies `K ≥ 2`, so the `hK` of `info_boundary` follows from `hq1`; it is
kept to match the "`K ≥ 2`" of the paper literally. -/
theorem two_le_card_of_agreeFrac_lt_one {I L : Type*} [Fintype I] [Nonempty I] [Fintype L] (VA VB : I → L)
    (hq1 : agreeFrac VA VB < 1) : 2 ≤ Fintype.card L := by
  by_contra h
  have h1 : Fintype.card L ≤ 1 := by omega
  have hsub : Subsingleton L := Fintype.card_le_one_iff_subsingleton.mp h1
  have h2 : agreeFrac VA VB = 1 := by
    have h3 : (fun i => if VA i = VB i then (1 : ℝ) else 0) = fun _ => 1 := by
      funext i
      simp [Subsingleton.elim (VA i) (VB i)]
    rw [agreeFrac, h3, mean_const]
  linarith

private def ibG : Bool → Bool := id
private def ibVA : Bool → Bool := fun _ => true
private def ibVB : Bool → Bool := id

private lemma ibQ : agreeFrac ibVA ibVB = 1 / 2 := by
  simp [agreeFrac, mean, ibVA, ibVB]

private lemma ibBal : (univ.filter fun j => ibG j = true).card = (univ.filter fun j => ibG j = false).card := by
  have h1 : (univ.filter fun j : Bool => ibG j = true) = {true} := by
    ext j
    constructor
    · intro hj
      exact Finset.mem_singleton.mpr (Finset.mem_filter.mp hj).2
    · intro hj
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_singleton.mp hj⟩
  have h2 : (univ.filter fun j : Bool => ibG j = false) = {false} := by
    ext j
    constructor
    · intro hj
      exact Finset.mem_singleton.mpr (Finset.mem_filter.mp hj).2
    · intro hj
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_singleton.mp hj⟩
  rw [h1, h2, Finset.card_singleton, Finset.card_singleton]

/-- The existential form of the statement in the paper (deterministic version): there exist
a set of judges, a set of items, a set of labels and a vote matrix (the two groups vote `VA` and
`VB`) such that the two models (gold label `= VA` and gold label `= VB`) share this one vote
matrix, and for every `w` whose two group weights are both positive: if it is strictly better
than equal weights under one model, it is strictly worse than equal weights under the other
(hence it is strictly better than equal weights under at most one model).
Witness: two judges, one in each group, two items, two labels, `q = 1/2`. The probabilistic
layer of the statement in the paper (`V^A`, `V^B` independent and uniform) is not formalized. -/
theorem info_boundary_exists :
    ∃ (g : Bool → Bool) (VA VB : Bool → Bool),
      ∀ w : Bool → ℝ, 0 < WA g w → 0 < WB g w →
        (sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ Bool))
            < sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
          → sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
            < sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ Bool)))
        ∧ (sharpe (port (ret (twoGroupVotes g VA VB) VB) (wEQ Bool))
            < sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
          → sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
            < sharpe (port (ret (twoGroupVotes g VA VB) VA) (wEQ Bool))) := by
  refine ⟨ibG, ibVA, ibVB, fun w hA hB => ?_⟩
  have h := info_boundary ibG ibVA ibVB hA hB ibBal (by simp) (by rw [ibQ]; norm_num)
    (by rw [ibQ]; norm_num)
  exact ⟨h.1, h.2.1⟩

end Existence

end JudgeFolio
