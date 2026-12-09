/-
JudgeFolio formalization: Corollary 1 (duplicate judges; Appendix A.5)
Paper: JudgeFolio, Appendix A.5.

Statement in the paper: all votes are valid and `Σ` is positive definite; `w*` is the long-only
tangency portfolio under `(μ, Σ)`, and `SR(w*) > 0`. Add a `(p+1)`-th judge whose return equals
that of judge `j` on every item. Then the weights that maximize the Sharpe on the new
panel are exactly those `w'` that satisfy `w'_j + w'_{p+1} = w*_j` and `w'_l = w*_l` (`l ≠ j`);
the per-item return of the portfolio and the Sharpe are unchanged; the solution that is symmetric
in `j` and its copy splits `w*_j` equally.

How it is formalized: the set of judges of the original panel is `J`, the new panel is
`Option J`, and `none` is the copy of judge `j0`.
The Sharpe on the new panel is taken directly as `sharpe (port …)` of the sequence of per-item
returns (Eq. (2)), without going through the covariance of the new panel (which is singular).
`cor1_symmetric`: the equal-split solution is a maximizer; `cor1_symmetric_unique`: it is the
only maximizer with equal weights on `j0` and the copy.
-/
import JudgeFolio.Tangency

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section Cor1

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Per-item returns of the new panel: `none` is the copy of judge `j0`. -/
def dupRet (r : I → J → ℝ) (j0 : J) : I → Option J → ℝ :=
  fun i o => o.elim (r i j0) (r i)

/-- The merge map `Π`: add the weight of the copy to judge `j0`. -/
def mergeW (j0 : J) (w' : Option J → ℝ) : J → ℝ :=
  fun l => w' (some l) + if l = j0 then w' none else 0

/-- Carry weights on the original panel over to the new panel; the copy gets weight 0. -/
def liftW (w : J → ℝ) : Option J → ℝ := fun o => o.elim 0 w

/-- The symmetric solution: split `w*_j0` equally between judge `j0` and its copy. -/
def splitW (j0 : J) (w : J → ℝ) : Option J → ℝ :=
  fun o => o.elim (w j0 / 2) fun l => if l = j0 then w j0 / 2 else w l

omit [Fintype I] in
/-- The copy has the same per-item return as judge `j0`, so `R_i(w') = R_i(Π(w'))`. -/
theorem port_dup (r : I → J → ℝ) (j0 : J) (w' : Option J → ℝ) :
    port (dupRet r j0) w' = port r (mergeW j0 w') := by
  funext i
  simp only [port, dupRet, mergeW, Fintype.sum_option, Option.elim_none, Option.elim_some,
    add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
    ite_true]
  ring

omit [Fintype I] in
lemma mergeW_mem_simplex (j0 : J) {w' : Option J → ℝ} (hw' : w' ∈ simplex (Option J)) :
    mergeW j0 w' ∈ simplex J := by
  refine ⟨fun l => ?_, ?_⟩
  · simp only [mergeW]
    split_ifs
    · exact add_nonneg (hw'.1 _) (hw'.1 _)
    · simpa using hw'.1 (some l)
  · have h := hw'.2
    rw [Fintype.sum_option] at h
    simp only [mergeW, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    linarith

omit [Fintype I] in
lemma liftW_mem_simplex {w : J → ℝ} (hw : w ∈ simplex J) : liftW w ∈ simplex (Option J) := by
  refine ⟨fun o => ?_, ?_⟩
  · cases o with
    | none => simp [liftW]
    | some l => simpa [liftW] using hw.1 l
  · rw [Fintype.sum_option]
    simpa [liftW] using hw.2

omit [Fintype I] [Fintype J] in
lemma mergeW_liftW (j0 : J) (w : J → ℝ) : mergeW j0 (liftW w) = w := by
  funext l
  simp [mergeW, liftW]

omit [Fintype I] [Fintype J] in
lemma mergeW_splitW (j0 : J) (w : J → ℝ) : mergeW j0 (splitW j0 w) = w := by
  funext l
  simp only [mergeW, splitW, Option.elim_some, Option.elim_none]
  split_ifs with h
  · subst h
    ring
  · ring

omit [Fintype I] in
lemma splitW_mem_simplex (j0 : J) {w : J → ℝ} (hw : w ∈ simplex J) :
    splitW j0 w ∈ simplex (Option J) := by
  refine ⟨fun o => ?_, ?_⟩
  · cases o with
    | none =>
      simp only [splitW, Option.elim_none]
      exact div_nonneg (hw.1 j0) (by norm_num)
    | some l =>
      simp only [splitW, Option.elim_some]
      split_ifs
      · exact div_nonneg (hw.1 j0) (by norm_num)
      · exact hw.1 l
  · have h1 : ∑ l, mergeW j0 (splitW j0 w) l = 1 := by
      rw [mergeW_splitW]
      exact hw.2
    rw [Fintype.sum_option]
    simp only [mergeW, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      at h1
    linarith

omit [Fintype J] in
lemma covOf_symm (r : I → J → ℝ) : IsSymm (covOf r) := by
  intro j l
  simp only [covOf, cov, mul_comm]

/-- A Sharpe maximizer on a panel (used for both the original and the new panel): `w ∈ Δ` and
`SR(v) ≤ SR(w)` for all `v ∈ Δ`. -/
def IsMaxSharpe {K : Type*} [Fintype K] (r : I → K → ℝ) (w : K → ℝ) : Prop :=
  w ∈ simplex K ∧ ∀ v ∈ simplex K, sharpe (port r v) ≤ sharpe (port r w)

lemma isMaxSharpe_iff_isTangency (r : I → J → ℝ) (w : J → ℝ) :
    IsMaxSharpe r w ↔ IsTangency (muOf r) (covOf r) w := by
  simp only [IsMaxSharpe, IsTangency, sharpe_port]

/-- Corollary 1: the weights that maximize Sharpe on the new panel are exactly the `w'` whose
merge equals `w*`, that is, `w'_j0 + w'_copy = w*_j0` and the weights of the other judges are
unchanged. -/
theorem cor1 [Nonempty J] (r : I → J → ℝ) (j0 : J) (hPD : IsPD (covOf r)) {wstar : J → ℝ}
    (hstar : IsMaxSharpe r wstar) (hpos : 0 < sharpe (port r wstar)) (w' : Option J → ℝ)
    (hw' : w' ∈ simplex (Option J)) :
    IsMaxSharpe (dupRet r j0) w' ↔ mergeW j0 w' = wstar := by
  constructor
  · intro hmax
    have hm : IsMaxSharpe r (mergeW j0 w') := by
      refine ⟨mergeW_mem_simplex j0 hw', fun v hv => ?_⟩
      have h1 := hmax.2 (liftW v) (liftW_mem_simplex hv)
      rwa [port_dup, port_dup, mergeW_liftW] at h1
    rw [isMaxSharpe_iff_isTangency] at hm hstar
    rw [sharpe_port] at hpos
    exact (tangency_unique (covOf_symm r) hPD hstar hm hpos).symm
  · intro hmerge
    refine ⟨hw', fun v hv => ?_⟩
    rw [port_dup, port_dup, hmerge]
    exact hstar.2 _ (mergeW_mem_simplex j0 hv)

omit [Fintype I] in
/-- Corollary 1: under these `w'` the per-item return of the portfolio is the same as under
`w*` on the original panel. -/
theorem cor1_port (r : I → J → ℝ) (j0 : J) {wstar : J → ℝ} {w' : Option J → ℝ}
    (hmerge : mergeW j0 w' = wstar) : port (dupRet r j0) w' = port r wstar := by
  rw [port_dup, hmerge]

/-- Corollary 1: the Sharpe is unchanged. -/
theorem cor1_sharpe (r : I → J → ℝ) (j0 : J) {wstar : J → ℝ} {w' : Option J → ℝ}
    (hmerge : mergeW j0 w' = wstar) :
    sharpe (port (dupRet r j0) w') = sharpe (port r wstar) := by
  rw [cor1_port r j0 hmerge]

/-- Corollary 1: the symmetric solution splits `w*_j0` equally between judge `j0` and its
copy, and it is a Sharpe maximizer on the new panel. -/
theorem cor1_symmetric [Nonempty J] (r : I → J → ℝ) (j0 : J) (hPD : IsPD (covOf r))
    {wstar : J → ℝ} (hstar : IsMaxSharpe r wstar) (hpos : 0 < sharpe (port r wstar)) :
    IsMaxSharpe (dupRet r j0) (splitW j0 wstar)
      ∧ splitW j0 wstar (some j0) = wstar j0 / 2 ∧ splitW j0 wstar none = wstar j0 / 2 := by
  refine ⟨(cor1 r j0 hPD hstar hpos _ (splitW_mem_simplex j0 hstar.1)).mpr
    (mergeW_splitW j0 wstar), ?_, ?_⟩
  · simp [splitW]
  · simp [splitW]

/-- The uniqueness direction of the last sentence of the statement in the paper ("the solution
symmetric in j and its copy splits `w*_j` equally"): a Sharpe maximizer on the new panel that
puts equal weights on `j0` and the copy is `splitW`. -/
theorem cor1_symmetric_unique [Nonempty J] (r : I → J → ℝ) (j0 : J) (hPD : IsPD (covOf r))
    {wstar : J → ℝ} (hstar : IsMaxSharpe r wstar) (hpos : 0 < sharpe (port r wstar))
    (w' : Option J → ℝ) (hmax : IsMaxSharpe (dupRet r j0) w')
    (hsym : w' (some j0) = w' none) : w' = splitW j0 wstar := by
  have hm := (cor1 r j0 hPD hstar hpos w' hmax.1).mp hmax
  funext o
  cases o with
  | none =>
    have h := congrFun hm j0
    simp only [mergeW, ite_true] at h
    simp only [splitW, Option.elim_none]
    linarith
  | some l =>
    have h := congrFun hm l
    simp only [mergeW] at h
    simp only [splitW, Option.elim_some]
    by_cases hl : l = j0
    · subst hl
      simp only [ite_true] at h ⊢
      linarith
    · simp only [hl, ite_false, add_zero] at h ⊢
      exact h

end Cor1

end JudgeFolio
