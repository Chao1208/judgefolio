/-
JudgeFolio 形式化证明 · 推论 1（重复的判官；附录 A.5）
对应论文：JudgeFolio，附录 A.5。

论文陈述：全有效、`Σ` 正定；`w*` 是 `(μ, Σ)` 下的只做多切点组合，`SR(w*) > 0`。加入第 `p+1` 个判官，
它在每道题上的收益都与判官 `j` 相同。则新面板上使 Sharpe 最大的权重恰好是满足
`w'_j + w'_{p+1} = w*_j`、`w'_l = w*_l`（`l ≠ j`）的那些 `w'`；组合的逐题收益与 Sharpe 不变；
对 `j` 与其副本对称的解把 `w*_j` 平分。

形式化的方式：原面板的判官集合是 `J`，新面板是 `Option J`，`none` 是判官 `j0` 的副本。
新面板上的 Sharpe 直接用逐题收益序列的 `sharpe (port …)`（式 (2)），不经过新面板的协方差
（它是奇异的）。
`cor1_symmetric`：平分解是最大点；`cor1_symmetric_unique`：在 `j0` 与副本上权重相等的最大点只有它。

-/
import JudgeFolio.Tangency

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section Cor1

variable {I J : Type*} [Fintype I] [Fintype J]

/-- 新面板的逐题收益：`none` 是判官 `j0` 的副本。 -/
def dupRet (r : I → J → ℝ) (j0 : J) : I → Option J → ℝ :=
  fun i o => o.elim (r i j0) (r i)

/-- 合并 `Π`：把副本的权重并入判官 `j0`。 -/
def mergeW (j0 : J) (w' : Option J → ℝ) : J → ℝ :=
  fun l => w' (some l) + if l = j0 then w' none else 0

/-- 把原面板的权重搬到新面板上，副本的权重为 0。 -/
def liftW (w : J → ℝ) : Option J → ℝ := fun o => o.elim 0 w

/-- 对称解：把 `w*_j0` 在判官 `j0` 与其副本之间平分。 -/
def splitW (j0 : J) (w : J → ℝ) : Option J → ℝ :=
  fun o => o.elim (w j0 / 2) fun l => if l = j0 then w j0 / 2 else w l

omit [Fintype I] in
/-- 副本与判官 `j0` 逐题收益相同，所以 `R_i(w') = R_i(Π(w'))`。 -/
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

/-- 新面板上的 Sharpe 最大点：`w' ∈ Δ` 且对一切 `v' ∈ Δ` 有 `SR(v') ≤ SR(w')`。 -/
def IsMaxSharpe {K : Type*} [Fintype K] (r : I → K → ℝ) (w : K → ℝ) : Prop :=
  w ∈ simplex K ∧ ∀ v ∈ simplex K, sharpe (port r v) ≤ sharpe (port r w)

lemma isMaxSharpe_iff_isTangency (r : I → J → ℝ) (w : J → ℝ) :
    IsMaxSharpe r w ↔ IsTangency (muOf r) (covOf r) w := by
  simp only [IsMaxSharpe, IsTangency, sharpe_port]

/-- 推论 1：新面板上使 Sharpe 最大的权重恰好是合并后等于 `w*` 的那些 `w'`，
即 `w'_j0 + w'_副本 = w*_j0`、其余判官的权重不变。 -/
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
/-- 推论 1：这些 `w'` 下组合的逐题收益与原面板的 `w*` 相同。 -/
theorem cor1_port (r : I → J → ℝ) (j0 : J) {wstar : J → ℝ} {w' : Option J → ℝ}
    (hmerge : mergeW j0 w' = wstar) : port (dupRet r j0) w' = port r wstar := by
  rw [port_dup, hmerge]

/-- 推论 1：Sharpe 不变。 -/
theorem cor1_sharpe (r : I → J → ℝ) (j0 : J) {wstar : J → ℝ} {w' : Option J → ℝ}
    (hmerge : mergeW j0 w' = wstar) :
    sharpe (port (dupRet r j0) w') = sharpe (port r wstar) := by
  rw [cor1_port r j0 hmerge]

/-- 推论 1：对称解把 `w*_j0` 平分给判官 `j0` 与其副本，它是新面板上的 Sharpe 最大点。 -/
theorem cor1_symmetric [Nonempty J] (r : I → J → ℝ) (j0 : J) (hPD : IsPD (covOf r))
    {wstar : J → ℝ} (hstar : IsMaxSharpe r wstar) (hpos : 0 < sharpe (port r wstar)) :
    IsMaxSharpe (dupRet r j0) (splitW j0 wstar)
      ∧ splitW j0 wstar (some j0) = wstar j0 / 2 ∧ splitW j0 wstar none = wstar j0 / 2 := by
  refine ⟨(cor1 r j0 hPD hstar hpos _ (splitW_mem_simplex j0 hstar.1)).mpr
    (mergeW_splitW j0 wstar), ?_, ?_⟩
  · simp [splitW]
  · simp [splitW]

/-- 论文末句「对 j 与其副本对称的解把 `w*_j` 平分」的唯一性方向：
新面板上的 Sharpe 最大点若在 `j0` 与副本上权重相等，则它就是 `splitW`。 -/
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
