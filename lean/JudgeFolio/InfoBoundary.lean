/-
JudgeFolio 形式化证明 · 不揭开题时的信息边界（附录 A.5，式 (A.10)；正文 §3.7）
对应论文：JudgeFolio，附录 A.5。

构造：判官分成 A、B 两组（`g j = true` 为 A 组）。每道题上 A 组都投 `VA i`，B 组都投 `VB i`，全有效。
模型 1 的金标是 `VA`，模型 2 的金标是 `VB`。投票矩阵在两个模型下是同一个，
只依赖投票的配权规则在两个模型下给出同一组权重 `w`，所以定理对固定的投票矩阵与任意 `w` 陈述。
`q` 是两组投票一致的题所占比例，`σ_q = √(q(1−q))`。

相对论文的陈述：论文说「存在两个投票分布相同的模型」，并带概率设定（`V^A`、`V^B` 独立均匀）。这里两个模型
是同一个投票矩阵配两种金标，概率层没有形式化；存在形式见 `info_boundary_exists`。
`info_boundary` 假设 `W_A, W_B > 0`（论文的证明里有，陈述里没有写）：一组权重为 0 时另一组的组合收益
在一个模型下是常数，Lean 的 `sharpe` 按 `x / 0 = 0` 取 0。
文件末尾：`portRet_eq_port` 把 `Lemma1.lean` 里带分母的式 (1) 接到这里不带分母的 `port (ret V y) w`。

-/
import JudgeFolio.Lemma1

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section InfoBoundary

variable {I J L : Type*} [Fintype I] [Nonempty I] [Fintype J] [Fintype L]

/-- 全有效时判官 `j` 在题 `i` 上的超额收益 `𝟙[V_ij = y_i] − 1/K`。 -/
def ret (V : I → J → L) (y : I → L) : I → J → ℝ :=
  fun i j => (if V i j = y i then (1 : ℝ) else 0) - 1 / (Fintype.card L : ℝ)

/-- 两组判官的投票矩阵：A 组都投 `VA`，B 组都投 `VB`。 -/
def twoGroupVotes (g : J → Bool) (VA VB : I → L) : I → J → L :=
  fun i j => if g j then VA i else VB i

/-- A 组的权重和 `W_A`。 -/
def WA (g : J → Bool) (w : J → ℝ) : ℝ := ∑ j, if g j then w j else 0

/-- B 组的权重和 `W_B`。 -/
def WB (g : J → Bool) (w : J → ℝ) : ℝ := ∑ j, if g j then 0 else w j

/-- 两组投票一致的题所占比例 `q`。 -/
def agreeFrac (VA VB : I → L) : ℝ := mean fun i => if VA i = VB i then (1 : ℝ) else 0

/-! ### 辅助引理 -/

omit [Fintype J] [Fintype L] in
/-- 逐题收益是示性量 `a_i ∈ {0,1}` 的仿射函数 `c + d·a_i` 时的平均。 -/
lemma mean_affine_ind (a : I → ℝ) (c d : ℝ) :
    mean (fun i => c + d * a i) = c + d * mean a := by
  rw [mean_add, mean_const, mean_const_mul]

omit [Fintype J] [Fintype L] in
/-- `c + d·a_i`（`a_i ∈ {0,1}`）的方差是 `d²·(ā − ā²)`。 -/
lemma var_affine_ind {a : I → ℝ} (ha : ∀ i, a i = 0 ∨ a i = 1) (c d : ℝ) :
    var (fun i => c + d * a i) = d ^ 2 * (mean a - mean a ^ 2) := by
  have h : (fun i => (c + d * a i) ^ 2) = fun i => (c ^ 2 + (2 * c * d) * a i) + d ^ 2 * a i := by
    funext i
    rcases ha i with h | h <;> rw [h] <;> ring
  rw [var_eq, mean_affine_ind, h, mean_add, mean_add, mean_const, mean_const_mul, mean_const_mul]
  ring

omit [Fintype J] [Fintype L] in
/-- `c + d·a_i`（`a_i ∈ {0,1}`、`d ≥ 0`）的标准差是 `d·√(ā(1 − ā))`。 -/
lemma sd_affine_ind {a : I → ℝ} (ha : ∀ i, a i = 0 ∨ a i = 1) (c : ℝ) {d : ℝ} (hd : 0 ≤ d) :
    sd (fun i => c + d * a i) = d * Real.sqrt (mean a * (1 - mean a)) := by
  rw [sd, var_affine_ind ha, show mean a - mean a ^ 2 = mean a * (1 - mean a) by ring,
    Real.sqrt_mul (sq_nonneg d), Real.sqrt_sq hd]

omit [Fintype J] [Fintype L] in
/-- `c + d·a_i`（`a_i ∈ {0,1}`、`d ≥ 0`）的 Sharpe。 -/
lemma sharpe_affine_ind {a : I → ℝ} (ha : ∀ i, a i = 0 ∨ a i = 1) (c : ℝ) {d : ℝ} (hd : 0 ≤ d) :
    sharpe (fun i => c + d * a i) = (c + d * mean a) / (d * Real.sqrt (mean a * (1 - mean a))) := by
  rw [sharpe, mean_affine_ind, sd_affine_ind ha c hd]

omit [Fintype I] [Nonempty I] [Fintype J] [Fintype L] in
/-- 两组投票一致的示性量只取 0、1。 -/
lemma agree_ind (VA VB : I → L) (i : I) :
    (if VA i = VB i then (1 : ℝ) else 0) = 0 ∨ (if VA i = VB i then (1 : ℝ) else 0) = 1 := by
  by_cases h : VA i = VB i <;> simp [h]

omit [Fintype I] [Nonempty I] in
/-- 模型 1 下组合的逐题收益：`[W_A(1−1/K) − W_B/K] + W_B·𝟙[V^A_i = V^B_i]`。 -/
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
/-- 模型 2 下组合的逐题收益：`[W_B(1−1/K) − W_A/K] + W_A·𝟙[V^A_i = V^B_i]`。 -/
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

/-! ### 式 (A.10) -/

/-- 式 (A.10) 第一行：模型 1（金标 = `VA`）下的 Sharpe。

相对论文的陈述去掉了三条用不到的假设：`w ∈ simplex J`（Sharpe 对权重的整体缩放不变，公式只经
`W_A`、`W_B` 依赖 `w`）与 `0 < q < 1`（`σ_q = 0` 时两边都按 Lean 的约定 `x / 0 = 0` 取 0）。 -/
theorem sr_model1 (g : J → Bool) (VA VB : I → L) {w : J → ℝ} (hWB : 0 < WB g w) :
    sharpe (port (ret (twoGroupVotes g VA VB) VA) w)
      = (WA g w * (1 - 1 / (Fintype.card L : ℝ))
          + WB g w * (agreeFrac VA VB - 1 / (Fintype.card L : ℝ)))
        / (WB g w * Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))) := by
  rw [port_model1, sharpe_affine_ind (agree_ind VA VB) _ hWB.le, agreeFrac]
  congr 1
  ring

/-- 式 (A.10) 第二行：模型 2（金标 = `VB`）下的 Sharpe。

相对论文的陈述去掉了三条用不到的假设：`w ∈ simplex J` 与 `0 < q < 1`（理由同 `sr_model1`）。 -/
theorem sr_model2 (g : J → Bool) (VA VB : I → L) {w : J → ℝ} (hWA : 0 < WA g w) :
    sharpe (port (ret (twoGroupVotes g VA VB) VB) w)
      = (WB g w * (1 - 1 / (Fintype.card L : ℝ))
          + WA g w * (agreeFrac VA VB - 1 / (Fintype.card L : ℝ)))
        / (WA g w * Real.sqrt (agreeFrac VA VB * (1 - agreeFrac VA VB))) := by
  rw [port_model2, sharpe_affine_ind (agree_ind VA VB) _ hWA.le, agreeFrac]
  congr 1
  ring

omit [Fintype I] [Nonempty I] [Fintype L] in
/-- 两组人数相等时，等权的 `W_A = W_B = 1/2`。 -/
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

/-- 式 (A.10) 第三行：两组人数相等时，等权在两个模型下的 Sharpe 相同，都等于
`[(1 − 1/K) + (q − 1/K)] / σ_q`。

相对论文的陈述去掉了用不到的假设 `0 < q < 1`（`σ_q = 0` 时两边都取 0）。 -/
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

/-- 两个模型下相对等权的 Sharpe 差：
`SR_1(w) − SR(w_EQ) = (1−1/K)/σ_q · (W_A/W_B − 1)`，`SR_2(w) − SR(w_EQ) = (1−1/K)/σ_q · (W_B/W_A − 1)`。

相对论文的陈述去掉了用不到的假设 `w ∈ simplex J` 与 `0 < q < 1`（理由同 `sr_model1`）。 -/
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

/-- 信息边界：`K ≥ 2`、两组人数相等、`0 < q < 1`、`W_A, W_B > 0`。
任一组权重至多在一个模型下严格优于等权；在一个模型下严格优于等权，则在另一个模型下严格劣于等权；
`W_A = W_B` 时两个模型下都等于等权。

相对论文的陈述去掉了用不到的假设 `w ∈ simplex J`（结论只经 `W_A`、`W_B` 依赖 `w`，
权重是否非负、和是否为 1 都不影响）。 -/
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
  -- 两个差的符号分别由 `W_A − W_B` 与 `W_B − W_A` 决定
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

/-- 对只依赖投票矩阵的配权规则 `rule` 的陈述：同一个投票矩阵下它在两个模型里用同一组权重，
所以不可能在两个模型下都严格优于等权。

相对论文的陈述去掉了用不到的假设 `rule (twoGroupVotes g VA VB) ∈ simplex J`（理由同 `info_boundary`）。 -/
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

/-! ## 与论文陈述的衔接 -/

section Link

variable {I J L : Type*} [Fintype I] [Fintype J] [Fintype L]

/-- 全有效时式 (1) 的分母是 `Σ_j w_j = 1`。 -/
theorem portRet_full (w : J → ℝ) (V : J → L) (y : L) (hw : ∑ j, w j = 1) :
    portRet w (fun _ => 1) V y = ∑ j, w j * judgeRet (fun _ => 1) V y j := by
  simp [portRet, hw]

omit [Fintype I] [Fintype J] in
theorem ret_eq_judgeRet (V : I → J → L) (y : I → L) (i : I) (j : J) :
    ret V y i j = judgeRet (fun _ => 1) (V i) (y i) j := by
  simp [ret, judgeRet]

omit [Fintype I] in
/-- 全有效、`w ∈ Δ` 时论文的 `R_i(w)` 就是 `port (ret V y) w i`。 -/
theorem portRet_eq_port (w : J → ℝ) (V : I → J → L) (y : I → L) (hw : w ∈ simplex J) (i : I) :
    portRet w (fun _ => 1) (V i) (y i) = port (ret V y) w i := by
  rw [portRet_full w (V i) (y i) hw.2]
  simp [port, ret_eq_judgeRet]

end Link

section Existence

/-- `q < 1` 已经推出 `K ≥ 2`，所以 `info_boundary` 的 `hK` 可由 `hq1` 推出；保留它是为了与论文的「`K ≥ 2`」字面对应。 -/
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

/-- 论文陈述的存在形式（确定性版本）：存在判官集、题集、标签集与一个投票矩阵（两组各投 `VA`、`VB`），
使得两个模型（金标 `= VA` 与金标 `= VB`）共用这一个投票矩阵，并且对任何两组权重和都为正的 `w`：
在一个模型下严格优于等权，就在另一个模型下严格劣于等权（因而至多在一个模型下严格优于等权）。
见证：两个判官各成一组，两道题，两个标签，`q = 1/2`。论文陈述里的概率层（`V^A`、`V^B` 独立均匀）没有形式化。 -/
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
