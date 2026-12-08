/-
JudgeFolio 形式化证明 · 式 (B.1)：式 (13) 的截断倾斜是切点组合（附录 B.1「JudgeFolio-1 的倾斜强度」）
对应论文：JudgeFolio，附录 B.1。

论文陈述：给定已标准化的方向 `z` 与强度 `λ > 0`，考虑均值 `m·1 + s_λ·z`（`m > 0`）与等方差、相关为 `ρ`
的协方差。由命题 2，它的只做多切点组合是 `w_j ∝ max(m + s_λ z_j − θ, 0)`，当 `(m − θ)/s_λ = 1/λ` 时
等于 `w ∝ max(1 + λz, 0)`。代入截断方程得式 (B.1)：
`m/s_λ = 1/λ + ρ/(1−ρ)·Σ_j max(z_j + 1/λ, 0)`。
右端为正，`s_λ` 唯一确定；所以式 (13) 是均值 `m·1 + s_λ·z`、等方差等相关协方差下的切点组合，
`ρ` 只改变与 `λ` 对应的尺度 `s_λ`，不改变权重。

形式化的内容
* `b1_cutoff`：按式 (B.1) 取 `s_λ`，则 `θ = m − s_λ/λ` 满足截断方程。
* `b1_necessary`：反过来，`θ = m − s/λ` 满足截断方程时 `m/s` 必等于式 (B.1) 的右端（`s_λ` 唯一）。
* `eq13_isTangency`、`eq13_unique`：式 (13) 的权重 `max(1 + λz_j, 0)/Σ_l max(1 + λz_l, 0)` 是
  `(m·1 + s_λ·z, Σ)` 下唯一的只做多切点组合；对每个 `ρ ∈ [0, 1)`、`σ² > 0` 都成立，权重本身不含 `ρ`。
这里只用到 `Σ_j z_j = 0`，不需要 `‖z‖² = p`。
-/
import JudgeFolio.Prop2

open Finset

open Classical

noncomputable section

namespace JudgeFolio

section B1

variable {J : Type*} [Fintype J]

/-- 式 (B.1) 的右端：`1/λ + ρ/(1−ρ)·Σ_j max(z_j + 1/λ, 0)`。 -/
def b1Rhs (ρ lam : ℝ) (z : J → ℝ) : ℝ := 1 / lam + ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0

/-- 与倾斜强度 `λ` 对应的尺度 `s_λ`：由式 (B.1) `m/s_λ = b1Rhs` 解出。 -/
def sLam (m ρ lam : ℝ) (z : J → ℝ) : ℝ := m / b1Rhs ρ lam z

lemma b1Rhs_pos {ρ lam : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam) (z : J → ℝ) :
    0 < b1Rhs ρ lam z := by
  have h1 : 0 < 1 / lam := one_div_pos.mpr hlam
  have h2 : 0 ≤ ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0 :=
    mul_nonneg (div_nonneg hρ0 (by linarith)) (Finset.sum_nonneg fun j _ => le_max_right _ _)
  simp only [b1Rhs]
  linarith

lemma sLam_pos {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam)
    (z : J → ℝ) : 0 < sLam m ρ lam z :=
  div_pos hm (b1Rhs_pos hρ0 hρ1 hlam z)

/-- 式 (B.1)：`m/s_λ = 1/λ + ρ/(1−ρ)·Σ_j max(z_j + 1/λ, 0)`。 -/
theorem b1_eq {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam)
    (z : J → ℝ) : m / sLam m ρ lam z = 1 / lam + ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0 := by
  have hR := b1Rhs_pos hρ0 hρ1 hlam z
  have h : m / (m / b1Rhs ρ lam z) = b1Rhs ρ lam z := by
    field_simp
  simp only [sLam]
  rw [h]
  rfl

/-- `s > 0`、`λ > 0` 时 `max(s·z_j + s/λ, 0) = s·max(z_j + 1/λ, 0) = (s/λ)·max(1 + λz_j, 0)`。 -/
lemma max_scale {s lam : ℝ} (hs : 0 < s) (hlam : 0 < lam) (x : ℝ) :
    max (s * x + s / lam) 0 = s * max (x + 1 / lam) 0
      ∧ max (s * x + s / lam) 0 = s / lam * max (1 + lam * x) 0 := by
  constructor
  · rw [mul_max_of_nonneg _ _ hs.le, mul_zero]
    congr 1
    ring
  · rw [mul_max_of_nonneg _ _ (div_pos hs hlam).le, mul_zero]
    congr 1
    field_simp
    ring

/-- 按式 (B.1) 取 `s_λ`，则 `θ = m − s_λ/λ` 满足均值 `m·1 + s_λ·z` 的截断方程。 -/
theorem b1_cutoff {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam)
    (z : J → ℝ) :
    IsCutoffCC ρ (fun j => m + sLam m ρ lam z * z j) (m - sLam m ρ lam z / lam) := by
  have hs := sLam_pos hm hρ0 hρ1 hlam z
  have hR := b1Rhs_pos hρ0 hρ1 hlam z
  have hterm : ∀ j, max (m + sLam m ρ lam z * z j - (m - sLam m ρ lam z / lam)) 0
      = sLam m ρ lam z * max (z j + 1 / lam) 0 := by
    intro j
    rw [← (max_scale hs hlam (z j)).1]
    congr 1
    ring
  have hsR : sLam m ρ lam z * b1Rhs ρ lam z = m := div_mul_cancel₀ m hR.ne'
  simp only [IsCutoffCC, hterm, ← Finset.mul_sum]
  simp only [b1Rhs] at hsR
  linear_combination -hsR

/-- 反过来：`s > 0` 且 `θ = m − s/λ` 满足均值 `m·1 + s·z` 的截断方程，则 `m/s` 等于式 (B.1) 的右端。 -/
theorem b1_necessary {m s ρ lam : ℝ} (hs : 0 < s) (hlam : 0 < lam) (z : J → ℝ)
    (h : IsCutoffCC ρ (fun j => m + s * z j) (m - s / lam)) :
    m / s = 1 / lam + ρ / (1 - ρ) * ∑ j, max (z j + 1 / lam) 0 := by
  have hterm : ∀ j, max (m + s * z j - (m - s / lam)) 0 = s * max (z j + 1 / lam) 0 := by
    intro j
    rw [← (max_scale hs hlam (z j)).1]
    congr 1
    ring
  simp only [IsCutoffCC, hterm, ← Finset.mul_sum] at h
  rw [div_eq_iff hs.ne']
  have : s / lam = 1 / lam * s := by ring
  linear_combination h + this

/-- 截断后的权重归一化后就是式 (13)。 -/
lemma nrm_cut_eq_truncTilt {m ρ lam : ℝ} (hm : 0 < m) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hlam : 0 < lam) (z : J → ℝ) :
    nrm (fun j => max (m + sLam m ρ lam z * z j - (m - sLam m ρ lam z / lam)) 0)
      = nrm (truncTilt lam z) := by
  have hs := sLam_pos hm hρ0 hρ1 hlam z
  have h : (fun j => max (m + sLam m ρ lam z * z j - (m - sLam m ρ lam z / lam)) 0)
      = fun j => sLam m ρ lam z / lam * truncTilt lam z j := by
    funext j
    simp only [truncTilt]
    rw [← (max_scale hs hlam (z j)).2]
    congr 1
    ring
  rw [h, nrm_smul (div_pos hs hlam).ne']

/-- `Σ_j z_j = 0`、`m > 0` 时至少一个判官的均值为正。 -/
lemma exists_pos_of_mean_pos [Nonempty J] {m s : ℝ} (hm : 0 < m) {z : J → ℝ}
    (hz : ∑ j, z j = 0) : ∃ j, 0 < m + s * z j := by
  by_contra hall
  simp only [not_exists, not_lt] at hall
  have h1 : ∑ j, (m + s * z j) ≤ 0 := Finset.sum_nonpos fun j _ => hall j
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hz, mul_zero, add_zero, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul] at h1
  have := mul_pos (card_pos_real (ι := J)) hm
  linarith

/-- 式 (13) 的权重 `max(1 + λz_j, 0)/Σ_l max(1 + λz_l, 0)` 是均值 `m·1 + s_λ·z`、
等方差等相关协方差下的只做多切点组合；对每个 `ρ ∈ [0, 1)` 都成立，权重不含 `ρ`。 -/
theorem eq13_isTangency [Nonempty J] {σ2 m ρ lam : ℝ} (hσ : 0 < σ2) (hm : 0 < m)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam) {z : J → ℝ} (hz : ∑ j, z j = 0) :
    IsTangency (fun j => m + sLam m ρ lam z * z j) (ccov σ2 ρ) (nrm (truncTilt lam z)) := by
  have h := prop2_cc hσ hρ0 hρ1 (b1_cutoff hm hρ0 hρ1 hlam z) (exists_pos_of_mean_pos hm hz)
  rw [nrm_cut_eq_truncTilt hm hρ0 hρ1 hlam z] at h
  exact h

/-- 它是唯一的只做多切点组合。 -/
theorem eq13_unique [Nonempty J] {σ2 m ρ lam : ℝ} (hσ : 0 < σ2) (hm : 0 < m)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hlam : 0 < lam) {z : J → ℝ} (hz : ∑ j, z j = 0) {w : J → ℝ}
    (hw : IsTangency (fun j => m + sLam m ρ lam z * z j) (ccov σ2 ρ) w) :
    w = nrm (truncTilt lam z) := by
  have h := prop2_cc_unique hσ hρ0 hρ1 (b1_cutoff hm hρ0 hρ1 hlam z)
    (exists_pos_of_mean_pos hm hz) hw
  rw [nrm_cut_eq_truncTilt hm hρ0 hρ1 hlam z] at h
  exact h

end B1

end JudgeFolio
