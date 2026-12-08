/-
JudgeFolio 形式化证明 · 命题 4（后验均值下的切点组合；附录 A.4，式 (A.7)、(A.8)、(A.9)）
对应论文：JudgeFolio。

论文陈述（全有效，`μ̄ > 0`）：
(i) `Σ` 给定时，对任意 `w ∈ Δ`，`E[SR(w) | μ̂, ĝ] = wᵀE[μ | μ̂, ĝ] / √(wᵀΣw)`；
    所以式 (10) 取 `Σ̃ = Σ` 时的权重在 `Δ` 上使后验期望 Sharpe 最大。
(ii) `Σ` 等方差等相关，`z` 已标准化，`IC(z) = a > 0`。在直线 `w(λ) = (1 + λz)/p` 上 Sharpe 在
    `λ_opt = a·λ*` 处最大，`SR(w(λ_opt))² − SR(w_EQ)² = a²·pσ_μ²/[σ²(1−ρ)]`。
    对 `z = zs(μ̃)`、`a = IC(μ̃)`，`(μ̃, Σ)` 下无约束的切点组合正是这一点；
    `a·λ* ≤ λ_c = 1/max_j(−z_j)` 时它也是只做多切点组合。

形式化的内容
* `prop4_i`：条件期望对 `μ` 线性，`E[SR(w) | m] = SR(w; E[μ | m], Σ)` 几乎处处成立（对任意子 σ-代数 `m`）。
  「后验期望 Sharpe 的最大点就是 `(E[μ | m], Σ)` 下的只做多切点组合」由此按 `IsTangency` 的定义直接得到。
  单个判官的 `E[μ_j | μ̂_j, ĝ_j] = μ̃_j` 在 `Prop3.lean`（`NormalModel.condExp_mu`）；
  多个判官、噪声相互独立时的 `E[μ_j | 全部判官的 μ̂, ĝ] = μ̃_j` 在 `Prop4Post.lean`。
* `srSq_tilt`：式 (A.7)。`prop4_ii_opt`：`λ_opt = a·λ*` 处 Sharpe 最大。
  `prop4_ii_gain`：式 (A.8)；`prop4_ii_gain_frac`：它是命题 1 增益的 `a²` 倍。
* `prop4_ii_posterior`、`prop4_ii_longonly`：`μ̃` 的截面均值为 `μ̄`、标准差为 `a·σ_μ` 时（命题 3 (ii)），
  `(μ̃, Σ)` 下无约束切点组合是沿 `zs(μ̃)` 强度 `a·λ*` 的倾斜；权重非负时它也是只做多切点组合。
  `tilt_nonneg_of_le_lamC`：`λ ≤ λ_c` 时权重非负。`prop4_ii_combined`：把这几条拼成论文的那一句
  （取 `z = zs(μ̃)`、`a = IC(z)`）。「`μ̃` 的截面均值、标准差」在这里是前提，不是结论。
* `tilt_neg_ic_lt`：等相关下 `IC(z) < 0` 时，直线 `w(λ)` 上每个 `λ > 0` 处都严格劣于等权（正文 §3.7 末句）。
* `sharpe_tilt_hasDerivAt`：式 (A.9)，一般协方差下 `SR(w(λ))` 在 `λ = 0` 处的导数
  （一阶系数；余项是 `o(λ)`，论文写的 `O(λ²)` 没有证）。

-/
import JudgeFolio.Prop2

open Finset

open Classical

noncomputable section

namespace JudgeFolio

/-! ## 命题 4 (i) -/

section PosteriorSharpe

open MeasureTheory

variable {J : Type*} [Fintype J] {Ω : Type*} {m m0 : MeasurableSpace Ω} {P : Measure Ω}

/-- 命题 4 (i)：`Σ` 给定时 Sharpe 对 `μ` 线性，所以
`E[SR(w) | m] = wᵀE[μ | m] / √(wᵀΣw)` 几乎处处成立。 -/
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

/-! ## 命题 4 (ii) -/

section Prop4ii

variable {J : Type*} [Fintype J] [Nonempty J]

/-- 已标准化的方向：`Σ_j z_j = 0`，`‖z‖² = p`。 -/
def IsStd (z : J → ℝ) : Prop := ∑ j, z j = 0 ∧ mean (fun j => z j ^ 2) = 1

/-- `zs(x)` 已标准化（`sd(x) ≠ 0`）。 -/
lemma isStd_zs {x : J → ℝ} (h : sd x ≠ 0) : IsStd (zs x) := ⟨sum_zs x, mean_zs_sq h⟩

/-- `w(λ)ᵀμ = μ̄ + λ·σ_μ·IC(z)`。 -/
lemma dot_tilt_ic (lam : ℝ) {z : J → ℝ} (hz : ∑ j, z j = 0) (μ : J → ℝ) :
    dot (tilt lam z) μ = mean μ + lam * (sd μ * ic z μ) := by
  rw [dot_tilt, mean_mul_eq_sd_mul_ic z μ hz]

/-- 式 (A.7)：`SR(w(λ))² = (p/σ²)·(μ̄ + aσ_μλ)² / [(1−ρ+pρ) + (1−ρ)λ²]`。 -/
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

/-- 倾斜线上任一点的平方 Sharpe 不超过 `(p/σ²)[μ̄²/(1−ρ+pρ) + a²σ_μ²/(1−ρ)]`。 -/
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

/-- `λ_opt = a·λ*` 处的平方 Sharpe：`(p/σ²)[μ̄²/(1−ρ+pρ) + a²σ_μ²/(1−ρ)]`（式 (A.8) 的第一个等号）。 -/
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

/-- 命题 4 (ii)：直线 `w(λ) = (1 + λz)/p` 上 Sharpe 在 `λ_opt = a·λ*` 处最大。 -/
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

/-- 式 (A.8)：`SR(w(λ_opt))² − SR(w_EQ)² = a²·pσ_μ²/[σ²(1−ρ)]`。 -/
theorem prop4_ii_gain {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) - srSq μ (ccov σ2 ρ) (wEQ J)
      = ic z μ ^ 2 * ((Fintype.card J : ℝ) * sd μ ^ 2 / (σ2 * (1 - ρ))) := by
  have hD := D_pos (J := J) hρ0 hρ1
  have h1 : (1 - ρ) ≠ 0 := (sub_pos.mpr hρ1).ne'
  rw [srSq_tilt_opt hσ hρ0 hρ1 hz hμ, srSq_wEQ hσ hρ0 hρ1 μ]
  field_simp
  ring

/-- 命题 4 (ii)：这一增益是命题 1 的切点组合相对等权增益的 `a²` 倍。 -/
theorem prop4_ii_gain_frac {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) :
    srSq μ (ccov σ2 ρ) (tilt (ic z μ * lamStar μ ρ) z) - srSq μ (ccov σ2 ρ) (wEQ J)
      = ic z μ ^ 2
        * (srSq μ (ccov σ2 ρ) (tilt (lamStar μ ρ) (zs μ)) - srSq μ (ccov σ2 ρ) (wEQ J)) := by
  rw [prop4_ii_gain hσ hρ0 hρ1 hz hμ, prop1_gain hσ hρ0 hρ1 hμ]

omit [Nonempty J] in
/-- `μ̃` 的截面均值为 `μ̄`、标准差为 `a·σ_μ` 时，`λ*(μ̃) = a·λ*(μ)`。 -/
lemma lamStar_posterior {μ μt : J → ℝ} {a : ℝ} (hmean : mean μt = mean μ)
    (hsd : sd μt = a * sd μ) (ρ : ℝ) : lamStar μt ρ = a * lamStar μ ρ := by
  simp only [lamStar, hmean, hsd]
  ring

/-- 命题 4 (ii)：`μ̃` 的截面均值为 `μ̄`、标准差为 `a·σ_μ`（命题 3 (ii)）时，
`(μ̃, Σ)` 下无约束的切点组合是沿 `zs(μ̃)` 强度 `a·λ*` 的倾斜。 -/
theorem prop4_ii_posterior {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    {μ μt : J → ℝ} {a : ℝ} (hμ : 0 < mean μ) (hmean : mean μt = mean μ)
    (hsd : sd μt = a * sd μ) (w : J → ℝ) :
    srOf μt (ccov σ2 ρ) w ≤ srOf μt (ccov σ2 ρ) (tilt (a * lamStar μ ρ) (zs μt)) := by
  rw [← lamStar_posterior hmean hsd]
  exact prop1_optimal hσ hρ0 hρ1 (by rw [hmean]; exact hμ) w

/-- 命题 4 (ii)：这一点的权重非负时，它也是 `(μ̃, Σ)` 下的只做多切点组合。 -/
theorem prop4_ii_longonly {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    {μ μt : J → ℝ} {a : ℝ} (hμ : 0 < mean μ) (hmean : mean μt = mean μ)
    (hsd : sd μt = a * sd μ) (hnn : ∀ j, 0 ≤ 1 + a * lamStar μ ρ * zs μt j) :
    IsTangency μt (ccov σ2 ρ) (tilt (a * lamStar μ ρ) (zs μt)) := by
  refine ⟨⟨fun j => div_nonneg (hnn j) card_pos_real.le, sum_tilt _ (sum_zs μt)⟩, fun w _ => ?_⟩
  exact prop4_ii_posterior hσ hρ0 hρ1 hμ hmean hsd w

/-- 截断开始处的倾斜强度 `λ_c = 1/max_j(−z_j)`。 -/
def lamC (z : J → ℝ) : ℝ := 1 / Finset.univ.sup' Finset.univ_nonempty (fun j => -z j)

/-- 已标准化的方向至少有一个分量为负。 -/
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

/-- `0 ≤ λ ≤ λ_c` 时倾斜线上的权重非负（没有判官被截断）。 -/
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
/-- `IC(z) ≠ 0` 时 `σ_μ > 0`。 -/
lemma sd_pos_of_ic_ne_zero {z μ : J → ℝ} (h : ic z μ ≠ 0) : 0 < sd μ := by
  rcases (sd_nonneg μ).eq_or_lt with h0 | hpos
  · exfalso
    apply h
    have hz : ∀ j, zs μ j = 0 := fun j => by simp [zs, ← h0]
    simp [ic, hz, mean]
  · exact hpos

/-- **命题 4 (ii) 后半的合并陈述**（论文的写法）：取 `z = zs(μ̃)`、`a = IC(z) > 0`，`μ̃` 的截面均值为 `μ̄`、
标准差为 `a·σ_μ`（命题 3 (ii) 的结论，这里是前提），且 `a·λ* ≤ λ_c`。则 `w(a·λ*)` 是 `(μ̃, Σ)` 下的
只做多切点组合，并且是直线 `w(λ)` 上使真实 Sharpe 最大的那一点。 -/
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

/-- 附录 A.4 的说明与正文 §3.7：等相关下，沿与真实技能负相关的方向（`IC(z) < 0`）倾斜，
直线 `w(λ)` 上每个 `λ > 0` 处的 Sharpe 都严格低于等权。 -/
theorem tilt_neg_ic_lt {σ2 ρ : ℝ} (hσ : 0 < σ2) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) {z : J → ℝ}
    (hz : IsStd z) {μ : J → ℝ} (hμ : 0 < mean μ) (ha : ic z μ < 0) {lam : ℝ} (hlam : 0 < lam) :
    srOf μ (ccov σ2 ρ) (tilt lam z) < srOf μ (ccov σ2 ρ) (wEQ J) := by
  have hp := card_pos_real (ι := J)
  have hD := D_pos (J := J) hρ0 hρ1
  have hE : 0 < 1 - ρ := by linarith
  have hsd := sd_pos_of_ic_ne_zero ha.ne
  have hc : 0 < σ2 / (Fintype.card J : ℝ) := div_pos hσ hp
  -- 等权
  have hEQ : srOf μ (ccov σ2 ρ) (wEQ J)
      = mean μ / Real.sqrt (σ2 / (Fintype.card J : ℝ) * (1 - ρ + (Fintype.card J : ℝ) * ρ)) := by
    rw [wEQ_eq_tilt]
    simp only [srOf]
    rw [dot_tilt, bil_ccov_tilt σ2 ρ 0 (z := fun _ : J => (0 : ℝ)) (by simp)]
    simp
  -- 倾斜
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

/-! ## 式 (A.9)：一般协方差下的一阶展开 -/

section FirstOrder

variable {J : Type*} [Fintype J] [Nonempty J]

omit [Nonempty J] in
/-- 一般协方差下 `w(λ)ᵀΣw(λ) = [1ᵀΣ1 + 2λ·1ᵀΣz + λ²·zᵀΣz]/p²`。 -/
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

/-- 式 (A.9)：`SR(w(λ))` 在 `λ = 0` 处的导数是
`(1/σ_EQ)·[σ_μ·IC(z) − μ̄·1ᵀΣz/1ᵀΣ1]`，`σ_EQ² = 1ᵀΣ1/p²` 是等权组合收益的跨题方差。 -/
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
