/-
JudgeFolio 形式化证明 · 命题 3 的概率部分（附录 A.3：正态–正态共轭的后验均值，式 (7)、(8)、(A.3)、(A.5)）
对应论文：JudgeFolio，附录 A.3。

论文把判官看作截面上的样本，「截面均值／标准差／IC」取总体值。这里对**一个判官**在概率空间
`(Ω, P)` 上陈述：`IC(X)` 定义为 `X` 与 `z*` 的相关系数 `corr X zstar P`
（`μ = m + s·z*`、`s > 0`，所以它也等于 `corr X mu P`，见 `corr_mu`）。

记号对应（`S : NormalModel Ω` 是假设 (A1)）
* `S.zstar`、`S.u`、`S.ξ`：`z*_j`、`u_j`、`ξ_j`，分布 `N(0,1)`、`N(0,1)`、`N(0,v)`，三者相互独立。
* `S.m`、`S.s`、`S.b`、`S.v`：`m`、`s > 0`、`b`（`b² < 1`）、`v_j > 0`。
* `S.mu = m + s·z*`；`S.ghat = b·z* + √(1−b²)·u`；`S.muhat = μ + ξ`。
* `S.v0 = s²(1−b²)`（式 (7) 的 `v₀`）；`S.w0 = v/(v+v₀)`（先验权重）。
* `S.mutilde = postMean μ̂ (m + s·b·ĝ) v v₀`（式 (8)，先验均值 `μ⁰ = m + s·b·ĝ` 是式 (7)）。
* `S.sigma`：`σ(μ̂, ĝ)`，取 `MeasurableSpace.comap (fun ω => (μ̂ ω, ĝ ω))`（由二元映射生成的 σ-代数）。
* `S.resid = μ − μ̃`：后验均值的误差。
* `S.zS κ0 k = (μ̂ − m)/(s√(1+κ₀/k))`（式 (A.5) 的 `z_S`）。
* `corr X Y P = cov[X, Y; P] / (√Var[X; P] · √Var[Y; P])`。

主要结论
* T1（命题 3 (i)）：`condExp_mu`：`P[μ | σ(μ̂, ĝ)] = μ̃` a.e.；
  其关键一步 `indepFun_resid`：误差 `μ − μ̃` 与 `(μ̂, ĝ)` 独立（由三个独立正态变量推出，不是假设）。
  先验权重 `v/(v+v₀)`：`postMean_weighted`、`mutilde_eq_weighted`。
* T2（命题 3 (ii)）：`integral_mutilde`、`cov_mutilde_mu`、`variance_mu`、`sd_mutilde`（IC 写成
  `corr μ̃ μ`）、`sd_mutilde'`（IC 写成 `corr μ̃ z*`）、`corr_mu`。
* T3（式 (A.5) 与命题 3 (iii)）：`corr_muhat_zstar`、`corr_ghat_zstar`、`variance_zS`、`variance_ghat`、
  `cov_zS_ghat`、`cov_zS_zstar`、`cov_ghat_zstar`、`corr_zS_add_smul_ghat`（式 (A.5)）、
  `corr_zS_ghat_comb`、`corr_linComb`、`mutilde_eq_direction`、`corr_mutilde_zstar`、
  `prec_corr_mutilde`、`corr_linComb_le`；`condExp_zstar`（式 (A.6) 的比例式）。
  其中 `mutilde_eq_direction`、`corr_mutilde_zstar`、`prec_corr_mutilde`、`corr_linComb_le` 引用
  `Cor2.lean` 的代数定理（`cor2_i`、`gammaStar_eq_gammaK`、`prec_icComb_gammaStar`、`icLin_le`）；
  其余各条（含 T1、T2、T4）不依赖 `Cor2.lean`。
  (A2) 写成定理的假设 `0 < κ0`、`0 < k`（`k` 取实数）、`S.v = κ0 * S.s ^ 2 / k`。
* T4（命题 3 (i) 的 MMSE）：`mmse`。
* `exists_normalModel`：假设 (A1) 可以实现（对任意允许的参数存在这样的概率空间与随机变量），
  所以以上定理不是空真。

在论文假设之外加的假设：`zstar`、`u`、`ξ` 是可测函数（`Measurable`）。`HasLaw` 只带 a.e. 可测；
而 `σ(μ̂, ĝ)` 要是 `Ω` 上 σ-代数的子 σ-代数，条件期望才有意义（否则 Mathlib 的 `condExp` 按约定为 0），
所以这条假设不能省。`P` 是概率测度不必另设，由 `z*` 的分布是概率测度推出。

论文命题 3 (ii) 说的跨判官截面矩（各判官的 `v_j` 可以不同）是 `Prop4Post.lean` 的
`MultiNormalModel.pooled_moments`；本文件的 `integral_mutilde`、`cov_mutilde_mu`、`sd_mutilde` 是逐判官的等式。

-/
import JudgeFolio.Cor2

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace JudgeFolio

variable {Ω : Type*} [mΩ : MeasurableSpace Ω]

/-! ## 相关系数与两个不依赖模型的小引理 -/

/-- 相关系数 `corr(X, Y) = Cov(X, Y) / (sd(X)·sd(Y))`。 -/
def corr (X Y : Ω → ℝ) (P : Measure Ω) : ℝ :=
  cov[X, Y; P] / (Real.sqrt Var[X; P] * Real.sqrt Var[Y; P])

/-- 相关系数对第一个变量的正仿射变换不变：`corr(c + C·X, Y) = corr(X, Y)`，`C > 0`。 -/
theorem corr_const_add_mul {P : Measure Ω} [IsProbabilityMeasure P] {X : Ω → ℝ}
    (hX : Integrable X P) (Y : Ω → ℝ) (c : ℝ) {C : ℝ} (hC : 0 < C) :
    corr (fun ω => c + C * X ω) Y P = corr X Y P := by
  unfold corr
  rw [covariance_const_add_left (X := fun ω => C * X ω) (hX.const_mul C) c,
    covariance_const_mul_left,
    variance_const_add (X := fun ω => C * X ω) (hX.const_mul C).aestronglyMeasurable c,
    variance_const_mul, Real.sqrt_mul (sq_nonneg C), Real.sqrt_sq hC.le, mul_assoc,
    mul_div_mul_left _ _ hC.ne']

/-- 式 (8) 写成加权平均：`μ̃ = (1 − ω₀)·μ̂ + ω₀·μ⁰`，先验权重 `ω₀ = v/(v + v₀)`
（命题 3 (i)「the prior weight is v_j/(v_j+v_0)」）。与 `Cor2.lean` 的 `postMean_eq_weighted` 同一陈述，
在这里另证一遍，使命题 3 (i)、(ii) 的证明不引用 `Cor2.lean` 的定理（本文件仍 import 它，供 (iii) 用）。 -/
theorem postMean_weighted {v v0 : ℝ} (hv : 0 < v) (hv0 : 0 < v0) (muhat mu0 : ℝ) :
    postMean muhat mu0 v v0 = (1 - v / (v + v0)) * muhat + v / (v + v0) * mu0 := by
  have h : v + v0 ≠ 0 := (add_pos hv hv0).ne'
  unfold postMean
  field_simp
  ring

/-- 三个平方可积变量的线性组合的协方差（对第一个变量）。 -/
lemma cov_comb3_left {P : Measure Ω} [IsFiniteMeasure P] {X1 X2 X3 Y : Ω → ℝ}
    (h1 : MemLp X1 2 P) (h2 : MemLp X2 2 P) (h3 : MemLp X3 2 P) (hY : MemLp Y 2 P)
    (a1 a2 a3 : ℝ) :
    cov[a1 • X1 + a2 • X2 + a3 • X3, Y; P]
      = a1 * cov[X1, Y; P] + a2 * cov[X2, Y; P] + a3 * cov[X3, Y; P] := by
  rw [covariance_add_left ((h1.const_smul a1).add (h2.const_smul a2)) (h3.const_smul a3) hY,
    covariance_add_left (h1.const_smul a1) (h2.const_smul a2) hY]
  simp only [covariance_smul_left]

/-! ## 假设 (A1)：截面正态模型 -/

/-- 假设 (A1)：`μ = m + s·z*`，`ĝ = b·z* + √(1−b²)·u`，`μ̂ = μ + ξ`，其中 `z*, u ∼ N(0,1)`、
`ξ ∼ N(0,v)` 相互独立，`s > 0`，`b ∈ (−1,1)`（写成 `b² < 1`），`v > 0`。
三个随机变量另假设可测（见文件头）。 -/
structure NormalModel (Ω : Type*) [MeasurableSpace Ω] where
  /-- 概率测度。 -/
  P : Measure Ω
  /-- 标准化的真实技能 `z*`。 -/
  zstar : Ω → ℝ
  /-- 先验方向里与 `z*` 无关的部分 `u`。 -/
  u : Ω → ℝ
  /-- 揭开题上样本均值的噪声 `ξ`。 -/
  ξ : Ω → ℝ
  /-- 截面均值 `m`。 -/
  m : ℝ
  /-- 截面标准差 `s`。 -/
  s : ℝ
  /-- 先验方向的 IC `b`。 -/
  b : ℝ
  /-- 噪声方差 `v`。 -/
  v : ℝ
  hs : 0 < s
  hb : b ^ 2 < 1
  hv : 0 < v
  meas_zstar : Measurable zstar
  meas_u : Measurable u
  meas_ξ : Measurable ξ
  law_zstar : HasLaw zstar (gaussianReal 0 1) P
  law_u : HasLaw u (gaussianReal 0 1) P
  law_ξ : HasLaw ξ (gaussianReal 0 v.toNNReal) P
  indep : iIndepFun ![zstar, u, ξ] P

namespace NormalModel

variable (S : NormalModel Ω)

instance : IsProbabilityMeasure S.P := S.law_zstar.isProbabilityMeasure

/-- 真实均值 `μ = m + s·z*`。 -/
def mu : Ω → ℝ := fun ω => S.m + S.s * S.zstar ω

/-- 先验方向 `ĝ = b·z* + √(1−b²)·u`。 -/
def ghat : Ω → ℝ := fun ω => S.b * S.zstar ω + Real.sqrt (1 - S.b ^ 2) * S.u ω

/-- 揭开题上的样本均值 `μ̂ = μ + ξ`。 -/
def muhat : Ω → ℝ := fun ω => S.mu ω + S.ξ ω

/-- 式 (7) 的先验方差 `v₀ = s²(1−b²)`。 -/
def v0 : ℝ := S.s ^ 2 * (1 - S.b ^ 2)

/-- 先验权重 `ω₀ = v/(v + v₀)`。 -/
def w0 : ℝ := S.v / (S.v + S.v0)

/-- 式 (8) 的后验均值 `μ̃`，先验均值是式 (7) 的 `μ⁰ = m + s·b·ĝ`。 -/
def mutilde : Ω → ℝ :=
  fun ω => postMean (S.muhat ω) (S.m + S.s * S.b * S.ghat ω) S.v (S.s ^ 2 * (1 - S.b ^ 2))

/-- `σ(μ̂, ĝ)`：由 `ω ↦ (μ̂ ω, ĝ ω)` 生成的 σ-代数。 -/
@[reducible] def sigma : MeasurableSpace Ω :=
  MeasurableSpace.comap (fun ω => (S.muhat ω, S.ghat ω)) inferInstance

/-- 后验均值的误差 `μ − μ̃`。 -/
def resid : Ω → ℝ := fun ω => S.mu ω - S.mutilde ω

/-- 式 (A.5) 的 `z_S = (μ̂ − m)/(s√(1+κ₀/k))`。 -/
def zS (κ0 k : ℝ) : Ω → ℝ := fun ω => (S.muhat ω - S.m) / (S.s * Real.sqrt (1 + κ0 / k))

/-! ### 参数的基本事实 -/

lemma one_sub_sq_pos : 0 < 1 - S.b ^ 2 := sub_pos.2 S.hb

lemma v0_pos : 0 < S.v0 := mul_pos (pow_pos S.hs 2) S.one_sub_sq_pos

lemma sq_sqrt_one_sub : Real.sqrt (1 - S.b ^ 2) ^ 2 = 1 - S.b ^ 2 :=
  Real.sq_sqrt S.one_sub_sq_pos.le

lemma w0_mul : S.w0 * (S.v + S.s ^ 2 * (1 - S.b ^ 2)) = S.v := by
  have h : S.v + S.v0 ≠ 0 := (add_pos S.hv S.v0_pos).ne'
  have : S.w0 * (S.v + S.v0) = S.v := by unfold w0; field_simp
  simpa [v0] using this

/-! ### 二阶矩：`z*`、`u`、`ξ` 的仿射组合 -/

/-- 仿射组合 `c + a₁·z* + a₂·u + a₃·ξ`。模型里的每个量都是这种形式。 -/
def lin (c a1 a2 a3 : ℝ) : Ω → ℝ :=
  fun ω => c + (a1 * S.zstar ω + a2 * S.u ω + a3 * S.ξ ω)

lemma memLp_zstar : MemLp S.zstar 2 S.P :=
  S.law_zstar.memLp (memLp_id_gaussianReal' 2 (by simp))

lemma memLp_u : MemLp S.u 2 S.P :=
  S.law_u.memLp (memLp_id_gaussianReal' 2 (by simp))

lemma memLp_ξ : MemLp S.ξ 2 S.P :=
  S.law_ξ.memLp (memLp_id_gaussianReal' 2 (by simp))

lemma integral_zstar : ∫ ω, S.zstar ω ∂S.P = 0 := by
  rw [S.law_zstar.integral_eq, integral_id_gaussianReal]

lemma integral_u : ∫ ω, S.u ω ∂S.P = 0 := by
  rw [S.law_u.integral_eq, integral_id_gaussianReal]

lemma integral_ξ : ∫ ω, S.ξ ω ∂S.P = 0 := by
  rw [S.law_ξ.integral_eq, integral_id_gaussianReal]

lemma variance_zstar : Var[S.zstar; S.P] = 1 := by
  rw [S.law_zstar.variance_eq, variance_id_gaussianReal]; simp

lemma variance_u : Var[S.u; S.P] = 1 := by
  rw [S.law_u.variance_eq, variance_id_gaussianReal]; simp

lemma variance_ξ : Var[S.ξ; S.P] = S.v := by
  rw [S.law_ξ.variance_eq, variance_id_gaussianReal, Real.coe_toNNReal _ S.hv.le]

lemma cov_zstar_zstar : cov[S.zstar, S.zstar; S.P] = 1 := by
  rw [covariance_self S.memLp_zstar.aemeasurable, S.variance_zstar]

lemma cov_u_u : cov[S.u, S.u; S.P] = 1 := by
  rw [covariance_self S.memLp_u.aemeasurable, S.variance_u]

lemma cov_ξ_ξ : cov[S.ξ, S.ξ; S.P] = S.v := by
  rw [covariance_self S.memLp_ξ.aemeasurable, S.variance_ξ]

lemma cov_zstar_u : cov[S.zstar, S.u; S.P] = 0 :=
  (S.indep.indepFun (i := 0) (j := 1) (by decide)).covariance_eq_zero S.memLp_zstar S.memLp_u

lemma cov_zstar_ξ : cov[S.zstar, S.ξ; S.P] = 0 :=
  (S.indep.indepFun (i := 0) (j := 2) (by decide)).covariance_eq_zero S.memLp_zstar S.memLp_ξ

lemma cov_u_ξ : cov[S.u, S.ξ; S.P] = 0 :=
  (S.indep.indepFun (i := 1) (j := 2) (by decide)).covariance_eq_zero S.memLp_u S.memLp_ξ

lemma cov_u_zstar : cov[S.u, S.zstar; S.P] = 0 := by rw [covariance_comm, S.cov_zstar_u]

lemma cov_ξ_zstar : cov[S.ξ, S.zstar; S.P] = 0 := by rw [covariance_comm, S.cov_zstar_ξ]

lemma cov_ξ_u : cov[S.ξ, S.u; S.P] = 0 := by rw [covariance_comm, S.cov_u_ξ]

lemma memLp_comb (a1 a2 a3 : ℝ) : MemLp (a1 • S.zstar + a2 • S.u + a3 • S.ξ) 2 S.P :=
  ((S.memLp_zstar.const_smul a1).add (S.memLp_u.const_smul a2)).add (S.memLp_ξ.const_smul a3)

lemma lin_eq (c a1 a2 a3 : ℝ) :
    S.lin c a1 a2 a3 = fun ω => c + (a1 • S.zstar + a2 • S.u + a3 • S.ξ) ω := by
  funext ω
  simp [lin]

lemma memLp_lin (c a1 a2 a3 : ℝ) : MemLp (S.lin c a1 a2 a3) 2 S.P := by
  rw [lin_eq]
  exact (memLp_const c).add (S.memLp_comb a1 a2 a3)

lemma integrable_lin (c a1 a2 a3 : ℝ) : Integrable (S.lin c a1 a2 a3) S.P :=
  (S.memLp_lin c a1 a2 a3).integrable one_le_two

/-- `E[c + a₁z* + a₂u + a₃ξ] = c`。 -/
lemma integral_lin (c a1 a2 a3 : ℝ) : ∫ ω, S.lin c a1 a2 a3 ω ∂S.P = c := by
  have hz := S.memLp_zstar.integrable one_le_two
  have hu := S.memLp_u.integrable one_le_two
  have hξ := S.memLp_ξ.integrable one_le_two
  have h1 : Integrable (fun ω => a1 * S.zstar ω) S.P := hz.const_mul a1
  have h2 : Integrable (fun ω => a2 * S.u ω) S.P := hu.const_mul a2
  have h3 : Integrable (fun ω => a3 * S.ξ ω) S.P := hξ.const_mul a3
  have h12 : Integrable (fun ω => a1 * S.zstar ω + a2 * S.u ω) S.P := h1.add h2
  have h123 : Integrable (fun ω => a1 * S.zstar ω + a2 * S.u ω + a3 * S.ξ ω) S.P := h12.add h3
  unfold lin
  rw [integral_add (integrable_const c) h123, integral_add h12 h3, integral_add h1 h2,
    integral_const_mul, integral_const_mul, integral_const_mul,
    S.integral_zstar, S.integral_u, S.integral_ξ]
  simp

/-- `Cov(c + a₁z* + a₂u + a₃ξ, d + b₁z* + b₂u + b₃ξ) = a₁b₁ + a₂b₂ + a₃b₃v`。 -/
lemma cov_lin (c a1 a2 a3 d b1 b2 b3 : ℝ) :
    cov[S.lin c a1 a2 a3, S.lin d b1 b2 b3; S.P] = a1 * b1 + a2 * b2 + a3 * b3 * S.v := by
  have hz := S.memLp_zstar
  have hu := S.memLp_u
  have hξ := S.memLp_ξ
  rw [lin_eq, lin_eq,
    covariance_const_add_left ((S.memLp_comb a1 a2 a3).integrable one_le_two),
    covariance_const_add_right ((S.memLp_comb b1 b2 b3).integrable one_le_two),
    cov_comb3_left hz hu hξ (S.memLp_comb b1 b2 b3),
    covariance_comm S.zstar, covariance_comm S.u, covariance_comm S.ξ,
    cov_comb3_left hz hu hξ hz, cov_comb3_left hz hu hξ hu, cov_comb3_left hz hu hξ hξ,
    S.cov_zstar_zstar, S.cov_u_u, S.cov_ξ_ξ, S.cov_zstar_u, S.cov_zstar_ξ, S.cov_u_ξ,
    S.cov_u_zstar, S.cov_ξ_zstar, S.cov_ξ_u]
  ring

/-- `Var(c + a₁z* + a₂u + a₃ξ) = a₁² + a₂² + a₃²v`。 -/
lemma variance_lin (c a1 a2 a3 : ℝ) :
    Var[S.lin c a1 a2 a3; S.P] = a1 ^ 2 + a2 ^ 2 + a3 ^ 2 * S.v := by
  rw [← covariance_self (S.memLp_lin c a1 a2 a3).aemeasurable, cov_lin]
  ring

lemma zstar_eq_lin : S.zstar = S.lin 0 1 0 0 := by
  funext ω; simp [lin]

lemma mu_eq_lin : S.mu = S.lin S.m S.s 0 0 := by
  funext ω; simp [lin, mu]

lemma ghat_eq_lin : S.ghat = S.lin 0 S.b (Real.sqrt (1 - S.b ^ 2)) 0 := by
  funext ω; simp [lin, ghat]

lemma muhat_eq_lin : S.muhat = S.lin S.m S.s 0 1 := by
  funext ω; simp [lin, muhat, mu]; ring

/-- 命题 3 (i)：`μ̃ = (1 − ω₀)·μ̂ + ω₀·μ⁰`，先验权重 `ω₀ = v/(v + v₀)`。 -/
theorem mutilde_eq_weighted (ω : Ω) :
    S.mutilde ω = (1 - S.w0) * S.muhat ω + S.w0 * (S.m + S.s * S.b * S.ghat ω) := by
  have := postMean_weighted S.hv S.v0_pos (S.muhat ω) (S.m + S.s * S.b * S.ghat ω)
  simpa [mutilde, w0, v0] using this

lemma mutilde_eq_lin :
    S.mutilde = S.lin S.m (S.s * (1 - S.w0 * (1 - S.b ^ 2)))
      (S.w0 * S.s * S.b * Real.sqrt (1 - S.b ^ 2)) (1 - S.w0) := by
  funext ω
  rw [S.mutilde_eq_weighted]
  simp only [lin, muhat, mu, ghat]
  ring

lemma resid_eq_lin :
    S.resid = S.lin 0 (S.w0 * S.s * (1 - S.b ^ 2))
      (-(S.w0 * S.s * S.b * Real.sqrt (1 - S.b ^ 2))) (-(1 - S.w0)) := by
  funext ω
  simp only [resid, S.mutilde_eq_lin, lin, mu]
  ring

lemma measurable_lin (c a1 a2 a3 : ℝ) : Measurable (S.lin c a1 a2 a3) := by
  have := S.meas_zstar
  have := S.meas_u
  have := S.meas_ξ
  unfold lin
  fun_prop

/-! ### 联合正态与独立性 -/

/-- 独立的正态变量 `(z*, u, ξ)` 联合正态。 -/
lemma hasGaussianLaw_vec :
    HasGaussianLaw (fun ω i => (![S.zstar, S.u, S.ξ] : Fin 3 → Ω → ℝ) i ω) S.P := by
  refine iIndepFun.hasGaussianLaw (fun i => ?_) S.indep
  fin_cases i
  · exact S.law_zstar.hasGaussianLaw
  · exact S.law_u.hasGaussianLaw
  · exact S.law_ξ.hasGaussianLaw

/-- 线性泛函 `x ↦ a₁x₀ + a₂x₁ + a₃x₂`。 -/
def linForm (a1 a2 a3 : ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ :=
  a1 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) 0
    + a2 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) 1
    + a3 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) 2

/-- `(z*, u, ξ)` 的三个线性组合联合正态。 -/
lemma hasGaussianLaw_lin3 (a1 a2 a3 b1 b2 b3 c1 c2 c3 : ℝ) :
    HasGaussianLaw
      (fun ω => (S.lin 0 a1 a2 a3 ω, (S.lin 0 b1 b2 b3 ω, S.lin 0 c1 c2 c3 ω))) S.P := by
  have h := S.hasGaussianLaw_vec.map
    ((linForm a1 a2 a3).prod ((linForm b1 b2 b3).prod (linForm c1 c2 c3)))
  convert h using 1
  funext ω
  simp [lin, linForm]

/-- 联合正态下协方差为零推出独立：`(z*, u, ξ)` 的线性组合 `X` 与另两个线性组合 `Y₁`、`Y₂`
都不相关，则 `X` 与 `(Y₁, Y₂)` 独立。 -/
lemma indepFun_lin (a1 a2 a3 b1 b2 b3 c1 c2 c3 : ℝ)
    (h1 : a1 * b1 + a2 * b2 + a3 * b3 * S.v = 0)
    (h2 : a1 * c1 + a2 * c2 + a3 * c3 * S.v = 0) :
    IndepFun (S.lin 0 a1 a2 a3) (fun ω => (S.lin 0 b1 b2 b3 ω, S.lin 0 c1 c2 c3 ω)) S.P := by
  refine (S.hasGaussianLaw_lin3 a1 a2 a3 b1 b2 b3 c1 c2 c3).indepFun_of_covariance_strongDual
    fun L₁ L₂ => ?_
  have e1 : L₁ ∘ S.lin 0 a1 a2 a3 = S.lin 0 (L₁ 1 * a1) (L₁ 1 * a2) (L₁ 1 * a3) := by
    funext ω
    have h : L₁ (S.lin 0 a1 a2 a3 ω) = S.lin 0 a1 a2 a3 ω * L₁ 1 := by
      simpa using L₁.map_smul (S.lin 0 a1 a2 a3 ω) 1
    rw [Function.comp_apply, h]
    simp only [lin]
    ring
  have e2 : (L₂ ∘ fun ω => (S.lin 0 b1 b2 b3 ω, S.lin 0 c1 c2 c3 ω))
      = S.lin 0 (L₂ (1, 0) * b1 + L₂ (0, 1) * c1) (L₂ (1, 0) * b2 + L₂ (0, 1) * c2)
          (L₂ (1, 0) * b3 + L₂ (0, 1) * c3) := by
    funext ω
    have h : ∀ x y : ℝ, L₂ (x, y) = x * L₂ (1, 0) + y * L₂ (0, 1) := by
      intro x y
      have hxy : ((x, y) : ℝ × ℝ) = x • ((1, 0) : ℝ × ℝ) + y • ((0, 1) : ℝ × ℝ) := by simp
      rw [hxy, map_add, map_smul, map_smul]
      simp
    rw [Function.comp_apply, h]
    simp only [lin]
    ring
  rw [e1, e2, cov_lin]
  linear_combination L₁ 1 * L₂ (1, 0) * h1 + L₁ 1 * L₂ (0, 1) * h2

/-! ### 可测性 -/

lemma measurable_muhat : Measurable S.muhat := by
  rw [muhat_eq_lin]; exact S.measurable_lin _ _ _ _

lemma measurable_ghat : Measurable S.ghat := by
  rw [ghat_eq_lin]; exact S.measurable_lin _ _ _ _

lemma sigma_le : S.sigma ≤ mΩ :=
  (S.measurable_muhat.prodMk S.measurable_ghat).comap_le

/-- `μ̃` 关于 `σ(μ̂, ĝ)` 可测。 -/
lemma stronglyMeasurable_mutilde : StronglyMeasurable[S.sigma] S.mutilde := by
  have hg : Measurable fun p : ℝ × ℝ =>
      postMean p.1 (S.m + S.s * S.b * p.2) S.v (S.s ^ 2 * (1 - S.b ^ 2)) := by
    unfold postMean
    fun_prop
  have hpair : Measurable[S.sigma] fun ω => (S.muhat ω, S.ghat ω) := comap_measurable _
  exact (hg.comp hpair).stronglyMeasurable

/-! ## T1：命题 3 (i) -/

/-- 命题 3 (i) 的关键一步：后验均值的误差 `μ − μ̃` 与 `(μ̂, ĝ)` 独立。
`(μ − μ̃, μ̂ − m, ĝ)` 是独立正态向量 `(z*, u, ξ)` 的线性像，所以联合正态；
`Cov(μ − μ̃, μ̂) = Cov(μ − μ̃, ĝ) = 0`，于是独立。 -/
theorem indepFun_resid : IndepFun S.resid (fun ω => (S.muhat ω, S.ghat ω)) S.P := by
  have h := S.indepFun_lin (S.w0 * S.s * (1 - S.b ^ 2))
    (-(S.w0 * S.s * S.b * Real.sqrt (1 - S.b ^ 2))) (-(1 - S.w0))
    S.s 0 1 S.b (Real.sqrt (1 - S.b ^ 2)) 0
    (by linear_combination S.w0_mul)
    (by linear_combination (-(S.w0 * S.s * S.b)) * S.sq_sqrt_one_sub)
  have hψ : Measurable fun p : ℝ × ℝ => (S.m + p.1, p.2) := by fun_prop
  have h' := h.comp measurable_id hψ
  have e : ((fun p : ℝ × ℝ => (S.m + p.1, p.2)) ∘ fun ω =>
      (S.lin 0 S.s 0 1 ω, S.lin 0 S.b (Real.sqrt (1 - S.b ^ 2)) 0 ω))
      = fun ω => (S.muhat ω, S.ghat ω) := by
    funext ω
    simp [muhat_eq_lin, ghat_eq_lin, lin]
  rw [← S.resid_eq_lin, e, Function.id_comp] at h'
  exact h'

/-- 误差 `μ − μ̃` 生成的 σ-代数与 `σ(μ̂, ĝ)` 独立。 -/
lemma indep_resid_sigma :
    Indep (MeasurableSpace.comap S.resid inferInstance) S.sigma S.P :=
  (IndepFun_iff_Indep _ _ _).1 S.indepFun_resid

lemma measurable_resid : Measurable S.resid := by
  rw [resid_eq_lin]; exact S.measurable_lin _ _ _ _

lemma integral_resid : ∫ ω, S.resid ω ∂S.P = 0 := by
  rw [resid_eq_lin, integral_lin]

/-- 误差的条件期望为零：`E[μ − μ̃ ∣ μ̂, ĝ] = 0` a.e.。 -/
lemma condExp_resid : S.P[S.resid | S.sigma] =ᵐ[S.P] 0 := by
  have h := condExp_indep_eq (μ := S.P) (f := S.resid) S.measurable_resid.comap_le S.sigma_le
    (comap_measurable S.resid).stronglyMeasurable S.indep_resid_sigma
  rw [S.integral_resid] at h
  exact h

/-- **命题 3 (i)**（式 (A.3)）：(A1) 下 `E[μ ∣ μ̂, ĝ] = μ̃` a.e.，`μ̃` 是式 (8) 的后验均值。 -/
theorem condExp_mu : S.P[S.mu | S.sigma] =ᵐ[S.P] S.mutilde := by
  have hdecomp : S.mu = S.mutilde + S.resid := by
    funext ω; simp [resid]
  have hmt : Integrable S.mutilde S.P := by
    rw [mutilde_eq_lin]; exact S.integrable_lin _ _ _ _
  have hres : Integrable S.resid S.P := by
    rw [resid_eq_lin]; exact S.integrable_lin _ _ _ _
  have hself : S.P[S.mutilde | S.sigma] = S.mutilde :=
    condExp_of_stronglyMeasurable S.sigma_le S.stronglyMeasurable_mutilde hmt
  rw [hdecomp]
  refine (condExp_add hmt hres S.sigma).trans ?_
  rw [hself]
  filter_upwards [S.condExp_resid] with ω hω
  simp [hω]

/-! ## T2：命题 3 (ii) -/

/-- 命题 3 (ii)：`μ̃` 的截面均值是 `m`（`E μ̃ = E μ = m`）。 -/
theorem integral_mutilde : ∫ ω, S.mutilde ω ∂S.P = S.m := by
  rw [mutilde_eq_lin, integral_lin]

/-- `E μ = m`。 -/
theorem integral_mu : ∫ ω, S.mu ω ∂S.P = S.m := by
  rw [mu_eq_lin, integral_lin]

/-- `Var(μ) = s²`。 -/
theorem variance_mu : Var[S.mu; S.P] = S.s ^ 2 := by
  rw [mu_eq_lin, variance_lin]
  ring

/-- 命题 3 (ii) 的证明里的 `Cov(μ̃, μ) = Var(μ̃)`。 -/
theorem cov_mutilde_mu : cov[S.mutilde, S.mu; S.P] = Var[S.mutilde; S.P] := by
  rw [mutilde_eq_lin, mu_eq_lin, cov_lin, variance_lin]
  linear_combination (1 - S.w0) * S.w0_mul
    - S.w0 ^ 2 * S.s ^ 2 * S.b ^ 2 * S.sq_sqrt_one_sub

/-- `μ = m + s·z*`、`s > 0`，所以任何 `X` 与 `μ` 的相关系数等于它与 `z*` 的相关系数：
两种写法的 IC 是同一个量。 -/
theorem corr_mu (X : Ω → ℝ) : corr X S.mu S.P = corr X S.zstar S.P := by
  have hmu : S.mu = fun ω => S.m + S.s * S.zstar ω := rfl
  unfold corr
  rw [S.variance_mu, S.variance_zstar, Real.sqrt_sq S.hs.le, Real.sqrt_one, hmu,
    covariance_const_add_right (Y := fun ω => S.s * S.zstar ω)
      ((S.memLp_zstar.integrable one_le_two).const_mul _),
    covariance_const_mul_right, mul_one, mul_comm S.s, mul_div_mul_right _ _ S.hs.ne']

/-- **命题 3 (ii)**：`sd(μ̃) = IC(μ̃)·s`，IC 写成 `corr(μ̃, μ)`。 -/
theorem sd_mutilde : Real.sqrt Var[S.mutilde; S.P] = corr S.mutilde S.mu S.P * S.s := by
  unfold corr
  rw [S.cov_mutilde_mu, S.variance_mu, Real.sqrt_sq S.hs.le, ← div_div, Real.div_sqrt,
    div_mul_cancel₀ _ S.hs.ne']

/-- **命题 3 (ii)**：`sd(μ̃) = IC(μ̃)·s`，IC 写成 `corr(μ̃, z*)`。 -/
theorem sd_mutilde' : Real.sqrt Var[S.mutilde; S.P] = corr S.mutilde S.zstar S.P * S.s := by
  rw [← S.corr_mu, S.sd_mutilde]

/-! ## T3：式 (A.5) 与命题 3 (iii) -/

section A2

variable {κ0 k : ℝ}

lemma sqrtPsi_pos (hκ : 0 < κ0) (hk : 0 < k) : 0 < Real.sqrt (psi k κ0) :=
  Real.sqrt_pos.2 (by unfold psi; positivity)

lemma sqrtPsi_lt_one (hκ : 0 < κ0) (hk : 0 < k) : Real.sqrt (psi k κ0) < 1 := by
  rw [Real.sqrt_lt' one_pos, one_pow]
  unfold psi
  rw [div_lt_one (by positivity)]
  linarith

lemma sqrtPsi_sq_mul (hκ : 0 < κ0) (hk : 0 < k) :
    Real.sqrt (psi k κ0) ^ 2 * (1 + κ0 / k) = 1 := by
  rw [Real.sq_sqrt (by unfold psi; positivity)]
  have : k + κ0 ≠ 0 := by positivity
  unfold psi
  field_simp

lemma sqrtPsi_mul_sqrt (hκ : 0 < κ0) (hk : 0 < k) :
    Real.sqrt (psi k κ0) * Real.sqrt (1 + κ0 / k) = 1 := by
  have h : psi k κ0 * (1 + κ0 / k) = 1 := by
    have : k + κ0 ≠ 0 := by positivity
    unfold psi
    field_simp
  rw [← Real.sqrt_mul (by unfold psi; positivity), h, Real.sqrt_one]

lemma sqrt_one_add_pos (hκ : 0 < κ0) (hk : 0 < k) : 0 < Real.sqrt (1 + κ0 / k) :=
  Real.sqrt_pos.2 (by positivity)

/-- `a = √ψ_k = 1/√(1+κ₀/k)`。 -/
lemma sqrtPsi_eq (hκ : 0 < κ0) (hk : 0 < k) :
    Real.sqrt (psi k κ0) = 1 / Real.sqrt (1 + κ0 / k) :=
  eq_div_of_mul_eq (sqrt_one_add_pos hκ hk).ne' (sqrtPsi_mul_sqrt hκ hk)

/-- (A2) `v = κ₀s²/k` 下 `(x/s)²·v = x²·κ₀/k`。 -/
lemma sq_div_mul_v (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) (x : ℝ) :
    (x / S.s) ^ 2 * S.v = x ^ 2 * (κ0 / k) := by
  have := S.hs.ne'
  rw [hA2]
  field_simp

/-- `μ̂ = m + s√(1+κ₀/k)·z_S`。 -/
lemma muhat_eq_zS (hκ : 0 < κ0) (hk : 0 < k) (ω : Ω) :
    S.muhat ω = S.m + S.s * Real.sqrt (1 + κ0 / k) * S.zS κ0 k ω := by
  have := S.hs.ne'
  have := (sqrt_one_add_pos hκ hk).ne'
  unfold zS
  field_simp
  ring

/-- 式 (A.5)：`z_S = a·z* + (a/s)·ξ`，`a = √ψ_k`。 -/
lemma zS_eq_lin (hκ : 0 < κ0) (hk : 0 < k) :
    S.zS κ0 k = S.lin 0 (Real.sqrt (psi k κ0)) 0 (Real.sqrt (psi k κ0) / S.s) := by
  have := S.hs.ne'
  have := (sqrt_one_add_pos hκ hk).ne'
  funext ω
  rw [sqrtPsi_eq hκ hk]
  simp only [zS, muhat, mu, lin]
  field_simp
  ring

lemma cov_lin_zstar (c a1 a2 a3 : ℝ) : cov[S.lin c a1 a2 a3, S.zstar; S.P] = a1 := by
  have h := S.cov_lin c a1 a2 a3 0 1 0 0
  rw [← zstar_eq_lin] at h
  rw [h]
  ring

/-- `corr(c + a₁z* + a₂u + a₃ξ, z*) = a₁/√(a₁² + a₂² + a₃²v)`。 -/
lemma corr_lin_zstar (c a1 a2 a3 : ℝ) :
    corr (S.lin c a1 a2 a3) S.zstar S.P = a1 / Real.sqrt (a1 ^ 2 + a2 ^ 2 + a3 ^ 2 * S.v) := by
  unfold corr
  rw [S.variance_zstar, S.variance_lin, Real.sqrt_one, mul_one, S.cov_lin_zstar]

/-- 式 (A.5)：`Var(ĝ) = 1`。 -/
theorem variance_ghat : Var[S.ghat; S.P] = 1 := by
  rw [ghat_eq_lin, variance_lin]
  linear_combination S.sq_sqrt_one_sub

/-- 式 (A.5)：`Cov(ĝ, z*) = b`。 -/
theorem cov_ghat_zstar : cov[S.ghat, S.zstar; S.P] = S.b := by
  rw [ghat_eq_lin, cov_lin_zstar]

/-- 命题 3 (iii)：`ĝ` 的 IC 是 `b`（只用 (A1)）。 -/
theorem corr_ghat_zstar : corr S.ghat S.zstar S.P = S.b := by
  unfold corr
  rw [S.variance_ghat, S.variance_zstar, S.cov_ghat_zstar, Real.sqrt_one, mul_one, div_one]

/-- 式 (A.5)：`Var(z_S) = 1`。 -/
theorem variance_zS (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) :
    Var[S.zS κ0 k; S.P] = 1 := by
  rw [S.zS_eq_lin hκ hk, variance_lin, S.sq_div_mul_v hk hA2]
  linear_combination sqrtPsi_sq_mul hκ hk

/-- 式 (A.5)：`Cov(z_S, z*) = a`，`a = √ψ_k`。 -/
theorem cov_zS_zstar (hκ : 0 < κ0) (hk : 0 < k) :
    cov[S.zS κ0 k, S.zstar; S.P] = Real.sqrt (psi k κ0) := by
  rw [S.zS_eq_lin hκ hk, cov_lin_zstar]

/-- 式 (A.5)：`Cov(z_S, ĝ) = a·b`。 -/
theorem cov_zS_ghat (hκ : 0 < κ0) (hk : 0 < k) :
    cov[S.zS κ0 k, S.ghat; S.P] = Real.sqrt (psi k κ0) * S.b := by
  rw [S.zS_eq_lin hκ hk, ghat_eq_lin, cov_lin]
  ring

/-- 命题 3 (iii)：(A2) 下 `μ̂` 的 IC 是 `a = √ψ_k`。 -/
theorem corr_muhat_zstar (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) :
    corr S.muhat S.zstar S.P = Real.sqrt (psi k κ0) := by
  have hs := S.hs.ne'
  have hq := (sqrt_one_add_pos hκ hk).ne'
  have hvar : S.s ^ 2 + 0 ^ 2 + 1 ^ 2 * S.v = S.s ^ 2 * (1 + κ0 / k) := by
    rw [hA2]
    field_simp
    ring
  rw [muhat_eq_lin, corr_lin_zstar, hvar, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq S.hs.le,
    sqrtPsi_eq hκ hk]
  field_simp

/-- `c + d₁·z_S + d₂·ĝ` 的 IC：`corr(c + d₁z_S + d₂ĝ, z*) = icLin a b d₁ d₂`。 -/
theorem corr_zS_ghat_comb (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k)
    (c d1 d2 : ℝ) :
    corr (fun ω => c + d1 * S.zS κ0 k ω + d2 * S.ghat ω) S.zstar S.P
      = icLin (Real.sqrt (psi k κ0)) S.b d1 d2 := by
  have e : (fun ω => c + d1 * S.zS κ0 k ω + d2 * S.ghat ω)
      = S.lin c (d1 * Real.sqrt (psi k κ0) + d2 * S.b) (d2 * Real.sqrt (1 - S.b ^ 2))
          (d1 * Real.sqrt (psi k κ0) / S.s) := by
    funext ω
    rw [S.zS_eq_lin hκ hk, ghat_eq_lin]
    simp only [lin]
    ring
  have hvar : (d1 * Real.sqrt (psi k κ0) + d2 * S.b) ^ 2 + (d2 * Real.sqrt (1 - S.b ^ 2)) ^ 2
      + (d1 * Real.sqrt (psi k κ0) / S.s) ^ 2 * S.v
      = d1 ^ 2 + d2 ^ 2 + 2 * d1 * d2 * Real.sqrt (psi k κ0) * S.b := by
    rw [S.sq_div_mul_v hk hA2]
    linear_combination d1 ^ 2 * sqrtPsi_sq_mul hκ hk + d2 ^ 2 * S.sq_sqrt_one_sub
  rw [e, corr_lin_zstar, hvar]
  rfl

/-- **式 (A.5)**：`IC(z(γ)) = corr(z_S + γ·ĝ, z*) = (a + γb)/√(1 + γ² + 2γab)`。 -/
theorem corr_zS_add_smul_ghat (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k)
    (γ : ℝ) :
    corr (S.zS κ0 k + γ • S.ghat) S.zstar S.P = icComb (Real.sqrt (psi k κ0)) S.b γ := by
  have e : (S.zS κ0 k + γ • S.ghat) = fun ω => 0 + 1 * S.zS κ0 k ω + γ * S.ghat ω := by
    funext ω
    simp
  rw [e, S.corr_zS_ghat_comb hκ hk hA2]
  simp [icLin, icComb]

/-- 推论 2 (i) 的随机变量形式：`μ̃ = m + C·(z_S + γ(k)·ĝ)`，`C > 0`。引用 `cor2_i`。 -/
theorem mutilde_eq_direction (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) :
    ∃ C : ℝ, 0 < C ∧
      S.mutilde = fun ω => S.m + C * (S.zS κ0 k ω + gammaK S.b κ0 k * S.ghat ω) := by
  obtain ⟨C, hC, h⟩ := cor2_i (m := S.m) S.hs S.hb hκ hk
  refine ⟨C, hC, ?_⟩
  funext ω
  have h1 := h (S.zS κ0 k ω) (S.ghat ω)
  rw [← S.muhat_eq_zS hκ hk, ← hA2] at h1
  unfold mutilde
  linarith

/-- **命题 3 (iii)**：(A2) 下 `IC(μ̃) = icComb a b γ(k)`，即后验均值的 IC 等于合成方向
`z_S + γ(k)·ĝ` 的 IC。引用 `cor2_i`。 -/
theorem corr_mutilde_zstar (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) :
    corr S.mutilde S.zstar S.P
      = icComb (Real.sqrt (psi k κ0)) S.b (gammaK S.b κ0 k) := by
  obtain ⟨C, hC, e⟩ := S.mutilde_eq_direction hκ hk hA2
  have hint : Integrable (fun ω => S.zS κ0 k ω + gammaK S.b κ0 k * S.ghat ω) S.P := by
    have hz : Integrable (S.zS κ0 k) S.P := by
      rw [S.zS_eq_lin hκ hk]; exact S.integrable_lin _ _ _ _
    have hg : Integrable S.ghat S.P := by
      rw [ghat_eq_lin]; exact S.integrable_lin _ _ _ _
    exact hz.add (hg.const_mul _)
  have e2 : (fun ω => S.zS κ0 k ω + gammaK S.b κ0 k * S.ghat ω)
      = S.zS κ0 k + gammaK S.b κ0 k • S.ghat := by
    funext ω
    simp
  rw [e, corr_const_add_mul hint _ _ hC, e2, S.corr_zS_add_smul_ghat hκ hk hA2]

/-- **命题 3 (iii)**：`P(IC(μ̃)) = P(a) + P(b)`，`a = √ψ_k`。
引用 `cor2_i`、`gammaStar_eq_gammaK`、`prec_icComb_gammaStar`。 -/
theorem prec_corr_mutilde (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) :
    prec (corr S.mutilde S.zstar S.P) = prec (Real.sqrt (psi k κ0)) + prec S.b := by
  rw [S.corr_mutilde_zstar hκ hk hA2, ← gammaStar_eq_gammaK hκ hk]
  exact prec_icComb_gammaStar (sqrtPsi_pos hκ hk) (sqrtPsi_lt_one hκ hk) S.hb

/-- `μ̂` 与 `ĝ` 的线性组合的 IC：`corr(c₁μ̂ + c₂ĝ, z*) = icLin a b (c₁·s·√(1+κ₀/k)) c₂`。 -/
theorem corr_linComb (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k)
    (c1 c2 : ℝ) :
    corr (c1 • S.muhat + c2 • S.ghat) S.zstar S.P
      = icLin (Real.sqrt (psi k κ0)) S.b (c1 * S.s * Real.sqrt (1 + κ0 / k)) c2 := by
  have e : (c1 • S.muhat + c2 • S.ghat) = fun ω =>
      c1 * S.m + c1 * S.s * Real.sqrt (1 + κ0 / k) * S.zS κ0 k ω + c2 * S.ghat ω := by
    funext ω
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [S.muhat_eq_zS hκ hk ω]
    ring
  rw [e, S.corr_zS_ghat_comb hκ hk hA2]

/-- **命题 3 (iii)**：在 `μ̂` 与 `ĝ` 的全部线性组合里 `μ̃` 的 IC 最大。
引用 `cor2_i`、`gammaStar_eq_gammaK`、`icLin_le`。 -/
theorem corr_linComb_le (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k)
    (c1 c2 : ℝ) :
    corr (c1 • S.muhat + c2 • S.ghat) S.zstar S.P ≤ corr S.mutilde S.zstar S.P := by
  rw [S.corr_linComb hκ hk hA2, S.corr_mutilde_zstar hκ hk hA2, ← gammaStar_eq_gammaK hκ hk]
  exact icLin_le (sqrtPsi_pos hκ hk) (sqrtPsi_lt_one hκ hk) S.hb _ _

/-- **式 (A.6) 的比例式**：(A1)、(A2) 下 `E[z* ∣ μ̂, ĝ] = C·(z_S + γ*·ĝ)` a.e.，`C > 0`，
`γ* = [b/(1−b²)] / [a/(1−a²)]`、`a = √ψ_k`。由 `condExp_mu` 与 `mutilde_eq_direction` 得到
（`z* = (μ − m)/s`）。式 (A.6) 第一个等号（精度加权的写法）没有单独成条。 -/
theorem condExp_zstar (hκ : 0 < κ0) (hk : 0 < k) (hA2 : S.v = κ0 * S.s ^ 2 / k) :
    ∃ C : ℝ, 0 < C ∧ S.P[S.zstar | S.sigma] =ᵐ[S.P]
      fun ω => C * (S.zS κ0 k ω + gammaStar (Real.sqrt (psi k κ0)) S.b * S.ghat ω) := by
  obtain ⟨C, hC, e⟩ := S.mutilde_eq_direction hκ hk hA2
  refine ⟨C / S.s, div_pos hC S.hs, ?_⟩
  have hs := S.hs.ne'
  have hz : S.zstar = S.s⁻¹ • S.mu - fun _ => S.s⁻¹ * S.m := by
    funext ω
    simp only [NormalModel.mu, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    field_simp
    ring
  have hmu : Integrable S.mu S.P := by
    rw [NormalModel.mu_eq_lin]; exact S.integrable_lin _ _ _ _
  rw [hz]
  have h1 := condExp_sub (μ := S.P) (hmu.smul S.s⁻¹) (integrable_const (S.s⁻¹ * S.m)) S.sigma
  have h2 := condExp_smul (μ := S.P) S.s⁻¹ S.mu S.sigma
  have h3 : S.P[fun _ : Ω => S.s⁻¹ * S.m | S.sigma] = fun _ => S.s⁻¹ * S.m :=
    condExp_const S.sigma_le _
  filter_upwards [h1, h2, S.condExp_mu] with ω a1 a2 a3
  rw [a1, Pi.sub_apply, a2, Pi.smul_apply, a3, h3, e, gammaStar_eq_gammaK hκ hk]
  simp only [smul_eq_mul]
  field_simp
  ring

end A2

/-! ## T4：命题 3 (i) 的后半句（均方误差最小） -/

/-- **命题 3 (i)**：`μ̃` 是均方误差最小的估计——对任何关于 `σ(μ̂, ĝ)` 可测且平方可积的 `f`，
`E(μ − μ̃)² ≤ E(μ − f)²`。 -/
theorem mmse {f : Ω → ℝ} (hf : StronglyMeasurable[S.sigma] f) (hf2 : MemLp f 2 S.P) :
    ∫ ω, (S.mu ω - S.mutilde ω) ^ 2 ∂S.P ≤ ∫ ω, (S.mu ω - f ω) ^ 2 ∂S.P := by
  have hgσ : StronglyMeasurable[S.sigma] (fun ω => S.mutilde ω - f ω) :=
    S.stronglyMeasurable_mutilde.sub hf
  have hmt2 : MemLp S.mutilde 2 S.P := by
    rw [mutilde_eq_lin]; exact S.memLp_lin _ _ _ _
  have hres2 : MemLp S.resid 2 S.P := by
    rw [resid_eq_lin]; exact S.memLp_lin _ _ _ _
  have hg2 : MemLp (fun ω => S.mutilde ω - f ω) 2 S.P := hmt2.sub hf2
  have hind : IndepFun S.resid (fun ω => S.mutilde ω - f ω) S.P := by
    rw [IndepFun_iff_Indep]
    exact indep_of_indep_of_le_right S.indep_resid_sigma hgσ.measurable.comap_le
  have hcross : ∫ ω, S.resid ω * (S.mutilde ω - f ω) ∂S.P = 0 := by
    rw [hind.integral_fun_mul_eq_mul_integral hres2.aestronglyMeasurable
      hg2.aestronglyMeasurable, S.integral_resid, zero_mul]
  have hexp : ∀ ω, (S.mu ω - f ω) ^ 2
      = S.resid ω ^ 2 + (2 * (S.resid ω * (S.mutilde ω - f ω)) + (S.mutilde ω - f ω) ^ 2) := by
    intro ω
    simp only [resid]
    ring
  have hsq1 : Integrable (fun ω => S.resid ω ^ 2) S.P := hres2.integrable_sq
  have hsq2 : Integrable (fun ω => (S.mutilde ω - f ω) ^ 2) S.P := hg2.integrable_sq
  have hmul : Integrable (fun ω => S.resid ω * (S.mutilde ω - f ω)) S.P :=
    hres2.integrable_mul hg2
  have hmul2 : Integrable (fun ω => 2 * (S.resid ω * (S.mutilde ω - f ω))) S.P :=
    hmul.const_mul 2
  have hsum : Integrable
      (fun ω => 2 * (S.resid ω * (S.mutilde ω - f ω)) + (S.mutilde ω - f ω) ^ 2) S.P :=
    hmul2.add hsq2
  have hsplit : ∫ ω, (S.mu ω - f ω) ^ 2 ∂S.P
      = ∫ ω, S.resid ω ^ 2 ∂S.P + ∫ ω, (S.mutilde ω - f ω) ^ 2 ∂S.P := by
    simp_rw [hexp]
    rw [integral_add hsq1 hsum, integral_add hmul2 hsq2, integral_const_mul, hcross]
    ring
  have hnn : 0 ≤ ∫ ω, (S.mutilde ω - f ω) ^ 2 ∂S.P := integral_nonneg fun ω => sq_nonneg _
  have hres : ∫ ω, (S.mu ω - S.mutilde ω) ^ 2 ∂S.P = ∫ ω, S.resid ω ^ 2 ∂S.P := rfl
  rw [hsplit, hres]
  linarith

end NormalModel

/-- 假设 (A1) 可以实现：对任意参数 `m`、`s > 0`、`b² < 1`、`v > 0`，存在概率空间和其上的三个
独立正态变量满足 `NormalModel` 的全部条件。所以上面的定理不是空真。 -/
theorem exists_normalModel (m s b v : ℝ) (hs : 0 < s) (hb : b ^ 2 < 1) (hv : 0 < v) :
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (S : NormalModel Ω),
      S.m = m ∧ S.s = s ∧ S.b = b ∧ S.v = v := by
  let μ : Fin 3 → Measure ℝ := ![gaussianReal 0 1, gaussianReal 0 1, gaussianReal 0 v.toNNReal]
  have hμ : ∀ i, IsProbabilityMeasure (μ i) := by
    intro i
    fin_cases i
    · exact (inferInstance : IsProbabilityMeasure (gaussianReal 0 1))
    · exact (inferInstance : IsProbabilityMeasure (gaussianReal 0 1))
    · exact (inferInstance : IsProbabilityMeasure (gaussianReal 0 v.toNNReal))
  obtain ⟨Ω, mΩ, P, X, hXm, hXl, hXi, _⟩ := exists_hasLaw_indepFun (fun _ : Fin 3 => ℝ) μ
  have hX : ![X 0, X 1, X 2] = X := by
    funext i
    fin_cases i <;> rfl
  exact ⟨Ω, mΩ,
    { P := P, zstar := X 0, u := X 1, ξ := X 2, m := m, s := s, b := b, v := v
      hs := hs, hb := hb, hv := hv
      meas_zstar := hXm 0, meas_u := hXm 1, meas_ξ := hXm 2
      law_zstar := hXl 0, law_u := hXl 1, law_ξ := hXl 2
      indep := by rw [hX]; exact hXi },
    rfl, rfl, rfl, rfl⟩

end JudgeFolio
