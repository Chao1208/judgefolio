/-
JudgeFolio 形式化证明 · 命题 4 (i) 的多判官部分（附录 A.4：全部判官的数据给定时的后验均值与后验期望 Sharpe）
对应论文：JudgeFolio，附录 A.4。

论文陈述（命题 4 (i) 的后半句）：(A1) 且各判官的噪声独立时 `E[μ ∣ μ̂, ĝ] = μ̃`（向量，条件是全部判官的
`μ̂`、`ĝ`），所以式 (10) 取 `Σ̃ = Σ` 时的权重在 `Δ` 上使后验期望 Sharpe 最大。

记号对应（`M : MultiNormalModel Ω J`，`J` 是判官的指标集）
* `M.zstar j`、`M.u j`、`M.ξ j`：判官 `j` 的 `z*_j`、`u_j`、`ξ_j`，分布 `N(0,1)`、`N(0,1)`、`N(0, v_j)`；
  全部 `3p` 个变量相互独立（字段 `indep`，指标集 `J × Fin 3`），即判官是截面上的独立样本。
  论文命题 4 (i) 的陈述写「(A1) and independent judge noise」，证明写「judges are mutually independent」；
  这里取的是证明里的那一条。只有噪声 `ξ_j` 跨判官独立是不够的（`z*_j` 跨判官相关时结论不成立）。
  `m`、`s`、`b` 对各判官相同，噪声方差 `v_j` 可以不同。
* `M.mu j`、`M.ghat j`、`M.muhat j`、`M.mutilde j`：与 `Prop3.lean` 里单个判官的定义相同
  （`mu_eq`、`ghat_eq`、`muhat_eq`、`mutilde_eq`，都是 `rfl`），`M.toNormalModel j` 是判官 `j` 的单判官模型。
* `M.sigmaAll`：由 `ω ↦ (μ̂_i ω, ĝ_i ω)_{i ∈ J}` 生成的 σ-代数，即全部判官的数据。

主要结论
* `indepFun_resid_all`：判官 `j` 的后验均值误差 `μ_j − μ̃_j` 与全部判官的数据独立。
  证法：`(μ_j − μ̃_j, (μ̂_i − m, ĝ_i)_i)` 是 `3p` 个独立正态变量的线性像，联合正态；误差与每个 `μ̂_i`、`ĝ_i`
  的协方差为 0（`i = j` 是 `Prop3.lean` 的单判官计算，`i ≠ j` 由独立性）。
* `condExp_mu_all`：`E[μ_j ∣ 全部判官的 μ̂, ĝ] = μ̃_j` a.e.。
* `posterior_sharpe`：`E[SR(w) ∣ 全部数据] = SR(w; μ̃, Σ)` a.e.（与 `Prop4.lean` 的 `prop4_i` 合起来）。
* `posterior_sharpe_max`：若 `w*(ω)` 是 `(μ̃(ω), Σ)` 下的只做多切点组合，则对任意固定的 `w ∈ Δ`，
  `E[SR(w) ∣ 全部数据] ≤ SR(w*; μ̃, Σ)` a.e.。
* `posterior_sharpe_rule`：数据可测的权重规则的后验期望 Sharpe 等于它在 `μ̃` 处的 Sharpe（`Σ` 正定）。
* `posterior_sharpe_max_rule`：`w*` 是数据的可测函数时，任意固定 `w ∈ Δ` 的后验期望 Sharpe 不超过规则 `w*` 的
  后验期望 Sharpe——论文命题 4 (i) 末句的字面意思。`w*` 的存在见 `Tangency.lean` 的 `exists_isTangency`。
* `pooled_moments`：命题 3 (ii) 的跨判官形式（`v_j` 可以不同）。
* `exists_multiNormalModel`：对任意允许的参数，这样的模型存在，所以以上定理的假设可以满足。

在论文假设之外加的假设：各变量可测（理由同 `Prop3.lean`）；`P` 是概率测度写成字段 `prob`
（`J` 非空时它可由任一变量的分布推出，写成字段是为了 `J` 为空时陈述仍然成立）。

-/
import JudgeFolio.Prop3
import JudgeFolio.Prop4

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace JudgeFolio

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {J : Type*}

/-- 多判官的截面正态模型：每个判官满足 (A1)，全部 `3p` 个变量 `z*_j`、`u_j`、`ξ_j` 相互独立。 -/
structure MultiNormalModel (Ω : Type*) [MeasurableSpace Ω] (J : Type*) where
  /-- 概率测度。 -/
  P : Measure Ω
  prob : IsProbabilityMeasure P
  /-- 判官 `j` 标准化的真实技能 `z*_j`。 -/
  zstar : J → Ω → ℝ
  /-- 判官 `j` 的先验方向里与 `z*_j` 无关的部分 `u_j`。 -/
  u : J → Ω → ℝ
  /-- 判官 `j` 在揭开题上样本均值的噪声 `ξ_j`。 -/
  ξ : J → Ω → ℝ
  /-- 截面均值 `m`。 -/
  m : ℝ
  /-- 截面标准差 `s`。 -/
  s : ℝ
  /-- 先验方向的 IC `b`。 -/
  b : ℝ
  /-- 判官 `j` 的噪声方差 `v_j`。 -/
  v : J → ℝ
  hs : 0 < s
  hb : b ^ 2 < 1
  hv : ∀ j, 0 < v j
  meas_zstar : ∀ j, Measurable (zstar j)
  meas_u : ∀ j, Measurable (u j)
  meas_ξ : ∀ j, Measurable (ξ j)
  law_zstar : ∀ j, HasLaw (zstar j) (gaussianReal 0 1) P
  law_u : ∀ j, HasLaw (u j) (gaussianReal 0 1) P
  law_ξ : ∀ j, HasLaw (ξ j) (gaussianReal 0 (v j).toNNReal) P
  indep : iIndepFun (fun q : J × Fin 3 => ![zstar q.1, u q.1, ξ q.1] q.2) P

namespace MultiNormalModel

variable (M : MultiNormalModel Ω J)

instance : IsProbabilityMeasure M.P := M.prob

/-- 判官 `j` 的单判官模型（`Prop3.lean` 的 `NormalModel`）。 -/
def toNormalModel (j : J) : NormalModel Ω where
  P := M.P
  zstar := M.zstar j
  u := M.u j
  ξ := M.ξ j
  m := M.m
  s := M.s
  b := M.b
  v := M.v j
  hs := M.hs
  hb := M.hb
  hv := M.hv j
  meas_zstar := M.meas_zstar j
  meas_u := M.meas_u j
  meas_ξ := M.meas_ξ j
  law_zstar := M.law_zstar j
  law_u := M.law_u j
  law_ξ := M.law_ξ j
  indep := M.indep.precomp (g := fun r : Fin 3 => (j, r)) fun _ _ h => (Prod.mk.inj h).2

/-! ### 定义：与 `Prop3.lean` 的单判官定义相同 -/

/-- 判官 `j` 的真实均值 `μ_j = m + s·z*_j`。 -/
def mu (j : J) : Ω → ℝ := fun ω => M.m + M.s * M.zstar j ω

/-- 判官 `j` 的先验方向 `ĝ_j = b·z*_j + √(1−b²)·u_j`。 -/
def ghat (j : J) : Ω → ℝ := fun ω => M.b * M.zstar j ω + Real.sqrt (1 - M.b ^ 2) * M.u j ω

/-- 判官 `j` 在揭开题上的样本均值 `μ̂_j = μ_j + ξ_j`。 -/
def muhat (j : J) : Ω → ℝ := fun ω => M.mu j ω + M.ξ j ω

/-- 判官 `j` 的先验权重 `ω₀ = v_j/(v_j + v₀)`，`v₀ = s²(1−b²)`。 -/
def w0 (j : J) : ℝ := M.v j / (M.v j + M.s ^ 2 * (1 - M.b ^ 2))

/-- 判官 `j` 的后验均值 `μ̃_j`（式 (8)，先验均值是式 (7) 的 `m + s·b·ĝ_j`）。 -/
def mutilde (j : J) : Ω → ℝ :=
  fun ω => postMean (M.muhat j ω) (M.m + M.s * M.b * M.ghat j ω) (M.v j) (M.s ^ 2 * (1 - M.b ^ 2))

/-- 判官 `j` 的后验均值误差 `μ_j − μ̃_j`。 -/
def resid (j : J) : Ω → ℝ := fun ω => M.mu j ω - M.mutilde j ω

/-- 判官 `j` 的三个变量的仿射组合 `c + a₁·z*_j + a₂·u_j + a₃·ξ_j`。 -/
def lin (j : J) (c a1 a2 a3 : ℝ) : Ω → ℝ :=
  fun ω => c + (a1 * M.zstar j ω + a2 * M.u j ω + a3 * M.ξ j ω)

lemma mu_eq (j : J) : M.mu j = (M.toNormalModel j).mu := rfl

lemma ghat_eq (j : J) : M.ghat j = (M.toNormalModel j).ghat := rfl

lemma muhat_eq (j : J) : M.muhat j = (M.toNormalModel j).muhat := rfl

lemma mutilde_eq (j : J) : M.mutilde j = (M.toNormalModel j).mutilde := rfl

lemma resid_eq (j : J) : M.resid j = (M.toNormalModel j).resid := rfl

lemma lin_eq_toNormalModel (j : J) (c a1 a2 a3 : ℝ) :
    M.lin j c a1 a2 a3 = (M.toNormalModel j).lin c a1 a2 a3 := rfl

/-- `σ(μ̂, ĝ)`：全部判官的数据 `ω ↦ (μ̂_i ω, ĝ_i ω)_{i ∈ J}` 生成的 σ-代数。 -/
@[reducible] def sigmaAll : MeasurableSpace Ω :=
  MeasurableSpace.comap (fun ω (i : J) => (M.muhat i ω, M.ghat i ω)) inferInstance

/-! ### 从单判官模型搬来的事实 -/

lemma w0_mul (j : J) : M.w0 j * (M.v j + M.s ^ 2 * (1 - M.b ^ 2)) = M.v j :=
  (M.toNormalModel j).w0_mul

lemma sq_sqrt_one_sub : Real.sqrt (1 - M.b ^ 2) ^ 2 = 1 - M.b ^ 2 :=
  Real.sq_sqrt (sub_pos.2 M.hb).le

lemma memLp_zstar (j : J) : MemLp (M.zstar j) 2 M.P := (M.toNormalModel j).memLp_zstar

lemma memLp_u (j : J) : MemLp (M.u j) 2 M.P := (M.toNormalModel j).memLp_u

lemma memLp_ξ (j : J) : MemLp (M.ξ j) 2 M.P := (M.toNormalModel j).memLp_ξ

lemma memLp_comb (j : J) (a1 a2 a3 : ℝ) :
    MemLp (a1 • M.zstar j + a2 • M.u j + a3 • M.ξ j) 2 M.P :=
  (((M.memLp_zstar j).const_smul a1).add ((M.memLp_u j).const_smul a2)).add
    ((M.memLp_ξ j).const_smul a3)

lemma lin_eq (j : J) (c a1 a2 a3 : ℝ) :
    M.lin j c a1 a2 a3 = fun ω => c + (a1 • M.zstar j + a2 • M.u j + a3 • M.ξ j) ω :=
  (M.toNormalModel j).lin_eq c a1 a2 a3

lemma measurable_lin (j : J) (c a1 a2 a3 : ℝ) : Measurable (M.lin j c a1 a2 a3) :=
  (M.toNormalModel j).measurable_lin c a1 a2 a3

lemma integrable_lin (j : J) (c a1 a2 a3 : ℝ) : Integrable (M.lin j c a1 a2 a3) M.P :=
  (M.toNormalModel j).integrable_lin c a1 a2 a3

lemma integral_lin (j : J) (c a1 a2 a3 : ℝ) : ∫ ω, M.lin j c a1 a2 a3 ω ∂M.P = c :=
  (M.toNormalModel j).integral_lin c a1 a2 a3

/-- 同一个判官的两个仿射组合的协方差（`Prop3.lean` 的 `cov_lin`）。 -/
lemma cov_lin_self (j : J) (c a1 a2 a3 d b1 b2 b3 : ℝ) :
    cov[M.lin j c a1 a2 a3, M.lin j d b1 b2 b3; M.P] = a1 * b1 + a2 * b2 + a3 * b3 * M.v j :=
  (M.toNormalModel j).cov_lin c a1 a2 a3 d b1 b2 b3

lemma mu_eq_lin (j : J) : M.mu j = M.lin j M.m M.s 0 0 := (M.toNormalModel j).mu_eq_lin

lemma ghat_eq_lin (j : J) : M.ghat j = M.lin j 0 M.b (Real.sqrt (1 - M.b ^ 2)) 0 :=
  (M.toNormalModel j).ghat_eq_lin

lemma muhat_eq_lin (j : J) : M.muhat j = M.lin j M.m M.s 0 1 := (M.toNormalModel j).muhat_eq_lin

lemma mutilde_eq_lin (j : J) :
    M.mutilde j = M.lin j M.m (M.s * (1 - M.w0 j * (1 - M.b ^ 2)))
      (M.w0 j * M.s * M.b * Real.sqrt (1 - M.b ^ 2)) (1 - M.w0 j) :=
  (M.toNormalModel j).mutilde_eq_lin

lemma resid_eq_lin (j : J) :
    M.resid j = M.lin j 0 (M.w0 j * M.s * (1 - M.b ^ 2))
      (-(M.w0 j * M.s * M.b * Real.sqrt (1 - M.b ^ 2))) (-(1 - M.w0 j)) :=
  (M.toNormalModel j).resid_eq_lin

/-! ### 不同判官之间：协方差为零 -/

/-- 不同判官的仿射组合不相关（由 `3p` 个变量相互独立）。 -/
lemma cov_lin_cross {i j : J} (hij : i ≠ j) (c a1 a2 a3 d b1 b2 b3 : ℝ) :
    cov[M.lin j c a1 a2 a3, M.lin i d b1 b2 b3; M.P] = 0 := by
  have hzj := M.memLp_zstar j
  have huj := M.memLp_u j
  have hξj := M.memLp_ξ j
  have hzi := M.memLp_zstar i
  have hui := M.memLp_u i
  have hξi := M.memLp_ξ i
  have hne : ∀ r r' : Fin 3, ((i, r) : J × Fin 3) ≠ (j, r') :=
    fun r r' h => hij (Prod.mk.inj h).1
  have c00 : cov[M.zstar i, M.zstar j; M.P] = 0 :=
    (M.indep.indepFun (hne 0 0)).covariance_eq_zero hzi hzj
  have c01 : cov[M.zstar i, M.u j; M.P] = 0 :=
    (M.indep.indepFun (hne 0 1)).covariance_eq_zero hzi huj
  have c02 : cov[M.zstar i, M.ξ j; M.P] = 0 :=
    (M.indep.indepFun (hne 0 2)).covariance_eq_zero hzi hξj
  have c10 : cov[M.u i, M.zstar j; M.P] = 0 :=
    (M.indep.indepFun (hne 1 0)).covariance_eq_zero hui hzj
  have c11 : cov[M.u i, M.u j; M.P] = 0 :=
    (M.indep.indepFun (hne 1 1)).covariance_eq_zero hui huj
  have c12 : cov[M.u i, M.ξ j; M.P] = 0 :=
    (M.indep.indepFun (hne 1 2)).covariance_eq_zero hui hξj
  have c20 : cov[M.ξ i, M.zstar j; M.P] = 0 :=
    (M.indep.indepFun (hne 2 0)).covariance_eq_zero hξi hzj
  have c21 : cov[M.ξ i, M.u j; M.P] = 0 :=
    (M.indep.indepFun (hne 2 1)).covariance_eq_zero hξi huj
  have c22 : cov[M.ξ i, M.ξ j; M.P] = 0 :=
    (M.indep.indepFun (hne 2 2)).covariance_eq_zero hξi hξj
  rw [M.lin_eq, M.lin_eq,
    covariance_const_add_left ((M.memLp_comb j a1 a2 a3).integrable one_le_two),
    covariance_const_add_right ((M.memLp_comb i b1 b2 b3).integrable one_le_two),
    cov_comb3_left hzj huj hξj (M.memLp_comb i b1 b2 b3),
    covariance_comm (M.zstar j), covariance_comm (M.u j), covariance_comm (M.ξ j),
    cov_comb3_left hzi hui hξi hzj, cov_comb3_left hzi hui hξi huj, cov_comb3_left hzi hui hξi hξj,
    c00, c01, c02, c10, c11, c12, c20, c21, c22]
  ring

/-! ### 联合正态 -/

/-- `3p` 个独立的正态变量联合正态。 -/
lemma hasGaussianLaw_base [Finite J] :
    HasGaussianLaw
      (fun ω (q : J × Fin 3) => (![M.zstar q.1, M.u q.1, M.ξ q.1] : Fin 3 → Ω → ℝ) q.2 ω) M.P := by
  refine iIndepFun.hasGaussianLaw (fun q => ?_) M.indep
  obtain ⟨j, r⟩ := q
  fin_cases r
  · exact (M.law_zstar j).hasGaussianLaw
  · exact (M.law_u j).hasGaussianLaw
  · exact (M.law_ξ j).hasGaussianLaw

/-- 线性泛函 `x ↦ a₁·x_(j,0) + a₂·x_(j,1) + a₃·x_(j,2)`。 -/
def linForm (j : J) (a1 a2 a3 : ℝ) : (J × Fin 3 → ℝ) →L[ℝ] ℝ :=
  a1 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : J × Fin 3 => ℝ) (j, 0)
    + a2 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : J × Fin 3 => ℝ) (j, 1)
    + a3 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : J × Fin 3 => ℝ) (j, 2)

/-- 判官 `j` 的三个变量的线性组合，若与 `μ̂_j`、`ĝ_j` 都不相关，则与全部判官的数据独立。 -/
lemma indepFun_lin_data [Fintype J] (j : J) (a1 a2 a3 : ℝ)
    (h1 : a1 * M.s + a3 * M.v j = 0)
    (h2 : a1 * M.b + a2 * Real.sqrt (1 - M.b ^ 2) = 0) :
    IndepFun (M.lin j 0 a1 a2 a3) (fun ω (i : J) => (M.muhat i ω, M.ghat i ω)) M.P := by
  let X : Unit → Ω → ℝ := fun _ => M.lin j 0 a1 a2 a3
  let Y : J ⊕ J → Ω → ℝ :=
    Sum.elim (fun i => M.lin i 0 M.s 0 1) (fun i => M.lin i 0 M.b (Real.sqrt (1 - M.b ^ 2)) 0)
  let L : (J × Fin 3 → ℝ) →L[ℝ] ((Unit → ℝ) × (J ⊕ J → ℝ)) :=
    (ContinuousLinearMap.pi fun _ : Unit => linForm j a1 a2 a3).prod
      (ContinuousLinearMap.pi fun k : J ⊕ J =>
        Sum.elim (fun i => linForm i M.s 0 1)
          (fun i => linForm i M.b (Real.sqrt (1 - M.b ^ 2)) 0) k)
  have hG : HasGaussianLaw (fun ω => (fun i => X i ω, fun k => Y k ω)) M.P := by
    have h := M.hasGaussianLaw_base.map L
    convert h using 1
    funext ω
    refine Prod.ext (funext fun _ => ?_) (funext fun k => ?_)
    · simp [X, L, lin, linForm]
    · rcases k with i | i <;> simp [Y, L, lin, linForm]
  have hcov : ∀ (i : Unit) (k : J ⊕ J), cov[X i, Y k; M.P] = 0 := by
    intro _ k
    rcases k with i | i
    · show cov[M.lin j 0 a1 a2 a3, M.lin i 0 M.s 0 1; M.P] = 0
      by_cases hij : i = j
      · subst hij
        rw [M.cov_lin_self]
        linear_combination h1
      · exact M.cov_lin_cross hij _ _ _ _ _ _ _ _
    · show cov[M.lin j 0 a1 a2 a3, M.lin i 0 M.b (Real.sqrt (1 - M.b ^ 2)) 0; M.P] = 0
      by_cases hij : i = j
      · subst hij
        rw [M.cov_lin_self]
        linear_combination h2
      · exact M.cov_lin_cross hij _ _ _ _ _ _ _ _
  have hind := hG.indepFun_of_covariance_eval hcov
  have hφ : Measurable fun f : Unit → ℝ => f () := measurable_pi_apply ()
  have hψ : Measurable fun f : J ⊕ J → ℝ => fun i : J => (M.m + f (Sum.inl i), f (Sum.inr i)) := by
    fun_prop
  have h' := hind.comp hφ hψ
  have e : ((fun f : J ⊕ J → ℝ => fun i : J => (M.m + f (Sum.inl i), f (Sum.inr i)))
      ∘ fun ω k => Y k ω) = fun ω (i : J) => (M.muhat i ω, M.ghat i ω) := by
    funext ω i
    simp [Y, muhat_eq_lin, ghat_eq_lin, lin]
  rw [e] at h'
  exact h'

/-! ### 可测性 -/

lemma measurable_muhat (j : J) : Measurable (M.muhat j) := by
  rw [muhat_eq_lin]; exact M.measurable_lin _ _ _ _ _

lemma measurable_ghat (j : J) : Measurable (M.ghat j) := by
  rw [ghat_eq_lin]; exact M.measurable_lin _ _ _ _ _

lemma measurable_data : Measurable fun ω (i : J) => (M.muhat i ω, M.ghat i ω) :=
  measurable_pi_iff.mpr fun i => (M.measurable_muhat i).prodMk (M.measurable_ghat i)

lemma sigmaAll_le : M.sigmaAll ≤ mΩ := M.measurable_data.comap_le

/-- `μ̃_j` 关于全部判官的数据可测。 -/
lemma stronglyMeasurable_mutilde (j : J) : StronglyMeasurable[M.sigmaAll] (M.mutilde j) := by
  have hg : Measurable fun p : J → ℝ × ℝ =>
      postMean (p j).1 (M.m + M.s * M.b * (p j).2) (M.v j) (M.s ^ 2 * (1 - M.b ^ 2)) := by
    unfold postMean
    fun_prop
  have hdata : Measurable[M.sigmaAll] fun ω (i : J) => (M.muhat i ω, M.ghat i ω) :=
    comap_measurable _
  exact (hg.comp hdata).stronglyMeasurable

lemma measurable_resid (j : J) : Measurable (M.resid j) := by
  rw [resid_eq_lin]; exact M.measurable_lin _ _ _ _ _

lemma integral_resid (j : J) : ∫ ω, M.resid j ω ∂M.P = 0 := by
  rw [resid_eq_lin, integral_lin]

lemma integrable_mu (j : J) : Integrable (M.mu j) M.P := by
  rw [mu_eq_lin]; exact M.integrable_lin _ _ _ _ _

/-! ## 命题 4 (i)：全部判官的数据给定时的后验均值 -/

/-- 判官 `j` 的后验均值误差 `μ_j − μ̃_j` 与全部判官的数据 `(μ̂_i, ĝ_i)_{i ∈ J}` 独立。 -/
theorem indepFun_resid_all [Fintype J] (j : J) :
    IndepFun (M.resid j) (fun ω (i : J) => (M.muhat i ω, M.ghat i ω)) M.P := by
  rw [resid_eq_lin]
  refine M.indepFun_lin_data j _ _ _ ?_ ?_
  · linear_combination M.w0_mul j
  · linear_combination (-(M.w0 j * M.s * M.b)) * M.sq_sqrt_one_sub

/-- 误差的条件期望为零：`E[μ_j − μ̃_j ∣ 全部数据] = 0` a.e.。 -/
lemma condExp_resid_all [Fintype J] (j : J) : M.P[M.resid j | M.sigmaAll] =ᵐ[M.P] 0 := by
  have hind : Indep (MeasurableSpace.comap (M.resid j) inferInstance) M.sigmaAll M.P :=
    (IndepFun_iff_Indep _ _ _).1 (M.indepFun_resid_all j)
  have h := condExp_indep_eq (μ := M.P) (f := M.resid j) (M.measurable_resid j).comap_le
    M.sigmaAll_le (comap_measurable (M.resid j)).stronglyMeasurable hind
  rw [M.integral_resid j] at h
  exact h

/-- **命题 4 (i)**：(A1) 且各判官的变量相互独立时，`E[μ_j ∣ 全部判官的 μ̂, ĝ] = μ̃_j` a.e.。 -/
theorem condExp_mu_all [Fintype J] (j : J) : M.P[M.mu j | M.sigmaAll] =ᵐ[M.P] M.mutilde j := by
  have hdecomp : M.mu j = M.mutilde j + M.resid j := by
    funext ω; simp [resid]
  have hmt : Integrable (M.mutilde j) M.P := by
    rw [mutilde_eq_lin]; exact M.integrable_lin _ _ _ _ _
  have hres : Integrable (M.resid j) M.P := by
    rw [resid_eq_lin]; exact M.integrable_lin _ _ _ _ _
  have hself : M.P[M.mutilde j | M.sigmaAll] = M.mutilde j :=
    condExp_of_stronglyMeasurable M.sigmaAll_le (M.stronglyMeasurable_mutilde j) hmt
  rw [hdecomp]
  refine (condExp_add hmt hres M.sigmaAll).trans ?_
  rw [hself]
  filter_upwards [M.condExp_resid_all j] with ω hω
  simp [hω]

/-- **命题 4 (i)**：`Σ` 给定时，任意权重 `w` 的后验期望 Sharpe 等于在后验均值 `μ̃` 处算的 Sharpe：
`E[SR(w) ∣ 全部判官的 μ̂, ĝ] = wᵀμ̃ / √(wᵀΣw)` a.e.。 -/
theorem posterior_sharpe [Fintype J] (Sg : J → J → ℝ) (w : J → ℝ) :
    M.P[fun ω => srOf (fun j => M.mu j ω) Sg w | M.sigmaAll]
      =ᵐ[M.P] fun ω => srOf (fun j => M.mutilde j ω) Sg w := by
  have h1 := prop4_i (m := M.sigmaAll) (P := M.P) Sg w (fun ω j => M.mu j ω)
    (fun j => M.integrable_mu j)
  have h2 : ∀ᵐ ω ∂M.P, ∀ j, M.P[M.mu j | M.sigmaAll] ω = M.mutilde j ω :=
    ae_all_iff.mpr fun j => M.condExp_mu_all j
  filter_upwards [h1, h2] with ω hω1 hω2
  rw [hω1]
  exact congrArg (fun μ => srOf μ Sg w) (funext fun j => hω2 j)

/-- **命题 4 (i)**：若对每个 `ω`，`w*(ω)` 是 `(μ̃(ω), Σ)` 下的只做多切点组合（式 (10) 取 `Σ̃ = Σ`），
则任意固定的 `w ∈ Δ` 的后验期望 Sharpe 都不超过 `w*` 在后验均值处的 Sharpe（a.e.）。 -/
theorem posterior_sharpe_max [Fintype J] (Sg : J → J → ℝ) {wstar : Ω → J → ℝ}
    (hstar : ∀ ω, IsTangency (fun j => M.mutilde j ω) Sg (wstar ω)) {w : J → ℝ}
    (hw : w ∈ simplex J) :
    ∀ᵐ ω ∂M.P, (M.P[fun ω' => srOf (fun j => M.mu j ω') Sg w | M.sigmaAll]) ω
      ≤ srOf (fun j => M.mutilde j ω) Sg (wstar ω) := by
  filter_upwards [M.posterior_sharpe Sg w] with ω hω
  rw [hω]
  exact (hstar ω).2 w hw

/-- 数据可测的权重规则 `wr`（取值在 `Δ` 上，`Σ` 正定）的后验期望 Sharpe 等于它在后验均值处的 Sharpe：
`E[SR(wr) ∣ 全部数据] = SR(wr; μ̃, Σ)` a.e.（把数据可测的系数提出条件期望）。 -/
theorem posterior_sharpe_rule [Fintype J] [Nonempty J] {Sg : J → J → ℝ} (hP : IsPD Sg)
    {wr : Ω → J → ℝ} (hmeas : Measurable[M.sigmaAll] wr) (hsimp : ∀ ω, wr ω ∈ simplex J) :
    M.P[fun ω => srOf (fun j => M.mu j ω) Sg (wr ω) | M.sigmaAll]
      =ᵐ[M.P] fun ω => srOf (fun j => M.mutilde j ω) Sg (wr ω) := by
  have hbc : Continuous (fun w : J → ℝ => bil Sg w w) := by simp only [bil]; fun_prop
  obtain ⟨w0, hw0, hmin⟩ :=
    isCompact_simplex.exists_isMinOn ⟨wEQ J, wEQ_mem_simplex⟩ hbc.continuousOn
  have hδ : 0 < bil Sg w0 w0 := hP w0 (ne_zero_of_mem_simplex hw0)
  set c : J → Ω → ℝ := fun j ω => wr ω j / Real.sqrt (bil Sg (wr ω) (wr ω)) with hcdef
  have hcm : ∀ j, StronglyMeasurable[M.sigmaAll] (c j) := by
    intro j
    have hg : Measurable fun w : J → ℝ => w j / Real.sqrt (bil Sg w w) := by
      simp only [bil]; fun_prop
    exact (hg.comp hmeas).stronglyMeasurable
  have hcb : ∀ j ω, ‖c j ω‖ ≤ 1 / Real.sqrt (bil Sg w0 w0) := by
    intro j ω
    have h1 : 0 ≤ wr ω j := (hsimp ω).1 j
    have h2 : wr ω j ≤ 1 := by
      rw [← (hsimp ω).2]
      exact Finset.single_le_sum (fun i _ => (hsimp ω).1 i) (Finset.mem_univ j)
    have h3 : Real.sqrt (bil Sg w0 w0) ≤ Real.sqrt (bil Sg (wr ω) (wr ω)) :=
      Real.sqrt_le_sqrt (hmin (hsimp ω))
    have h4 : 0 < Real.sqrt (bil Sg w0 w0) := Real.sqrt_pos.2 hδ
    rw [Real.norm_eq_abs, abs_of_nonneg (div_nonneg h1 (Real.sqrt_nonneg _))]
    exact div_le_div₀ zero_le_one h2 h4 h3
  have hL : (fun ω => srOf (fun j => M.mu j ω) Sg (wr ω)) = ∑ j, c j * M.mu j := by
    funext ω
    simp only [srOf, dot, Finset.sum_apply, Pi.mul_apply, hcdef, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hR : (fun ω => srOf (fun j => M.mutilde j ω) Sg (wr ω)) = ∑ j, c j * M.mutilde j := by
    funext ω
    simp only [srOf, dot, Finset.sum_apply, Pi.mul_apply, hcdef, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hL, hR]
  have hint : ∀ j, Integrable (c j * M.mu j) M.P := fun j =>
    (M.integrable_mu j).bdd_mul ((hcm j).mono M.sigmaAll_le).aestronglyMeasurable
      (Filter.Eventually.of_forall (hcb j))
  refine (condExp_finsetSum (fun j _ => hint j) M.sigmaAll).trans ?_
  have h2 : ∀ᵐ ω ∂M.P, ∀ j, (M.P[c j * M.mu j | M.sigmaAll]) ω = c j ω * M.mutilde j ω := by
    refine ae_all_iff.mpr fun j => ?_
    have ha := condExp_stronglyMeasurable_mul_of_bound M.sigmaAll_le (hcm j) (M.integrable_mu j) _
      (Filter.Eventually.of_forall (hcb j))
    filter_upwards [ha, M.condExp_mu_all j] with ω h1 h2
    rw [h1, Pi.mul_apply, h2]
  filter_upwards [h2] with ω hω
  simp only [Finset.sum_apply, hω, Pi.mul_apply]

/-- **命题 4 (i) 末句**（论文的字面意思）：`Σ` 正定，`w*` 是全部数据的可测函数，且对每个 `ω` 都是
`(μ̃(ω), Σ)` 下的只做多切点组合（式 (10) 取 `Σ̃ = Σ`）。则任意固定的 `w ∈ Δ` 的后验期望 Sharpe
不超过规则 `w*` 的后验期望 Sharpe（a.e.）。 -/
theorem posterior_sharpe_max_rule [Fintype J] [Nonempty J] {Sg : J → J → ℝ} (hP : IsPD Sg)
    {wstar : Ω → J → ℝ} (hmeas : Measurable[M.sigmaAll] wstar)
    (hstar : ∀ ω, IsTangency (fun j => M.mutilde j ω) Sg (wstar ω)) {w : J → ℝ}
    (hw : w ∈ simplex J) :
    ∀ᵐ ω ∂M.P, (M.P[fun ω' => srOf (fun j => M.mu j ω') Sg w | M.sigmaAll]) ω
      ≤ (M.P[fun ω' => srOf (fun j => M.mu j ω') Sg (wstar ω') | M.sigmaAll]) ω := by
  filter_upwards [M.posterior_sharpe_max Sg hstar hw,
    M.posterior_sharpe_rule hP hmeas fun ω => (hstar ω).1] with ω h1 h2
  rw [h2]
  exact h1

/-- **命题 3 (ii) 的跨判官形式**（各判官的噪声方差 `v_j` 可以不同）。每个判官的 `μ̃_j`、`μ_j` 期望都是 `m`，
所以把判官当作截面（从判官里等概率抽一个）时，截面的方差、协方差就是逐判官方差、协方差的平均。
结论：`μ̃` 的截面均值是 `m`；`Cov(μ̃, μ) = Var(μ̃)`；`Var(μ) = s²`；`sd(μ̃) = IC(μ̃)·s`，
其中 `IC(μ̃) = Cov(μ̃, μ)/(sd(μ̃)·sd(μ))` 都取截面值。 -/
theorem pooled_moments [Fintype J] [Nonempty J] :
    mean (fun j => ∫ ω, M.mutilde j ω ∂M.P) = M.m ∧
    mean (fun j => cov[M.mutilde j, M.mu j; M.P]) = mean (fun j => Var[M.mutilde j; M.P]) ∧
    mean (fun j => Var[M.mu j; M.P]) = M.s ^ 2 ∧
    Real.sqrt (mean fun j => Var[M.mutilde j; M.P])
      = mean (fun j => cov[M.mutilde j, M.mu j; M.P])
          / (Real.sqrt (mean fun j => Var[M.mutilde j; M.P])
              * Real.sqrt (mean fun j => Var[M.mu j; M.P])) * M.s := by
  have h1 : ∀ j, ∫ ω, M.mutilde j ω ∂M.P = M.m := fun j => (M.toNormalModel j).integral_mutilde
  have h2 : ∀ j, cov[M.mutilde j, M.mu j; M.P] = Var[M.mutilde j; M.P] :=
    fun j => (M.toNormalModel j).cov_mutilde_mu
  have h3 : ∀ j, Var[M.mu j; M.P] = M.s ^ 2 := fun j => (M.toNormalModel j).variance_mu
  have hCt : mean (fun j => cov[M.mutilde j, M.mu j; M.P])
      = mean (fun j => Var[M.mutilde j; M.P]) := by simp only [h2]
  have hVm : mean (fun j => Var[M.mu j; M.P]) = M.s ^ 2 := by
    simp only [h3]; exact mean_const _
  refine ⟨by simp only [h1]; exact mean_const _, hCt, hVm, ?_⟩
  rw [hCt, hVm, Real.sqrt_sq M.hs.le, ← div_div, Real.div_sqrt, div_mul_cancel₀ _ M.hs.ne']

end MultiNormalModel

/-- 多判官模型可以实现：对任意参数 `m`、`s > 0`、`b² < 1`、各判官的 `v_j > 0`，存在概率空间和其上
`3p` 个相互独立的正态变量满足 `MultiNormalModel` 的全部条件。 -/
theorem exists_multiNormalModel (J : Type) (m s b : ℝ) (v : J → ℝ) (hs : 0 < s)
    (hb : b ^ 2 < 1) (hv : ∀ j, 0 < v j) :
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (M : MultiNormalModel Ω J),
      M.m = m ∧ M.s = s ∧ M.b = b ∧ M.v = v := by
  let μ : J × Fin 3 → Measure ℝ := fun q =>
    (![gaussianReal 0 1, gaussianReal 0 1, gaussianReal 0 (v q.1).toNNReal] : Fin 3 → Measure ℝ) q.2
  have hμ : ∀ q, IsProbabilityMeasure (μ q) := by
    rintro ⟨j, r⟩
    fin_cases r
    · exact (inferInstance : IsProbabilityMeasure (gaussianReal 0 1))
    · exact (inferInstance : IsProbabilityMeasure (gaussianReal 0 1))
    · exact (inferInstance : IsProbabilityMeasure (gaussianReal 0 (v j).toNNReal))
  obtain ⟨Ω, mΩ, P, X, hXm, hXl, hXi, hP⟩ := exists_hasLaw_indepFun (fun _ : J × Fin 3 => ℝ) μ
  have hX : (fun q : J × Fin 3 =>
      (![X (q.1, 0), X (q.1, 1), X (q.1, 2)] : Fin 3 → Ω → ℝ) q.2) = X := by
    funext ⟨j, r⟩
    fin_cases r <;> rfl
  exact ⟨Ω, mΩ,
    { P := P, prob := hP
      zstar := fun j => X (j, 0), u := fun j => X (j, 1), ξ := fun j => X (j, 2)
      m := m, s := s, b := b, v := v, hs := hs, hb := hb, hv := hv
      meas_zstar := fun j => hXm (j, 0), meas_u := fun j => hXm (j, 1)
      meas_ξ := fun j => hXm (j, 2)
      law_zstar := fun j => hXl (j, 0), law_u := fun j => hXl (j, 1)
      law_ξ := fun j => hXl (j, 2)
      indep := by rw [hX]; exact hXi },
    rfl, rfl, rfl, rfl⟩

end JudgeFolio
