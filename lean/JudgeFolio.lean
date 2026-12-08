/-
JudgeFolio 形式化证明 · 总入口（论文陈述 ↔ Lean 定理对照表）
对应论文：JudgeFolio 的 §3 与附录 A、B.1。
工具链：Lean 4（`lean-toolchain`）+ Mathlib 提交 d90ff83d480759c4319cefcc1a1507caf3880f1d（`lakefile.toml`、`lake-manifest.json`）。
检查方法（`sh check.sh` 一次跑完）：`lake build`，全部模块不含 `sorry`；`lake env lean AxiomCheck.lean`
对全部常量收集公理，只出现 `propext`、`Classical.choice`、`Quot.sound`；`lake env leanchecker JudgeFolio.<模块>`
逐模块做内核重放。`lakefile.toml` 里关掉了 `autoImplicit`，拼错的名字不会悄悄变成全称变量。

对照表（左：论文；右：文件与定理名）

* §3.1 组合 Sharpe 写成 `wᵀμ/√(wᵀΣw)` —— `Basic.lean`：`sharpe_port`。
  式 (1)（带无效票与分母）在全有效、`w ∈ Δ` 时就是这里的 `port`：`InfoBoundary.lean` 的 `portRet_eq_port`。
* 引理 1（Sharpe 与加权多数票错误率，A.1）—— `Lemma1.lean`
  论文的整句（对式 (1) 的 `R_i(w)` 与加权多数票的错误概率陈述）：
  (i) `lemma1_i_full`；(ii) `lemma1_ii_full`、`lemma1_ii_binary_full`；(iii) `lemma1_iii_eq_full`、`lemma1_iii_full`。
  组成它们的各层：`lemma1_i_lower`、`lemma1_i_upper`、`share_isShare`、`portRet_eq_itemRet`、
  `cantelli_empirical`（式 (A.1)）、`lemma1_ii`、`lemma1_ii_binary`、`errProb_binary`、`lemma1_iii_eq`、`lemma1_iii`。
* 命题 1（等相关下切点组合 = 等权 + 线性倾斜，A.2）—— `Prop1.lean`
  `prop1_mulV`、`prop1_scaled`（`Σw* = c·μ`，`c > 0`）、`prop1_optimal`（Sharpe 最大）；
  字面形式 `w* = Σ⁻¹μ / (1ᵀΣ⁻¹μ)`：`prop1_nrm_eq`（在 `Prop2.lean`）、`prop1_sum_pos`、`mulV_ccov_injective`；
  式 (A.2)：`prop1_quad`（第一行的 `μᵀΣ⁻¹μ`）、`srSq_tangency`、`srSq_wEQ`；增益 `prop1_gain`、`prop1_gain_le`。
* 命题 2（权重非负 = 在零处截断，A.2）—— `Prop2.lean`
  `prop2`（合并陈述）；单因子协方差 `prop2_sf`、`prop2_sf_unique`；等相关 `prop2_cc`、`prop2_cc_unique`；
  截点 `cutoff_exists`、`cutoff_unique`、`cutoffCC_exists`、`cutoffCC_unique`；截断倾斜形式 `prop2_tilt`。
  公共工具在 `Tangency.lean`：`srOf_le_of_kkt`（KKT 充分性）、`isTangency_nrm_of_kkt`、`tangency_unique`、
  `exists_isTangency`（`Σ` 正定时只做多切点组合存在）。
* 推论 1（重复判官不重复计数，A.5）—— `Cor1.lean`
  `cor1`、`cor1_port`、`cor1_sharpe`、`cor1_symmetric`、`cor1_symmetric_unique`。
* 命题 3（后验均值，A.3，式 (8)、(A.3)、(A.5)；式 (7) 以定义的形式进入 `μ̃`）—— `Prop3.lean`、`Cor2.lean`
  (i) `NormalModel.condExp_mu`（`E[μ ∣ μ̂, ĝ] = μ̃`）、`NormalModel.mmse`、`NormalModel.mutilde_eq_weighted`；
  (ii) 逐判官：`NormalModel.integral_mutilde`、`NormalModel.cov_mutilde_mu`、`NormalModel.sd_mutilde`；
       跨判官的截面矩（各判官的 `v_j` 可以不同）：`MultiNormalModel.pooled_moments`（在 `Prop4Post.lean`）；
  (iii) `NormalModel.corr_muhat_zstar`、`NormalModel.corr_ghat_zstar`、`NormalModel.prec_corr_mutilde`、
        `NormalModel.corr_linComb_le`、`prior_weight_eq`、`prior_weight_strictAnti`；
  式 (A.5)：`NormalModel.corr_zS_add_smul_ghat`；假设 (A1) 可实现：`exists_normalModel`。
* 推论 2（合成方向与 `γ(k)`，A.3）—— `Cor2.lean`、`Prop3.lean`
  (i) `cor2_i`（随机变量形式 `NormalModel.mutilde_eq_direction`；式 (A.4) 的内容由它覆盖）；
  (ii) `cor2_ii`（`icComb_le`、`icComb_eq_iff`）；式 (A.6) 的比例式 `NormalModel.condExp_zstar`
       （`E[z* ∣ μ̂, ĝ] ∝ z_S + γ*·ĝ`）与 `gammaStar_eq_gammaK`（`γ* = γ(k)`）；
  (iii) `gammaK_abs_strictAnti`、`gammaK_elasticity`、`elasticity_mem`；比例关系
        `gammaK_abs_mul_sqrt_tendsto`（小 `k`：`|γ|·√k` 有非零极限）、`gammaK_abs_mul_tendsto`（大 `k`：`|γ|·k`）；
        弹性的极限 `psi_tendsto_zero`、`psi_tendsto_one`。
* 命题 4（后验均值下的切点组合，A.4，式 (A.7)、(A.8)）—— `Prop4.lean`、`Prop4Post.lean`
  (i) `prop4_i`（条件期望对 `μ` 线性）；`MultiNormalModel.condExp_mu_all`
      （各判官的变量相互独立时 `E[μ_j ∣ 全部判官的 μ̂, ĝ] = μ̃_j`）、`MultiNormalModel.posterior_sharpe`；
      最大性：`MultiNormalModel.posterior_sharpe_max_rule`（`w*` 是数据的可测函数时，任意固定 `w ∈ Δ` 的
      后验期望 Sharpe 不超过规则 `w*` 的后验期望 Sharpe），由 `MultiNormalModel.posterior_sharpe_max` 与
      `MultiNormalModel.posterior_sharpe_rule` 得到；模型可实现：`exists_multiNormalModel`；
  (ii) `srSq_tilt`（式 (A.7)）、`prop4_ii_opt`、`prop4_ii_gain`（式 (A.8)）、`prop4_ii_gain_frac`；
       后半的合并陈述 `prop4_ii_combined`（由 `prop4_ii_posterior`、`prop4_ii_longonly`、`tilt_nonneg_of_le_lamC` 拼成）。
  命题后的说明（一般协方差，式 (A.9)）：`sharpe_tilt_hasDerivAt`（`λ = 0` 处的导数，即一阶系数）。
  正文 §3.7 末句（IC 为负的方向劣于等权）：`tilt_neg_ic_lt`。
* 不揭开题时的信息边界（A.5，式 (A.10)）—— `InfoBoundary.lean`
  `sr_model1`、`sr_model2`、`sr_eq_both`（式 (A.10) 三行）、`sr_diff`、`info_boundary`、
  `no_vote_only_rule_beats_both`；存在形式 `info_boundary_exists`。
* 式 (B.1)（JudgeFolio-1 的截断倾斜与截点方程的对应）—— `B1.lean`
  `b1_cutoff`、`b1_necessary`、`eq13_isTangency`、`eq13_unique`（`b1_eq` 只是 `s_λ` 定义的改写）。

与论文陈述的差别（详见各文件头）
* 截面量一律取有限指标集上的总体矩（除以 `p`，不是 `p − 1`）。Lean 里 `x / 0 = 0`：标准差为 0 时
  `sharpe`、`corr` 取 0（论文里无定义或为 `+∞`）；各定理的前提排除了这些情形，例外是 `lemma1_ii_binary`，
  它在 `σ_R = 0` 时成为平凡的 `ε ≤ 1`（这时 `lemma1_ii` 给出 `ε ≤ 0`）。
* 引理 1 多一条前提：每道题上有效票的权重和为正（否则式 (1) 的分母为 0；论文附录 B.3 把这种题排除在
  Sharpe 之外，引理应读作「在有组合收益的题上」）。权重与有效指示只要求非负。
* 工程不定义逆矩阵：`u = Σ⁻¹μ` 一律写成 `Σu = μ`。
* 命题 1 的增益上界 `prop1_gain_le` 对任意权重成立，比论文要的「只做多」更强。
  附录 A.2 证明里「等号成立当且仅当 `w ∝ Σ⁻¹μ`」的必要性方向没有形式化（命题 1、2 与推论 1 不依赖它）。
* 命题 2 的备注「`θ ≥ μ̄` 的退化情形」没有形式化；`prop2_tilt` 只在 `θ < μ̄` 时陈述，与论文一致。
* 命题 3 在概率空间上陈述，IC 定义为与 `z*` 的相关系数（总体值）。`NormalModel` 是一个判官；
  论文 (ii) 说的跨判官截面矩是 `MultiNormalModel.pooled_moments`（把判官当作等概率抽取的截面）。
  技术前提：`z*`、`u`、`ξ` 可测；`s > 0`、`v > 0`（论文隐含）；(A2) 写成 `κ₀ > 0`、`k > 0`（`k` 取实数）、
  `v = κ₀s²/k`；`mmse` 的比较类是关于 `σ(μ̂, ĝ)` 可测且平方可积的函数。
  (iii) 的「最大」写成 IC 的不等式 `corr(c₁μ̂ + c₂ĝ, z*) ≤ corr(μ̃, z*)`，没有再套一层 `P(·)`。
* 式 (A.6) 只形式化了比例式；第一个等号（精度加权的写法）没有单独成条。
* 命题 4 (i) 的「independent judge noise」形式化为：各判官的 `(z*_j, u_j, ξ_j)` 全体相互独立
  （论文证明里的「mutually independent」）。只有噪声 `ξ_j` 跨判官独立是不够的。
  `prop4_i` 要求各 `μ_j` 可积（模型里自动成立）；最大性要求 `Σ` 正定、`w*` 关于全部数据可测。
* 命题 4 (ii) 后半以命题 3 (ii) 的结论为前提（有限截面上 `μ̃` 的均值为 `μ̄`、标准差为 `IC·σ_μ`）；
  概率空间上的总体矩与有限截面矩之间没有形式化的联系，这是论文「截面矩取总体值」的理想化。
* 式 (A.9) 形式化为导数，余项是 `o(λ)`；论文写的 `O(λ²)` 没有证。
* 信息边界对固定的投票矩阵陈述：两个模型是同一个矩阵配两种金标，论文陈述里「投票分布相同」的概率层
  （`V^A`、`V^B` 独立均匀）没有形式化。式 (A.10) 三行与差的公式不需要 `w ∈ Δ` 与 `0 < q < 1`；
  `info_boundary` 假设 `W_A, W_B > 0`（在论文的证明里，陈述里没有写）。
* 推论 1 的重复判官用指标集 `Option J` 表示（`none` 是 `j₀` 的副本）。
-/
import JudgeFolio.Basic
import JudgeFolio.Tangency
import JudgeFolio.Lemma1
import JudgeFolio.Prop1
import JudgeFolio.Prop2
import JudgeFolio.Cor1
import JudgeFolio.PostDefs
import JudgeFolio.Cor2
import JudgeFolio.Prop3
import JudgeFolio.Prop4
import JudgeFolio.Prop4Post
import JudgeFolio.InfoBoundary
import JudgeFolio.B1
