/-
JudgeFolio 形式化证明 · 后验均值与 JudgeFolio-1 合成方向的定义（论文 §3.5–3.6，式 (8)、(12)，附录 A.3）
对应论文：JudgeFolio。

这些定义由 `Cor2.lean`（代数部分）与 `Prop3.lean`（概率部分）共用。
-/
import JudgeFolio.Basic

noncomputable section

namespace JudgeFolio

/-- 揭开 `k` 题时样本均值的可靠度 `ψ_k = k/(k + κ₀)`。 -/
def psi (k κ0 : ℝ) : ℝ := k / (k + κ0)

/-- 式 (12)：先验权重 `γ(k) = b/(1−b²) · κ₀/√(k(k+κ₀))`。 -/
def gammaK (b κ0 k : ℝ) : ℝ := b / (1 - b ^ 2) * (κ0 / Real.sqrt (k * (k + κ0)))

/-- IC 为 `r` 的信号的精度 `P(r) = r²/(1−r²)`。 -/
def prec (r : ℝ) : ℝ := r ^ 2 / (1 - r ^ 2)

/-- 式 (8)：一个判官的后验均值 `(μ̂/v + μ⁰/v₀)/(1/v + 1/v₀)`。 -/
def postMean (muhat mu0 v v0 : ℝ) : ℝ := (muhat / v + mu0 / v0) / (1 / v + 1 / v0)

/-- 式 (A.5) 右端：合成方向 `z_S + γ·ĝ` 的 IC，`a`、`b` 是两个分量各自的 IC。 -/
def icComb (a b γ : ℝ) : ℝ := (a + γ * b) / Real.sqrt (1 + γ ^ 2 + 2 * γ * a * b)

/-- 一般线性组合 `c₁·z_S + c₂·ĝ` 的 IC。 -/
def icLin (a b c1 c2 : ℝ) : ℝ :=
  (c1 * a + c2 * b) / Real.sqrt (c1 ^ 2 + c2 ^ 2 + 2 * c1 * c2 * a * b)

/-- 使合成方向 IC 最大的系数比 `γ* = [b/(1−b²)] / [a/(1−a²)]`。 -/
def gammaStar (a b : ℝ) : ℝ := (b / (1 - b ^ 2)) / (a / (1 - a ^ 2))

/-- `κ_m = κ₀/(1−b²)`。 -/
def kappaM (κ0 b : ℝ) : ℝ := κ0 / (1 - b ^ 2)

end JudgeFolio
