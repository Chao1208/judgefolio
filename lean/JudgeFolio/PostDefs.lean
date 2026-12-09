/-
JudgeFolio formalization: definitions of the posterior mean and of the combined direction of
JudgeFolio-1 (§3.5–3.6 of the paper, Eqs. (8), (12), Appendix A.3)
Paper: JudgeFolio.

These definitions are shared by `Cor2.lean` (the algebraic part) and `Prop3.lean` (the
probabilistic part).
-/
import JudgeFolio.Basic

noncomputable section

namespace JudgeFolio

/-- Reliability of the sample mean with `k` labeled items: `ψ_k = k/(k + κ₀)`. -/
def psi (k κ0 : ℝ) : ℝ := k / (k + κ0)

/-- Eq. (12): the prior weight `γ(k) = b/(1−b²) · κ₀/√(k(k+κ₀))`. -/
def gammaK (b κ0 k : ℝ) : ℝ := b / (1 - b ^ 2) * (κ0 / Real.sqrt (k * (k + κ0)))

/-- Precision of a signal with IC `r`: `P(r) = r²/(1−r²)`. -/
def prec (r : ℝ) : ℝ := r ^ 2 / (1 - r ^ 2)

/-- Eq. (8): the posterior mean of one judge, `(μ̂/v + μ⁰/v₀)/(1/v + 1/v₀)`. -/
def postMean (muhat mu0 v v0 : ℝ) : ℝ := (muhat / v + mu0 / v0) / (1 / v + 1 / v0)

/-- Right-hand side of Eq. (A.5): the IC of the combined direction `z_S + γ·ĝ`, where `a` and `b`
are the ICs of the two components. -/
def icComb (a b γ : ℝ) : ℝ := (a + γ * b) / Real.sqrt (1 + γ ^ 2 + 2 * γ * a * b)

/-- The IC of a general linear combination `c₁·z_S + c₂·ĝ`. -/
def icLin (a b c1 c2 : ℝ) : ℝ :=
  (c1 * a + c2 * b) / Real.sqrt (c1 ^ 2 + c2 ^ 2 + 2 * c1 * c2 * a * b)

/-- The ratio of coefficients that maximizes the IC of the combined direction:
`γ* = [b/(1−b²)] / [a/(1−a²)]`. -/
def gammaStar (a b : ℝ) : ℝ := (b / (1 - b ^ 2)) / (a / (1 - a ^ 2))

/-- `κ_m = κ₀/(1−b²)`. -/
def kappaM (κ0 b : ℝ) : ℝ := κ0 / (1 - b ^ 2)

end JudgeFolio
