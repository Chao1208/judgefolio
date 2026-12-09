# Lean 4 formalization of the JudgeFolio theory

This directory contains a Lean 4 formalization, built on Mathlib, of the theoretical statements in Section 3 and Appendices A and B.1 of the paper: Lemma 1, Propositions 1–4, Corollaries 1–2, the information boundary, and Eq. (B.1). Every proof is checked by the Lean kernel. No proof uses `sorry`, and the only axioms used are the three standard ones of Lean and Mathlib: `propext`, `Classical.choice`, and `Quot.sound`.

The library has 13 modules and about 5,200 lines, with 355 hand-written theorems and lemmas. `JudgeFolio.lean` is the entry point. Its header holds the same map as below, and the header of each module restates the corresponding statement of the paper.

## How to check

Install [elan](https://github.com/leanprover/elan), which reads the Lean version from `lean-toolchain` (Lean 4, v4.37.0-rc2). Mathlib is pinned to commit `d90ff83d480759c4319cefcc1a1507caf3880f1d` in `lakefile.toml` and `lake-manifest.json`. Do not run `lake update`, which would move the dependencies off the pinned versions.

```sh
cd lean
lake exe cache get   # download the prebuilt Mathlib
sh check.sh
```

`check.sh` runs three steps and stops with a non-zero exit code if any of them fails:

1. `lake build` compiles all modules from source.
2. `lake env lean AxiomCheck.lean` collects the axioms behind every constant in the library, including private and auto-generated ones, and fails if any axiom other than the three above appears. A `sorry`, a custom axiom, or `native_decide` would show up here.
3. `lake env leanchecker JudgeFolio.<Module>` replays the compiled declarations of each module through the kernel. This catches declarations added to the environment without kernel checking, which step 2 cannot see.

A successful run ends with `ALL CHECKS PASSED`. `lakefile.toml` turns off `autoImplicit`, so a misspelled name is an error and not a silently introduced variable.

## Map from the paper to the Lean theorems

Section, equation, and appendix numbers are those of the paper.

| Paper | File | Theorems |
|---|---|---|
| §3.1, portfolio Sharpe ratio equals `wᵀμ/√(wᵀΣw)` under full validity | `Basic.lean` | `sharpe_port`. Eq. (1), with invalid votes and the denominator, reduces to the `port` used here under full validity and `w ∈ Δ`: `portRet_eq_port` in `InfoBoundary.lean`. |
| Lemma 1 (Sharpe ratio and the error rate of the weighted majority vote, A.1) | `Lemma1.lean` | The statements for `R_i(w)` of Eq. (1) and the error probability of the weighted vote: (i) `lemma1_i_full`; (ii) `lemma1_ii_full`, `lemma1_ii_binary_full`; (iii) `lemma1_iii_eq_full`, `lemma1_iii_full`. Their building blocks: `lemma1_i_lower`, `lemma1_i_upper`, `share_isShare`, `portRet_eq_itemRet`, `cantelli_empirical` (Eq. (A.1)), `lemma1_ii`, `lemma1_ii_binary`, `errProb_binary`, `lemma1_iii_eq`, `lemma1_iii`. |
| Proposition 1 (under equal correlation the tangency portfolio is equal weights plus a linear tilt, A.2) | `Prop1.lean` | `prop1_mulV`, `prop1_scaled` (`Σw* = c·μ` with `c > 0`), `prop1_optimal` (maximal Sharpe ratio). The literal form `w* = Σ⁻¹μ / (1ᵀΣ⁻¹μ)`: `prop1_nrm_eq` (in `Prop2.lean`), `prop1_sum_pos`, `mulV_ccov_injective`. Eq. (A.2): `prop1_quad` (the closed form of `μᵀΣ⁻¹μ`), `srSq_tangency`, `srSq_wEQ`. The gain: `prop1_gain`, `prop1_gain_le`. |
| Proposition 2 (non-negative weights truncate at zero, A.2) | `Prop2.lean` | `prop2` (combined statement). Single-factor covariance: `prop2_sf`, `prop2_sf_unique`. Equal correlation: `prop2_cc`, `prop2_cc_unique`. The cutoff: `cutoff_exists`, `cutoff_unique`, `cutoffCC_exists`, `cutoffCC_unique`. Truncated-tilt form: `prop2_tilt`. Shared tools in `Tangency.lean`: `srOf_le_of_kkt` (sufficiency of the KKT conditions), `isTangency_nrm_of_kkt`, `tangency_unique`, `exists_isTangency` (a long-only tangency portfolio exists when `Σ` is positive definite). |
| Corollary 1 (a duplicated judge is not counted twice, A.5) | `Cor1.lean` | `cor1`, `cor1_port`, `cor1_sharpe`, `cor1_symmetric`, `cor1_symmetric_unique`. |
| Proposition 3 (posterior mean, A.3, Eqs. (8), (A.3), (A.5); Eq. (7) enters as the definition of `μ̃`) | `Prop3.lean`, `Cor2.lean` | (i) `NormalModel.condExp_mu` (`E[μ ∣ μ̂, ĝ] = μ̃`), `NormalModel.mmse`, `NormalModel.mutilde_eq_weighted`. (ii) For one judge: `NormalModel.integral_mutilde`, `NormalModel.cov_mutilde_mu`, `NormalModel.sd_mutilde`. Across judges, with possibly different `v_j`: `MultiNormalModel.pooled_moments` (in `Prop4Post.lean`). (iii) `NormalModel.corr_muhat_zstar`, `NormalModel.corr_ghat_zstar`, `NormalModel.prec_corr_mutilde`, `NormalModel.corr_linComb_le`, `prior_weight_eq`, `prior_weight_strictAnti`. Eq. (A.5): `NormalModel.corr_zS_add_smul_ghat`. Assumption (A1) can be realized: `exists_normalModel`. |
| Corollary 2 (the composite direction and `γ(k)`, A.3) | `Cor2.lean`, `Prop3.lean` | (i) `cor2_i`, with the random-variable form `NormalModel.mutilde_eq_direction`; this covers Eq. (A.4). (ii) `cor2_ii` (`icComb_le`, `icComb_eq_iff`); the proportionality in Eq. (A.6), `NormalModel.condExp_zstar` (`E[z* ∣ μ̂, ĝ] ∝ z_S + γ*·ĝ`), and `gammaStar_eq_gammaK` (`γ* = γ(k)`). (iii) `gammaK_abs_strictAnti`, `gammaK_elasticity`, `elasticity_mem`; the two rates `gammaK_abs_mul_sqrt_tendsto` (small `k`: `|γ|·√k` has a non-zero limit) and `gammaK_abs_mul_tendsto` (large `k`: `|γ|·k`); the limits of the elasticity, `psi_tendsto_zero` and `psi_tendsto_one`. |
| Proposition 4 (tangency portfolio under the posterior mean, A.4, Eqs. (A.7), (A.8)) | `Prop4.lean`, `Prop4Post.lean` | (i) `prop4_i` (the conditional expectation is linear in `μ`); `MultiNormalModel.condExp_mu_all` (`E[μ_j ∣ μ̂, ĝ of all judges] = μ̃_j` when the judges' variables are mutually independent), `MultiNormalModel.posterior_sharpe`. Maximality: `MultiNormalModel.posterior_sharpe_max_rule` (when `w*` is a measurable function of the data, no fixed `w ∈ Δ` has a higher posterior expected Sharpe ratio than the rule `w*`), obtained from `MultiNormalModel.posterior_sharpe_max` and `MultiNormalModel.posterior_sharpe_rule`. The model can be realized: `exists_multiNormalModel`. (ii) `srSq_tilt` (Eq. (A.7)), `prop4_ii_opt`, `prop4_ii_gain` (Eq. (A.8)), `prop4_ii_gain_frac`; the second half as one statement, `prop4_ii_combined` (from `prop4_ii_posterior`, `prop4_ii_longonly`, `tilt_nonneg_of_le_lamC`). |
| Remark after Proposition 4 (general covariance, Eq. (A.9)) | `Prop4.lean` | `sharpe_tilt_hasDerivAt` (the derivative at `λ = 0`, which is the first-order coefficient). |
| §3.7, last sentence (a direction with negative IC does worse than equal weights) | `Prop4.lean` | `tilt_neg_ic_lt`. |
| Information boundary without revealing items (A.5, Eq. (A.10)) | `InfoBoundary.lean` | `sr_model1`, `sr_model2`, `sr_eq_both` (the three lines of Eq. (A.10)), `sr_diff`, `info_boundary`, `no_vote_only_rule_beats_both`; existence form `info_boundary_exists`. |
| Eq. (B.1) (the truncated tilt of JudgeFolio-1 and the cutoff equation) | `B1.lean` | `b1_cutoff`, `b1_necessary`, `eq13_isTangency`, `eq13_unique`. (`b1_eq` only rewrites the definition of `s_λ`.) |

## Where the Lean statements differ from the paper

- Cross-sectional quantities are population moments over a finite index set (division by `p`, not `p − 1`). In Lean `x / 0 = 0`, so `sharpe` and `corr` are 0 when a standard deviation is 0, where the paper leaves them undefined or `+∞`. The hypotheses of the theorems exclude these cases, with one exception: `lemma1_ii_binary` becomes the trivial bound `ε ≤ 1` when `σ_R = 0`, and in that case `lemma1_ii` gives `ε ≤ 0`.
- Lemma 1 assumes that on every item the valid votes have positive total weight (`Σ_j w_j M_ij > 0`). Without it the denominator of Eq. (1) is zero. The current version of the paper writes this condition in the lemma; earlier versions omit it. Weights and validity indicators are only required to be non-negative.
- The project does not define matrix inverses. `u = Σ⁻¹μ` is written as `Σu = μ` throughout.
- The upper bound on the gain in Proposition 1, `prop1_gain_le`, holds for arbitrary weights, which is stronger than the long-only case the paper needs. In the proof in Appendix A.2, the "only if" direction of "equality holds if and only if `w ∝ Σ⁻¹μ`" is not formalized. Propositions 1 and 2 and Corollary 1 do not depend on it.
- The remark to Proposition 2 on the degenerate case `θ ≥ μ̄` is not formalized. `prop2_tilt` is stated for `θ < μ̄`, as in the paper.
- Proposition 3 is stated on a probability space, and IC is defined as the population correlation with `z*`. `NormalModel` describes one judge. The cross-judge moments of part (ii) are `MultiNormalModel.pooled_moments`, which treats the judge as drawn uniformly from the panel. Technical hypotheses: `z*`, `u`, and `ξ` are measurable; `s > 0` and `v > 0` (implicit in the paper); (A2) is written as `κ₀ > 0`, `k > 0` (with `k` real), and `v = κ₀s²/k`; the comparison class in `mmse` is the square-integrable functions measurable with respect to `σ(μ̂, ĝ)`. The maximality in part (iii) is the inequality `corr(c₁μ̂ + c₂ĝ, z*) ≤ corr(μ̃, z*)`.
- For Eq. (A.6) only the proportionality is formalized. The first equality (the precision-weighted form) is not a separate theorem.
- Proposition 4 (i) assumes that all the variables `(z*_j, u_j, ξ_j)` of all judges are mutually independent. The current version of the paper states this as "the triples `(z*_j, u_j, ξ_j)` independent across judges"; earlier versions say "independent judge noise" in the statement and "mutually independent" in the proof. Independence of the noise terms `ξ_j` alone would not be enough. `prop4_i` assumes each `μ_j` is integrable, which holds in the model. Maximality assumes `Σ` is positive definite and `w*` is measurable with respect to the data.
- The second half of Proposition 4 (ii) takes the conclusion of Proposition 3 (ii) as a hypothesis: over the finite panel, `μ̃` has mean `μ̄` and standard deviation `IC·σ_μ`. The step from population moments on the probability space to moments over a finite panel is not formalized; it is the idealization the paper makes when it takes cross-sectional moments at their population values.
- Eq. (A.9) is formalized as a derivative, which gives a remainder of `o(λ)`. The `O(λ²)` of the paper is not proved.
- The information boundary is stated for a fixed vote matrix: the two models are the same matrix paired with two gold labelings. The probability layer of the paper's statement (`V^A` and `V^B` independent and uniform, so that the votes have the same distribution under both models) is not formalized. The three lines of Eq. (A.10) and the formula for the difference need neither `w ∈ Δ` nor `0 < q < 1`. `info_boundary` assumes `W_A, W_B > 0`. The current version of the paper writes this condition in the statement (positive weight on both groups); earlier versions have it only in the proof.
- The duplicated judge of Corollary 1 is represented by the index set `Option J`, where `none` is the copy of `j₀`.
