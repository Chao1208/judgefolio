/-
JudgeFolio formalization: root file (table mapping statements in the paper to Lean theorems)
Paper: JudgeFolio, §3 and Appendices A and B.1.
Toolchain: Lean 4 (`lean-toolchain`) + Mathlib commit d90ff83d480759c4319cefcc1a1507caf3880f1d
(`lakefile.toml`, `lake-manifest.json`).
How to check (`sh check.sh` runs everything at once): `lake build`, with no `sorry` in any module;
`lake env lean AxiomCheck.lean` collects the axioms of every constant, and only `propext`,
`Classical.choice`, `Quot.sound` appear; `lake env leanchecker JudgeFolio.<module>` replays each
module in the kernel. `autoImplicit` is turned off in `lakefile.toml`, so a misspelled name does
not silently become a universally quantified variable.

Table (left: paper; right: file and theorem names)

* §3.1, the portfolio Sharpe written as `wᵀμ/√(wᵀΣw)` -- `Basic.lean`: `sharpe_port`.
  When all votes are valid and `w ∈ Δ`, Eq. (1) (with invalid votes and the denominator) is the
  `port` used here: `portRet_eq_port` in `InfoBoundary.lean`.
* Lemma 1 (Sharpe and the error rate of the weighted majority vote, A.1) -- `Lemma1.lean`
  The full statement of the paper (stated for `R_i(w)` of Eq. (1) and the error probability of
  the weighted majority vote):
  (i) `lemma1_i_full`; (ii) `lemma1_ii_full`, `lemma1_ii_binary_full`;
  (iii) `lemma1_iii_eq_full`, `lemma1_iii_full`.
  The layers they are built from: `lemma1_i_lower`, `lemma1_i_upper`, `share_isShare`,
  `portRet_eq_itemRet`, `cantelli_empirical` (Eq. (A.1)), `lemma1_ii`, `lemma1_ii_binary`,
  `errProb_binary`, `lemma1_iii_eq`, `lemma1_iii`.
* Proposition 1 (under constant correlation, tangency portfolio = equal weights + linear tilt,
  A.2) -- `Prop1.lean`
  `prop1_mulV` (`Σw* = c·μ`), `prop1_const_pos` (`c > 0`), `prop1_scaled` (`Σ(w*/c) = μ`),
  `prop1_optimal` (maximal Sharpe);
  the literal form `w* = Σ⁻¹μ / (1ᵀΣ⁻¹μ)`: `prop1_nrm_eq` (in `Prop2.lean`), `prop1_sum_pos`,
  `mulV_ccov_injective`;
  Eq. (A.2): `prop1_quad` (the `μᵀΣ⁻¹μ` in the first line), `srSq_tangency`, `srSq_wEQ`;
  the gain: `prop1_gain`, `prop1_gain_le`.
* Proposition 2 (nonnegative weights = truncation at zero, A.2) -- `Prop2.lean`
  `prop2` (combined statement); single-factor covariance: `prop2_sf`, `prop2_sf_unique`;
  constant correlation: `prop2_cc`, `prop2_cc_unique`;
  the cutoff: `cutoff_exists`, `cutoff_unique`, `cutoffCC_exists`, `cutoffCC_unique`;
  the truncated-tilt form: `prop2_tilt`.
  Shared tools are in `Tangency.lean`: `srOf_le_of_kkt` (sufficiency of the KKT conditions),
  `isTangency_nrm_of_kkt`, `tangency_unique`, `exists_isTangency` (a long-only tangency
  portfolio exists when `Σ` is positive definite).
* Corollary 1 (duplicate judges are not counted twice, A.5) -- `Cor1.lean`
  `cor1`, `cor1_port`, `cor1_sharpe`, `cor1_symmetric`, `cor1_symmetric_unique`.
* Proposition 3 (posterior mean, A.3, Eqs. (8), (A.3), (A.5); Eq. (7) enters `μ̃` as a
  definition) -- `Prop3.lean`, `Cor2.lean`
  (i) `NormalModel.condExp_mu` (`E[μ ∣ μ̂, ĝ] = μ̃`), `NormalModel.mmse`,
      `NormalModel.mutilde_eq_weighted`;
  (ii) per judge: `NormalModel.integral_mutilde`, `NormalModel.cov_mutilde_mu`,
       `NormalModel.sd_mutilde`;
       cross-sectional moments across judges (the `v_j` may differ from judge to judge):
       `MultiNormalModel.pooled_moments` (in `Prop4Post.lean`);
  (iii) `NormalModel.corr_muhat_zstar`, `NormalModel.corr_ghat_zstar`,
        `NormalModel.prec_corr_mutilde`, `NormalModel.corr_linComb_le`, `prior_weight_eq`,
        `prior_weight_strictAnti`;
  Eq. (A.5): `NormalModel.corr_zS_add_smul_ghat`; assumption (A1) is realizable:
  `exists_normalModel`.
* Corollary 2 (the combined direction and `γ(k)`, A.3) -- `Cor2.lean`, `Prop3.lean`
  (i) `cor2_i` (random-variable form: `NormalModel.mutilde_eq_direction`; it covers the content
      of Eq. (A.4));
  (ii) `cor2_ii` (`icComb_le`, `icComb_eq_iff`); the proportionality in Eq. (A.6):
       `NormalModel.condExp_zstar` (`E[z* ∣ μ̂, ĝ] ∝ z_S + γ*·ĝ`) and `gammaStar_eq_gammaK`
       (`γ* = γ(k)`);
  (iii) `gammaK_abs_strictAnti`, `gammaK_elasticity`, `elasticity_mem`; the proportionality
        relations `gammaK_abs_mul_sqrt_tendsto` (small `k`: `|γ|·√k` has a nonzero limit) and
        `gammaK_abs_mul_tendsto` (large `k`: `|γ|·k`);
        the limits of `ψ_k`, which give the limits 1/2 and 1 of the elasticity:
        `psi_tendsto_zero`, `psi_tendsto_one`.
* Proposition 4 (tangency portfolio under the posterior mean, A.4, Eqs. (A.7), (A.8))
  -- `Prop4.lean`, `Prop4Post.lean`
  (i) `prop4_i` (the conditional expectation is linear in `μ`);
      `MultiNormalModel.condExp_mu_all` (when the variables of the judges are mutually
      independent, `E[μ_j ∣ μ̂, ĝ of all judges] = μ̃_j`), `MultiNormalModel.posterior_sharpe`;
      maximality: `MultiNormalModel.posterior_sharpe_max_rule` (when `w*` is a measurable
      function of the data, the posterior expected Sharpe of any fixed `w ∈ Δ` is at most the
      posterior expected Sharpe of the rule `w*`), obtained from
      `MultiNormalModel.posterior_sharpe_max` and `MultiNormalModel.posterior_sharpe_rule`;
      the model is realizable: `exists_multiNormalModel`;
  (ii) `srSq_tilt` (Eq. (A.7)), `prop4_ii_opt`, `prop4_ii_gain` (Eq. (A.8)),
       `prop4_ii_gain_frac`;
       the combined statement of the second half: `prop4_ii_combined` (assembled from
       `prop4_ii_posterior`, `prop4_ii_longonly`, `tilt_nonneg_of_le_lamC`).
  The remark after the proposition (general covariance, Eq. (A.9)): `sharpe_tilt_hasDerivAt`
  (the derivative at `λ = 0`, i.e. the first-order coefficient).
  The last sentence of §3.7 in the main text (a direction with negative IC is worse than equal
  weights): `tilt_neg_ic_lt`.
* Information boundary with no labeled items (A.5, Eq. (A.10)) -- `InfoBoundary.lean`
  `sr_model1`, `sr_model2`, `sr_eq_both` (the three lines of Eq. (A.10)), `sr_diff`,
  `info_boundary`, `no_vote_only_rule_beats_both`; existential form: `info_boundary_exists`.
* Eq. (B.1) (correspondence between the truncated tilt of JudgeFolio-1 and the cutoff equation)
  -- `B1.lean`
  `b1_cutoff`, `b1_necessary`, `eq13_isTangency`, `eq13_unique` (`b1_eq` only rewrites the
  definition of `s_λ`).

Differences from the statements in the paper (details are in the header of each file)
* Cross-sectional quantities are always population moments over a finite index set (divided by
  `p`, not `p − 1`). In Lean `x / 0 = 0`: when the standard deviation is 0, `sharpe` and `corr`
  take the value 0 (in the paper they are undefined or `+∞`). Each theorem either has hypotheses
  that exclude these cases or remains true in them under this convention (for example
  `sr_model1`, `sr_model2`, `sr_eq_both`, `sr_diff` when `σ_q = 0`, where both sides are 0).
  In `lemma1_ii_binary`, and so in `lemma1_ii_binary_full`, the convention makes the statement
  weaker than the one in the paper: it becomes the trivial `ε ≤ 1` when `σ_R = 0` (in that case
  `lemma1_ii` and `lemma1_ii_full` with `h = 0` give `ε ≤ 0`).
* Lemma 1 assumes that on every item the weights of the valid votes have a positive sum
  (`Σ_j w_j M_ij > 0`; otherwise the denominator of Eq. (1) is 0). The current version of the
  paper writes this condition in the lemma; earlier versions omit it.
  The weights and the validity indicators are only required to be nonnegative.
* The project does not define the inverse matrix: `u = Σ⁻¹μ` is always written as `Σu = μ`.
* The upper bound on the gain in Proposition 1, `prop1_gain_le`, holds for arbitrary weights,
  which is stronger than the "long-only" case the paper needs.
  The necessity direction of "equality holds if and only if `w ∝ Σ⁻¹μ`" in the proof in
  Appendix A.2 is not formalized (Propositions 1, 2 and Corollary 1 do not depend on it).
* The remark of Proposition 2 on "the degenerate case `θ ≥ μ̄`" is not formalized; `prop2_tilt`
  is stated only for `θ < μ̄`, in agreement with the paper.
* Proposition 3 is stated on a probability space, and the IC is defined as the correlation
  coefficient with `z*` (population value). `NormalModel` is a single judge; the cross-sectional
  moments across judges in part (ii) of the paper are `MultiNormalModel.pooled_moments` (the
  judges are treated as a cross-section drawn with equal probabilities).
  Technical hypotheses: `z*`, `u`, `ξ` are measurable; `s > 0`, `v > 0` (implicit in the paper);
  (A2) is written as `κ₀ > 0`, `k > 0` (`k` is a real number), `v = κ₀s²/k`; the comparison class
  of `mmse` consists of the functions that are measurable with respect to `σ(μ̂, ĝ)` and square
  integrable.
  The "maximal" in (iii) is written as the inequality of ICs
  `corr(c₁μ̂ + c₂ĝ, z*) ≤ corr(μ̃, z*)`, without a further layer of `P(·)` around it.
* Only the proportionality in Eq. (A.6) is formalized; the first equality (the
  precision-weighted form) is not formalized.
* Independence in Proposition 4 (i): all the variables `(z*_j, u_j, ξ_j)` of all judges are
  mutually independent. The current version of the paper states this as "the triples
  `(z*_j, u_j, ξ_j)` independent across judges", which agrees with the hypothesis here; earlier
  versions say "independent judge noise" in the statement. The proof in the paper says
  "mutually independent". Independence across judges of the noise `ξ_j` alone is not enough.
  `prop4_i` requires each `μ_j` to be integrable (automatic in the model); maximality requires
  `Σ` to be positive definite and `w*` to be measurable with respect to all the data.
* The second half of Proposition 4 (ii) takes the conclusion of Proposition 3 (ii) as a
  hypothesis (on the finite cross-section, `μ̃` has mean `μ̄` and standard deviation `IC·σ_μ`);
  there is no formalized link between the population moments on the probability space and the
  moments of the finite cross-section. This is the idealization "cross-sectional moments take
  their population values" of the paper.
* Eq. (A.9) is formalized as a derivative, with remainder `o(λ)`; the `O(λ²)` written in the
  paper is not proved.
* The information boundary is stated for a fixed vote matrix: the two models are the same matrix
  paired with two sets of gold labels, and the probabilistic layer of "the votes have the same
  distribution" in the statement of the paper (`V^A`, `V^B` independent and uniform) is not
  formalized. The three lines of Eq. (A.10) and the formula for the difference do not need
  `w ∈ Δ` or `0 < q < 1`; `info_boundary` assumes `W_A, W_B > 0` (the current version of the
  paper writes this in the statement; earlier versions have it only in the proof).
* The duplicate judge of Corollary 1 is represented by the index set `Option J` (`none` is the
  copy of `j₀`).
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
