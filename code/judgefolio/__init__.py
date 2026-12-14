"""JudgeFolio: weighting LLM judges like a portfolio with training priors.

Method core of the paper "JudgeFolio: Weighting LLM Judges Like a Portfolio
with Training Priors Across Labeling Budgets" (arXiv:2612.10937).

Modules:
  constants   calibrated constants and the evaluation protocol
  data        reading the votes and gold labels; check that the gold labels are complete
  portfolio   moments, Ledoit-Wolf covariance, long-only tangency portfolio
  methods     JudgeFolio, JudgeFolio-1, JudgeFolio (no prior)
  baselines   equal weights, one-coin, best single judge, Dawid-Skene
  priors      training priors, computed from all training tasks
  selection   random splits by item cluster and entropy-based item selection
  metrics     Sharpe ratio and weighted-majority accuracy
  evaluate    the seven methods on one task across labeling budgets
  summary     from splits to data sources, bootstrap intervals, paired differences, label savings
  diagnostics reference portfolio and alignment of the prior direction
  variants    JudgeFolio and JudgeFolio-1 with one setting changed; intermediate methods
  controls    baselines that are given a prior
  supplement  functions of the supplementary analyses of the appendix
  mincq       MinCq on the binary tasks
  downstream  ranking held-out judges with aggregated labels
  calibration the constants b, kappa_0, and nu from their definitions
  optimism    optimism from selecting the method on the training set
"""
from . import (baselines, calibration, constants, controls, data, diagnostics, downstream,  # noqa: F401
               evaluate, methods, metrics, mincq, optimism, portfolio, priors, selection, summary,
               supplement, variants)

__version__ = "0.3.0"
