# JudgeFolio

Code and data for the paper *JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets*.

JudgeFolio selects and weights a panel of LLM judges by treating judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level, and the weights maximize the Sharpe ratio of this portfolio. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. Both priors carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from first moments.

## Status

The release is in preparation, and nothing has been uploaded yet. It will contain:

- the code;
- the per-item votes of the 30 LLM judges;
- the gold labels of the 232 human-labeled tasks.

## Citation

A citation entry will be added once the preprint is online.

## License

The code is released under the MIT License; see `LICENSE`.

Last updated: December 6, 2026.
