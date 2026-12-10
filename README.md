# JudgeFolio

Code and data for the paper *JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets* ([arXiv:2612.10937](https://arxiv.org/abs/2612.10937)).

JudgeFolio selects and weights a panel of LLM judges by treating judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level, and the weights maximize the Sharpe ratio of this portfolio. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. Both priors carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from first moments.

## Status

The release is in preparation. Available now:

- `lean/`: a Lean 4 formalization of the theoretical statements of the paper (Lemma 1, Propositions 1–4, Corollaries 1–2, the information boundary, and Eq. (B.1)), with every proof checked by the Lean kernel. See `lean/README.md` for the map from the paper to the Lean theorems and for how to run the check.

Still to come:

- the code;
- the per-item votes of the 30 LLM judges;
- the gold labels of the 232 human-labeled tasks.

## Citation

The paper is on arXiv: [arXiv:2612.10937](https://arxiv.org/abs/2612.10937).

```bibtex
@misc{li2026judgefolio,
  title         = {JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets},
  author        = {Li, Chao and Guan, Yong and Yu, Yingying and Wang, Zhiyang},
  year          = {2026},
  eprint        = {2612.10937},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## License

The code is released under the MIT License; see `LICENSE`.

Last updated: December 10, 2026.
