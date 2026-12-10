# JudgeFolio

Code and data for the paper *JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets* ([arXiv:2612.10937](https://arxiv.org/abs/2612.10937)).

JudgeFolio selects and weights a panel of LLM judges by treating judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level, and the weights maximize the Sharpe ratio of this portfolio. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. Both priors carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from first moments.

## Contents

| Path | Content |
|---|---|
| `data/` | Votes of the 30 LLM judges on every item of the 232 tasks of the paper (197 training tasks and 35 test tasks), gold labels for 209 of the tasks, and the table of source datasets |
| `prompts/` | Prompt templates of the 232 tasks |
| `supplementary/` | Supplementary Tables S1–S23, which the appendix of the paper refers to |
| `lean/` | Lean 4 formalization of the theoretical statements of the paper |

The experiment code is in preparation and will be added to this repository.

## Third-party datasets are not redistributed

The 232 tasks are built from existing human-labeled datasets. Because of the licenses of these datasets, we do not redistribute them: this repository contains no item text and no individual human annotations (the prompt template of `pap-1500` quotes one three-word example from its source dataset). It contains what we produced ourselves, namely the votes of the judges and the gold label of each item, which we compiled from the human annotations of the source datasets. `data/sources.csv` lists the source dataset of each task, with its reference, URL, and license, and the rule by which the gold label is obtained.

We do not release the gold labels of 23 tasks, for which we found terms that prohibit or restrict redistribution or that require permission. For these tasks the two gold columns of the vote files are empty; the votes of the judges on these tasks are released:

- the license or terms of the dataset prohibit derivatives or redistribution: `dwug-en-1500`, `dwug-de-1500`, `dwug-es-1500`, `dwug-sv-1500`, `brunato2018-1200`, `exist23-sexism-950` (test);
- the terms of use of the dataset restrict publishing or copying its content, or attach conditions to the redistribution of derivatives: `gpqa-extended-546`, `wikiqa-1663`, `race-high-950` (test);
- the texts that the dataset annotates come from a source whose terms prohibit derivatives, sharing, or distribution, or from a corpus distributed under its own agreement: `dialsummeval-cons-1400`, `tofueval-1777`, `asap-aes-1500`, `dynasent-r1-2000`, `lau2017-bnc-2500`, `pragbank-726` (test);
- the dataset is available only on request or after accepting access terms, or its data file asks users to contact the authors before use: `voiced-2338`, `wildguardtest-a-850`, `wildguardtest-b-850`, `md-agreement-offensive-1500`, `sprouse2013-1000`, `unimoral-en-488` (test), `smb21-ellipsis-950` (test), `sprouse12-adger-me-950` (test).

The rule by which their gold labels are obtained from the source datasets is given in `data/sources.csv`.

## Data

`data/tasks.csv` has one row per task:

| Column | Meaning |
|---|---|
| `task` | Name of the task |
| `split` | `train` or `test` |
| `family` | Task family |
| `source_unit` | Data source; tasks from the same source share one value |
| `n_items` | Number of items in the vote file. The number at the end of a task name is part of the name and can differ from this count; `data/sources.csv` explains the difference for each task |
| `n_items_majority`, `n_items_expert` | Number of items that have a label under human-majority labels and under expert labels |
| `n_labels` | Length of the label list of the task |
| `n_clusters` | Number of item clusters |
| `gold_released` | 1 if the vote file of the task contains the gold labels, 0 for the 23 tasks whose gold labels are not released |

`data/sources.csv` has one row per task: the source dataset, its reference, URL, and license, the rule by which the human-majority label is obtained (`gold_rule`), the rule of the expert label where the task has one (`expert_gold_rule`), and notes on how the items were selected.

`data/labels.json` maps each task to its label list. The label names are ours and can differ in spelling or case from the answer words of the prompt template (for example, `e`, `n`, and `c` in `chaosnli-mnli-m-1599` and `chaosnli-snli-1514`).

`data/votes/<split>/<task>.csv` has one row per item:

| Column | Meaning |
|---|---|
| `item_id` | Identifier of the item within the task, derived from the source dataset |
| `cluster` | Index of the item cluster within the task. The paper splits each task by item cluster |
| `n_options` | Number of labels that the item can take; the chance level of the item is 1/`n_options` |
| `gold_majority` | Human-majority label of the item, or `-1` if the item has none (for example, when the human annotators are tied). Empty in the 23 tasks whose gold labels are not released |
| `gold_expert` | Label of the item under expert labels, or `-1` if the item has none. The expert label replaces the human-majority label where a task provides one; the two columns differ on 15 training tasks (14 of them among the tasks whose gold labels are released) and on no test task. Empty in the 23 tasks whose gold labels are not released |
| `Judge01` to `Judge30` | Vote of each judge, or `-1` if the judge has no valid vote on the item |

Gold labels and votes are given as the position of the label in the label list of the task, counted from 0. This position is not the position of an option within the item, and it should not be compared with `n_options`: in tasks whose items have different numbers of options, `n_options` can be smaller or larger than the length of the label list.

A judge is correct on an item if its vote equals the gold label, and has no value on the item if its vote is `-1`. The paper departs from this rule in 44 cells. The 43 cells of `mqm-zhen-1500` are listed in `data/correctness_overrides.csv` (columns `task`, `item_id`, `judge`, `correct`, where `correct` is 1, 0, or `-1` for no value); the remaining cell is in `sprouse2013-1000`, whose gold labels are not released. In some tasks, items with identical text are merged into one item. The vote file gives the vote of each judge on one item of the group, whereas the paper scores the judge by the majority of its votes over the group, with no value when they are tied. The two differ in these 44 cells. With the overrides, the files reproduce the correctness matrices of the paper exactly for the 209 tasks whose gold labels are released. The gold label of a merged item is the majority of the human votes pooled over the group.

For tasks whose source dataset provides a single label per item (for example an answer key) or its own aggregated label, `gold_majority` is that label.

Item identifiers are derived from the identifiers and fields of the source datasets. Names of systems that appear in some identifiers are the systems evaluated in those datasets, not our judges. In `socialchem-action-1500`, the title words in 331 identifiers were removed because they are part of the item text.

The vote files have 303,015 items in total. The training set has 272,373 items, of which 272,082 have a human-majority label; these are the items evaluated in the paper under human-majority labels. The test set has 30,642 items, all with a human-majority label. The 23 tasks whose gold labels are not released (17 training tasks and 6 test tasks) account for 23,883 of the training items and 5,014 of the test items.

The judges are not named in these files. They appear as Judge01 to Judge30, in an order unrelated to Table G.1 of the paper, and the order is the same in every file. We do not provide the mapping from these names to the judges of Table G.1.

## Prompt templates

`prompts/<split>/<task>.txt` is the prompt template of the task, the same for all judges. Fields in braces are filled with the fields of the item in our processed item files; the code that builds these fields from the source datasets will be released with the experiment code. In `gug-1500`, the template offers the answers 1 to 4, and the answers 1 and 2 are merged into one label. The directory covers all 232 tasks; tasks that were collected with the same template have identical files (158 distinct templates).

## Supplementary tables

`supplementary/JudgeFolio_Supplementary_Tables.html` contains Supplementary Tables S1–S23. Open the file in a browser; the formulas are rendered by MathJax, which the page loads from a CDN.

## Lean formalization

`lean/` formalizes Lemma 1, Propositions 1–4, Corollaries 1–2, the information boundary, and Eq. (B.1), with every proof checked by the Lean kernel. See `lean/README.md` for the map from the paper to the Lean theorems and for how to run the check.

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

The votes of the judges and the other files that we compiled in `data/`, `prompts/`, and `supplementary/` are released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0). The gold labels are derived from the source datasets and remain subject to the licenses of those datasets, which are listed in `data/sources.csv`.

Last updated: December 11, 2026.
