# Code: method core and main-text experiments

This directory contains the method core of the paper: JudgeFolio, JudgeFolio-1, JudgeFolio (no prior), and the four baselines (equal weights, one-coin, best single judge, Dawid–Skene), as plain functions on NumPy arrays, together with the calibrated constants, the computation of the training priors, a reader of the files in `data/`, and one example. `experiments/` holds the scripts behind the results of the main text (Section 4 and the numbers of the abstract). The scripts behind the appendix are not part of this directory yet.

## Complete data only

**The code needs the gold labels of all 232 tasks and does not run on the files of this repository alone.** The gold labels of 23 tasks (17 training tasks and 6 test tasks, `gold_released = 0` in `data/tasks.csv`) are not distributed with this repository. The results of the paper are computed from all 232 tasks, with training priors computed from all 197 training tasks, and the code was checked on these complete data only. It is not meant to be run on a part of the tasks, and we do not report results for a part of the tasks. The example and every experiment script therefore check the gold labels first; while some are missing, they stop and list the tasks, before anything is computed.

To supply the missing gold labels, put one file `<task>.csv` for each of the 23 tasks into a directory and pass it with `--gold-dir` (the argument `gold_dir` of the functions). A file has the columns `item_id`, `gold_majority`, `gold_expert`: the `item_id` values are those of the vote file of the task, and the two gold columns hold the index of the label in the list of the task in `data/labels.json`, or `-1` if the item has no label under that gold standard. The labels come from the source datasets listed in `data/sources.csv`, under their own terms; to reproduce the paper they must be the labels as curated for the paper (items with identical text are merged, see the README at the root).

## Requirements

Python 3.11 or later with NumPy and SciPy; the pinned versions `numpy==2.3.3` and `scipy==1.16.2` do not install on earlier versions of Python. The code was run with Python 3.12.15 and these two versions:

```
pip install -r requirements.txt
```

Nothing is installed from this directory; run the commands below from `code/`. The code reads only `data/`, `code/protocol.json`, and the directory given with `--gold-dir`; it does not access the network. `experiments/plot_figure2.py` also needs matplotlib, which is optional and not in `requirements.txt`.

## Example

```
python examples/run_task.py --gold-dir <dir>
python examples/run_task.py --gold-dir <dir> --task ambifc-950 --gold majority --budgets 0,10,50,200
```

For one task and a few labeling budgets k, the example computes the training prior of the task from all 197 training tasks and the weights of the seven methods on 20 random splits of the task, and prints the Sharpe ratio, the weighted-majority accuracy, and the effective number of judges on the held-out evaluation sets (means over the splits), followed by the largest weights of the first split. It takes less than half a minute, most of it for the training priors. A budget larger than the labeling pool of a split is skipped for that split; a column is the mean over the splits where the budget fits. The beginning of the output of the first command, with the gold labels of the paper:

```
Task ambifc-950 (test, family nli): 950 items, 30 judges, 3 labels, gold standard: majority
Training prior: computed from 197 training tasks; m0 = 0.4640, sigma0 = 0.0384, rho_E = 0.557
Constants: b = 0.1661, kappa0 = 68.41, nu = 574.7
Labeling pool: 439 to 508 items over the 20 splits

Sharpe ratio (mean over splits)
  method                     k = 0    k = 10    k = 50   k = 200
  Equal weights             1.1360    1.1360    1.1360    1.1360
  One-coin                  1.1329    1.1379    1.1520    1.1416
  Best single judge            n/a    0.9613    0.9921    1.0610
  Dawid-Skene               1.1328    1.1332    1.1338    1.1359
  JudgeFolio                1.1377    1.1400    1.1605    1.1725
  JudgeFolio-1              1.1379    1.1513    1.1619    1.1610
  JudgeFolio (no prior)     1.1360    1.1315    1.1503    1.1780
```

`--task` takes any of the 232 tasks.

## Using the functions

```python
import numpy as np
from judgefolio import data, evaluate, methods, metrics, priors

stored = priors.training_priors("majority", gold_dir="my_gold")   # priors of all tasks from the 197 training tasks;
                                                           # raises data.GoldIncomplete while gold labels are missing
task = data.load_task("ambifc-950", gold="majority", gold_dir="my_gold")   # votes, returns, gold labels of one task
prior, nu = stored["priors"][task.name], stored["constants"]["nu"]

labeled = np.arange(50)                                    # indices of the labeled items
X, M = task.R[labeled], task.M[labeled]                    # returns of Eq. (1) and validity mask
w, parts = methods.judgefolio_weights(X, M, prior, task.kbar, nu)

rest = np.setdiff1d(np.arange(task.n_items), labeled)
print(metrics.sharpe(task.R[rest], task.M[rest], w[None])) # Sharpe ratio of Eq. (2) on the other items

W = evaluate.method_weights(task, labeled, prior, nu)      # the seven methods, in the order evaluate.METHODS
```

`evaluate.evaluate_task` runs the protocol of Section 4.1 on one task: random splits by item cluster, entropy-based selection of the labeled items, all labeling budgets, and the scores on the evaluation sets.

## Modules and the paper

| Module | Content | Paper |
|---|---|---|
| `judgefolio/constants.py` | Calibrated constants b, κ₀, ν for the two gold standards; constants of JudgeFolio-1; number of splits and labeling budgets | Section 4.1, Appendix B.2, Appendix B.3 |
| `judgefolio/data.py` | Reader of `data/` and of the gold labels of `gold_dir`: votes, gold labels, correctness, excess returns, vote entropy; check that the gold labels of all tasks are available | Section 3.1, Eq. (1) |
| `judgefolio/portfolio.py` | Masked moments, Ledoit–Wolf covariance, long-only tangency portfolio (Charnes–Cooper transformation, SLSQP), closed form under constant correlation, truncated tilt | Sections 3.2 to 3.6, Proposition 2, Eqs. (10) and (13) |
| `judgefolio/methods.py` | `judgefolio_weights`: posterior mean, combined covariance, tangency portfolio. `judgefolio1_weights` and `judgefolio1_weights_direct`: labeled-item evidence, reliability, tilt strength, truncated tilt. `judgefolio_no_prior_weights` | Section 3.5, Eqs. (7) to (10), (B.4); Section 3.6, Eqs. (11) to (13), (B.5), (B.6); Appendix B.1 |
| `judgefolio/baselines.py` | Equal weights; one-coin log-odds weights and the unsupervised one-coin used at k = 0; best single judge; Dawid–Skene with the labeled items clamped | Section 4.1 |
| `judgefolio/priors.py` | Residual skill, prior direction with its shrinkage, level, dispersion, and correlation prior of a task from a set of training tasks; the priors of all tasks from the 197 training tasks; reader of `protocol.json` | Section 3.4, Eqs. (4) to (6), (B.3) |
| `judgefolio/selection.py` | Random splits by item cluster; entropy order of the labeling pool | Section 4.1, Appendix B.3 |
| `judgefolio/metrics.py` | Sharpe ratio, weighted-majority accuracy, effective number of judges | Eqs. (1) and (2), Appendix B.3 |
| `judgefolio/evaluate.py` | The seven methods for one set of labeled items; the evaluation of one task across splits and budgets | Section 4.1 |
| `judgefolio/summary.py` | From splits to tasks to data sources; family-clustered bootstrap intervals; paired differences; label savings; share of the gap to the reference portfolio; agreement of Sharpe and accuracy differences | Section 4.1 (protocol), Sections 4.2 to 4.4, Appendix C.3 |
| `judgefolio/diagnostics.py` | Reference portfolio; alignment of the prior direction with the judges' accuracies | Sections 4.4, 4.5, and 6 |

Judges are always in the order `Judge01` to `Judge30` of the vote files.

## Training priors

`priors.training_priors` computes the training prior of every task with the functions of `judgefolio/priors.py` from all 197 training tasks, as in the paper: the prior direction ĝ (30 numbers, in the order `Judge01` to `Judge30`), the level m₀, the dispersion σ₀, and the average prior correlation ρ_E. The prior of a task leaves out the task itself, the training tasks of its source unit, and the excluded tasks listed in `protocol.json`, so that 187 to 197 training tasks enter it. Six training tasks have no training task of their family outside their own source unit; their prior is taken over all families (Appendix B.3). The repository contains no precomputed priors.

`protocol.json` gives, for each task, the two integer seeds with which the paper draws the random splits and breaks ties of the best single judge, and the training tasks that are left out of its prior in addition to those of its own source unit. It contains no quantity computed from votes or gold labels.

The constants b, κ₀, and ν in `judgefolio/constants.py` are the values of the paper, calibrated on all 197 training tasks (Appendix B.2). The calibration procedure is not part of this directory.

## Conventions

- **Class of an item.** The experiments of the paper work from the correctness of the judges and their votes, and take the class of an item to be the label voted by a judge that is correct on it (`data.recover_labels`). If no judge is correct on an item, its class is the other label in a task with two labels and unknown in a task with more labels. An item of unknown class counts as an item on which every judge is wrong in the returns and the Sharpe ratio; it is spread over its feasible classes in the class-wise statistics of JudgeFolio-1 and Dawid–Skene, and it is left out of the weighted-majority accuracy. About 5% of the items are of this kind.
- **Gold labels of all tasks.** `data.require_complete` raises `data.GoldIncomplete`, which lists the tasks, while the gold labels of some tasks are neither in `data/` nor in `gold_dir`. `priors.training_priors`, `data.load_tasks`, the example, and the experiment scripts call it first (see "Complete data only" for the files of `gold_dir`).
- **Fallback to equal weights.** JudgeFolio and JudgeFolio (no prior) return equal weights when no component of the mean is positive or the solver does not converge (Appendix B.3). JudgeFolio-1 returns equal weights when the level m is not positive (Appendix B.3).
- **Random numbers.** `evaluate.evaluate_task` takes the seed of the splits and the seed of the tie-breaking keys as arguments. With the seeds of `protocol.json` and the default list of budgets it draws the splits and the tie-breaking keys of the paper.

## Experiments: the results of the main text

`experiments/` recomputes the results of the main text of the paper: the evaluation of the seven methods on every task, the paired differences and their bootstrap intervals (Table 1, Sections 4.2 and 4.3), the label savings and the reference portfolio (Section 4.4), the comparison with JudgeFolio (no prior) (Section 4.5), and the data of Figure 2. The ablation of the single priors (Figure 3), the sensitivity to the constants, the same-prior baselines, the downstream evaluation of Section 4.6, and the calibration of b, κ₀, and ν belong to the appendix experiments and are not here.

These scripts stop unless the gold labels of all 232 tasks are available (see "Complete data only"): `run_evaluation.py` stops before anything is computed, and `paired_differences.py`, `label_savings.py`, and `main_text_numbers.py` stop when the results do not cover every task of the split. Run from `code/`:

```
python experiments/run_evaluation.py --gold-dir <dir> --split all --selection both   # every task, both selection rules
python experiments/paired_differences.py                            # Table 1, counts of significant budgets, data of Figure 2
python experiments/paired_differences.py --split train
python experiments/label_savings.py
python experiments/main_text_numbers.py                             # every number of the main text next to the value in the paper
python experiments/plot_figure2.py                                  # optional, needs matplotlib
```

`run_evaluation.py --gold-dir <dir>` without further arguments evaluates the 35 test tasks under human-majority labels and entropy selection, which is enough for Table 1, Figure 2, and the label savings. `--gold expert` (or `both`) evaluates with expert labels; `paired_differences.py`, `label_savings.py`, and `plot_figure2.py` take `--gold expert` as well (Appendix C.1). `main_text_numbers.py` needs the training tasks and random selection for some of its rows and skips those rows when there are no result files for them at all.

With the gold labels of the paper, `main_text_numbers.py` shows the value printed in the paper in each of its 43 rows (Table 1 with its 48 cells counts as 8 rows), and the paired statistics, levels, and label savings agree with those behind the paper (see "Agreement with the numbers of the paper").

### What each script does

| Script | Input | Output |
|---|---|---|
| `run_evaluation.py` | `data/`, the gold labels of `--gold-dir`, `protocol.json` | `results/evaluation/<gold>/<selection>/<task>.npz`: Sharpe ratio, weighted-majority accuracy, and effective number of judges for 20 splits × 19 budgets × 7 methods; under entropy selection also the Sharpe ratio of the reference portfolio and the alignment of the prior direction on each split |
| `paired_differences.py` | the per-task files | `results/tables/paired_<split>_<gold>_<selection>.csv` (15 comparisons × 19 budgets × 2 metrics: median and mean over data sources, interval, better/worse counts, significance) and `levels_<split>_<gold>_<selection>.csv` (median and mean of each method); prints Table 1 |
| `label_savings.py` | the per-task files | `results/tables/label_savings_<split>_<gold>.csv` |
| `main_text_numbers.py` | the per-task files | `results/tables/main_text_numbers.csv`: location in the paper, quantity, value in the paper, recomputed value |
| `plot_figure2.py` | `levels_*.csv` | `results/tables/figure2_*.pdf` |

The summary follows Section 4.1. Within a task, a value is the mean over the 20 splits; a budget that does not fit into the labeling pool of every split is left out for that task. Within a data source, it is the mean over the tasks of the source. Across data sources, the tables give the median (and the mean, used in Figure 2 and Appendix C.10). A comparison is the difference of two methods on the same splits, summarized in the same way. The interval is a family-clustered bootstrap 95% interval of the median with 2,000 draws; the seeds of the draws are those of the paper (`judgefolio/summary.py`). At k = 0, one-coin is the unsupervised one-coin.

`run_evaluation.py` skips a task whose file exists, so an interrupted run is continued by repeating the command; to recompute, delete the files. A task whose file exists is skipped whatever gold labels the file was computed with, so use a new results directory after changing the files of `--gold-dir`. A `.lock` file in each result directory keeps two runs from writing to it at the same time; a lock left behind by an interrupted run is removed automatically, except on Windows, where it has to be deleted by hand. The results directory is `code/results/` unless `--results` is given.

### From the figures, tables, and statements of the paper to the scripts

| In the paper | Script | Where the numbers are |
|---|---|---|
| Table 1; Section 4.2, paired differences against equal weights and one-coin; counts of significant budgets (abstract, Sections 1, 4.2, and 5) | `paired_differences.py` | `paired_test_majority_entropy.csv`, rows `JudgeFolio` or `JudgeFolio-1` minus `Equal weights`, `One-coin`, `Best single judge`, `Dawid-Skene` |
| Figure 2, mean Sharpe ratio and accuracy of each method against k | `paired_differences.py`, `plot_figure2.py` | `levels_test_majority_entropy.csv`, column `mean` |
| Sections 4.2 and 5, effective number of judges | `paired_differences.py` | `levels_test_majority_entropy.csv`, metric `n_eff`, column `median` |
| Abstract and Section 4.2, relative reduction of the error rate; Spearman correlation and sign agreement of Sharpe and accuracy differences | `main_text_numbers.py` | `main_text_numbers.csv` |
| Section 4.3, JudgeFolio against JudgeFolio-1 on the test and training sets | `paired_differences.py` (`--split train` for the training set) | `paired_*_majority_entropy.csv`, rows `JudgeFolio` minus `JudgeFolio-1` |
| Section 4.4, share of the gap to the reference portfolio | `main_text_numbers.py` | `main_text_numbers.csv` |
| Abstract and Section 4.4, label savings against one-coin | `label_savings.py` | `label_savings_test_majority.csv` |
| Section 4.4, random instead of entropy selection | `paired_differences.py --selection random` | `paired_test_majority_random.csv`, rows `JudgeFolio` minus `One-coin` |
| Section 4.5, JudgeFolio against JudgeFolio (no prior) on the test and training sets; removal of one family | `paired_differences.py`, `main_text_numbers.py` | `paired_*_majority_entropy.csv`, rows `JudgeFolio` minus `JudgeFolio (no prior)`; `main_text_numbers.csv` |
| Section 6, families below equal weights at k = 0; data sources with negative prior alignment; data sources with one to four same-family training sources | `main_text_numbers.py` | `main_text_numbers.csv` |
| Section 4.2, the same skill prior given to the baselines; Section 4.5 and Figure 3, removal of a single prior, raw accuracy as the direction, the constants halved or doubled; Section 4.6 and the abstract, Kendall τ of the model rankings | not in this directory | — |

### Running time

Measured on a 10-core Apple M5 with 8 processes (the default is one process less than the number of cores, at most 8), while other jobs were running on the machine. `run_evaluation.py --gold-dir <dir> --split all --selection both` (232 tasks × 2 selection rules, one gold standard) took between 4 and 5 minutes; with `--gold both` it takes about twice as long, and the result files take about 65 MB. The default command (35 test tasks) took less than a minute, most of it for the training priors. Each of the other scripts took 3 to 20 seconds. The scripts were run with Python 3.12.15 and 3.13.16, with the same per-task results.

## Agreement with the numbers of the paper

The functions of this directory are those of the code behind the paper: given the same votes and gold labels in the same judge order, they return the same numbers, which was checked with the data of the paper. With the gold labels of the paper supplied through `--gold-dir`, the inputs differ from those of the paper in the following ways. None of them changes a number printed in the main text: `main_text_numbers.py` shows the printed value in each of its 43 rows.

- **Judge order.** The order `Judge01` to `Judge30` is not the order in which the experiments of the paper stored the judges, and floating-point sums and the SLSQP solver depend slightly on the order. On the 35 test tasks, for a task and budget (mean over the 20 splits), the Sharpe ratios of equal weights, one-coin, and Dawid–Skene agree with those of the paper to 1e-14, those of JudgeFolio and JudgeFolio-1 to about 1e-6 (at most 6e-5), and those of JudgeFolio (no prior) to 3e-5. On single splits, JudgeFolio (no prior) can differ more where the solver stops at a different point or converges in one order and not in the other (then one of the two results is the equal-weight fallback).
- **Best single judge.** Ties between judges with the same accuracy on the labeled items are broken by random keys. The keys are the same numbers as in the paper, but they are attached to the judges in the released order, so a different judge among the tied ones can be chosen. Single cells differ substantially at small budgets.
- **Two training tasks.** In `mqm-zhen-1500` the correctness of 43 cells does not follow from the vote and the gold label (see `data/correctness_overrides.csv`), and the class recovered for one item depends on the judge order; its accuracies differ from those of the paper by up to 0.2 percentage points. One cell of the correctness of `sprouse2013-1000` that does not follow from the vote and the gold label (see the README at the root) cannot be supplied through `--gold-dir`; it changes the Sharpe ratio of equal weights on this task by 4.5e-5.

These comparisons were made on macOS (Apple silicon) with the versions listed under Requirements. On other platforms or library versions, the results of the methods that use the solver (JudgeFolio and JudgeFolio (no prior)) and the order of items with tied vote entropy can differ slightly.

## License

MIT License; see `LICENSE` at the root of the repository.
