# Code: method core and experiments

This directory contains the method core of the paper: JudgeFolio, JudgeFolio-1, JudgeFolio (no prior), and the four baselines (equal weights, one-coin, best single judge, Dawid–Skene), as plain functions on NumPy arrays, together with the calibrated constants, the computation of the training priors, a reader of the files in `data/`, and one example. `experiments/` holds the scripts behind the results of the main text (Section 4 and the numbers of the abstract) and of the appendix. The parts of the paper that are not recomputed are listed under "Not in this directory".

## Complete data only

**The code needs the gold labels of all 232 tasks and does not run on the files of this repository alone.** The gold labels of 23 tasks (17 training tasks and 6 test tasks, `gold_released = 0` in `data/tasks.csv`) are not distributed with this repository. The results of the paper are computed from all 232 tasks, with training priors computed from all 197 training tasks, and the code was checked on these complete data only. It is not meant to be run on a part of the tasks, and we do not report results for a part of the tasks. The example and every experiment script therefore check the gold labels first; while some are missing, they stop and list the tasks, before anything is computed.

To supply the missing gold labels, put one file `<task>.csv` for each of the 23 tasks into a directory and pass it with `--gold-dir` (the argument `gold_dir` of the functions). A file has the columns `item_id`, `gold_majority`, `gold_expert`: the `item_id` values are those of the vote file of the task, and the two gold columns hold the index of the label in the list of the task in `data/labels.json`, or `-1` if the item has no label under that gold standard. The labels come from the source datasets listed in `data/sources.csv`, under their own terms; to reproduce the paper they must be the labels as curated for the paper (items with identical text are merged, see the README at the root).

## Requirements

Python 3.11 or later with NumPy and SciPy; the pinned versions `numpy==2.3.3` and `scipy==1.16.2` do not install on earlier versions of Python. The code was run with Python 3.12.15 and these two versions:

```
pip install -r requirements.txt
```

Nothing is installed from this directory; run the commands below from `code/`. The code reads only `data/`, `code/protocol.json`, and the directory given with `--gold-dir`; it does not access the network. The four plotting scripts (`experiments/plot_figure2.py`, `plot_ablations.py`, `plot_supplementary.py`, `plot_downstream_calibration.py`) also need matplotlib, which is optional and not in `requirements.txt`.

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
| `judgefolio/baselines.py` | Equal weights; one-coin log-odds weights and the unsupervised one-coin used at k = 0; best single judge; Dawid–Skene with the labeled items clamped, optionally started from given accuracies | Section 4.1, Appendix C.4 |
| `judgefolio/priors.py` | Residual skill, prior direction with its shrinkage, level, dispersion, and correlation prior of a task from a set of training tasks; the priors of all tasks from the 197 training tasks; reader of `protocol.json` | Section 3.4, Eqs. (4) to (6), (B.3) |
| `judgefolio/selection.py` | Random splits by item cluster; entropy order of the labeling pool | Section 4.1, Appendix B.3 |
| `judgefolio/metrics.py` | Sharpe ratio, weighted-majority accuracy, effective number of judges | Eqs. (1) and (2), Appendix B.3 |
| `judgefolio/evaluate.py` | The seven methods for one set of labeled items; the evaluation of one task across splits and budgets | Section 4.1 |
| `judgefolio/summary.py` | From splits to tasks to data sources; family-clustered bootstrap intervals; paired differences; label savings, with the median or another statistic; share of the gap to the reference portfolio and the tasks that enter it; agreement of Sharpe and accuracy differences; interval of the mean and of any statistic over data sources; paired differences averaged over a range of budgets; least-squares line with the Spearman correlation; the alternative bootstrap clusters; bootstrap draws of the medians at many budgets at once, the quantile band and the symmetric band over them | Section 4.1 (protocol), Sections 4.2 to 4.4, Appendices C.3, C.7, C.10, D.1, G.4 |
| `judgefolio/diagnostics.py` | Reference portfolio; alignment of the prior direction with the judges' accuracies; description of a task (items, item clusters, labels per item, missing votes) | Sections 4.4, 4.5, and 6; Appendix G.4, Supplementary Table S14 |
| `judgefolio/variants.py` | JudgeFolio and JudgeFolio-1 with one setting changed (a prior removed, another prior direction, a variance or covariance setting, a constant halved or doubled); the six intermediate methods between JudgeFolio-1 and JudgeFolio; the terms of Eq. (A.9) for a tilt direction and the split of a Sharpe change into mean and standard deviation | Section 4.5, Figure 3, Appendices E.1 to E.3 |
| `judgefolio/controls.py` | Baselines that are given a prior: Beta prior from the training accuracies of the judges or from the skill prior of JudgeFolio, in one-coin weights, weights from the prior alone, ridge stacking centered at the prior, and semi-supervised Dawid–Skene; the selection of the ridge penalty on the training tasks | Section 4.2, Appendix C.4, Table C.7, Figure C.5 |
| `judgefolio/supplement.py` | Functions of the supplementary analyses: level, dispersion, and correlation of the judge returns under a selection rule and JudgeFolio with one component replaced; description of the judge weights; Dawid–Skene with item posteriors; candidate rules of the tilt strength and their criterion; numerical check of the closed form of JudgeFolio-1; the correlation prior with its matrix replaced | Appendices B.1, B.2, C.6, C.8, D.3, G.4 |
| `judgefolio/mincq.py` | MinCq on tasks with two labels: signed weights that minimize the second moment of the vote margin at a margin level chosen by cross-validation, and the transductive version | Appendix C.11 |
| `judgefolio/downstream.py` | Statistics of a training task with one judge left out and the training prior built from them; accuracy of a held-out judge estimated from aggregated labels; Kendall τ; pairwise misranking rate; relative reduction | Section 4.6, Appendix F |
| `judgefolio/calibration.py` | Prior alignment of a task; noise-to-signal ratio of an evaluation set; the loss of Eq. (B.2) on a grid of ν; minimizer by parabolic interpolation in ln ν; re-estimates on folds of the data sources | Appendix B.2 |
| `judgefolio/optimism.py` | The three selection criteria; selection with one family left out; the assembled table and its bootstrap interval; the optimism | Appendix E.4 |

Judges are always in the order `Judge01` to `Judge30` of the vote files.

## Training priors

`priors.training_priors` computes the training prior of every task with the functions of `judgefolio/priors.py` from all 197 training tasks, as in the paper: the prior direction ĝ (30 numbers, in the order `Judge01` to `Judge30`), the level m₀, the dispersion σ₀, and the average prior correlation ρ_E. The prior of a task leaves out the task itself, the training tasks of its source unit, and the excluded tasks listed in `protocol.json`, so that 187 to 197 training tasks enter it. Six training tasks have no training task of their family outside their own source unit; their prior is taken over all families (Appendix B.3). The repository contains no precomputed priors.

`protocol.json` gives, for each task, the two integer seeds with which the paper draws the random splits and breaks ties of the best single judge, and the training tasks that are left out of its prior in addition to those of its own source unit. It contains no quantity computed from votes or gold labels.

The constants b, κ₀, and ν in `judgefolio/constants.py` are the values of the paper, calibrated on all 197 training tasks (Appendix B.2). The three constants are recomputed from their definitions by `experiments/calibrate_constants.py`, and the choice of the tilt strength of JudgeFolio-1 (Appendix B.2) by `experiments/tilt_strength_calibration.py`.

## Conventions

- **Class of an item.** The experiments of the paper work from the correctness of the judges and their votes, and take the class of an item to be the label voted by a judge that is correct on it (`data.recover_labels`). If no judge is correct on an item, its class is the other label in a task with two labels and unknown in a task with more labels. An item of unknown class counts as an item on which every judge is wrong in the returns and the Sharpe ratio; it is spread over its feasible classes in the class-wise statistics of JudgeFolio-1 and Dawid–Skene, and it is left out of the weighted-majority accuracy. About 5% of the items are of this kind.
- **Gold labels of all tasks.** `data.require_complete` raises `data.GoldIncomplete`, which lists the tasks, while the gold labels of some tasks are neither in `data/` nor in `gold_dir`. `priors.training_priors`, `data.load_tasks`, the example, and the experiment scripts call it first (see "Complete data only" for the files of `gold_dir`).
- **Fallback to equal weights.** JudgeFolio and JudgeFolio (no prior) return equal weights when no component of the mean is positive or the solver does not converge (Appendix B.3). JudgeFolio-1 returns equal weights when the level m is not positive (Appendix B.3).
- **Random numbers.** `evaluate.evaluate_task` takes the seed of the splits and the seed of the tie-breaking keys as arguments. With the seeds of `protocol.json` and the default list of budgets it draws the splits and the tie-breaking keys of the paper.

## Experiments: overview

`experiments/` has five groups of scripts, described in the next five sections:

1. **The results of the main text**: the evaluation of the seven methods on every task (`run_evaluation.py`) and its summaries. The other groups build on it: the second group reads its per-task files, and some scripts of the third, fourth, and fifth groups do (stated in each section).
2. **Appendix results that are summaries of the main evaluation** (Appendices C.1 to C.3, C.5, C.7 to C.10, D.1, D.2, and G.4): no weights are recomputed.
3. **Ablations, sensitivity, and baselines with a prior** (Section 4.5, Figure 3, Appendices C.4 and E.1 to E.3): `run_ablations.py` recomputes the weights of every variant.
4. **Supplementary analyses** (Appendices B.1, B.2, C.6, C.8, C.11, D.3, and G.4): one script per analysis.
5. **Downstream evaluation, optimism from selecting the method, and the constants** (Section 4.6, Appendices B.2, E.4, and F): the downstream evaluation and the calibration of the constants are recomputed from the data; the optimism is computed from the per-task files of the first and third groups.

Every script that computes weights stops unless the gold labels of all 232 tasks are available (see "Complete data only"), writes one file per task under `results/`, and continues an interrupted run when the command is repeated. The summary scripts write csv files to `results/tables/`. The results directory is `code/results/` unless `--results` is given. In each group, a script lists the numbers printed in the paper next to the recomputed values (`main_text_numbers.py`, `appendix_numbers.py`, `ablation_numbers.py`, `supplementary_numbers.py`, `downstream_calibration_numbers.py`); how far they agree is described under "Agreement with the numbers of the paper".

## Experiments: the results of the main text

`experiments/` recomputes the results of the main text of the paper: the evaluation of the seven methods on every task, the paired differences and their bootstrap intervals (Table 1, Sections 4.2 and 4.3), the label savings and the reference portfolio (Section 4.4), the comparison with JudgeFolio (no prior) (Section 4.5), and the data of Figure 2. The ablation of the single priors (Figure 3), the sensitivity to the constants, and the same-prior baselines are computed by the scripts of "Experiments: ablations, sensitivity, and baselines with a prior". The downstream evaluation of Section 4.6 and the calibration of b, κ₀, and ν are computed by the scripts of "Experiments: downstream evaluation, optimism from selecting the method, and the constants".

These scripts stop unless the gold labels of all 232 tasks are available (see "Complete data only"): `run_evaluation.py` stops before anything is computed, and `paired_differences.py`, `label_savings.py`, and `main_text_numbers.py` stop when the results do not cover every task of the split. Run from `code/`:

```
python experiments/run_evaluation.py --gold-dir <dir> --split all --selection both   # every task, both selection rules
python experiments/paired_differences.py                            # Table 1, counts of significant budgets, data of Figure 2
python experiments/paired_differences.py --split train
python experiments/label_savings.py
python experiments/main_text_numbers.py                             # the numbers of the main text next to the values in the paper
python experiments/plot_figure2.py                                  # optional, needs matplotlib
```

`run_evaluation.py --gold-dir <dir>` without further arguments evaluates the 35 test tasks under human-majority labels and entropy selection, which is enough for Table 1, Figure 2, and the label savings. `--gold expert` (or `both`) evaluates with expert labels; `paired_differences.py`, `label_savings.py`, and `plot_figure2.py` take `--gold expert` as well (Appendix C.1). `main_text_numbers.py` needs the training tasks and random selection for some of its rows and skips those rows when there are no result files for them at all.

With the gold labels of the paper, `main_text_numbers.py` shows the value printed in the paper in each of its 43 rows (Table 1 with its 48 cells counts as 8 rows), and the paired statistics, levels, and label savings agree with those behind the paper (see "Agreement with the numbers of the paper").

### What each script does

| Script | Input | Output |
|---|---|---|
| `run_evaluation.py` | `data/`, the gold labels of `--gold-dir`, `protocol.json` | `results/evaluation/<gold>/<selection>/<task>.npz`: Sharpe ratio, weighted-majority accuracy, and effective number of judges for 20 splits × 19 budgets × 7 methods; under entropy selection also the Sharpe ratio of the reference portfolio, the alignment of the prior direction, and the tilt strength of JudgeFolio-1 (`tilt_strength`) for each split and budget; the description of the task (`n_clusters`, `largest_cluster`, `n_labels_min`, `n_labels_max`, `missing_rate`, `missing_rate_max_judge`, `n_items_all_missing`) and the values of its prior (`prior_level`, `prior_dispersion`, `prior_correlation`, `prior_eta`, `n_family_tasks`) |
| `paired_differences.py` | the per-task files | `results/tables/paired_<split>_<gold>_<selection>.csv` (15 comparisons × 19 budgets × 2 metrics: median and mean over data sources, interval, better/worse counts, significance) and `levels_<split>_<gold>_<selection>.csv` (median and mean of each method); prints Table 1 |
| `label_savings.py` | the per-task files | `results/tables/label_savings_<split>_<gold>.csv` |
| `main_text_numbers.py` | the per-task files | `results/tables/main_text_numbers.csv`: location in the paper, quantity, value in the paper, recomputed value |
| `plot_figure2.py` | `levels_*.csv` | `results/tables/figure2_*.pdf` |

The summary follows Section 4.1. Within a task, a value is the mean over the 20 splits; a budget that does not fit into the labeling pool of every split is left out for that task. Within a data source, it is the mean over the tasks of the source. Across data sources, the tables give the median (and the mean, used in Figure 2 and Appendix C.10). A comparison is the difference of two methods on the same splits, summarized in the same way. The interval is a family-clustered bootstrap 95% interval of the median with 2,000 draws; the seeds of the draws are those of the paper (`judgefolio/summary.py`). At k = 0, one-coin is the unsupervised one-coin.

`run_evaluation.py` skips a task whose file exists, so an interrupted run is continued by repeating the command; to recompute, delete the files. A task whose file exists is skipped whatever gold labels the file was computed with, so use a new results directory after changing the files of `--gold-dir`. A `.lock` file in each result directory keeps two runs from writing to it at the same time; a lock left behind by an interrupted run is removed automatically, except on Windows, where it has to be deleted by hand.

Result files from version 0.2.0 of this directory lack the tilt strength, the description of the task, and the values of its prior. The scripts of the main text run on them as before; `appendix_tables.py` and `appendix_numbers.py` stop with a message that asks for a new run.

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
| Section 4.2, the same skill prior given to the baselines; Section 4.5 and Figure 3, removal of a single prior, raw accuracy as the direction, the constants halved or doubled | `run_ablations.py`, `ablation_tables.py`, `ablation_numbers.py` | see "Experiments: ablations, sensitivity, and baselines with a prior" |
| Section 4.6 and the abstract, Kendall τ of the model rankings | `downstream_evaluation.py`, `downstream_calibration_numbers.py` | see "Experiments: downstream evaluation, optimism from selecting the method, and the constants" |

### Running time

Measured on a 10-core Apple M5 with 8 processes (the default is one process less than the number of cores, at most 8), while other jobs were running on the machine. `run_evaluation.py --gold-dir <dir> --split all --selection both` (232 tasks × 2 selection rules, one gold standard) took between 4 and 5 minutes; with `--gold both` it takes about twice as long, and the result files take about 65 MB. With fewer processes it takes longer: the same command took 12.5 minutes with 3 processes, and with both gold standards 50 minutes with 2 processes (`--gold both --procs 2`). The default command (35 test tasks) took less than a minute, most of it for the training priors. Each of the other scripts took 3 to 20 seconds. The scripts were run with Python 3.12.15 and 3.13.16, with the same per-task results.

## Experiments: appendix results that are summaries of the main evaluation

These scripts recompute the appendix tables and figures that need no weights beyond those of the main evaluation: Appendices C.1 to C.3, C.5, C.7, the first paragraph of C.8, C.9, C.10, D.1, D.2, and the data scale and bootstrap clusters of G.4, with the corresponding Supplementary Tables. They read the per-task files of `run_evaluation.py` and need both gold standards and both selection rules. Run from `code/`:

```
python experiments/run_evaluation.py --gold-dir <dir> --split all --gold both --selection both
for split in test train; do
  for gold in majority expert; do
    python experiments/paired_differences.py --split $split --gold $gold
    python experiments/appendix_tables.py    --split $split --gold $gold
  done
  python experiments/label_savings.py --split $split
done
python experiments/paired_differences.py --selection random
python experiments/simultaneous_intervals.py          # 200,000 bootstrap draws and five further seeds
python experiments/appendix_numbers.py                # the values printed in the appendix next to the recomputed ones
```

### What each script does

| Script | Input | Output |
|---|---|---|
| `appendix_tables.py` | the per-task files of one split and gold standard | under `results/tables/`: `paired_appendix_*`, `paired_means_*`, `selection_*`, `gap_closure_*`, `pooled_*`, `label_savings_means_*`, `sources_*`, `by_source_*`, `alignment_*`, `alignment_fits_*`, `families_*`, `strata_*`, `leave_one_family_out_*`, `tasks_*`, `data_scale_*`, `clustering_sensitivity_*` (each ending in `<split>_<gold>.csv`) |
| `simultaneous_intervals.py` | the per-task files of one split and gold standard (entropy selection) | `simultaneous_<split>_<gold>.csv` (per comparison and budget: median, pointwise interval from 2,000 and from all draws, the bands over one comparison, over the four comparisons of one version, and over the eight comparisons, the symmetric band) and `simultaneous_counts_<split>_<gold>.csv` (numbers of significant budgets, the share ζ cut off at either end, the counts under the further seeds) |
| `appendix_numbers.py` | the per-task files; `simultaneous_test_majority.csv` and `simultaneous_counts_test_majority.csv` | `results/tables/appendix_numbers.csv`: location in the paper, quantity, value in the paper, recomputed value. Tables C.1 to C.6, C.8 to C.10, D.1, and D.2 are compared row by row. The rows of the training set are skipped when there are no result files for it |

### From the tables, figures, and statements of the appendix to the scripts

File names are given for the test set under human-majority labels; `--split train` and `--gold expert` write the corresponding files.

| In the paper | Script | Where the numbers are |
|---|---|---|
| Tables C.1 and C.2; Figure C.1; Supplementary Table S3 (training set) | `paired_differences.py` | `paired_test_majority_entropy.csv`, `paired_test_expert_entropy.csv`, `paired_train_majority_entropy.csv`, metric `sharpe` |
| Table C.3; Supplementary Tables S1, S2, S11 | `paired_differences.py` | `paired_test_<gold>_entropy.csv`, rows `JudgeFolio` minus `JudgeFolio (no prior)`, `One-coin`, `JudgeFolio-1`; `JudgeFolio-1` minus `One-coin` |
| Table C.4 | `paired_differences.py` | `paired_test_majority_entropy.csv`, metric `accuracy` |
| Appendix C.1, baselines against equal weights; Figure C.9 (Appendix C.8) | `appendix_tables.py` | `paired_appendix_test_majority.csv`; `by_source_test_majority.csv` and `sources_test_majority.csv` (Sharpe ratio of each method and number of items of each data source) |
| Appendix C.1, agreement of Sharpe and accuracy differences; data sources on which JudgeFolio (no prior) equals one-coin | `appendix_numbers.py` | `appendix_numbers.csv` |
| Appendix C.2; Figures C.2 to C.4 | `paired_differences.py --split train` | `paired_train_<gold>_entropy.csv`, `levels_train_majority_entropy.csv` |
| Table C.5; Supplementary Table S4 | `appendix_tables.py` | `gap_closure_test_majority.csv`, `gap_closure_train_majority.csv` |
| Table C.6; Figure C.11 | `label_savings.py` | `label_savings_test_majority.csv`, `label_savings_train_majority.csv` |
| Table C.8; Figure C.6 | `paired_differences.py --selection random`, `appendix_tables.py` | `paired_test_majority_random.csv` (every method selects at random), `selection_test_majority.csv` (entropy-based minus random selection) |
| Appendix C.7, pooled budgets; Figure C.8; Supplementary Table S17 | `appendix_tables.py` | `pooled_test_majority.csv`, `pooled_test_expert.csv`, `pooled_train_majority.csv` |
| Appendix C.7, simultaneous intervals; Supplementary Table S21 | `simultaneous_intervals.py` | `simultaneous_test_majority.csv`, `simultaneous_counts_test_majority.csv` |
| Table C.9; Figure C.12 | `paired_differences.py` | `paired_test_<gold>_entropy.csv`, rows with `JudgeFolio (no prior)`; rows `JudgeFolio` minus `JudgeFolio-1` |
| Appendix C.9, effective number of judges; Supplementary Tables S12 (Appendix C.10) and S13a | `paired_differences.py` | `levels_test_majority_entropy.csv` (metrics `sharpe`, `accuracy`, `n_eff`) |
| Appendix C.10; Table C.10 | `appendix_tables.py` | `paired_means_test_majority.csv` (mean and interval of the mean), `label_savings_means_test_majority.csv` |
| Appendix D.1; Table D.1; Figure D.1 | `appendix_tables.py` | `alignment_<split>_majority.csv`, `alignment_fits_<split>_majority.csv`; the points of Figure D.1 are the column `prior_alignment` of `sources_test_majority.csv` and the rows of `by_source_test_majority.csv` at budget 0 |
| Appendix D.2; Table D.2; Supplementary Table S6 | `appendix_tables.py` | `families_test_majority.csv`, `strata_test_majority.csv`, `leave_one_family_out_test_majority.csv`; the Spearman correlation of Appendix D.2 is in `appendix_numbers.csv` |
| Appendix G.4, data scale, prior values, item clusters, missing votes; Supplementary Table S14 | `appendix_tables.py` | `data_scale_<split>_majority.csv`, `tasks_<split>_majority.csv` |
| Appendix G.4, alternative bootstrap clusters | `appendix_tables.py` | `clustering_sensitivity_test_majority.csv` |
| Appendix C.4, the prior covariance alone in Appendix C.9, Appendices E.1 to E.3 | `run_ablations.py` and its summaries | see "Experiments: ablations, sensitivity, and baselines with a prior" |
| Appendices C.6, C.11, and D.3, the judge weights of Appendix C.8, the realized tilt strength of Appendix C.9 (Supplementary Table S13b), the item-posterior rule of Dawid–Skene in Appendix G.4 | one script each | see "Experiments: supplementary analyses" |

### Running time

Measured on a 10-core Apple M5 while other jobs were running on the machine. For one split and gold standard, `appendix_tables.py` took 36 to 39 seconds and `paired_differences.py` 14 to 17 seconds; `label_savings.py` took 4 to 7 seconds and `appendix_numbers.py` 67 seconds. `simultaneous_intervals.py` with its default arguments (200,000 draws and five further seeds, one process) took about 10 minutes and about 2 GB of memory. The running time of `run_evaluation.py` is given under "Experiments: the results of the main text".

## Experiments: ablations, sensitivity, and baselines with a prior

`run_ablations.py` evaluates, with the splits and the entropy order of the main evaluation and on 10 of the 19 budgets (0, 1, 2, 5, 10, 25, 50, 100, 200, full pool), the method variants of Section 4.5 and Appendix E and the baselines of Appendix C.4. The weights of every variant are recomputed on every task, split, and budget. It needs the gold labels of all 232 tasks like `run_evaluation.py`, and the summaries need the results of `run_evaluation.py` for the same split and gold standard under entropy selection. Run from `code/`:

```
python experiments/run_ablations.py --gold-dir <dir> --split all       # both parts, test and training tasks
python experiments/ablation_tables.py                                   # Tables E.1, E.2, E.3, C.7; data of Figures 3, E.2, C.5
python experiments/ablation_tables.py --split train                     # Supplementary Tables S5, S7, S8, S9; data of Figure E.1
python experiments/ablation_numbers.py                                  # every printed number next to the value in the paper
python experiments/plot_ablations.py --figure 3                         # optional, needs matplotlib; also E2, C5
```

`run_ablations.py --gold-dir <dir>` without further arguments evaluates the 35 test tasks under human-majority labels. `ablation_tables.py` needs both parts for all tasks of the split it summarizes; `ablation_numbers.py` needs them for the test tasks and skips the training-set rows when there are no result files for them at all. `--part variants` computes only the variants of the two methods (Section 4.5, Appendix E), `--part controls` only the baselines with a prior (Appendix C.4). The penalty strength τ of the ridge stacking is selected on the training tasks (Appendix C.4): `ablation_tables.py` and `ablation_numbers.py` apply the rule of `controls.select_tau` to the training-set results of `--part controls`. Without these results the rows of the two ridge stackings are left out (one row of Table C.7, one curve of Figure C.5) and the scripts say so; `--tau` sets the penalty strength by hand instead. When these results cover only a part of the training tasks, `ablation_tables.py` without `--tau` and `ablation_numbers.py` stop and ask for a run on the whole split. The alignment b of the raw-accuracy direction (Appendix E.1) is estimated from the training tasks at run time.

### What each script does

| Script | Input | Output |
|---|---|---|
| `run_ablations.py` | `data/`, the gold labels of `--gold-dir`, `protocol.json` | `results/ablations/<gold>/variants/<task>.npz`: Sharpe ratio, weighted-majority accuracy, and effective number of judges for 20 splits × 10 budgets × 42 columns (JudgeFolio and 17 variants, JudgeFolio-1 and 17 variants, 6 intermediate methods); the alignment of four prior directions with the judges' accuracies on each split; the terms of Eq. (A.9) for five directions; the split of the Sharpe change into mean and standard deviation for six weight vectors. `results/ablations/<gold>/controls/<task>.npz`: the same three metrics for the 13 baselines with the training-accuracy prior and the 12 with the skill prior (the ridge stacking at 8 values of τ), and the number of items each prior is worth. One file per task; an interrupted run resumes with the same command |
| `ablation_tables.py` | the per-task files of `run_ablations.py` and `run_evaluation.py` | `results/tables/ablation_pairs_<split>_<gold>.csv` (paired differences by group: `judgefolio`, `judgefolio1`, `no_prior`, `steps`, `raw_direction`, `training_accuracy`, `skill_prior`; median and mean over data sources, interval, better/worse counts, significance), `ablation_levels_<split>_<gold>.csv` (median and mean of each column), `raw_direction_<split>_<gold>.csv` (terms of Eq. (A.9), mean and standard-deviation split, alignment); prints Tables E.1, E.2, E.3, and C.7 |
| `ablation_numbers.py` | the same per-task files | `results/tables/ablation_numbers.csv`: location in the paper, quantity, value in the paper, recomputed value |
| `plot_ablations.py` | `ablation_pairs_*.csv` (and `paired_*_entropy.csv` for Figure C.5) | `results/tables/figure3_<split>_<gold>.pdf` (`figure3_<split>_<gold>_all.pdf` with `--budgets all`), `figureE2_*.pdf`, `figureC5_*.pdf` |

### From the figures, tables, and statements of the paper to the scripts

| In the paper | Script | Where the numbers are |
|---|---|---|
| Section 4.5, Figure 3a, Appendix E.1, Supplementary Table S20: JudgeFolio without the correlation prior, without the skill prior, with b = 0, with another prior direction, with other variance and covariance settings | `run_ablations.py --part variants`, `ablation_tables.py`, `plot_ablations.py --figure 3` | `ablation_pairs_test_majority.csv`, group `judgefolio`, rows `JudgeFolio / <change>` minus `JudgeFolio`; group `no_prior` for the differences against `JudgeFolio (no prior)`; `ablation_levels_test_majority.csv`, metric `n_eff` |
| Figure 3b, Appendix E.1: JudgeFolio-1 with γ = 0, with another prior direction, with a score without classes, with λ fixed at 1 | the same | group `judgefolio1`, rows `JudgeFolio-1 / <change>` minus `JudgeFolio-1` |
| Figure E.1 and the training-set paragraphs of Appendix E.1 | the same with `--split train`; `plot_ablations.py --figure 3 --split train --budgets all` | `ablation_pairs_train_majority.csv`; the figure is written to `figure3_train_majority_all.pdf` |
| Appendix E.1 and Supplementary Tables S16a to S16f: the raw-accuracy direction with b re-estimated; IC, regression coefficient, and slope of Eq. (A.9); the split of the Sharpe change into mean and standard deviation; alignment with the judges' accuracies | `run_ablations.py --part variants`, `ablation_tables.py` | group `raw_direction` of `ablation_pairs_*.csv` (metrics `sharpe` and `accuracy`); `raw_direction_*.csv` |
| Section 4.5, Appendix E.2, Tables E.1 and E.2, Figure E.2, Supplementary Tables S7 and S8: the constants halved or doubled | `run_ablations.py --part variants`, `ablation_tables.py`, `plot_ablations.py --figure E2` | groups `judgefolio` and `judgefolio1`, rows `<method> / b halved` and the like |
| Appendix E.3, Table E.3, Supplementary Table S9: the replacements from JudgeFolio-1 to JudgeFolio one at a time | `run_ablations.py --part variants`, `ablation_tables.py` | group `steps`, rows `Step 1` minus `JudgeFolio-1`, …, `JudgeFolio` minus `Step 6` |
| Section 4.2, Appendix C.4, Table C.7, Supplementary Table S5: the baselines with the training accuracies of the judges as a prior | `run_ablations.py --part controls`, `ablation_tables.py` | group `training_accuracy`, rows `JudgeFolio` or `JudgeFolio-1` minus the baseline |
| Appendix C.4, Figure C.5, Supplementary Tables S19a to S19h: the baselines with the skill prior of JudgeFolio | `run_ablations.py --part controls`, `ablation_tables.py`, `plot_ablations.py --figure C5` | group `skill_prior`; `ablation_levels_*.csv` for the accuracy and the effective number of judges |
| The numbers printed in Section 4.5 and Appendices C.4 and E.1 to E.3 | `ablation_numbers.py` | `ablation_numbers.csv` |

The names of the columns follow the paper where it names a method. Two baselines of Table C.7 are named after what they compute: `Training accuracy` (the second row of the table) has weights proportional to the accuracy of the judge on the training tasks, and `Training accuracy above chance` (the third row) weights proportional to the excess of this accuracy over the chance level of the task.

### Running time

Measured on the same machine with 2 processes, while other jobs were running on it. `run_ablations.py --gold-dir <dir>` (35 test tasks, both parts) took 33 minutes: 3 minutes for the part `variants` and 30 minutes for the part `controls`, whose ridge stackings and semi-supervised Dawid–Skene runs are fitted for every split and budget. `run_ablations.py --split train --part variants` (197 tasks) took 15 minutes. The part `controls` on the training tasks is the long one: about 140 seconds of one core per task, which is 7 to 8 core-hours for the 197 tasks (about one hour with 8 processes). It is needed for the selection of τ and for `ablation_tables.py --split train` (Supplementary Tables S5, S7 to S9, and S19; the data of Figure E.1), which stops when this part is missing. `ablation_tables.py` and `ablation_numbers.py` took about a minute each. The result files of both parts for all 232 tasks take about 80 MB.

## Experiments: supplementary analyses

Each of the following scripts is one self-contained analysis of the appendix. Like the scripts of the main text they stop unless the gold labels of all 232 tasks are available (see "Complete data only"), write one file per task under `results/<analysis>/<gold>/<task>.npz` (an interrupted run can be restarted with the same command), and write their summaries as csv files to `results/tables/`. The summaries follow the conventions of the main text: mean over the 20 splits of a task, mean over the tasks of a data source, median over data sources, and family-clustered bootstrap 95% intervals with 2,000 draws. `selection_bias.py`, `correlation_prior.py`, and the effective number of judges of `judge_weights.py` average a task over the splits in which the budget fits into the labeling pool, as the paper does in Appendices C.6, C.8, and D.3; the other scripts count a task at a budget only if it fits in every split, as the main text does. The functions are in `judgefolio/supplement.py` and `judgefolio/mincq.py`, and `experiments/supplement_common.py` holds what the scripts share. Run from `code/`:

```
python experiments/run_evaluation.py --gold-dir <dir> --split all --selection both   # needed by dawid_skene_posterior.py and mincq_comparison.py
python experiments/numerical_checks.py --gold-dir <dir>              # Appendix B.1
python experiments/tilt_strength_calibration.py --gold-dir <dir> --gold both   # Appendix B.2, tilt strength; Supplementary Table S13b
python experiments/selection_bias.py --gold-dir <dir>                # Appendix C.6, Figure C.7, Supplementary Table S18
python experiments/judge_weights.py --gold-dir <dir>                 # Appendix C.8, Figure C.10
python experiments/mincq_comparison.py --gold-dir <dir>              # Appendix C.11, Table C.11, Supplementary Table S23
python experiments/correlation_prior.py --gold-dir <dir>             # Appendix D.3, Figures D.2 and D.3, Supplementary Table S15
python experiments/dawid_skene_posterior.py --gold-dir <dir>         # Appendix G.4, Supplementary Table S22
python experiments/supplementary_numbers.py                          # the printed numbers next to the recomputed values
python experiments/plot_supplementary.py                             # optional, needs matplotlib
```

Each of the seven analysis scripts takes `--split` (`test`, `train`, or `all`; the default is `all`, and `test` for `judge_weights.py`), `--gold`, `--data-dir`, `--gold-dir`, `--results`, `--procs`, and `--summary-only` (summarize existing per-task files without computing). `supplementary_numbers.py` takes only `--results` and skips the sections whose result files are missing; `plot_supplementary.py` takes `--figure`, `--split`, `--gold`, `--budget`, and `--results`.

### What each script does

| Script | Input | Output |
|---|---|---|
| `numerical_checks.py` | `data/`, the gold labels of `--gold-dir`, `protocol.json` | Closed form of JudgeFolio-1 against the constrained problem solved numerically on random instances (`--random-only` runs this part alone and needs no data); JudgeFolio with the prior switched off against JudgeFolio (no prior) on every task; cells in which the posterior level is not positive. `results/tables/numerical_checks_<gold>.csv` |
| `tilt_strength_calibration.py` | as above | Criterion of the 16 candidate rules for the tilt strength on the training set, leave-one-family-out choice, larger caps, and the realized tilt strength at each budget. `tilt_strength_calibration_<gold>.csv`, `tilt_strength_larger_cap_<gold>.csv`, `tilt_strength_realized_<split>_<gold>.csv` |
| `selection_bias.py` | as above | Level, dispersion, and correlation of the judge returns on the labeled items, in the posterior, and on the evaluation set under entropy-based and random selection; JudgeFolio with one component replaced. `selection_bias_quantities_<split>_<gold>.csv`, `selection_bias_differences_<split>_<gold>.csv` |
| `judge_weights.py` | as above | Mean weight of each of the 30 judges under one-coin, JudgeFolio-1, and JudgeFolio, with the mean excess return of the judge and its average correlation with the other judges on the evaluation set; concentration of the weights. `judge_weights_<split>_<gold>.csv`, `judge_weight_statistics_<split>_<gold>.csv` |
| `mincq_comparison.py` | as above, and the per-task files of `run_evaluation.py` (both selection rules) | MinCq on the binary tasks with the labeled items (and its transductive variant), against the methods of the main text. `mincq_<split>_<gold>.csv`, `mincq_levels_<split>_<gold>.csv` |
| `correlation_prior.py` | as above | Description of the correlation prior against the realized correlation of the judge returns; JudgeFolio with the matrix of the correlation prior replaced. `correlation_prior_{description,tasks,matrices,variants,n_eff}_<split>_<gold>.csv` |
| `dawid_skene_posterior.py` | as above, and the per-task files of `run_evaluation.py` (entropy selection) | Accuracy of the item posteriors of Dawid–Skene against the weighted vote of the main text and the other methods. `dawid_skene_posterior_<split>_<gold>.csv` |
| `supplementary_numbers.py` | the per-task files of the scripts above | `supplementary_numbers.csv`: location in the paper, quantity, value in the paper, recomputed value |
| `plot_supplementary.py` | the csv files above and `label_savings_<split>_<gold>.csv` | `figure_*.pdf` in `results/tables/` |

### From the appendix and the supplementary tables to the scripts

| In the paper | Script | Where the numbers are |
|---|---|---|
| Appendix B.1, numerical checks of JudgeFolio-1 and JudgeFolio (no prior) | `numerical_checks.py` | `numerical_checks_majority.csv` |
| Appendix B.2, choice of the tilt strength: criterion of the candidates, leave-one-family-out, larger caps | `tilt_strength_calibration.py` (`--gold expert` for expert labels) | `tilt_strength_calibration_<gold>.csv`, `tilt_strength_larger_cap_<gold>.csv` |
| Appendices B.2 and C.9 and Supplementary Table S13b, realized tilt strength | `tilt_strength_calibration.py` | `tilt_strength_realized_<split>_majority.csv` |
| Appendix C.6, Figure C.7, Supplementary Table S18 | `selection_bias.py`, `plot_supplementary.py --figure selection_bias` | `selection_bias_quantities_*.csv`, `selection_bias_differences_*.csv` |
| Appendix C.8, Figure C.10, weights of the 30 judges | `judge_weights.py`, `plot_supplementary.py --figure judge_weights` | `judge_weights_test_majority.csv`, `judge_weight_statistics_test_majority.csv`, rows of budget 100 |
| Figure C.11, label savings | `label_savings.py`, `plot_supplementary.py --figure label_savings` | `label_savings_test_majority.csv` |
| Appendix C.11, Table C.11, Supplementary Table S23 | `mincq_comparison.py` | `mincq_<split>_majority.csv`, `mincq_levels_<split>_majority.csv` |
| Appendix D.3, Figures D.2 and D.3, Supplementary Table S15 | `correlation_prior.py`, `plot_supplementary.py --figure correlation_matrices` and `--figure correlation_variants` | `correlation_prior_*_<split>_majority.csv` |
| Appendix G.4, Supplementary Table S22 | `dawid_skene_posterior.py` | `dawid_skene_posterior_<split>_majority.csv` |

Figure D.2 of the paper uses a different order of the judges; the released data and `correlation_prior_matrices_*.csv` use the order `Judge01` to `Judge30`. The statements of Appendix D.3 about groups of judges are not reproduced.

### Running time

Measured on a 10-core Apple M5 with `--procs 3`, while other jobs were running on the machine, on all 232 tasks under human-majority labels: `numerical_checks.py` 1 minute; `tilt_strength_calibration.py --gold both` 1 minute; `judge_weights.py` (35 test tasks) 15 seconds; `dawid_skene_posterior.py` 3.5 minutes; `selection_bias.py` 3.5 minutes; `mincq_comparison.py` 7 minutes; `correlation_prior.py` 8 minutes; `supplementary_numbers.py` 1 minute. The per-task files of the seven analyses take about 85 MB.

## Experiments: downstream evaluation, optimism from selecting the method, and the constants

These scripts recompute the downstream evaluation of Section 4.6 and Appendix F, the optimism from selecting the method on the training set (Appendix E.4), and the three constants b, κ₀, and ν (Appendix B.2). The two scripts that read the data (`downstream_evaluation.py`, `calibrate_constants.py`) stop unless the gold labels of all 232 tasks are available (see "Complete data only") and write one file per task under `results/<analysis>/<gold>/<task>.npz` (an interrupted run can be restarted with the same command); the summaries are written as csv files to `results/tables/`. The summaries follow the conventions of the main text: mean over the 20 splits of a task, mean over the tasks of a data source, median over data sources, and family-clustered bootstrap 95% intervals with 2,000 draws. The functions are in `judgefolio/downstream.py`, `judgefolio/calibration.py`, and `judgefolio/optimism.py`. Run from `code/`:

```
python experiments/downstream_evaluation.py --gold-dir <dir>                  # Section 4.6, Appendix F, Figures F.1 and F.2, Table F.1 (upper block)
python experiments/downstream_evaluation.py --gold-dir <dir> --gold expert    # Table F.1 (lower block)
python experiments/downstream_evaluation.py --gold-dir <dir> --split train    # Figure F.3, Supplementary Table S10
python experiments/calibrate_constants.py --gold-dir <dir> --gold both        # Appendix B.2, Table B.2, Figure E.3
python experiments/run_evaluation.py --gold-dir <dir> --split all --gold both                     # needed by selection_optimism.py
python experiments/run_ablations.py --gold-dir <dir> --split train --part variants --gold both    # needed by selection_optimism.py
python experiments/selection_optimism.py                                      # Appendix E.4, Table E.4 (17 candidates)
python experiments/downstream_calibration_numbers.py                          # the printed numbers next to the recomputed values
python experiments/plot_downstream_calibration.py                             # optional, needs matplotlib
```

`downstream_evaluation.py` takes `--split` (`test`, `train`, or `all`; the default is `test`), `--gold`, `--data-dir`, `--gold-dir`, `--results`, `--procs`, and `--summary-only` (summarize existing per-task files without computing). `calibrate_constants.py` always works on the 197 training tasks and takes the same arguments except `--split`. `selection_optimism.py` computes no weights; it reads the per-task files of `run_evaluation.py` and `run_ablations.py`. `downstream_calibration_numbers.py` skips the sections whose result files are missing.

The downstream evaluation needs no input besides `data/` and the gold labels: the models under evaluation are the 30 judges themselves, one held out at a time, and their true accuracies are computed from their own votes and the gold labels of the held-out evaluation sets.

### What each script does

| Script | Input | Output |
|---|---|---|
| `downstream_evaluation.py` | `data/`, the gold labels of `--gold-dir`, `protocol.json` | Each judge in turn is held out as the model under evaluation and the other 29 are aggregated by equal weights, one-coin, JudgeFolio, and JudgeFolio-1; the vote entropy that orders the labeling pool, the unsupervised one-coin, and the training prior are recomputed without the held-out judge, and the constants are kept. Kendall τ between the estimated and the true accuracies of the 30 judges and the pairwise misranking rate at 10 budgets. `downstream_levels_<split>_<gold>.csv` (median of each method), `downstream_pairs_<split>_<gold>.csv` (paired differences in τ, reductions of the misranking rate in percentage points, and relative reductions in percent) |
| `calibrate_constants.py` | as above | b and κ₀ from their definitions on the 197 training tasks; the predictive likelihood loss of Eq. (B.2) on a grid of 57 values of ν, its minimizer, the minimizer for each k alone, and 1,000 re-estimates on 4 of 5 random folds of the data sources. `constants_<gold>.csv`, `prior_strength_curve_<gold>.csv` |
| `selection_optimism.py` | the per-task files of `run_evaluation.py --split all` and of `run_ablations.py --split train --part variants` | For each of the three criteria and each gold standard: the candidate selected among JudgeFolio and 16 changes to it on the full training set, its apparent value, the leave-one-family-out estimate with its interval, the optimism, the criterion value of JudgeFolio on the training and the test set, and the number of folds in which JudgeFolio is selected. `selection_optimism.csv` |
| `downstream_calibration_numbers.py` | the per-task files of the scripts above | `downstream_calibration_numbers.csv`: location in the paper, quantity, value in the paper, recomputed value |
| `plot_downstream_calibration.py` | the csv files above | `figure_*.pdf` in `results/tables/` |

### From the paper to the scripts

| In the paper | Script | Where the numbers are |
|---|---|---|
| Abstract, Section 4.6, Appendix F, Figure F.1: Kendall τ of each method on the test set | `downstream_evaluation.py`, `plot_downstream_calibration.py --figure kendall_tau` | `downstream_levels_test_majority.csv`, metric `tau` |
| Table F.1: paired differences in τ on the test set under both gold standards | `downstream_evaluation.py` (`--gold expert` for the lower block) | `downstream_pairs_test_<gold>.csv`, metric `tau` |
| Appendix F.1, Figure F.2: pairwise misranking rate, its reduction, and the relative reduction | `downstream_evaluation.py`, `plot_downstream_calibration.py --figure misranking` | `downstream_levels_test_majority.csv`, metric `misranking`; `downstream_pairs_test_majority.csv`, metrics `misranking_reduction_pp` and `misranking_relative_reduction_pct` |
| Appendix F.2, Figure F.3, Supplementary Table S10: the training set | `downstream_evaluation.py --split train`, `plot_downstream_calibration.py --figure training_set` | `downstream_levels_train_majority.csv`, `downstream_pairs_train_majority.csv` |
| Appendix B.2 (items 1 to 3, "Stability of ν"), Table B.2 | `calibrate_constants.py --gold both` | `constants_<gold>.csv` |
| Figure E.3: the loss as a function of ν | `calibrate_constants.py --gold both`, `plot_downstream_calibration.py --figure prior_strength` | `prior_strength_curve_<gold>.csv` |
| Appendix E.4, Table E.4, the six rows with 17 candidates and the example of the text | `selection_optimism.py` | `selection_optimism.csv` |
| Table E.4, the six rows with 75 candidates; the statements of Appendix E.4 over all 12 configurations | not in this directory | — |

The second candidate set of Appendix E.4 contains two other main-method settings that were saved during development, with their changes. The paper does not define these settings and they are not part of this directory, so the rows of Table E.4 with 75 candidates are not recomputed. `judgefolio/optimism.py` works for any set of candidates.

### Running time

Measured on a 10-core Apple M5 with `--procs 2`, while other jobs were running on the machine. `downstream_evaluation.py` took 6.5 minutes for the 35 test tasks under one gold standard and 37 minutes for the 197 training tasks; each task is evaluated 30 times, once for each held-out judge. `calibrate_constants.py --gold both` took 4 minutes. `selection_optimism.py` and `downstream_calibration_numbers.py` took less than 20 seconds each; the two runs that `selection_optimism.py` reads took 19 minutes (`run_evaluation.py --split all --gold both`, entropy-based selection only) and 38 minutes (`run_ablations.py --split train --part variants --gold both`, both gold standards) with 2 processes. The per-task files take about 5 MB for the downstream evaluation and 31 MB for the constants.

## Not in this directory

The following parts of the paper are not recomputed:

- the six rows of Table E.4 with 75 candidates and the statements of Appendix E.4 over all 12 configurations, because the second candidate set contains settings that the paper does not define (see "Experiments: downstream evaluation, optimism from selecting the method, and the constants");
- the statements of the paper about groups of judges (see the note on Figure D.2 under "Experiments: supplementary analyses").

## Agreement with the numbers of the paper

The functions of this directory are those of the code behind the paper: given the same votes and gold labels in the same judge order, they return the same numbers, which was checked with the data of the paper. With the gold labels of the paper supplied through `--gold-dir`, the inputs differ from those of the paper in the following ways. None of them changes a number listed by `main_text_numbers.py`, which shows the printed value in each of its 43 rows; of the other numbers of the main text, the Kendall τ of JudgeFolio at k = 100 (abstract and Section 4.6) differs by one unit of the last printed digit (see "Downstream evaluation, optimism from selecting the method, and the constants" below).

- **Judge order.** The order `Judge01` to `Judge30` is not the order in which the experiments of the paper stored the judges. On the 35 test tasks, for a task and budget (mean over the 20 splits), the Sharpe ratios of equal weights, one-coin, and Dawid–Skene agree with those of the paper to 1e-14, those of JudgeFolio and JudgeFolio-1 to about 1e-6 (at most 6e-5), and those of JudgeFolio (no prior) to 3e-5. The differences of JudgeFolio and JudgeFolio-1 come mainly through the training priors, not from floating-point sums or the SLSQP solver: the class recovered for one item of the training task `mqm-zhen-1500` depends on the judge order (see "Two training tasks" below), this task is a training task of all but 10 of the 232 tasks, and the variance ratio η of their priors changes by up to 0.001. On the 10 tasks whose priors do not involve it, where only the order of the floating-point operations and the solver are left, the judge order changes JudgeFolio by less than 1e-8 and JudgeFolio-1 by less than 1e-14 (except JudgeFolio-1 on `mqm-zhen-1500` itself, where the class of the item enters its class-wise statistics). JudgeFolio (no prior) uses no prior, and its differences come from the order of the floating-point operations, amplified by the solver: on single splits it can differ more where the solver stops at a different point or converges in one order and not in the other (then one of the two results is the equal-weight fallback).
- **Best single judge.** Ties between judges with the same accuracy on the labeled items are broken by random keys. The keys are the same numbers as in the paper, but they are attached to the judges in the released order, so a different judge among the tied ones can be chosen. Single cells differ substantially at small budgets.
- **Two training tasks.** In `mqm-zhen-1500` the correctness of 43 cells does not follow from the vote and the gold label (see `data/correctness_overrides.csv`), and the class recovered for one item depends on the judge order; its accuracies differ from those of the paper by up to 0.2 percentage points. One cell of the correctness of `sprouse2013-1000` that does not follow from the vote and the gold label (see the README at the root) cannot be supplied through `--gold-dir`; it changes the Sharpe ratio of equal weights on this task by 4.5e-5.

The next four subsections describe what these differences do to the other numbers, group by group; the fifth lists the places where the printed tables follow a convention other than that of the main text. The scripts `appendix_numbers.py`, `ablation_numbers.py`, `supplementary_numbers.py`, and `downstream_calibration_numbers.py` mark the rows that differ from the printed value.

### Appendix results that are summaries of the main evaluation

`appendix_numbers.py` lists 245 rows (a row of a table counts as one row). With the votes, the gold labels, and the judge order of the paper, every row shows the printed value, and the csv files give every one of the 4,237 cells of Supplementary Tables S1 to S4, S6, S11, S12, S13a, S14, S17, and S21. The bootstrap draws are those of `numpy.random.default_rng` with the seeds of `judgefolio/summary.py`; the counts of the simultaneous intervals need the default 200,000 draws.

With the released data and the gold labels of the paper supplied through `--gold-dir`, `appendix_numbers.py` shows the printed value in 224 of its 245 rows, and 4,063 of the 4,237 cells of the Supplementary Tables are the same; 147 of the other 174 cells are in rows of the best single judge. No significance mark of a printed number changes, and no printed median changes its sign. The 21 rows differ for three reasons.

- **Best single judge (10 rows).** Judges with the same accuracy on the labeled items are frequent at small budgets, and the random key that breaks the tie belongs to another judge in the released order. In the rows of Tables C.1 and C.2 against the best single judge, every median for k ≥ 1 changes, by up to 0.022, and stays significant. The other rows are statements about the best single judge: its median difference from equal weights at k = 10 (Appendix C.1), its mean accuracy against that of the two versions (Appendix C.10; one count of significant budgets changes by one), and, in Appendix C.7, the counts of the accuracy comparisons with it under the symmetric band (by one and two), the number of intervals whose lower end lies below the smallest draw, and the share of the draws that the band over all 150 intervals cuts off at each end. The bands over the comparisons of one version and over all eight comparisons are calibrated jointly, so the comparisons with the best single judge move the ends of the other intervals of these bands as well: in Supplementary Table S21d, lower ends of other comparisons change by up to 0.0020. With the seed of the paper, the numbers of significant budgets under these two bands are those of the paper except for one accuracy comparison with the best single judge, which differs by one; with the further seeds, the counts of three accuracy comparisons differ by one or two.
- **Judge order, through the training priors and the solver (5 rows).** The change of the priors described under "Judge order" above moves three rows in the last digit (an end of an interval in Table C.3 and in Table D.1, a median of Appendix C.2), as well as the largest η of the test tasks (Appendix G.4). On the training set, in one split of one task (`fed-interesting-375`) the solver stops at a different point for the reference portfolio, which changes the median gap closure at single budgets by up to 1.9 percentage points: one cell of Supplementary Table S4 changes by one point, and so does the rounded largest difference between the two versions for k ≤ 25 (Appendix C.3).
- **Two training tasks (6 rows).** Four rows differ in the last digit (one cell each of Tables C.1 and C.9, an end of an interval in Table C.3 and in Table D.1); the smallest η of the test tasks, in the row of Appendix G.4 counted above, differs in the last digit for this reason. In Table C.6, one number of items on the test set changes by 0.1, and the lower end of one interval on the training set by 0.2 items.

In the files `paired_<split>_<gold>_entropy.csv` (four files with 564 rows each), the medians of the comparisons that do not involve the best single judge agree with those behind the paper to 2e-5 (Sharpe ratio) and 0.01 percentage points (accuracy) on the test set, and to 0.0014 and 0.03 percentage points on the training set. The significance flag differs in 8 of the 2,256 rows, none of which is among the rows of `appendix_numbers.py` or the cells of the Supplementary Tables listed above: seven comparisons of the accuracy with the best single judge, and one accuracy comparison on the training set (JudgeFolio-1 minus one-coin at k = 25 under human-majority labels), where the lower end of the interval lies within 0.001 percentage points of zero.

### Ablations, sensitivity, and baselines with a prior

Given the votes and gold labels of the paper in the judge order of the paper, the functions of `variants.py` and `controls.py` return the per-task numbers of the paper exactly, and `ablation_numbers.py` shows the printed value in every row. With the released judge order the numbers move slightly, for the reasons listed above for the main evaluation. On the 35 test tasks, for a task and budget, the mean Sharpe ratio over the 20 splits of the baselines of Appendix C.4 agrees with that of the paper to 1e-5, and that of the variants to about 1e-4, except where the solver stops at a different point on single splits (`JudgeFolio / no skill prior`, up to 2e-2 on single tasks and budgets; `JudgeFolio / kappa0 halved`, up to 7e-3). On the training tasks the variants differ more on single tasks, up to 4e-2 where the solver stops at a different point. Of the rows of `ablation_numbers.py` computed from the test-set results and from the training-set results of `--part variants`, nine then differ from the printed value, each by one unit of the last printed digit or by one interval whose end crosses zero:

- Table C.7, the k = 0 cell of two rows (one-coin + training accuracy, ridge stacking): last digit;
- Table E.3, the k = 0 cell of step (7): the sign of a difference that rounds to zero;
- Appendix E.1, test set, one statement on accuracy with the raw-accuracy direction: one budget in the list of significant budgets;
- Appendix E.1, training set, four statements: the last digit of a range in three of them, and one budget in a list or count of significant budgets in two of them;
- Appendix E.2, training set, one statement: the last digit of a range.

Besides the cells described in the last subsection, 17 cells of Supplementary Tables S7 to S9, S16, S19a, S19b, S19e to S19h, and S20 differ: 16 by one unit of the last printed digit and one in its significance mark only (Supplementary Table S7). Supplementary Tables S5, S19c, and S19d, which need the training-set results of `--part controls`, are not included in this count.

### Supplementary analyses

Given the same votes and gold labels in the same judge order, the scripts return the numbers behind the appendix and the supplementary tables, which was checked with the data of the paper: `supplementary_numbers.py` then shows the printed value in 78 of its 79 rows, and the 1,786 cells of Supplementary Tables S13b, S15, S18, S22, and S23 are reproduced with two exceptions, the two cells of Supplementary Table S22 described in the last subsection. The row that differs is a rounding error:

- **Rounding error (Appendix B.1).** The largest difference between the numerical solution and the closed form of JudgeFolio-1 on the random instances, 6.7e-14 in the paper, is a rounding error. Its last digit depends on the order of the floating-point operations, and this row of `supplementary_numbers.py` can differ in that digit.

With the released data and the gold labels of the paper supplied through `--gold-dir`, the summaries that involve the solver move slightly, and `supplementary_numbers.py` shows the printed value in 75 of its 79 rows. Besides the rounding error above, the rows that differ are: one cell of Table C.11 (random selection, JudgeFolio − MinCq at k = 10, last printed digit); in Appendix D.3 on the training set, the upper end of the interval of the same-family matrix at k = 50, which crosses zero, so that k = 50 is no longer among the significant budgets, and the largest absolute median with the level set to the realized average correlation of the task (last printed digit). Of the 1,786 cells of the supplementary tables listed above, 35 more differ (S15a 2, S15b 11, S15c 2, S18d 3, S22b 1, S23a 1, S23b 6, S23d 7, S23e 2), most of them by one unit of the last printed digit and none by more than 0.0009 in Sharpe or 0.01 percentage points in accuracy; two significance marks change (S15b, same-family matrix at k = 50; S23d, JudgeFolio (no prior) − MinCq at k = 7).

### Downstream evaluation, optimism from selecting the method, and the constants

With the votes and gold labels of the paper in the judge order of the paper, the estimated and true accuracies of every held-out judge, the constants, the loss on the grid of ν, and the quantiles of the 1,000 re-estimates of ν are the same numbers as those behind the paper, and `downstream_calibration_numbers.py` shows the printed value in each of its 61 rows.

With the released judge order, the numbers move for the reasons listed above for the main evaluation. Kendall τ and the misranking rate are computed from the order of 30 estimated accuracies, so a weight that moves in a late digit can change the aggregated label of an item and with it the order of two judges. For equal weights and one-coin, τ and the misranking rate are the same as with the data of the paper on every task except the two training tasks named under "Two training tasks" above. For JudgeFolio and JudgeFolio-1 they differ on some splits; averaged over the 20 splits of a task, τ differs by at most 0.003 on the test tasks and 0.015 on the training tasks, and the medians over data sources by less than 0.0005. The three constants agree with the printed values in every printed digit (b to 2e-5, ν to 0.01), as do the quantiles of the re-estimates of ν and the range of the minimizers for each k. `downstream_calibration_numbers.py` then shows the printed value in 55 of its 61 rows. The six rows that differ:

- Abstract, Section 4.6, Appendix F: the τ of JudgeFolio at k = 100, by one unit of the last printed digit;
- Appendix F.1: the relative reduction of the misranking rate of equal weights by JudgeFolio at k = 10, by 0.1 percentage points, and that of one-coin by JudgeFolio at k = 100, by 0.2 percentage points (two rows);
- Table F.1, human-majority labels: the cell JudgeFolio − equal weights at k = 1, by one unit of the last printed digit;
- Supplementary Table S10: the cell JudgeFolio-1 − equal weights at k = 2, by one unit of the last printed digit;
- Table E.4, 17 candidates, criterion 1, expert labels: the candidate selected on the full training set and its apparent value are those of the paper; the candidate selected changes in three of the 23 folds, where the two best candidates are nearly tied, so the number of folds in which JudgeFolio is selected differs by one, the leave-one-family-out estimate and the optimism by 0.0003, and the upper end of the interval by 0.0006.

No significance mark and no sign changes in Table F.1, in Supplementary Table S10, or in any other paired difference of `downstream_pairs_*.csv`, and the lists of significant budgets of Section 4.6 and Appendix F are those of the paper.

### Places where the printed tables follow another convention

In three places the printed tables do not follow the definitions of the main text, and the code does. The cells named in the first two items therefore differ from the printed ones in part or in whole, whatever the judge order:

- **One-coin at k = 0 (Supplementary Tables S19f, S22a, and S22b).** In the k = 0 column of Supplementary Table S19f and in the cell "Dawid–Skene (posterior) − one-coin" at k = 0 of Supplementary Tables S22a and S22b, the printed values take equal weights in place of one-coin. The code uses the unsupervised one-coin of the main text at k = 0, as `run_evaluation.py` does.
- **Budget of 200 items on the training set (Supplementary Tables S16b and S19c).** In the k = 200 column of these two tables, the printed values average a task over the splits whose labeling pool holds 200 items. The code follows the main text: a budget that does not fit into the labeling pool of every split is left out for that task.
- **Two rows of Table C.7.** The baselines of the second and third rows of Table C.7 are named in this code after what they compute, `Training accuracy` and `Training accuracy above chance` (see the note below the table of "Experiments: ablations, sensitivity, and baselines with a prior"). These names differ from the names of the two rows in the paper.

These comparisons were made on macOS (Apple silicon) with the versions listed under Requirements. On other platforms or library versions, the results of the methods that use the solver (JudgeFolio and JudgeFolio (no prior)) and the order of items with tied vote entropy can differ slightly.

## License

MIT License; see `LICENSE` at the root of the repository.
