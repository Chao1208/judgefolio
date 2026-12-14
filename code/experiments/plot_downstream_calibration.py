"""Plot the data of the figures of the downstream evaluation and of the
prior strength, from the csv files in `results/tables/`:

  figure            appendix     csv files read                          script
  kendall_tau       Figure F.1   downstream_levels_test_<gold>.csv       downstream_evaluation.py
  misranking        Figure F.2   downstream_{levels,pairs}_test_<gold>   downstream_evaluation.py
  training_set      Figure F.3   downstream_{levels,pairs}_train_<gold>  downstream_evaluation.py --split train
  prior_strength    Figure E.3   prior_strength_curve_<gold>.csv,        calibrate_constants.py
                                 constants_<gold>.csv (both gold standards)

The figures are plain renderings of the data, not the typeset figures of the
paper. A figure whose csv files are missing is skipped. Requires matplotlib,
which is not in requirements.txt (`pip install matplotlib`).

Examples (run from code/):
  python experiments/plot_downstream_calibration.py
  python experiments/plot_downstream_calibration.py --figure prior_strength
"""
import argparse
import os

import common as C
from judgefolio import constants as CONST
from plot_supplementary import Missing, budget_axis, curve, draw, pairs, read

FIGURES = ["kendall_tau", "misranking", "training_set", "prior_strength"]
METHODS = ["Equal weights", "One-coin", "JudgeFolio", "JudgeFolio-1"]
BASELINES = {"JudgeFolio": ["Equal weights", "One-coin", "JudgeFolio-1"], "JudgeFolio-1": ["Equal weights", "One-coin"]}
GOLD_NAME = {"majority": "human-majority labels", "expert": "expert labels"}


def levels(ax, L, metric):
    for m in METHODS:
        draw(ax, curve([r for r in L if r["metric"] == metric and r["method"] == m]), label=m)
    ax.legend(fontsize=7); budget_axis(ax)


def differences(ax, P, method, metric):
    for b in BASELINES[method]:
        y, lo, hi = pairs(P, "%s - %s" % (method, b), metric); draw(ax, y, lo, hi, label="against " + b)
    ax.axhline(0, color="gray", linewidth=0.6); ax.legend(fontsize=7); budget_axis(ax)


def kendall_tau(plt, d, a):
    L = read(d, "downstream_levels_test_%s.csv" % a.gold)
    fig, ax = plt.subplots(figsize=(5.5, 4)); levels(ax, L, "tau")
    ax.set_ylabel("Kendall tau between estimated and true accuracies"); ax.set_title("Held-out models evaluated with aggregated labels (test set)", fontsize=9)
    return fig, "figure_downstream_tau_test_%s.pdf" % a.gold


def three_panels(plt, d, a, split, metric, pair_metric, name, unit):
    L = read(d, "downstream_levels_%s_%s.csv" % (split, a.gold)); P = read(d, "downstream_pairs_%s_%s.csv" % (split, a.gold))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    levels(axes[0], L, metric); axes[0].set_title("(a) %s of each method" % name, fontsize=9)
    for ax, m, tag in zip(axes[1:], BASELINES, "bc"):
        differences(ax, P, m, pair_metric); ax.set_title("(%s) %s" % (tag, unit % m), fontsize=9)
    return fig


def misranking(plt, d, a):
    fig = three_panels(plt, d, a, "test", "misranking", "misranking_reduction_pp", "Pairwise misranking rate", "Reduction in the misranking rate of %s (pp)")
    return fig, "figure_downstream_misranking_test_%s.pdf" % a.gold


def training_set(plt, d, a):
    fig = three_panels(plt, d, a, "train", "tau", "tau", "Kendall tau", "Kendall tau of %s minus each baseline")
    return fig, "figure_downstream_tau_train_%s.pdf" % a.gold


def prior_strength(plt, d, a):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for gold, ls in zip(CONST.GOLD_STANDARDS, ("-", "--")):
        rows = read(d, "prior_strength_curve_%s.csv" % gold); nu = [float(r["value"]) for r in read(d, "constants_%s.csv" % gold) if r["constant"] == "nu"][0]
        line, = ax.plot([float(r["nu"]) for r in rows], [float(r["total_loss_minus_minimum"]) for r in rows], linestyle=ls, linewidth=1.2, label="%s (nu = %.1f)" % (GOLD_NAME[gold], nu))
        ax.axvline(nu, color=line.get_color(), linestyle=ls, linewidth=0.6)
    ax.set_xscale("log"); ax.set_xlabel("prior strength nu"); ax.set_ylabel("predictive likelihood loss minus its minimum")
    ax.set_title("Loss on the evaluation sets of the training tasks (summed over k)", fontsize=9); ax.legend(fontsize=7)
    return fig, "figure_prior_strength.pdf"


PLOTS = {"kendall_tau": kendall_tau, "misranking": misranking, "training_set": training_set, "prior_strength": prior_strength}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", default="all", choices=["all"] + FIGURES)
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS, help="gold standard of the downstream figures (default majority)")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is not installed; the data of the figures are in the csv files of results/tables/")
    d = C.tables_dir(a.results); done = 0
    for name in (FIGURES if a.figure == "all" else [a.figure]):
        try:
            fig, out = PLOTS[name](plt, d, a)
        except Missing as e:
            print("%s: skipped, %s not found (run the script that writes it first)" % (name, e)); continue
        fig.tight_layout(); fp = os.path.join(d, out); fig.savefig(fp); plt.close(fig); print("written", fp); done += 1
    if not done:
        raise SystemExit("no figure written")


if __name__ == "__main__":
    main()
