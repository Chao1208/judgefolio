"""Plot the curves of Figure 2 from `results/tables/levels_<split>_<gold>_<selection>.csv`
(an output of `paired_differences.py`): the mean over data sources of the Sharpe
ratio (a) and of the weighted-majority accuracy (b) of each method against the
number of labeled items. The figure is a plain rendering of the data, not the
typeset figure of the paper. Requires matplotlib, which is not in
requirements.txt (`pip install matplotlib`).

Example (run from code/):
  python experiments/plot_figure2.py
"""
import argparse
import csv
import os

import common as C
from judgefolio import constants as CONST


def read_levels(path):
    """{(method, metric): [mean at each of the 19 budgets, None where missing]} from a levels csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = CONST.FULL_POOL if r["budget"] == "full" else int(r["budget"])
            out.setdefault((r["method"], r["metric"]), {})[k] = float(r["mean"])
    return {key: [v.get(k) for k in C.BUDGETS] for key, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--selection", default="entropy", choices=["entropy", "random"])
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    ap.add_argument("--out", default=None, help="output file (default: results/tables/figure2_<split>_<gold>_<selection>.pdf)")
    a = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is not installed; the data of the figure are in the levels csv")
    tag = "%s_%s_%s" % (a.split, a.gold, a.selection); d = C.tables_dir(a.results)
    src = os.path.join(d, "levels_%s.csv" % tag)
    if not os.path.exists(src):
        raise SystemExit("%s not found; run paired_differences.py first" % src)
    L = read_levels(src); x = list(range(len(C.BUDGETS)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in ((axes[0], "sharpe", "(a) Sharpe ratio"), (axes[1], "accuracy", "(b) Weighted-majority accuracy (%)")):
        for m in C.METHODS:
            y = L[(m, metric)]
            ax.plot([i for i, v in zip(x, y) if v is not None], [v for v in y if v is not None], marker="o", markersize=3, linewidth=1.2, label=m)
        ax.set_xticks(x); ax.set_xticklabels([C.budget_name(k) for k in C.BUDGETS], rotation=60, fontsize=7)
        ax.set_xlabel("number of labeled items k"); ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    out = a.out or os.path.join(d, "figure2_%s.pdf" % tag); fig.savefig(out); print("written", out)


if __name__ == "__main__":
    main()
