"""Reading the released data (the `data/` directory of the repository).

`load_task` reads one task under one gold standard and returns a `Task` with
the arrays that the methods use. The gold labels of some tasks are not in
`data/` (`gold_released` = 0 in `tasks.csv`); they have to be supplied in a
directory `gold_dir`. The results of the paper need the gold labels of every
task: `require_complete` raises GoldIncomplete while some are missing, and the
training priors, the example, and the experiment scripts call it first.
"""
import csv
import json
import os
import textwrap
from dataclasses import dataclass, field

import numpy as np

from .constants import JUDGES, N_JUDGES, GOLD_STANDARDS
from .portfolio import effective_classes

HEAD = ["item_id", "cluster", "n_options", "gold_majority", "gold_expert"] + JUDGES


class GoldNotReleased(Exception):
    """The gold labels of the task are not in the released data."""


INCOMPLETE = """The gold labels of %d of the %d tasks are not available:
  %s
The code reproduces the results of the paper, which are computed from all
tasks, and does not run on a part of them. The gold labels of these tasks are
not distributed with this repository (see the README at the root). Obtain
them from the source datasets (data/sources.csv), write one file <task>.csv
per task with the columns item_id, gold_majority, gold_expert, and pass the
directory as gold_dir (--gold-dir on the command line)."""


class GoldIncomplete(Exception):
    """The gold labels of some tasks are neither in the released data nor in
    gold_dir. `missing` lists the tasks."""

    def __init__(self, missing, n_tasks):
        self.missing = list(missing)
        super().__init__(INCOMPLETE % (len(self.missing), n_tasks, "\n  ".join(
            textwrap.wrap(", ".join(self.missing), 76, break_on_hyphens=False, break_long_words=False))))


def default_data_dir():
    """`data/` next to the `code/` directory of the repository."""
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))


def read_tasks(data_dir=None):
    """Rows of `tasks.csv` as dicts (numbers converted to int), in file order."""
    data_dir = data_dir or default_data_dir(); out = []
    with open(os.path.join(data_dir, "tasks.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in ("n_items", "n_items_majority", "n_items_expert", "n_labels", "n_clusters", "gold_released"):
                r[c] = int(r[c])
            out.append(r)
    return out


def read_labels(data_dir=None):
    """`labels.json`: task name -> label list."""
    data_dir = data_dir or default_data_dir()
    with open(os.path.join(data_dir, "labels.json"), encoding="utf-8") as f:
        return json.load(f)


def read_overrides(data_dir=None):
    """`correctness_overrides.csv` as {(task, item_id, judge index): value},
    value 1, 0, or -1 (no value)."""
    data_dir = data_dir or default_data_dir()
    with open(os.path.join(data_dir, "correctness_overrides.csv"), newline="", encoding="utf-8") as f:
        return {(r["task"], r["item_id"], int(r["judge"][5:]) - 1): int(r["correct"]) for r in csv.DictReader(f)}


def recover_labels(C, V, Kc):
    """Class label of each item as the experiments of the paper use it.

    The experiments work from the correctness matrix C (1 correct, 0 wrong,
    nan no value) and the votes V, and take the class of an item to be the
    label voted by a judge that is correct on it. If no judge is correct, the
    class is the other label in a task with two labels, and unknown (-1) in a
    task with more labels. On an item of unknown class every judge is wrong:
    the item enters the returns of Eq. (1) and the Sharpe ratio, is spread
    over its feasible classes in class-wise statistics, and is left out of the
    weighted-majority accuracy.
    """
    y = np.full(len(V), -1)
    for i in range(len(V)):
        okj = np.where(C[i] == 1)[0]
        if len(okj):
            y[i] = V[i, okj[0]]
        elif Kc == 2:
            w = V[i][V[i] >= 0]
            if len(w):
                y[i] = 1 - w[0]
    return y


def vote_entropy(V):
    """Vote entropy H_i of each item (Appendix B.3), in bits, over the valid
    votes; 0 for an item without valid votes."""
    V = np.asarray(V); ent = np.zeros(len(V))
    for i, v in enumerate(V):
        _, c = np.unique(v[v >= 0], return_counts=True)
        if len(c):
            q = c / c.sum(); ent[i] = float(-(q * np.log2(q)).sum())
    return ent


@dataclass
class Task:
    """One task under one gold standard. n items (those with a gold label under
    the gold standard), p judges.

    name, split, family, source_unit   from `tasks.csv`
    gold_standard   'majority' or 'expert'
    labels          label list of the task; Kc = len(labels)
    item_ids (n,)   item identifiers
    cluster (n,)    item cluster; splits are made by cluster
    K (n,)          number of candidate labels K_i of each item
    gold (n,)       gold label of each item (position in the label list)
    C (n, p)        correctness: 1, 0, or nan when the judge has no value
    M (n, p)        validity mask M_ij (Section 3.1)
    R (n, p)        excess returns r_ij of Eq. (1) (0 where M is False)
    V (n, p)        votes, -1 where M is False
    y (n,)          class labels recovered from C and V (see recover_labels)
    entropy (n,)    vote entropy of each item
    kbar            effective number of candidate labels K-bar
    """
    name: str
    split: str
    family: str
    source_unit: str
    gold_standard: str
    labels: list
    item_ids: np.ndarray
    cluster: np.ndarray
    K: np.ndarray
    gold: np.ndarray
    C: np.ndarray
    M: np.ndarray = field(init=False)
    R: np.ndarray = field(init=False)
    V: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)
    entropy: np.ndarray = field(init=False)
    kbar: float = field(init=False)
    raw_votes: np.ndarray = None

    def __post_init__(self):
        K = self.K.astype(float)
        self.M = ~np.isnan(self.C)
        self.R = np.where(self.M, self.C - 1.0 / K[:, None], 0.0)
        self.V = np.where(self.M, self.raw_votes, -1).astype(int)
        self.y = recover_labels(np.where(self.M, np.round(self.R + 1.0 / K[:, None]), np.nan), self.V, len(self.labels))
        self.entropy = vote_entropy(self.V)
        self.kbar = effective_classes(K)

    @property
    def Kc(self):
        return len(self.labels)

    @property
    def n_items(self):
        return len(self.item_ids)

    @property
    def n_judges(self):
        return self.C.shape[1]


def build_task(name, split, family, source_unit, gold_standard, labels, item_ids, cluster, K, gold, votes, overrides=None):
    """Assemble a Task from arrays over all items of a task. Items without a
    gold label under the gold standard (gold < 0) are dropped. A judge is
    correct on an item if its vote equals the gold label and has no value if
    its vote is -1; `overrides` ({(item_id, judge index): 1, 0, or -1})
    replaces individual cells (see the README of the repository)."""
    gold = np.asarray(gold, int); votes = np.asarray(votes, int); keep = gold >= 0
    C = np.where(votes >= 0, (votes == gold[:, None]).astype(float), np.nan)
    if overrides:
        pos = {str(x): i for i, x in enumerate(item_ids)}
        for (iid, j), o in overrides.items():
            C[pos[iid], j] = np.nan if o < 0 else float(o)
    return Task(name=name, split=split, family=family, source_unit=source_unit, gold_standard=gold_standard, labels=list(labels),
                item_ids=np.asarray(item_ids)[keep], cluster=np.asarray(cluster)[keep], K=np.asarray(K)[keep], gold=gold[keep],
                C=C[keep], raw_votes=votes[keep])


def load_task(name, gold="majority", data_dir=None, gold_dir=None, tasks=None, labels=None, overrides=None):
    """Load one task under the gold standard `gold` ('majority' or 'expert').

    Raises GoldNotReleased for a task whose gold labels are not in the
    released files, unless `gold_dir` contains `<task>.csv` with the columns
    item_id, gold_majority, gold_expert (-1 = the item has no label under that
    gold standard). Raises KeyError for a name that is not in `tasks.csv`.
    """
    assert gold in GOLD_STANDARDS, gold
    data_dir = data_dir or default_data_dir()
    tasks = read_tasks(data_dir) if tasks is None else tasks
    row = next((t for t in tasks if t["task"] == name), None)
    if row is None:
        raise KeyError("unknown task: %s" % name)
    labels = read_labels(data_dir) if labels is None else labels
    overrides = read_overrides(data_dir) if overrides is None else overrides
    with open(os.path.join(data_dir, "votes", row["split"], name + ".csv"), newline="", encoding="utf-8") as f:
        r = csv.reader(f); head = next(r); assert head == HEAD, "unexpected header in the vote file of %s" % name
        rows = [ln for ln in r]
    col = 3 + GOLD_STANDARDS.index(gold)
    if not row["gold_released"]:
        gf = os.path.join(gold_dir, name + ".csv") if gold_dir else None
        if not (gf and os.path.exists(gf)):
            raise GoldNotReleased(name)
        with open(gf, newline="", encoding="utf-8") as f:
            own = {x["item_id"]: (x["gold_majority"], x["gold_expert"]) for x in csv.DictReader(f)}
        for ln in rows:
            ln[3], ln[4] = own[ln[0]]
    ids = [ln[0] for ln in rows]
    ov = {(iid, j): o for (t, iid, j), o in overrides.items() if t == name}
    return build_task(name, row["split"], row["family"], row["source_unit"], gold, labels[name], ids,
                      np.array([int(ln[1]) for ln in rows]), np.array([int(ln[2]) for ln in rows]),
                      np.array([int(ln[col]) for ln in rows]), np.array([ln[5:] for ln in rows], int).reshape(len(rows), N_JUDGES), ov)


def missing_gold(data_dir=None, gold_dir=None, tasks=None):
    """Names of the tasks whose gold labels are neither released nor found in
    gold_dir (as `<task>.csv`)."""
    tasks = read_tasks(data_dir or default_data_dir()) if tasks is None else tasks
    return [t["task"] for t in tasks
            if not t["gold_released"] and not (gold_dir and os.path.exists(os.path.join(gold_dir, t["task"] + ".csv")))]


def require_complete(data_dir=None, gold_dir=None, tasks=None):
    """Raise GoldIncomplete unless the gold labels of every task are available."""
    tasks = read_tasks(data_dir or default_data_dir()) if tasks is None else tasks
    missing = missing_gold(data_dir, gold_dir, tasks)
    if missing:
        raise GoldIncomplete(missing, len(tasks))


def load_tasks(split=None, gold="majority", data_dir=None, gold_dir=None):
    """Load every task of a split ('train', 'test', or None for both). Raises
    GoldIncomplete unless the gold labels of every task of the data are
    available."""
    data_dir = data_dir or default_data_dir()
    tasks = read_tasks(data_dir); labels = read_labels(data_dir); overrides = read_overrides(data_dir)
    require_complete(data_dir, gold_dir, tasks)
    return [load_task(t["task"], gold, data_dir, gold_dir, tasks, labels, overrides) for t in tasks if split is None or t["split"] == split]
