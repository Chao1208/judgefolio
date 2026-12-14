"""The numbers of the appendix that are summaries of the main evaluation,
recomputed from the per-task files of `run_evaluation.py` and listed next to
the values printed in the paper.

Covered: Appendix C.1 (Tables C.1 to C.4), C.2, C.3 (Tables C.5 and C.6), C.5
(Table C.8), C.7, the first paragraph of C.8 (Figure C.9), C.9 (Table C.9),
C.10 (Table C.10), D.1 (Table D.1), D.2 (Table D.2), and the paragraphs of
Appendix G.4 on the data scale, the prior values, the item clusters, the
missing votes, and the bootstrap clusters. A table is compared row by row.

Not covered, because they need weights that the main evaluation does not
compute: the training prior given to other methods (Appendix C.4), the bias
from entropy-based selection (C.6), the judge weights of Appendix C.8, the
prior covariance alone (second paragraph of Appendix C.9), MinCq (C.11), the
item-posterior rule of Dawid-Skene (Appendix G.4), and Appendices D.3, E,
and F. The number of tasks on which the two kinds of gold labels differ
(Appendix C.1) is a property of the labels and is not recomputed either.

The values of the paper come from all 232 tasks and from priors trained on
all 197 training tasks, which is what `run_evaluation.py` computes. With the
released data, some rows differ from the paper, most of them rows of the best
single judge; the README lists them and the reasons ("Agreement with the
numbers of the paper", subsection "Appendix results that are summaries of the
main evaluation").

Needs the results of
  python experiments/run_evaluation.py --gold-dir <dir> --split all --gold both --selection both
and, for the simultaneous intervals of Appendix C.7, the files of
  python experiments/simultaneous_intervals.py
(test set, human-majority labels, default arguments). Rows whose results are
absent are skipped. Writes `results/tables/appendix_numbers.csv`.
"""
import argparse
import csv
import os

import numpy as np

import appendix_tables as AT
import common as C
import label_savings as LS
import paired_differences as PD
from judgefolio import constants as CONST, summary as SM

FULL = CONST.FULL_POOL
JF, JF1, JF0 = "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)"
EQ, OC, BEST, DS = "Equal weights", "One-coin", "Best single judge", "Dawid-Skene"
VERSIONS = [JF, JF1]
BASELINES = [EQ, OC, BEST, DS]
F4, F3, F2 = "%+.4f", "%+.3f", "%+.2f"
KB = C.BUDGETS
KC = C.COARSE_BUDGETS

# ---------------- the tables as printed in the paper ----------------
TABLE_C1 = {   # Table C.1 (Sharpe, test set, human-majority labels, coarse budgets)
    (JF, EQ): "+0.0158* +0.0208* +0.0273* +0.0518* +0.0656* +0.0875* +0.1041* +0.1100* +0.1344* +0.1451*",
    (JF, OC): "+0.0179* +0.0089 +0.0219 +0.0045 +0.0039 +0.0061 +0.0104* +0.0254* +0.0628* +0.1006*",
    (JF, BEST): "n/a +0.2204* +0.2077* +0.1688* +0.1636* +0.1401* +0.1366* +0.1194* +0.1242* +0.1297*",
    (JF, DS): "+0.0188* +0.0238* +0.0340* +0.0449* +0.0623* +0.0839* +0.0969* +0.1062* +0.1091* +0.1228*",
    (JF1, EQ): "+0.0304* +0.0269* +0.0448* +0.0484* +0.0682* +0.0851* +0.0940* +0.1163* +0.1145* +0.1146*",
    (JF1, OC): "+0.0263* +0.0109 +0.0095* +0.0065* +0.0085* +0.0065* +0.0062* +0.0140* +0.0319* +0.0673*",
    (JF1, BEST): "n/a +0.2142* +0.2140* +0.1701* +0.2000* +0.1427* +0.1345* +0.1130* +0.1117* +0.0995*",
    (JF1, DS): "+0.0275* +0.0263* +0.0407* +0.0440* +0.0649* +0.0812* +0.0871* +0.0956* +0.0995* +0.0915*",
    (JF, JF1): "-0.0010 -0.0022* -0.0022 -0.0052 -0.0122 -0.0070* -0.0004 +0.0048 +0.0154* +0.0231*",
}
TABLE_C2 = {   # Table C.2 (Sharpe, test set, expert labels, coarse budgets)
    (JF, EQ): "+0.0154* +0.0208* +0.0298* +0.0538* +0.0658* +0.0876* +0.1044* +0.1092* +0.1371* +0.1451*",
    (JF, OC): "+0.0182* +0.0050 +0.0213 +0.0063 +0.0047 +0.0060 +0.0104* +0.0253* +0.0633* +0.1013*",
    (JF, BEST): "n/a +0.2176* +0.2056* +0.1715* +0.1664* +0.1400* +0.1359* +0.1194* +0.1242* +0.1297*",
    (JF, DS): "+0.0184* +0.0232* +0.0343* +0.0487* +0.0626* +0.0835* +0.0971* +0.1061* +0.1123* +0.1252*",
    (JF1, EQ): "+0.0262* +0.0284* +0.0449* +0.0489* +0.0682* +0.0852* +0.0942* +0.1159* +0.1145* +0.1146*",
    (JF1, OC): "+0.0259* +0.0101 +0.0092* +0.0062* +0.0073* +0.0068* +0.0062* +0.0141* +0.0317* +0.0672*",
    (JF1, BEST): "n/a +0.2166* +0.2080* +0.1704* +0.2010* +0.1430* +0.1344* +0.1131* +0.1117* +0.0995*",
    (JF1, DS): "+0.0277* +0.0265* +0.0409* +0.0445* +0.0649* +0.0813* +0.0872* +0.0953* +0.0994* +0.0914*",
    (JF, JF1): "-0.0018 -0.0023* -0.0018 -0.0029 -0.0110 -0.0051 -0.0009 +0.0049 +0.0152* +0.0229*",
}
TABLE_C4 = {   # Table C.4 (accuracy in pp, test set, human-majority labels, coarse budgets)
    (JF, EQ): "+0.06 +0.23 +0.25 +0.60 +0.61* +0.71* +0.93* +1.92* +1.75* +1.97*",
    (JF, OC): "+0.10 +0.00 +0.17 +0.06 +0.02 +0.10 +0.26* +0.54* +1.05* +1.81*",
    (JF, JF1): "+0.00 -0.05 +0.01 -0.08 -0.02 -0.03 +0.01 +0.19* +0.22* +0.53*",
    (JF1, EQ): "+0.18 +0.32 +0.63 +0.76* +1.04* +1.00* +1.46* +1.61* +1.39* +1.36*",
    (JF1, OC): "+0.20 +0.07 +0.03 +0.06 +0.09 +0.08 +0.11* +0.39* +0.70* +1.19*",
    (JF, JF0): "+0.06 -0.00 +0.17 +0.13 +0.08 +0.02 +0.07 +0.05 -0.03 -0.04",
}
TABLE_C3 = {   # Table C.3: budget -> median, interval, wins/losses under human-majority and under expert labels
    0: ("+0.0158 [+0.0006, +0.0300] 22/10", "+0.0154 [+0.0007, +0.0299] 22/10"),
    1: ("+0.0089 [-0.0106, +0.0267] 20/12", "+0.0050 [-0.0112, +0.0242] 19/13"),
    2: ("+0.0219 [-0.0070, +0.0291] 20/12", "+0.0213 [-0.0052, +0.0286] 20/12"),
    3: ("+0.0129 [-0.0064, +0.0244] 19/13", "+0.0134 [-0.0039, +0.0236] 19/13"),
    4: ("+0.0088 [-0.0045, +0.0193] 20/12", "+0.0074 [-0.0053, +0.0228] 18/14"),
    5: ("+0.0091 [-0.0066, +0.0189] 19/13", "+0.0090 [-0.0049, +0.0200] 20/12"),
    6: ("+0.0109 [-0.0054, +0.0178] 21/11", "+0.0112 [-0.0056, +0.0198] 21/11"),
    7: ("+0.0085 [+0.0038, +0.0196] 22/10", "+0.0086 [+0.0037, +0.0204] 22/10"),
    8: ("+0.0084 [+0.0037, +0.0271] 22/10", "+0.0103 [+0.0031, +0.0235] 22/10"),
    9: ("+0.0084 [-0.0016, +0.0221] 21/11", "+0.0103 [-0.0017, +0.0240] 21/11"),
    10: ("+0.0077 [-0.0045, +0.0233] 21/11", "+0.0074 [-0.0046, +0.0256] 21/11"),
    15: ("+0.0061 [-0.0036, +0.0314] 19/13", "+0.0077 [-0.0020, +0.0311] 19/13"),
    20: ("+0.0071 [-0.0018, +0.0234] 18/14", "+0.0067 [-0.0019, +0.0232] 21/11"),
    25: ("+0.0052 [-0.0036, +0.0205] 21/11", "+0.0073 [-0.0037, +0.0219] 21/11"),
    30: ("+0.0111 [-0.0026, +0.0194] 19/13", "+0.0119 [-0.0020, +0.0199] 20/12"),
    50: ("+0.0086 [-0.0034, +0.0275] 19/13", "+0.0084 [-0.0030, +0.0267] 19/13"),
    100: ("+0.0034 [-0.0057, +0.0149] 19/13", "+0.0036 [-0.0072, +0.0143] 20/12"),
    200: ("-0.0020 [-0.0095, +0.0060] 14/18", "-0.0021 [-0.0100, +0.0060] 14/18"),
    FULL: ("+0.0017 [-0.0056, +0.0077] 17/15", "+0.0017 [-0.0057, +0.0079] 17/15"),
}
TABLE_C5 = {   # Table C.5 (gap closure in percent, coarse budgets)
    JF: "13 19 26 29 41 62 85 90 98 100",
    JF1: "16 26 32 43 58 68 81 82 78 79",
    OC: "1 13 19 33 51 56 66 61 40 16",
    DS: "0 1 1 1 1 4 6 8 11 11",
}
TABLE_C6 = {   # Table C.6 (items needed to match one-coin with 5, 10, 20, 25, 50 items)
    (JF, "test"): "3.0 [0.0, 7.6]; 6.9 [1.8, 15.7]; 14.3 [6.6, 29.1]; 17.6 [9.4, 31.0]; 34.7 [14.7, 43.3]",
    (JF1, "test"): "2.9 [0.0, 4.1]; 6.2 [1.3, 8.6]; 11.9 [4.9, 15.7]; 13.3 [5.4, 19.0]; 29.9 [13.5, 42.4]",
    (JF, "training"): "0.0 [0.0, 2.7]; 1.4 [0.0, 9.2]; 12.0 [1.0, 20.0]; 14.3 [6.5, 24.3]; 26.7 [17.8, 48.1]",
    (JF1, "training"): "0.0 [0.0, 2.3]; 3.5 [0.0, 5.7]; 9.3 [2.9, 14.2]; 12.5 [9.1, 17.9]; 31.7 [17.7, 43.7]",
}
TABLE_C8_RANDOM = {   # Table C.8, first three rows (every method selects at random)
    (JF, OC): "+0.0179* +0.0123 +0.0136 +0.0074 +0.0131* +0.0245* +0.0377* +0.0526* +0.0785* +0.1006*",
    (JF, JF1): "-0.0010 -0.0030* -0.0015 +0.0003 +0.0046 +0.0043 +0.0070* +0.0160* +0.0187* +0.0231*",
    (JF1, OC): "+0.0263* +0.0208* +0.0207* +0.0147* +0.0175* +0.0244* +0.0311* +0.0390* +0.0549* +0.0673*",
}
TABLE_C8_SELECTION = {   # Table C.8, last three rows (entropy-based minus random selection)
    JF: "+0.0000 +0.0038* +0.0114* +0.0131* +0.0125* +0.0219* +0.0229* +0.0083 +0.0064 +0.0000",
    JF1: "+0.0000 +0.0027 +0.0105* +0.0164* +0.0361* +0.0370* +0.0306* +0.0250* +0.0070* +0.0000",
    OC: "+0.0000 +0.0074 +0.0157 +0.0252 +0.0419* +0.0402* +0.0410* +0.0349* +0.0190* +0.0000",
}
TABLE_C9_COLUMNS = [(JF0, EQ), (JF0, OC), (JF1, JF0), (JF, JF0)]
TABLE_C9 = {   # Table C.9: (metric, budget) -> the four columns
    ("sharpe", 0): "+0.0000 -0.0001 +0.0304* +0.0158*",
    ("sharpe", 1): "+0.0112 +0.0000 +0.0109 +0.0089",
    ("sharpe", 2): "+0.0143 +0.0000 +0.0118 +0.0219",
    ("sharpe", 3): "+0.0089 -0.0025* +0.0111* +0.0129",
    ("sharpe", 4): "+0.0170 -0.0093 +0.0141* +0.0088",
    ("sharpe", 5): "+0.0186 -0.0113* +0.0204* +0.0091",
    ("sharpe", 6): "+0.0282 -0.0099* +0.0207* +0.0109",
    ("sharpe", 7): "+0.0421 -0.0077* +0.0167* +0.0085*",
    ("sharpe", 8): "+0.0468 -0.0078 +0.0146* +0.0084*",
    ("sharpe", 9): "+0.0455* -0.0078* +0.0165* +0.0084",
    ("sharpe", 10): "+0.0487* -0.0106 +0.0165* +0.0077",
    ("sharpe", 15): "+0.0385* -0.0048 +0.0140 +0.0061",
    ("sharpe", 20): "+0.0564* -0.0031 +0.0137 +0.0071",
    ("sharpe", 25): "+0.0634* -0.0050 +0.0142 +0.0052",
    ("sharpe", 30): "+0.0581* -0.0026 +0.0140* +0.0111",
    ("sharpe", 50): "+0.0924* +0.0005 +0.0095* +0.0086",
    ("sharpe", 100): "+0.1216* +0.0246* -0.0029 +0.0034",
    ("sharpe", 200): "+0.1254* +0.0718* -0.0174* -0.0020",
    ("sharpe", FULL): "+0.1372* +0.1075* -0.0246* +0.0017",
    ("accuracy", 0): "+0.00 -0.01 +0.18 +0.06",
    ("accuracy", 1): "+0.13 +0.00 +0.07 -0.00",
    ("accuracy", 2): "+0.23 +0.00 -0.03 +0.17",
    ("accuracy", 3): "+0.29 -0.03 +0.00 +0.16",
    ("accuracy", 4): "+0.44 -0.09 +0.09 +0.09",
    ("accuracy", 5): "+0.48 -0.10 +0.11 +0.13",
    ("accuracy", 6): "+0.67 -0.03 +0.06 +0.09",
    ("accuracy", 7): "+0.88 -0.05 +0.13 +0.06",
    ("accuracy", 8): "+1.02* -0.06 +0.07 +0.07",
    ("accuracy", 9): "+0.95 -0.05 +0.11 +0.09",
    ("accuracy", 10): "+0.99* -0.06 +0.06 +0.08",
    ("accuracy", 15): "+1.07* +0.00 +0.09 -0.05",
    ("accuracy", 20): "+1.22* +0.01 +0.08 -0.02",
    ("accuracy", 25): "+1.26* -0.03 +0.12 +0.02",
    ("accuracy", 30): "+1.28* +0.04 +0.09 +0.05",
    ("accuracy", 50): "+1.85* +0.18* +0.08 +0.07",
    ("accuracy", 100): "+2.20* +0.56* -0.07 +0.05",
    ("accuracy", 200): "+2.53* +1.26* -0.33* -0.03",
    ("accuracy", FULL): "+2.64* +2.35* -0.60* -0.04",
}
TABLE_C10 = {   # Table C.10: (metric, reference, method) -> k = 0, 10, 50, 100, 200, full pool
    ("sharpe", EQ, JF): "+0.0210 +0.0930* +0.1398* +0.1570* +0.1736* +0.1857*",
    ("sharpe", EQ, JF1): "+0.0287* +0.1027* +0.1306* +0.1365* +0.1362* +0.1333*",
    ("sharpe", EQ, JF0): "+0.0000 +0.0815* +0.1285* +0.1561* +0.1782* +0.1848*",
    ("sharpe", OC, JF): "+0.0159 +0.0015 +0.0233* +0.0489* +0.0985* +0.1494*",
    ("sharpe", OC, JF1): "+0.0236* +0.0111 +0.0142* +0.0284* +0.0611* +0.0970*",
    ("sharpe", OC, JF0): "-0.0051 -0.0101 +0.0121 +0.0480* +0.1030* +0.1485*",
    ("accuracy", EQ, JF): "+0.39 +1.62* +2.66* +3.27* +3.84* +3.96*",
    ("accuracy", EQ, JF1): "+0.60* +1.81* +2.42* +2.63* +2.79* +2.74*",
    ("accuracy", EQ, JF0): "+0.00 +1.56* +3.08* +3.54* +3.91* +4.05*",
    ("accuracy", OC, JF): "+0.40 +0.08 +0.46* +1.04* +1.97* +2.95*",
    ("accuracy", OC, JF1): "+0.61* +0.26* +0.23* +0.41* +0.93* +1.73*",
    ("accuracy", OC, JF0): "+0.01 +0.02 +0.88* +1.31* +2.05* +3.05*",
}
TABLE_D1 = {   # Table D.1: (split, method, metric) -> all data sources; negative alignment; nonnegative alignment
    ("test", JF, "sharpe"): "+0.0158 [+0.0006, +0.0300] 22/10; -0.0213 [-0.0540, +0.0006] 5/8; +0.0427 [+0.0254, +0.0681] 17/2",
    ("test", JF, "accuracy"): "+0.06 [-0.40, +0.85] 17/15; -0.60 [-1.22, -0.14] 2/11; +0.96 [+0.06, +1.99] 15/4",
    ("test", JF1, "sharpe"): "+0.0304 [+0.0020, +0.0344] 22/10; -0.0149 [-0.0436, -0.0003] 3/10; +0.0378 [+0.0326, +0.0679] 19/0",
    ("test", JF1, "accuracy"): "+0.18 [-0.34, +0.91] 18/14; -0.48 [-1.18, -0.16] 2/11; +1.08 [+0.30, +1.91] 16/3",
    ("train", JF, "sharpe"): "+0.0188 [+0.0119, +0.0284] 101/37; -0.0128 [-0.0399, -0.0058] 14/32; +0.0345 [+0.0197, +0.0544] 87/5",
    ("train", JF, "accuracy"): "+0.47 [+0.31, +0.70] 98/40; -0.42 [-0.73, +0.04] 16/30; +0.92 [+0.61, +1.36] 82/10",
    ("train", JF1, "sharpe"): "+0.0207 [+0.0134, +0.0306] 99/39; -0.0163 [-0.0296, -0.0040] 13/33; +0.0340 [+0.0236, +0.0519] 86/6",
    ("train", JF1, "accuracy"): "+0.36 [+0.30, +0.61] 101/37; -0.27 [-0.65, -0.00] 17/29; +0.97 [+0.52, +1.35] 84/8",
}
TABLE_D2 = {   # Table D.2: family -> tasks, prior alignment, and the six differences, in the order of the columns of the table
    "paraphrase": "2 +0.13 -0.081 +0.218 +0.216 +0.001 +0.001 +0.026",
    "irony": "1 -0.20 -0.064 +0.126 +0.279 -0.096 +0.029 -0.084",
    "politeness": "1 -0.23 -0.050 -0.057 +0.088 -0.043 +0.080 -0.044",
    "plausibility": "1 -0.23 -0.041 -0.004 +0.007 -0.022 -0.013 -0.014",
    "acceptability": "2 +0.08 -0.031 +0.092 +0.127 -0.019 +0.010 -0.024",
    "moral": "2 -0.04 +0.000 +0.002 +0.013 +0.009 +0.004 +0.000",
    "qa": "2 -0.09 +0.000 -0.002 +0.007 +0.009 -0.007 +0.004",
    "nli": "1 -0.02 +0.002 +0.004 +0.031 +0.002 +0.018 +0.002",
    "pairwise": "2 +0.05 +0.012 +0.013 +0.021 +0.017 +0.015 +0.018",
    "veridical": "2 +0.06 +0.014 +0.135 +0.219 +0.009 +0.085 +0.014",
    "rubric": "2 +0.26 +0.024 +0.041 +0.069 -0.006 +0.002 +0.021",
    "summ-faith": "2 +0.14 +0.027 +0.095 +0.108 +0.012 +0.017 +0.034",
    "dialogue": "3 +0.30 +0.031 +0.066 +0.142 +0.004 +0.023 +0.031",
    "sentiment": "1 +0.56 +0.043 +0.089 +0.219 -0.033 +0.090 +0.053",
    "mcqa": "3 +0.07 +0.043 +0.138 +0.223 -0.001 +0.136 +0.041",
    "toxic": "2 +0.05 +0.068 +0.111 +0.126 +0.010 +0.041 +0.063",
    "safety": "1 +0.15 +0.068 +0.094 +0.145 +0.032 +0.082 +0.049",
    "bias": "2 +0.05 +0.071 +0.295 +0.462 +0.010 +0.152 +0.068",
    "translation": "1 +0.33 +0.109 +0.294 +0.399 +0.035 +0.143 +0.100",
    "srl": "1 +0.57 +0.110 +0.176 +0.376 +0.057 +0.123 +0.121",
    "lexical": "1 +0.46 +0.149 -0.135 +0.106 +0.011 -0.017 +0.167",
}


# ---------------- formatting ----------------
def fm(metric):
    return F4 if metric == "sharpe" else F2


def bn(ks):
    return ", ".join(C.budget_name(k) for k in ks) if ks else "none"


def star(s, f):
    return "n/a" if s is None else (f % s["median"]) + ("*" if SM.significance(s) else "")


def star_mean(s, f):
    return "n/a" if s is None else (f % s["mean"]) + ("*" if SM.significance(s) else "")


def full_cell(s, f):
    return "n/a" if s is None else "%s [%s, %s] %d/%d" % (f % s["median"], f % s["ci"][0], f % s["ci"][1], s["win"], s["lose"])


def sig(stats, sign, budgets=None):
    return [k for k in (budgets or KB) if stats.get(k) is not None and SM.significance(stats[k]) == sign]


def rng(stats, budgets, f="%.4f", key="median"):
    v = [stats[k][key] for k in budgets if stats.get(k) is not None]; return "%s to %s" % (f % min(v), f % max(v))


def pct(v, f="%.0f%%"):
    return "n/a" if v is None else f % v


class Pairs:
    """Paired statistics of one result set, computed on demand."""

    def __init__(self, res):
        self.res = res; self.cache = {}

    def __call__(self, a, b, metric="sharpe"):
        key = (a, b, metric)
        if key not in self.cache:
            self.cache[key] = C.paired(self.res, a, b, metric)
        return self.cache[key]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------- the rows ----------------
def collect(R, det, simultaneous=None):
    """List of (location, quantity, value in the paper, recomputed value).
    R: {(split, gold, selection): load_results or None}; det: {split:
    load_task_details or None} under human-majority labels; simultaneous:
    (rows of simultaneous_test_majority.csv, rows of
    simultaneous_counts_test_majority.csv) or None."""
    out = []; add = lambda loc, what, paper, value: out.append((loc, what, paper, value))
    te, tx, tr, rd = R[("test", "majority", "entropy")], R.get(("test", "expert", "entropy")), R.get(("train", "majority", "entropy")), R.get(("test", "majority", "random"))
    P = Pairs(te); PX = Pairs(tx) if tx else None; PT = Pairs(tr) if tr else None; PR = Pairs(rd) if rd else None
    col = C.COL; jb = KB.index; U = te["U"]
    coarse = "k = " + bn(KC)

    # ---- Appendix C.1
    for name, table, pp in (("Table C.1", TABLE_C1, P), ("Table C.2", TABLE_C2, PX)):
        if pp is None:
            continue
        for (a, b), paper in table.items():
            add(name, "%s minus %s, Sharpe, %s" % (a, b.lower(), coarse), paper, " ".join(star(pp(a, b)[k], F4) for k in KC))
    if PX:
        same = sum(SM.significance(P(v, b)[k]) == SM.significance(PX(v, b)[k]) for v in VERSIONS for b in BASELINES for k in KC if P(v, b)[k] is not None)
        add("App. C.1", "cells of Tables C.1 and C.2 against the four baselines with the same significance under both kinds of labels", "78 of 78",
            "%d of %d" % (same, sum(P(v, b)[k] is not None for v in VERSIONS for b in BASELINES for k in KC)))
        add("App. C.1", "coarse budgets at which the significance of JudgeFolio minus JudgeFolio-1 differs between the two kinds of labels", "25",
            bn([k for k in KC if SM.significance(P(JF, JF1)[k]) != SM.significance(PX(JF, JF1)[k])]))
        for k, (pm, px) in TABLE_C3.items():
            add("Table C.3", "JudgeFolio minus JudgeFolio (no prior), Sharpe, k = %s: median, interval, wins/losses; human-majority | expert labels" % C.budget_name(k),
                pm + " | " + px, full_cell(P(JF, JF0)[k], F4) + " | " + full_cell(PX(JF, JF0)[k], F4))
        add("App. C.1", "budgets with JudgeFolio significantly above one-coin (Sharpe): human-majority | expert labels", "0, 50, 100, 200, full | 0, 50, 100, 200, full",
            bn(sig(P(JF, OC), 1)) + " | " + bn(sig(PX(JF, OC), 1)))
        add("App. C.1", "budgets with JudgeFolio significantly above JudgeFolio (no prior) (Sharpe): human-majority | expert labels", "0, 7, 8 | 0, 7, 8",
            bn(sig(P(JF, JF0), 1)) + " | " + bn(sig(PX(JF, JF0), 1)))
        add("App. C.1", "budgets with JudgeFolio significantly below JudgeFolio-1 (Sharpe): human-majority | expert labels", "1, 25 | 1",
            bn(sig(P(JF, JF1), -1)) + " | " + bn(sig(PX(JF, JF1), -1)))
        add("App. C.1", "budgets with JudgeFolio significantly above JudgeFolio-1 (Sharpe): human-majority | expert labels", "200, full | 200, full",
            bn(sig(P(JF, JF1), 1)) + " | " + bn(sig(PX(JF, JF1), 1)))
    d = C.difference(te, JF0, OC)
    add("App. C.1", "data sources (of all) on which JudgeFolio (no prior) and one-coin have the same Sharpe ratio at k = 1, 2", "22, 13 of 32",
        "%d, %d of %d" % (int((np.abs(d[:, jb(1)]) < 1e-12).sum()), int((np.abs(d[:, jb(2)]) < 1e-12).sum()), te["nu"]))
    for (a, b), paper in TABLE_C4.items():
        add("Table C.4", "%s minus %s, accuracy (pp), %s" % (a, b.lower(), coarse), paper, " ".join(star(P(a, b, "accuracy")[k], F2) for k in KC))
    s = P(BEST, EQ)
    add("App. C.1", "budgets (of 18) with a negative median Sharpe difference of the best single judge against equal weights; the median at k = 10 and the full pool",
        "18; -0.1033, -0.0371", "%d; %s, %s" % (sum(s[k]["median"] < 0 for k in KB if s[k] is not None), F4 % s[10]["median"], F4 % s[FULL]["median"]))
    lv = PD.levels(te); m = [lv[(DS, "sharpe")][k]["mean"] for k in KB]
    add("App. C.1", "mean Sharpe ratio of Dawid-Skene across budgets, min to max; of equal weights", "1.313 to 1.336; 1.314",
        "%.3f to %.3f; %.3f" % (min(m), max(m), lv[(EQ, "sharpe")][0]["mean"]))
    ag = SM.difference_agreement_all_pairs(U["sharpe"], U["accuracy"], [col[x] for x in (EQ, OC, DS, BEST, JF, JF1)])
    add("App. C.1", "Sharpe and accuracy differences over all pairs of 6 methods: cells, Spearman correlation [interval], share with the same sign",
        "8,960; 0.76 [0.71, 0.81]; 81%", "%s; %.2f [%.2f, %.2f]; %.0f%%" % ("{:,}".format(ag["n_cells"]), ag["spearman"], ag["spearman_ci"][0], ag["spearman_ci"][1],
                                                                             100 * ag["same_sign"]))
    add("App. C.1", "median error rate of equal weights (%)", "16.70", "%.2f" % (100 - SM.nanmedian(U["accuracy"][:, jb(0), col[EQ]])))

    # ---- Appendix C.2 (training set)
    if tr:
        TU = tr["U"]["sharpe"]; eqm = lambda k: SM.nanmedian(TU[:, jb(k), col[EQ]]); s = PT(JF, EQ)
        add("App. C.2", "training set: data sources, families", "138, 23", "%d, %d" % (tr["nu"], len(set(tr["families"]))))
        add("App. C.2", "training set: Sharpe of equal weights; of JudgeFolio at k = 0, 50, full pool (median of equal weights plus the median paired difference)",
            "0.987; 1.005, 1.053, 1.086", "%.3f; %s" % (eqm(0), ", ".join("%.3f" % (eqm(k) + s[k]["median"]) for k in (0, 50, FULL))))
        add("App. C.2", "training set: budgets with JudgeFolio significantly above equal weights (Sharpe); range of the medians", "19; 0.0188 to 0.0993",
            "%d; %s" % (len(sig(s, 1)), rng(s, KB)))
        s = PT(JF, OC)
        add("App. C.2", "training set: JudgeFolio minus one-coin (Sharpe): budgets with a positive median; smallest median; budgets that are not significant",
            "19; +0.0062; 9, 15, 20, 25", "%d; %s; %s" % (sum(s[k]["median"] > 0 for k in KB), F4 % min(s[k]["median"] for k in KB), bn(sig(s, 0))))
        s = PT(JF, EQ, "accuracy")
        add("App. C.2", "training set: budgets with JudgeFolio significantly above equal weights (accuracy); range of the medians (pp)", "19; 0.47 to 2.03",
            "%d; %s" % (len(sig(s, 1)), rng(s, KB, "%.2f")))
        s = PT(JF, JF0); small = [k for k in KB if 0 <= k <= 100]
        add("App. C.2", "training set: budgets with JudgeFolio significantly above JudgeFolio (no prior) (Sharpe); range of the medians for k <= 100; medians at k = 200 and the full pool",
            bn(small) + "; 0.0058 to 0.0263; +0.0026, +0.0013", "%s; %s; %s, %s" % (bn(sig(s, 1)), rng(s, small), F4 % s[200]["median"], F4 % s[FULL]["median"]))
        add("App. C.2", "test set: range of the medians of JudgeFolio minus JudgeFolio (no prior) for k from 1 to 50 (Sharpe)", "0.0052 to 0.0219",
            rng(P(JF, JF0), [k for k in KB if 1 <= k <= 50]))
        s = PT(JF, JF0, "accuracy"); upto = [k for k in KB if 0 <= k <= 200]
        add("App. C.2", "training set: budgets with JudgeFolio significantly above JudgeFolio (no prior) (accuracy); range of the medians for k <= 200 (pp)",
            bn(upto) + "; 0.10 to 0.47", "%s; %s" % (bn(sig(s, 1)), rng(s, upto, "%.2f")))
        add("App. C.2, C.9", "training set: budgets with JudgeFolio (no prior) significantly above equal weights (Sharpe)", bn([k for k in KB if k >= 4 or k == FULL]),
            bn(sig(PT(JF0, EQ), 1)))
        add("App. C.2", "training set: budgets with JudgeFolio (no prior) significantly below | above one-coin (Sharpe)", "3, 5, 25, 30 | 200, full",
            bn(sig(PT(JF0, OC), -1)) + " | " + bn(sig(PT(JF0, OC), 1)))
        s = PT(JF, JF1); mid = [k for k in KB if 1 <= k <= 100]
        add("App. C.2", "training set: JudgeFolio minus JudgeFolio-1 (Sharpe): median at k = 0 (* = significant); range for k from 1 to 100; significant budgets among them; "
            "medians at k = 200 and the full pool", "-0.0011*; -0.0012 to +0.0042; none; +0.0108*, +0.0256*",
            "%s; %s; %s; %s, %s" % (star(s[0], F4), rng(s, mid, F4), bn([k for k in mid if SM.significance(s[k])]), star(s[200], F4), star(s[FULL], F4)))

    # ---- Appendix C.3
    g = AT.gap_closure(te); gt = g["tasks"]
    add("App. C.3", "test set: tasks and data sources that enter the gap closure; median gap between the reference and equal weights", "32, 29; 0.157",
        "%d, %d; %.3f" % (gt["n_tasks"], gt["n_sources"], gt["median_gap"]))
    for m, paper in TABLE_C5.items():
        add("Table C.5", "gap closure of %s (%%), %s" % (m, coarse), paper, " ".join("n/a" if g["phi"][m][k] is None else "%.0f" % (100 * g["phi"][m][k]) for k in KC))
    best = {k: max(TABLE_C5, key=lambda m: g["phi"][m][k]) for k in KC}
    add("App. C.3", "coarse budgets at which JudgeFolio-1 | JudgeFolio has the highest gap closure of Table C.5", "0, 1, 2, 5, 10, 25 | 50, 100, 200, full",
        bn([k for k in KC if best[k] == JF1]) + " | " + bn([k for k in KC if best[k] == JF]))
    add("App. C.3", "gap closure at the full pool: JudgeFolio, JudgeFolio-1, one-coin", "100.4%, 79%, 16%",
        "%.1f%%, %.0f%%, %.0f%%" % tuple(100 * g["phi"][m][FULL] for m in (JF, JF1, OC)))
    if tr:
        g = AT.gap_closure(tr); gt = g["tasks"]; ph = g["phi"]
        add("App. C.3", "training set: tasks and data sources that enter the gap closure; median gap", "161, 119; 0.135", "%d, %d; %.3f" % (gt["n_tasks"], gt["n_sources"], gt["median_gap"]))
        add("App. C.3", "training set: largest gap-closure difference between the two versions at the coarse budgets up to 25 (pp); coarse budgets with JudgeFolio higher "
            "among k >= 50", "4; 50, 100, 200, full",
            "%.0f; %s" % (max(abs(100 * (ph[JF][k] - ph[JF1][k])) for k in KC if 0 <= k <= 25), bn([k for k in (50, 100, 200, FULL) if ph[JF][k] > ph[JF1][k]])))
    ks6 = (5, 10, 20, 25, 50); f1 = lambda v: ">100" if v is None else "%.1f" % v
    for split, res in (("test", te), ("training", tr)):
        if res is None:
            continue
        sv = LS.savings(res)
        for v in VERSIONS:
            add("Table C.6", "%s, %s set: items needed to match one-coin with 5, 10, 20, 25, 50 items [interval]" % (v, split), TABLE_C6[(v, split)],
                "; ".join("%s [%s, %s]" % (f1(sv[v][k]["k_needed"]), f1(sv[v][k]["k_needed_ci"][0]), f1(sv[v][k]["k_needed_ci"][1])) for k in ks6))
        sup = {v: [k for k in ks6 if sv[v][k]["k_needed_ci"][1] is not None and sv[v][k]["k_needed_ci"][1] < k] for v in VERSIONS}
        if split == "test":
            add("App. C.3", "test set: one-coin budgets at which the saving is supported by the interval: JudgeFolio-1 | JudgeFolio", "5, 10, 20, 25, 50 | 50",
                bn(sup[JF1]) + " | " + bn(sup[JF]))
            sh = [100 * sv[JF][k]["share_draws_saving"] for k in (5, 10, 20, 25)]
            add("App. C.3", "test set: share of the resamples in which JudgeFolio needs fewer items than one-coin, at 5, 10, 20, 25 items (min to max)", "84% to 92%",
                "%.0f%% to %.0f%%" % (min(sh), max(sh)))
        else:
            add("App. C.3", "training set: one-coin budgets at which the saving is supported: JudgeFolio-1 | JudgeFolio; upper end for JudgeFolio at 20 items",
                "5, 10, 20, 25, 50 | 5, 10, 25, 50; 20.03", "%s | %s; %.2f" % (bn(sup[JF1]), bn(sup[JF]), sv[JF][20]["k_needed_ci"][1]))

    # ---- Appendix C.5 (random selection)
    if rd:
        for (a, b), paper in TABLE_C8_RANDOM.items():
            add("Table C.8", "random selection: %s minus %s, Sharpe, %s" % (a, b.lower(), coarse), paper, " ".join(star(PR(a, b)[k], F4) for k in KC))
        sel = AT.selection_pairs(te, rd)
        for m, paper in TABLE_C8_SELECTION.items():
            add("Table C.8", "entropy-based minus random selection, %s, Sharpe, %s" % (m, coarse), paper, " ".join(star(sel[m]["sharpe"][k], F4) for k in KC))
        add("App. C.5", "budgets with JudgeFolio significantly above one-coin under random selection (under entropy-based selection); significantly below", "15 of 19 (5); 0",
            "%d of %d (%d); %d" % (len(sig(PR(JF, OC), 1)), len(KB), len(sig(P(JF, OC), 1)), len(sig(PR(JF, OC), -1))))
        add("App. C.5", "budgets with JudgeFolio-1 significantly above one-coin under random selection", "19 of 19", "%d of %d" % (len(sig(PR(JF1, OC), 1)), len(KB)))
        s = PR(JF, JF1)
        add("App. C.5", "random selection, JudgeFolio minus JudgeFolio-1 (Sharpe): significantly negative budgets (median); budgets with a negative median; significantly "
            "positive budgets", "1 (-0.0030); 0, 1, 2, 3; 20, 50, 100, 200, full",
            "%s; %s; %s" % (", ".join("%s (%s)" % (C.budget_name(k), F4 % s[k]["median"]) for k in sig(s, -1)) or "none", bn([k for k in KB if s[k]["median"] < 0]), bn(sig(s, 1))))
        mid = [k for k in KB if 1 <= k <= 50]; s = sel[JF]["sharpe"]
        add("App. C.5", "entropy-based minus random selection (Sharpe): budgets from 1 to 50 that are significantly positive for JudgeFolio; largest median for JudgeFolio, "
            "JudgeFolio-1, one-coin", "15 of 15; 0.0242, 0.0386, 0.0439",
            "%d of %d; %s" % (len(sig(s, 1, mid)), len(mid), ", ".join("%.4f" % max(sel[m]["sharpe"][k]["median"] for k in KB) for m in (JF, JF1, OC))))

    # ---- Appendix C.7: pooled budgets
    ranges = list(AT.RANGES); nine = [(v, b) for v in VERSIONS for b in BASELINES] + [(JF, JF1)]
    pl = AT.pooled(te); sg = lambda q, a, b, r: SM.significance(q[(a, b)]["sharpe"][r])
    add("App. C.7", "pooled Sharpe differences: cells (2 versions, 3 baselines, 3 ranges) significantly above equal weights, the best single judge, Dawid-Skene", "18 of 18",
        "%d of 18" % sum(sg(pl, v, b, r) == 1 for v in VERSIONS for b in (EQ, BEST, DS) for r in ranges))
    add("App. C.7", "pooled, JudgeFolio-1 minus one-coin: significantly positive ranges", "1-10, 1-50, 100-full", ", ".join(r for r in ranges if sg(pl, JF1, OC, r) == 1) or "none")
    for a, b, paper in ((JF, OC, "100-full; 0.0706"), (JF, JF1, "100-full; 0.0142")):
        add("App. C.7", "pooled, %s minus %s: significantly positive ranges; median for k from 100 to the full pool" % (a, b.lower() if b == OC else b), paper,
            "%s; %.4f" % (", ".join(r for r in ranges if sg(pl, a, b, r) == 1) or "none", pl[(a, b)]["sharpe"]["100-full"]["median"]))
    if tx:
        px = AT.pooled(tx)
        add("App. C.7", "pooled: cells (9 comparisons, 3 ranges) with the same significance under expert labels", "27 of 27",
            "%d of 27" % sum(sg(pl, a, b, r) == sg(px, a, b, r) for a, b in nine for r in ranges))
    if tr:
        pt = AT.pooled(tr)
        add("App. C.7", "pooled, training set: cells of the 9 comparisons that are not significantly positive", "JudgeFolio - JudgeFolio-1: 1-10, 1-50",
            "; ".join("%s - %s: %s" % (a, b, ", ".join(r for r in ranges if sg(pt, a, b, r) != 1)) for a, b in nine if any(sg(pt, a, b, r) != 1 for r in ranges)) or "none")

    # ---- Appendix C.7: simultaneous intervals (from the files of simultaneous_intervals.py)
    if simultaneous:
        cells, counts = simultaneous
        cn = {(r["metric"], r["method"], r["minus"]): r for r in counts}
        sign = lambda r, name: 0 if r[name + "_low"] == "" else (1 if float(r[name + "_low"]) > 0 else (-1 if float(r[name + "_high"]) < 0 else 0))
        bud = lambda q, a, b, name, s: [r["budget"] for r in cells if (r["metric"], r["method"], r["minus"]) == (q, a, b) and sign(r, name) == s]
        four = lambda q, v, key: ", ".join(cn[(q, v, b)][key] for b in BASELINES)
        both = lambda q, key: four(q, JF, key) + " | " + four(q, JF1, key)
        tails = [float(cn[("sharpe", v, b)]["tail_comparison"]) for v in VERSIONS for b in BASELINES]
        add("App. C.7", "share cut off at either end by the band over one comparison, eight Sharpe comparisons, min to max", "0.0039 to 0.0083", "%.4f to %.4f" % (min(tails), max(tails)))
        add("App. C.7", "Sharpe, band over one comparison: budgets significantly above equal weights, one-coin, the best single judge, Dawid-Skene; JudgeFolio | JudgeFolio-1",
            "18, 3, 18, 17 | 19, 8, 18, 19", both("sharpe", "band_comparison_above"))
        add("App. C.7", "Sharpe, band over one comparison: budgets that are not significant for JudgeFolio against equal weights | against Dawid-Skene", "0 | 0, 1",
            ", ".join(bud("sharpe", JF, EQ, "band_comparison", 0)) + " | " + ", ".join(bud("sharpe", JF, DS, "band_comparison", 0)))
        add("App. C.7", "Sharpe, band over one comparison: budgets significantly above one-coin (pointwise count); JudgeFolio | JudgeFolio-1",
            "100, 200, full (5) | 0, 15, 20, 25, 30, 100, 200, full (17)",
            " | ".join("%s (%s)" % (", ".join(bud("sharpe", v, OC, "band_comparison", 1)), cn[("sharpe", v, OC)]["pointwise_above"]) for v in VERSIONS))
        add("App. C.7", "Sharpe, one band over all intervals of the eight comparisons: intervals; share cut off; significant budgets, JudgeFolio | JudgeFolio-1",
            "150; 0.0013; 14, 3, 18, 16 | 18, 6, 18, 19", "%d; %.4f; %s" % (sum(int(cn[("sharpe", v, b)]["n_budgets"]) for v in VERSIONS for b in BASELINES),
                                                                           float(cn[("sharpe", JF, EQ)]["tail_all"]), both("sharpe", "band_all_above")))
        add("App. C.7", "JudgeFolio minus JudgeFolio-1, band over one comparison: significantly positive budgets (significantly negative), Sharpe | accuracy",
            "200, full (none) | 200, full (none)",
            " | ".join("%s (%s)" % (", ".join(bud(q, JF, JF1, "band_comparison", 1)) or "none", ", ".join(bud(q, JF, JF1, "band_comparison", -1)) or "none") for q in ("sharpe", "accuracy")))
        add("App. C.7", "JudgeFolio minus JudgeFolio-1, pointwise intervals: significantly negative budgets in Sharpe | in accuracy; significantly positive in accuracy",
            "1, 25 | 6, 7; 100, 200, full", "%s | %s; %s" % (", ".join(bud("sharpe", JF, JF1, "pointwise", -1)), ", ".join(bud("accuracy", JF, JF1, "pointwise", -1)),
                                                             ", ".join(bud("accuracy", JF, JF1, "pointwise", 1))))
        r1, r0 = cn[("sharpe", JF1, JF0)], cn[("sharpe", JF, JF0)]
        add("App. C.7", "Sharpe against JudgeFolio (no prior), band over one comparison: budgets significantly above (pointwise), JudgeFolio-1; budgets significantly below, "
            "JudgeFolio-1; significantly above (pointwise), JudgeFolio", "5 (11); 200, full; 0 (3)",
            "%s (%s); %s; %s (%s)" % (r1["band_comparison_above"], r1["pointwise_above"], ", ".join(bud("sharpe", JF1, JF0, "band_comparison", -1)) or "none",
                                      r0["band_comparison_above"], r0["pointwise_above"]))
        add("App. C.7", "accuracy, band over one comparison: budgets significantly above the four baselines; JudgeFolio | JudgeFolio-1", "8, 3, 17, 8 | 14, 4, 14, 9",
            both("accuracy", "band_comparison_above"))
        add("App. C.7", "accuracy, pointwise intervals: budgets significantly above the four baselines; JudgeFolio | JudgeFolio-1", "11, 4, 18, 10 | 15, 6, 15, 12",
            both("accuracy", "pointwise_above"))
        add("App. C.7", "symmetric band, Sharpe: budgets significantly above the four baselines; JudgeFolio | JudgeFolio-1", "7, 1, 17, 6 | 9, 2, 18, 8", both("sharpe", "symmetric_above"))
        add("App. C.7", "symmetric band, accuracy: budgets significantly above the four baselines; JudgeFolio | JudgeFolio-1", "0, 0, 12, 0 | 0, 1, 9, 0", both("accuracy", "symmetric_above"))
        add("App. C.7", "symmetric band, Sharpe: intervals (of the eight comparisons) whose lower end is below the smallest draw", "60 of 150",
            "%d of %d" % (sum(int(cn[("sharpe", v, b)]["symmetric_low_below_all_draws"]) for v in VERSIONS for b in BASELINES),
                          sum(int(cn[("sharpe", v, b)]["n_budgets"]) for v in VERSIONS for b in BASELINES)))
        if cn[("sharpe", JF, EQ)]["band_comparison_above_other_seeds"]:
            moved = []
            for key, name in (("band_comparison_above", "one comparison"), ("band_all_above", "all intervals")):
                for v in VERSIONS:
                    for b in BASELINES:
                        r = cn[("sharpe", v, b)]; other = r[key + "_other_seeds"].split(); diff = [x for x in other if x != r[key]]
                        if diff:
                            moved.append("%s - %s, band over %s: %s in %d of %d seeds" % (v, b, name, "/".join(sorted(set(diff))), len(diff), len(other)))
            add("App. C.7", "Sharpe counts of the bands over one comparison and over all intervals that change under other bootstrap seeds",
                "JudgeFolio-1 - One-coin, band over one comparison: 9 in 2 of 5 seeds; JudgeFolio - Equal weights, band over all intervals: 15 in 1 of 5 seeds", "; ".join(moved) or "none")
        moved = []
        for q in ("sharpe", "accuracy"):
            for v in VERSIONS:
                for b in BASELINES:
                    r = cn[(q, v, b)]
                    if r["pointwise_above"] != r["pointwise_all_draws_above"]:
                        ch = [x["budget"] for x in cells if (x["metric"], x["method"], x["minus"]) == (q, v, b) and sign(x, "pointwise") != sign(x, "pointwise_all_draws")]
                        moved.append("%s - %s, %s: %s (k = %s)" % (v, b, q, r["pointwise_all_draws_above"], ", ".join(ch)))
        add("App. C.7", "pointwise counts (of 16) that change with all draws in place of the first 2,000",
            "JudgeFolio-1 - One-coin, sharpe: 18 (k = 4); JudgeFolio - Equal weights, accuracy: 10 (k = 8); JudgeFolio - Dawid-Skene, accuracy: 9 (k = 10)", "; ".join(moved) or "none")

    # ---- Appendix C.8 (Figure C.9)
    win = lambda v, b, k: P(v, b)[k]["win"]
    add("App. C.8", "data sources on which JudgeFolio-1, JudgeFolio are above one-coin with 10 | 100 labeled items (Sharpe)", "23, 20 | 25, 26",
        " | ".join("%d, %d" % (win(JF1, OC, k), win(JF, OC, k)) for k in (10, 100)))
    add("App. C.8", "data sources on which JudgeFolio-1, JudgeFolio are above equal weights with 10 | 100 labeled items (Sharpe)", "26, 26 | 30, 29",
        " | ".join("%d, %d" % (win(JF1, EQ, k), win(JF, EQ, k)) for k in (10, 100)))

    # ---- Appendix C.9
    ne = lambda m: [lv[(m, "n_eff")][k]["median"] for k in KB]
    add("App. C.9", "effective number of judges (median over data sources): JudgeFolio-1 across budgets, min to max; JudgeFolio at k = 0 and k = 100", "13.5 to 18.0; 15.9, 6.1",
        "%.1f to %.1f; %.1f, %.1f" % (min(ne(JF1)), max(ne(JF1)), lv[(JF, "n_eff")][0]["median"], lv[(JF, "n_eff")][100]["median"]))
    nu = CONST.calibrated("majority")["nu"]
    add("App. C.9", "weight k / (nu + k) of the labeled-item covariance at k = 50, 200", "8%, 26%", "%.0f%%, %.0f%%" % (100 * 50 / (nu + 50), 100 * 200 / (nu + 200)))
    if det.get("test"):
        tilt = SM.to_units(det["test"]["tilt"], te["ui"], te["nu"])
        add("App. C.9", "largest tilt strength of JudgeFolio-1 over data sources and budgets is at most 4", "yes", "yes" if np.nanmax(tilt) <= 4 + 1e-9 else "no")
    for (metric, k), paper in TABLE_C9.items():
        add("Table C.9", "%s, k = %s: %s" % (metric, C.budget_name(k), "; ".join("%s - %s" % (a, b) for a, b in TABLE_C9_COLUMNS)), paper,
            " ".join(star(P(a, b, metric)[k], fm(metric)) for a, b in TABLE_C9_COLUMNS))
    ge = lambda n: bn([k for k in KB if k >= n or k == FULL])
    add("App. C.9", "budgets with JudgeFolio (no prior) significantly above equal weights (Sharpe)", ge(9), bn(sig(P(JF0, EQ), 1)))
    add("App. C.9", "budgets with JudgeFolio (no prior) significantly below | above one-coin (Sharpe)", "3, 5, 6, 7, 9 | 100, 200, full",
        bn(sig(P(JF0, OC), -1)) + " | " + bn(sig(P(JF0, OC), 1)))
    add("App. C.9", "budgets with JudgeFolio-1 significantly above | below JudgeFolio (no prior) (Sharpe)", "0, 3, 4, 5, 6, 7, 8, 9, 10, 30, 50 | 200, full",
        bn(sig(P(JF1, JF0), 1)) + " | " + bn(sig(P(JF1, JF0), -1)))
    add("App. C.9", "budgets with JudgeFolio significantly above | below JudgeFolio (no prior) (Sharpe)", "0, 7, 8 | none", bn(sig(P(JF, JF0), 1)) + " | " + bn(sig(P(JF, JF0), -1)))
    add("App. C.9", "accuracy: budgets with JudgeFolio (no prior) significantly above one-coin; JudgeFolio-1 significantly below JudgeFolio (no prior); JudgeFolio significantly "
        "different from JudgeFolio (no prior)", ge(50) + "; 200, full; none",
        "%s; %s; %s" % (bn(sig(P(JF0, OC, "accuracy"), 1)), bn(sig(P(JF1, JF0, "accuracy"), -1)), bn([k for k in KB if SM.significance(P(JF, JF0, "accuracy")[k])])))
    add("App. C.9", "budgets with JudgeFolio (no prior) significantly above Dawid-Skene | the best single judge (Sharpe)", ge(10) + " | " + ge(1),
        bn(sig(P(JF0, DS), 1)) + " | " + bn(sig(P(JF0, BEST), 1)))
    if tr:
        add("App. C.9", "training set: budgets with JudgeFolio significantly above JudgeFolio-1 (Sharpe)", "200, full", bn(sig(PT(JF, JF1), 1)))
        add("App. C.9", "training set: budgets with JudgeFolio-1 significantly above | below JudgeFolio (no prior) (Sharpe)", bn([k for k in KB if 0 <= k <= 100]) + " | full",
            bn(sig(PT(JF1, JF0), 1)) + " | " + bn(sig(PT(JF1, JF0), -1)))

    # ---- Appendix C.10 (means over data sources)
    M = AT.mean_pairs(te); MS = lambda a, b: M[(a, b)]["sharpe"]; MA = lambda a, b: M[(a, b)]["accuracy"]
    have = lambda s: [k for k in KB if s[k] is not None]; npos = lambda s: sum(s[k]["mean"] > 0 for k in have(s))
    for (metric, base, v), paper in TABLE_C10.items():
        add("Table C.10", "mean of %s minus %s, %s, k = %s" % (v, base.lower(), metric, bn(C.TABLE_BUDGETS)), paper,
            " ".join(star_mean(M[(v, base)][metric][k], fm(metric)) for k in C.TABLE_BUDGETS))
    s = MS(JF, EQ)[0]
    add("App. C.10", "mean Sharpe difference against equal weights: positive budgets, significant budgets; JudgeFolio | JudgeFolio-1; JudgeFolio at k = 0 [interval]",
        "19, 18 | 19, 19; +0.0210 [-0.0018, +0.0416]", "%s; %s [%s, %s]" % (" | ".join("%d, %d" % (npos(MS(v, EQ)), len(sig(MS(v, EQ), 1))) for v in VERSIONS),
                                                                            F4 % s["mean"], F4 % s["ci"][0], F4 % s["ci"][1]))
    s = MS(JF, OC)
    add("App. C.10", "mean Sharpe difference of JudgeFolio against one-coin: positive budgets; means at k = 5, 6; significant budgets (with medians)",
        "17; -0.0014, -0.0007; 50, 100, 200, full (5)", "%d; %s, %s; %s (%d)" % (npos(s), F4 % s[5]["mean"], F4 % s[6]["mean"], bn(sig(s, 1)), len(sig(P(JF, OC), 1))))
    s = MS(JF1, OC)
    add("App. C.10", "mean Sharpe difference of JudgeFolio-1 against one-coin: positive budgets; significant budgets (with medians)", "19; 6 (17)",
        "%d; %d (%d)" % (npos(s), len(sig(s, 1)), len(sig(P(JF1, OC), 1))))
    cellsm = [(v, b, k) for v in VERSIONS for b in (DS, BEST) for k in have(MS(v, b))]
    add("App. C.10", "mean Sharpe differences of both versions against Dawid-Skene and the best single judge: positive cells; cells that are not significant",
        "74 of 74; JudgeFolio - Dawid-Skene, k = 0", "%d of %d; %s" % (sum(MS(v, b)[k]["mean"] > 0 for v, b, k in cellsm), len(cellsm),
                                                                       "; ".join("%s - %s, k = %s" % (v, b, C.budget_name(k)) for v, b, k in cellsm if SM.significance(MS(v, b)[k]) != 1) or "none"))
    add("App. C.10", "JudgeFolio minus one-coin at the full pool (Sharpe): mean, median", "0.1494, 0.1006", "%.4f, %.4f" % (MS(JF, OC)[FULL]["mean"], P(JF, OC)[FULL]["median"]))
    nsig = lambda a, b: "%d, %d" % (len(sig(MA(a, b), 1)), len(sig(P(a, b, "accuracy"), 1)))
    add("App. C.10", "accuracy: significant budgets with means, with medians; against equal weights, JudgeFolio | JudgeFolio-1", "18, 11 | 19, 15", nsig(JF, EQ) + " | " + nsig(JF1, EQ))
    add("App. C.10", "accuracy: significant budgets with means, with medians; against one-coin, JudgeFolio | JudgeFolio-1", "4, 4 | 14, 6", nsig(JF, OC) + " | " + nsig(JF1, OC))
    add("App. C.10", "accuracy: significant budgets with means, with medians; against the best single judge, JudgeFolio | JudgeFolio-1", "5, 18 | 4, 15", nsig(JF, BEST) + " | " + nsig(JF1, BEST))
    big = (50, 100, 200, FULL); s = MA(JF1, BEST); gap = [-s[k]["mean"] for k in big]
    add("App. C.10", "mean accuracy of the best single judge minus JudgeFolio-1 for k >= 50 (pp), min to max; significant budgets among them; budgets among them with the mean "
        "accuracy of JudgeFolio above the best single judge", "0.03 to 0.40; none; 50, 100, 200, full",
        "%.2f to %.2f; %s; %s" % (min(gap), max(gap), bn([k for k in big if SM.significance(s[k])]), bn([k for k in big if MA(JF, BEST)[k]["mean"] > 0])))
    s = MS(JF, JF0); a = MA(JF, JF0); neg = [k for k in KB if a[k]["mean"] < 0]; kmin = min(KB, key=lambda k: a[k]["mean"])
    add("App. C.10", "mean Sharpe difference of JudgeFolio against JudgeFolio (no prior): positive budgets; mean at k = 200", "18; -0.0046", "%d; %s" % (npos(s), F4 % s[200]["mean"]))
    add("App. C.10", "mean accuracy difference of JudgeFolio against JudgeFolio (no prior): positive budgets; negative budgets; most negative mean (pp)",
        "10; 8, 15, 20, 25, 30, 50, 100, 200, full; -0.42 at k = 50", "%d; %s; %s at k = %s" % (npos(a), bn(neg), F2 % a[kmin]["mean"], C.budget_name(kmin)))
    add("App. C.10", "JudgeFolio against JudgeFolio (no prior): significant budgets with means, Sharpe, accuracy | with medians, Sharpe, accuracy", "0, 0 | 3, 0",
        "%d, %d | %d, %d" % (sum(SM.significance(s[k]) != 0 for k in KB), sum(SM.significance(a[k]) != 0 for k in KB),
                             sum(SM.significance(P(JF, JF0)[k]) != 0 for k in KB), sum(SM.significance(P(JF, JF0, "accuracy")[k]) != 0 for k in KB)))
    sv = AT.mean_savings(te)[JF1]
    add("App. C.10", "labels saved by JudgeFolio-1 with means, at one-coin budgets of 5, 10, 20, 50, 100 items [interval]",
        "30% [-10%, 95%]; 40% [-2%, 80%]; 46% [-22%, 83%]; 53% [4%, 89%]; 86% [53%, 95%]",
        "; ".join("%s [%s, %s]" % (pct(sv[k]["saving_pct"]), pct(sv[k]["saving_pct_ci"][0]), pct(sv[k]["saving_pct_ci"][1])) for k in (5, 10, 20, 50, 100)))

    # ---- Appendix D.1 (prior alignment)
    if "alignment" in te:
        sets = [("test", te)] + ([("train", tr)] if tr and "alignment" in tr else [])
        fit = {name: AT.alignment_fits(res) for name, res in sets}; grp = {name: AT.alignment_groups(res) for name, res in sets}
        add("App. D.1", "median prior alignment over the tasks: " + ", ".join("%s set" % n for n, _ in sets), "0.111, 0.157" if len(sets) == 2 else "0.111",
            ", ".join("%.3f" % np.nanmedian(res["alignment"]) for _, res in sets))
        f = fit["test"]
        add("App. D.1", "test set, across tasks, Sharpe difference to equal weights at k = 0 on the alignment: slope, R2, Spearman correlation; JudgeFolio | JudgeFolio-1",
            "0.204, 0.56, 0.81 | 0.197, 0.66, 0.88", " | ".join("%.3f, %.2f, %.2f" % (f[("task", v, "sharpe")]["slope"], f[("task", v, "sharpe")]["r2"], f[("task", v, "sharpe")]["spearman"])
                                                                for v in VERSIONS))
        add("App. D.1", "test set: intercept of JudgeFolio", "-0.001", F3 % f[("task", JF, "sharpe")]["intercept"])
        add("App. D.1", "test set, across data sources: slope of the Sharpe difference, JudgeFolio, JudgeFolio-1; accuracy difference (pp) per 0.1 of alignment",
            "0.209, 0.204; 0.47, 0.50", "%.3f, %.3f; %.2f, %.2f" % (f[("source", JF, "sharpe")]["slope"], f[("source", JF1, "sharpe")]["slope"],
                                                                     0.1 * f[("source", JF, "accuracy")]["slope"], 0.1 * f[("source", JF1, "accuracy")]["slope"]))
        if "train" in fit:
            f = fit["train"]
            add("App. D.1", "training set, across tasks: slope, R2; JudgeFolio | JudgeFolio-1; intercept of JudgeFolio", "0.186, 0.42 | 0.152, 0.40; +0.005",
                "%s; %s" % (" | ".join("%.3f, %.2f" % (f[("task", v, "sharpe")]["slope"], f[("task", v, "sharpe")]["r2"]) for v in VERSIONS), F3 % f[("task", JF, "sharpe")]["intercept"]))
        for name, res in sets:
            ag_, ic = grp[name]
            add("App. D.1", "%s set: data sources with a negative prior alignment" % name, {"test": "13 of 32", "train": "46 of 138"}[name], "%d of %d" % (int((ic < 0).sum()), res["nu"]))
            for v in VERSIONS:
                for q in ("sharpe", "accuracy"):
                    add("Table D.1", "%s set, %s minus equal weights at k = 0, %s: all data sources; negative alignment; nonnegative alignment (median [interval] better/worse)"
                        % (name, v, q), TABLE_D1[(name, v, q)], "; ".join(full_cell(ag_[(v, q, g_)], fm(q)) for g_ in ("all", "negative", "nonnegative")))

    # ---- Appendix D.2 (families)
    ft = AT.family_table(te); d0 = lambda f, a, b, k: ft[f]["diff"][(a, b)][k]
    if "alignment" in te:
        for f, paper in TABLE_D2.items():
            if f in ft:
                e = ft[f]
                add("Table D.2", "%s: tasks, prior alignment, JudgeFolio minus equal weights at k = 0, 10, 100, minus one-coin at k = 10, 100, JudgeFolio-1 minus equal weights at k = 0"
                    % f, paper, "%d %s %s" % (e["n_tasks"], F2 % e["alignment"], " ".join(F3 % d0(f, a, b, k) for a, b, k in (
                        (JF, EQ, 0), (JF, EQ, 10), (JF, EQ, 100), (JF, OC, 10), (JF, OC, 100), (JF1, EQ, 0)))))
        add("Table D.2", "families of the table that are not among the families of the results, and the reverse", "none", ", ".join(sorted(set(TABLE_D2) ^ set(ft))) or "none")
        neg0 = [f for f in ft if d0(f, JF, EQ, 0) < 0]; neg10 = [f for f in ft if d0(f, JF, EQ, 10) < 0]; neg100 = [f for f in ft if d0(f, JF, EQ, 100) < 0]
        add("App. D.2", "families with JudgeFolio below equal weights at k = 0; those among them with a negative prior alignment",
            "acceptability, irony, paraphrase, plausibility, politeness; irony, plausibility, politeness",
            "%s; %s" % (", ".join(neg0) or "none", ", ".join(f for f in neg0 if ft[f]["alignment"] < 0) or "none"))
        add("App. D.2", "families with JudgeFolio below equal weights with 10 labeled items (of all); of the negative families at k = 0, those positive with 10 items; families "
            "below equal weights with 100 items", "lexical, plausibility, politeness, qa (4 of 21); 3; none",
            "%s (%d of %d); %d; %s" % (", ".join(neg10), len(neg10), len(ft), sum(d0(f, JF, EQ, 10) > 0 for f in neg0), ", ".join(neg100) or "none"))
        st = AT.strata(te); (n1, s1), (n2, s2) = [(k, v) for k, v in st.items()]
        add("App. D.2", "data sources with 1 to 4 | 5 or more same-family training sources: number, median of JudgeFolio minus equal weights at k = 0", "14, -0.0044 | 18, +0.0212",
            "%d, %s | %d, %s" % (s1["n_sources"], F4 % s1["diff"][(JF, EQ)][0], s2["n_sources"], F4 % s2["diff"][(JF, EQ)][0]))
        add("App. D.2", "first stratum, against one-coin at k = 1, 2, 5: JudgeFolio | JudgeFolio-1", "-0.0131, -0.0056, -0.0092 | -0.0063, -0.0055, -0.0012",
            " | ".join(", ".join(F4 % s1["diff"][(v, OC)][k] for k in (1, 2, 5)) for v in VERSIONS))
        negs = lambda s_, b, ks: "; ".join("%s: %s" % (v, bn([k for k in ks if s_["diff"][(v, b)][k] < 0])) for v in VERSIONS)
        add("App. D.2", "coarse budgets with a negative median against one-coin, first stratum | second stratum", "JudgeFolio: 1, 2, 5; JudgeFolio-1: 1, 2, 5 | JudgeFolio: none; "
            "JudgeFolio-1: none", negs(s1, OC, KC) + " | " + negs(s2, OC, KC))
        add("App. D.2", "coarse budgets k >= 1 with a negative median against equal weights, first stratum | second stratum", "JudgeFolio: none; JudgeFolio-1: none | JudgeFolio: none; "
            "JudgeFolio-1: none", negs(s1, EQ, KC[1:]) + " | " + negs(s2, EQ, KC[1:]))
        add("App. D.2", "Spearman correlation across tasks between the Sharpe gain at k = 0 and the number of same-family training sources", "0.13", "%.2f" % AT.family_sources_fit(te)["spearman"])
    lo = AT.leave_one_family_out(te)
    add("App. D.2", "smallest median of JudgeFolio after removing any one family, over the coarse budgets: against equal weights, one-coin", "+0.0086, +0.0004",
        ", ".join(F4 % min(v["min"] for v in lo[(JF, b)].values()) for b in (EQ, OC)))

    # ---- Appendix G.4
    th = "{:,}".format
    for name, key, paper in (("test", "test", ("35; 30,642; 459 to 950; 950", "15; 3, 4; 0; 4")), ("training", "train", ("197; 272,082; 260 to 25,150; 1,450", "81; 6; 48"))):
        if not det.get(key):
            continue
        ds = AT.data_scale(det[key])
        add("App. G.4", "%s set: tasks; items; items per task, min to max; median" % name, paper[0],
            "%d; %s; %s to %s; %s" % (ds["n_tasks"], th(ds["n_items"]), th(ds["n_items_min"]), th(ds["n_items_max"]), th(int(round(ds["n_items_median"])))))
        if key == "test":
            add("App. G.4", "test set: binary tasks; numbers of labels of the other tasks; tasks with a varying number of labels; largest number of labels", paper[1],
                "%d; %s; %d; %d" % (ds["n_binary_tasks"], ds["n_labels_of_other_tasks"].replace(" ", ", "), ds["n_tasks_varying_labels"], ds["n_labels_max"]))
            add("App. G.4", "test set: prior level m0, min to max (median); dispersion sigma0; correlation rho_E", "0.155 to 0.681 (0.305); 0.016 to 0.085 (0.033); 0.478 to 0.787 (0.585)",
                "; ".join("%.3f to %.3f (%.3f)" % (ds[q + "_min"], ds[q + "_max"], ds[q + "_median"]) for q in ("prior_level", "prior_dispersion", "prior_correlation")))
            add("App. G.4", "test set: variance ratio eta, min to max; same-family training tasks of a test task, min to max, median", "7.37 to 8.21; 1 to 24, 8",
                "%.2f to %.2f; %d to %d, %d" % (ds["prior_eta_min"], ds["prior_eta_max"], ds["n_family_tasks_min"], ds["n_family_tasks_max"], ds["n_family_tasks_median"]))
        else:
            add("App. G.4", "training set: binary tasks; tasks with a varying number of labels; largest number of labels", paper[1],
                "%d; %d; %d" % (ds["n_binary_tasks"], ds["n_tasks_varying_labels"], ds["n_labels_max"]))
        add("App. G.4", "%s set: tasks that contain item clusters with more than one item" % name, {"test": "24", "train": "99"}[key], "%d" % ds["n_tasks_with_clusters"])
        add("App. G.4", "%s set: missing votes, share of all cells; median over tasks; maximum over tasks; highest rate of one judge within a task; items on which all judges are missing"
            % name, {"test": "0.14%; 0.05%; 2.3%; 34%; 0", "train": "0.15%; 0.06%; 5.2%; 33%; 0"}[key],
            "%.2f%%; %.2f%%; %.1f%%; %.0f%%; %d" % (100 * ds["missing_rate_pooled"], 100 * ds["missing_rate_task_median"], 100 * ds["missing_rate_task_max"],
                                                    100 * ds["missing_rate_max_judge"], ds["n_items_all_missing"]))
    cs = AT.clustering_sensitivity(te)
    add("App. G.4", "bootstrap clusters of the test set; under the alternative clusters" + ("; clusters of the training set" if tr else ""), "22; 20; 25" if tr else "22; 20",
        "%d; %d" % (cs["n_clusters"], cs["n_clusters_alternative"]) + ("; %d" % len(set(tr["groups"].tolist())) if tr else ""))
    add("App. G.4", "comparisons (of 20: 10 comparisons, 2 metrics) whose number of significant budgets changes under the alternative clusters: count instead of count",
        "JudgeFolio - Dawid-Skene, accuracy: 9 instead of 10; JudgeFolio-1 - Equal weights, accuracy: 16 instead of 15; JudgeFolio-1 - One-coin, sharpe: 16 instead of 17; "
        "JudgeFolio - JudgeFolio (no prior), sharpe: 2 instead of 3",
        "; ".join("%s - %s, %s: %d instead of %d" % (r["method"], r["minus"], r["metric"], r["significant_alternative"], r["significant"]) for r in cs["rows"]
                  if r["significant_alternative"] != r["significant"]) or "none")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()

    def get(split, gold, selection):
        try:
            return C.load_results(a.results, split, gold, selection, need_extras=selection == "entropy")
        except C.MissingResults:
            print("(no results for the %s set, %s labels, %s selection: those rows are skipped)" % (split, gold, selection)); return None
    R = {("test", "majority", "entropy"): C.load_results(a.results, "test", "majority", "entropy")}
    for key in (("test", "expert", "entropy"), ("train", "majority", "entropy"), ("test", "majority", "random")):
        R[key] = get(*key)
    det = {"test": C.load_task_details(a.results, "test", "majority"), "train": C.load_task_details(a.results, "train", "majority") if R[("train", "majority", "entropy")] else None}
    d = C.tables_dir(a.results); f1, f2 = (os.path.join(d, n % "test_majority") for n in ("simultaneous_%s.csv", "simultaneous_counts_%s.csv"))
    sim = (read_csv(f1), read_csv(f2)) if os.path.exists(f1) and os.path.exists(f2) else None
    if sim is None:
        print("(no files of simultaneous_intervals.py for the test set under human-majority labels: the rows on the simultaneous intervals are skipped)")
    rows = collect(R, det, sim)
    fp = os.path.join(d, "appendix_numbers.csv")
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["location", "quantity", "paper", "recomputed", "same"])
        for loc, what, paper, value in rows:
            w.writerow([loc, what, paper, value, int(paper == value)])
    for loc, what, paper, value in rows:
        print("%s | %s\n    paper: %s\n    here:  %s%s" % (loc, what, paper, value, "" if paper == value else "    <- differs"))
    same = sum(p == v for _, _, p, v in rows)
    print("\n%d of %d rows show the value of the paper" % (same, len(rows)))
    print("written", fp)


if __name__ == "__main__":
    main()
