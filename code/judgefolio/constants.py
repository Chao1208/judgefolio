"""Constants of the method and of the evaluation protocol.

The three calibrated constants b, kappa_0, and nu are fixed on the 197 training
tasks (Section 4.1 and Appendix B.2 of the paper). They are given for the two
gold standards of the data: human-majority labels (the main results of the
paper) and expert labels (Appendix C.1).
"""

N_JUDGES = 30
JUDGES = ["Judge%02d" % (j + 1) for j in range(N_JUDGES)]
GOLD_STANDARDS = ("majority", "expert")

# Prior alignment b, noise-to-signal ratio kappa_0, prior strength nu (Section 4.1).
CALIBRATED = {
    "majority": dict(b=0.1661269062193232, kappa0=68.41322740707284, nu=574.6822402566629),
    "expert": dict(b=0.15174541557796714, kappa0=69.71060238557126, nu=585.2195173846286),
}

# JudgeFolio-1 (Appendix B.3).
N0 = 20.0                          # shrinkage strength n_0 of the labeled-item score, Eq. (B.5)
LAMBDA_RULE = (1.0, 4.0, 0.0, 0.5)  # lambda_psi = lo + (hi - lo) * clip((psi - start) / width, 0, 1)

# Boundary conventions (Appendix B.3).
ACC_CLIP = 1e-3                    # accuracies are clipped to [0.001, 0.999]

# Evaluation protocol (Section 4.1).
N_SPLITS = 20
MIN_EVAL_ITEMS = 50                # a task is evaluated only if every evaluation set has at least 50 items
FULL_POOL = -1                     # code of the budget "all items of the labeling pool"
BUDGETS = list(range(11)) + [15, 20, 25, 30, 50, 100, 200, FULL_POOL]


def calibrated(gold="majority"):
    """The constants (b, kappa_0, nu) for one gold standard, as a dict."""
    return dict(CALIBRATED[gold])
