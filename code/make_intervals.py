"""Bootstrap intervals for the headline comparisons and selective prediction, from <name>_perinput.npz files.

    python make_intervals.py perinput [output folder]
Writes headline_intervals.csv and selective_prediction.csv.

Intervals: hierarchical bootstrap (seeds resampled, then test inputs within each seed), 400 resamples using the first
five stored draws of passes, percentile 95 %; the reported difference uses the same five draws.
Statistics: difference in NLL, ECE (15 equal-width bins) and error-detection AUROC by entropy between two variants,
each averaged over the stored random draws of passes and over seeds.
Selective prediction: area under the risk-coverage curve (AURC, mean error among the most certain inputs, averaged over
all coverages), with entropy as the uncertainty score; lower is better.
"""
import glob, os, sys
import numpy as np, pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "perinput"; out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
B = 400; RB = 5; rng = np.random.default_rng(0)
PAIRS = [("pre_n", "pre_pool", "budget-aware vs pooled, each pass"), ("post_n", "post_pool", "budget-aware vs pooled, average"),
         ("post_n", "pre_n", "average vs each pass, budget-aware"), ("pre_n", "T=1", "each pass budget-aware vs uncalibrated"), ("post_n", "T=1", "average budget-aware vs uncalibrated")]


def ece(conf, wrong, bins=15):
    b = np.minimum((conf * bins).astype(int), bins - 1); n = np.bincount(b, minlength=bins); c = np.bincount(b, conf, bins); a = np.bincount(b, 1 - wrong, bins)
    return np.abs(c - a).sum() / len(conf)


def auroc(score, pos):
    pos = pos.astype(bool); n1 = pos.sum(); n0 = len(pos) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = pd.Series(score).rank().values; return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def aurc(score, wrong):
    o = np.argsort(score, kind="stable"); w = wrong[o]; return float((np.cumsum(w) / np.arange(1, len(w) + 1)).mean())


def stats(D, v, j, idx, R=None):
    """NLL, ECE, AUROC, AURC of variant v at budget index j on the inputs idx, averaged over draws."""
    R = R or D["nll"].shape[2]
    return np.array([D["nll"][v, j][:R][:, idx].mean(), np.mean([ece(D["conf"][v, j, r, idx], D["wrong"][v, j, r, idx]) for r in range(R)]),
                     np.nanmean([auroc(D["ent"][v, j, r, idx], D["wrong"][v, j, r, idx]) for r in range(R)]), np.mean([aurc(D["ent"][v, j, r, idx], D["wrong"][v, j, r, idx]) for r in range(R)])])


files = sorted(glob.glob(os.path.join(src, "*_perinput.npz"))); groups = {}
for f in files: groups.setdefault(os.path.basename(f).rsplit("_s", 1)[0], []).append(f)
rows, sel = [], []
for reg, fs in groups.items():
    Ds = [dict(np.load(f)) for f in fs]; ns = list(Ds[0]["ns"]); V = list(Ds[0]["variants"]); S = len(Ds)
    for j, n in enumerate(ns):
        full = np.array([[stats(D, v, j, np.arange(D["nll"].shape[3])) for v in range(len(V))] for D in Ds])       # (seeds, variants, 4)
        for v, name in enumerate(V): sel.append(dict(regime=reg, n=int(n), variant=name, seeds=S, nll=full[:, v, 0].mean(), ece=full[:, v, 1].mean(), auroc=np.nanmean(full[:, v, 2]), aurc=full[:, v, 3].mean(), acc=1 - np.mean([D["wrong"][v, j].mean() for D in Ds])))
        full5 = np.array([[stats(D, v, j, np.arange(D["nll"].shape[3]), RB) for v in range(len(V))] for D in Ds])   # same draws as the bootstrap
        boot = np.zeros((B, len(V), 4))
        for b in range(B):
            acc = []
            for s in rng.integers(0, S, S):
                D = Ds[s]; idx = rng.integers(0, D["nll"].shape[3], D["nll"].shape[3]); acc.append([stats(D, v, j, idx, RB) for v in range(len(V))])
            boot[b] = np.nanmean(acc, 0)
        for a, c, label in PAIRS:
            ia, ic = V.index(a), V.index(c); d = full5[:, ia].mean(0) - full5[:, ic].mean(0); db = boot[:, ia] - boot[:, ic]
            for k, met in enumerate(["nll", "ece", "auroc", "aurc"]):
                lo, hi = np.nanpercentile(db[:, k], [2.5, 97.5]); rows.append(dict(regime=reg, n=int(n), comparison=label, metric=met, seeds=S, difference=d[k], lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    print(reg, "done", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(out, "headline_intervals.csv"), index=False); pd.DataFrame(sel).to_csv(os.path.join(out, "selective_prediction.csv"), index=False)
