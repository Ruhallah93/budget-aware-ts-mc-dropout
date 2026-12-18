"""Adaptive stopping (confidence-interval rule of Inoue, 2017) against a fixed number of MC-dropout passes.

Rule: after n passes, stop if the t-confidence interval of the top class's mean probability lies above that of the runner-up.
    python mcd_adaptive.py runs/digits_p0.3_s0.npz summaries
Writes <name>_adaptive.csv with test NLL / accuracy / ECE and the mean number of passes used.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import t as student
from mcd_analyze import softmax, ece, EPS
from mcd_budget import fit_T

CHECK = [2, 3, 5, 10, 20, 50, 100]; LEVELS = [0.5, 0.8, 0.95, 0.99]; FIXED = [1, 2, 3, 5, 10, 20, 50, 100]


def run(path, out, reps=10, seed=0):
    d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(seed)
    Zt, yt = d["test_logits"], d["y_test"]; X, N, K = Zt.shape; ar = np.arange(X)
    T_pool = fit_T([d["val_logits"].astype(np.float64)], d["y_val"]); rows = []
    met = lambda pm: [-np.log(pm[ar, yt] + EPS).mean(), (pm.argmax(1) == yt).mean(), ece(pm, yt)]
    for tag, T in [("T=1", 1.0), ("T_pool", T_pool)]:
        for n in FIXED:
            m = np.mean([met(softmax(Zt[:, rng.choice(N, n, replace=False)].astype(np.float64), T).mean(1)) for _ in range(reps)], 0)
            rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], temp=tag, rule="fixed", level=np.nan, mean_n=n, nll=m[0], acc=m[1], ece=m[2]))
        for lev in LEVELS:
            acc = []
            for _ in range(reps):
                perm = rng.permutation(N)[:CHECK[-1]]; P = softmax(Zt[:, perm].astype(np.float64), T)
                done = np.zeros(X, bool); pm_fin = np.zeros((X, K)); used = np.zeros(X)
                for n in CHECK:
                    Pn = P[:, :n]; pm = Pn.mean(1); se = Pn.std(1, ddof=1) / np.sqrt(n); q = student.ppf(0.5 + lev / 2, n - 1)
                    order = np.argsort(-pm, 1); top, second = order[:, 0], order[:, 1]
                    sep = pm[ar, top] - q * se[ar, top] > pm[ar, second] + q * se[ar, second]
                    stop = ~done & (sep | (n == CHECK[-1])); pm_fin[stop] = pm[stop]; used[stop] = n; done |= stop
                acc.append(met(pm_fin) + [used.mean()])
            m = np.mean(acc, 0)
            rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], temp=tag, rule="adaptive", level=lev, mean_n=m[3], nll=m[0], acc=m[1], ece=m[2]))
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/{name}_adaptive.csv", index=False); return df


if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "summaries").round(4).to_string())
