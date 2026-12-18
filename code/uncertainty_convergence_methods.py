"""Convergence of the MC-dropout predictive entropy with the number of passes under seven calibration methods.

    python uncertainty_convergence_methods.py runs/mnist1d_p0.3_s0.npz summaries_convergence
Writes <name>_convergence_methods.csv.

Each calibrator (netcal, see mcd_calibrators.py) is fitted once on the average of all stored validation passes and
applied to the n-pass test average. The stored test passes are split in two halves: the first half gives the reference
("all-pass") prediction, and budgets n are drawn from the second half, so that a large budget never overlaps its own
reference. For each budget the same random draws are used for all methods (one draw when n is the whole second half).
Per method we compare the n-pass entropy of every test input with the same method's entropy from the reference half:
    H_corr      Pearson correlation across inputs
    H_rel_err   mean absolute difference per input / mean all-pass entropy
    MU_rel_dev  |mean n-pass entropy - mean all-pass entropy| / mean all-pass entropy  (stability of the mean uncertainty)
    distinct    fraction of inputs with a distinct entropy value
"""
import os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from mcd_analyze import softmax, entropy
from mcd_calibrators import methods, apply

warnings.filterwarnings("ignore")
NS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]


def run(path, out, reps=8, seed=0):
    d = np.load(path); name = os.path.basename(path)[:-4]
    Pv = softmax(d["val_logits"].astype(np.float64)).mean(1); yv = d["y_val"]
    Z = d["test_logits"].astype(np.float32); Z -= Z.max(-1, keepdims=True); P = np.exp(Z); P /= P.sum(-1, keepdims=True); del Z
    N = P.shape[1]; h = N // 2; rng = np.random.default_rng(seed); ns = [n for n in NS if n <= N - h]
    draws = {n: [P[:, h + rng.choice(N - h, n, replace=False)].mean(1).astype(np.float64) for _ in range(reps if n < N - h else 1)] for n in ns}     # same draws for every method
    Pall = P[:, :h].mean(1).astype(np.float64); rows = []                    # reference: the first half of the stored passes
    cal = {"none": None}
    for m, cls in methods().items():
        t0 = time.time()
        try: c = cls(); c.fit(Pv, yv); cal[m] = c
        except Exception as e: print("  ", m, "fit failed:", type(e).__name__, str(e)[:120], flush=True)
        print("  ", m, "fitted in %.0f s" % (time.time() - t0), flush=True)
    for m, c in cal.items():
        f = (lambda p: p) if c is None else (lambda p: apply(c, p))
        Href = entropy(f(Pall))
        for n in ns:
            acc = []
            for Pn in draws[n]:
                H = entropy(f(Pn)); r = np.corrcoef(H, Href)[0, 1] if H.std() > 0 else np.nan
                acc.append([r, np.abs(H - Href).mean() / Href.mean(), abs(H.mean() - Href.mean()) / Href.mean(), H.mean(), len(np.unique(np.round(H, 6))) / len(H)])
            a = np.nanmean(acc, 0)
            rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], method=m, n=n, H_corr=a[0], H_rel_err=a[1], MU_rel_dev=a[2], H_mean=a[3], H_ref=Href.mean(), distinct=a[4], ref_passes=h))
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/{name}_convergence_methods.csv", index=False); return df


if __name__ == "__main__":
    df = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "summaries_convergence")
    print(df.pivot_table(index="method", columns="n", values="H_corr").round(3).to_string())
