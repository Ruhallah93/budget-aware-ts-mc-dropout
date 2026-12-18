"""Per-input quantities for bootstrap intervals and selective prediction.

    python mcd_intervals.py runs/mnist1d_p0.3_s0.npz perinput
Writes <name>_perinput.npz with, for every budget n in NS and every variant
    T=1, pre_pool, pre_n, post_pool, post_n      (temperature on each pass / on the average; pooled / budget-aware fit)
and R random draws of n test passes (the same draws for all variants), arrays of shape (variants, budgets, R, inputs):
    nll      negative log-likelihood of the true class
    conf     confidence (largest probability)
    wrong    1 if the prediction is wrong
    ent      predictive entropy
The temperatures are fitted as in mcd_placement.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mcd_analyze import softmax, entropy, EPS
from mcd_placement import fit, post

NS = [1, 2, 5, 10, 50]; VARS = ["T=1", "pre_pool", "pre_n", "post_pool", "post_n"]


def run(path, out, R=10, reps_val=10, seed=0):
    d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(seed)
    Zv, yv, Zt, yt = d["val_logits"].astype(np.float64), d["y_val"], d["test_logits"], d["y_test"]
    Nv, Nt = Zv.shape[1], Zt.shape[1]; X = len(yt); at = np.arange(X); Pv = softmax(Zv)
    T_pre_pool = fit([Zv], yv, "pre"); T_post_pool = fit([Pv.mean(1)], yv, "post"); ns = [n for n in NS if n <= Nv // 2]
    A = {k: np.zeros((len(VARS), len(ns), R, X), np.float32) for k in ["nll", "conf", "wrong", "ent"]}; Ts = np.zeros((len(VARS), len(ns)))
    for j, n in enumerate(ns):
        subs = [rng.choice(Nv, n, replace=False) for _ in range(reps_val)]
        T = {"T=1": ("pre", 1.0), "pre_pool": ("pre", T_pre_pool), "pre_n": ("pre", fit([Zv[:, i] for i in subs], yv, "pre")),
             "post_pool": ("post", T_post_pool), "post_n": ("post", fit([Pv[:, i].mean(1) for i in subs], yv, "post"))}
        for r in range(R):
            Z = Zt[:, rng.choice(Nt, n, replace=False)].astype(np.float64); P1 = softmax(Z).mean(1)
            for v, k in enumerate(VARS):
                mode, t = T[k]; pm = softmax(Z, t).mean(1) if mode == "pre" else post(P1, t); Ts[v, j] = t
                A["nll"][v, j, r] = -np.log(pm[at, yt] + EPS); A["conf"][v, j, r] = pm.max(1); A["wrong"][v, j, r] = pm.argmax(1) != yt; A["ent"][v, j, r] = entropy(pm)
    os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/{name}_perinput.npz", ns=np.array(ns), variants=np.array(VARS), T=Ts, **A)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "perinput"); print("saved", sys.argv[1])
