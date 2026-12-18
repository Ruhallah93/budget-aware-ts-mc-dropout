"""Budget-aware temperature scaling for MC dropout.

For a pass budget n, compare four temperatures on the test set:
    T = 1        uncalibrated
    T_det        fitted on the deterministic (dropout-off) network            (Guo et al. 2017)
    T_pool       fitted on the MC average of all validation passes            (pool-then-calibrate)
    T_n          fitted on validation MC averages of exactly n passes         (budget-aware, by subsampling)
    T_pred       argmin_T [ NLL_inf(T) + J(T)/n ] from validation moments     (budget-aware, closed form; expansion of
                 Lobacheva et al. 2020, Prop. 1:  NLL_n = NLL_inf + sigma^2/(2 n mu^2) + O(n^-2))

    python mcd_budget.py runs/digits_p0.3_s0.npz  summaries
Writes <name>_budget.csv (one row per budget and temperature) into the output folder.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from mcd_analyze import softmax, entropy, ece, auroc, EPS

NG = [1, 2, 3, 5, 10, 20, 50, 100]
TGRID = np.geomspace(0.05, 8.0, 80)


def fit_T(Z_list, y):
    """Temperature minimising the mean NLL of the MC-averaged prediction over a list of (X, n, K) logit arrays."""
    a = np.arange(len(y))
    def nll(lt):
        T = np.exp(lt); return np.mean([-np.log(softmax(Z, T).mean(1)[a, y] + EPS).mean() for Z in Z_list])
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 3), method="bounded").x))


def expansion_terms(Z, y, T):
    """NLL_inf(T) (bias-corrected) and Jensen coefficient J(T) = mean sigma^2/(2 mu^2) of the true-class probability."""
    p = softmax(Z, T)[np.arange(len(y)), :, y]; N = p.shape[1]
    mu = np.maximum(p.mean(1), EPS); var = p.var(1, ddof=1); J = np.mean(var / (2 * mu ** 2))
    return float(-np.log(mu).mean() - J / N), float(J)


def run(path, out, reps_val=10, reps_test=30, seed=0):
    d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(seed)
    Zv, yv, Zt, yt = d["val_logits"].astype(np.float64), d["y_val"], d["test_logits"], d["y_test"]
    Nv, Nt = Zv.shape[1], Zt.shape[1]; at = np.arange(len(yt))
    Zo = d["ood_logits"] if "ood_logits" in d.files else None          # out-of-distribution inputs (held-out classes)
    T_pool = fit_T([Zv], yv); T_det = fit_T([d["val_det"].astype(np.float64)[:, None, :]], yv)
    terms = np.array([expansion_terms(Zv, yv, T) for T in TGRID])            # (grid, 2): NLL_inf, J
    rows = []
    for n in [m for m in NG if m <= Nv // 2]:
        T_n = fit_T([Zv[:, rng.choice(Nv, n, replace=False)] for _ in range(reps_val)], yv)
        T_pred = float(TGRID[np.argmin(terms[:, 0] + terms[:, 1] / n)])
        for tag, T in [("T=1", 1.0), ("T_det", T_det), ("T_pool", T_pool), ("T_n", T_n), ("T_pred", T_pred)]:
            acc = []
            for _ in range(reps_test):
                idx = rng.choice(Nt, n, replace=False)
                P = softmax(Zt[:, idx].astype(np.float64), T); pm = P.mean(1)
                wrong = pm.argmax(1) != yt
                o = [np.nan, np.nan]
                if Zo is not None:                           # AUROC of separating OOD from test inputs by entropy and by mutual information
                    Po = softmax(Zo[:, idx].astype(np.float64), T); pmo = Po.mean(1); lab = np.r_[np.zeros(len(pm), bool), np.ones(len(pmo), bool)]
                    o[0] = auroc(np.r_[entropy(pm), entropy(pmo)], lab)
                    if n > 1: o[1] = auroc(np.r_[entropy(pm) - entropy(P).mean(1), entropy(pmo) - entropy(Po).mean(1)], lab)
                acc.append([-np.log(pm[at, yt] + EPS).mean(), ece(pm, yt), auroc(entropy(pm), wrong), 1 - wrong.mean(),
                            np.mean((pm - np.eye(pm.shape[1])[yt]) ** 2) * pm.shape[1]] + o)
            m = np.mean(acc, 0); inf, J = expansion_terms(Zt.astype(np.float64), yt, T)
            rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], n=n, temp=tag, T=T, nll=m[0], ece=m[1], auroc_H=m[2],
                             acc=m[3], brier=m[4], auroc_ood_H=m[5], auroc_ood_MI=m[6], nll_expansion=inf + J / n, nll_inf=inf, jensen_coef=J))
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/{name}_budget.csv", index=False)
    return df


if __name__ == "__main__":
    df = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "summaries")
    print(df.pivot_table(index="temp", columns="n", values="nll").round(4).to_string())
