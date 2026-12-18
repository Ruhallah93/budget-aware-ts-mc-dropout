"""Where to apply the temperature: to each pass, or to the average.

    pre   p = mean_t softmax(z_t / T)                   (each pass is scaled, then the passes are averaged)
    post  p = normalise( (mean_t softmax(z_t))^(1/T) )  (the passes are averaged, then the average is scaled)
At one pass the two are the same map. Each is fitted in two ways on stored validation passes:
    pool  on the average of all validation passes
    n     on validation averages of exactly n passes (budget-aware, by subsampling)
    pred  closed form, argmin_T [ NLL_inf(T) + J(T)/n ] from validation moments (second-order expansion in 1/n):
          pre:  J = mean  var_y / (2 mu_y^2)  at temperature T                                   (Lobacheva et al. 2020)
          post: J = mean  1/2 [ a var_y/mu_y^2 + a(a-1) sum_c q_c var_c/mu_c^2 - a^2 Var(sum_c q_c p_c/mu_c) ],
                a = 1/T, q = post(mu, T), moments of the T = 1 probabilities; at a = 1 this is the pre formula
All variants are scored on the same random subsets of test passes.

    python mcd_placement.py runs/mnist1d_p0.3_s0.npz summaries_placement
Writes <name>_placement.csv (one row per budget and variant).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from mcd_analyze import softmax, entropy, ece, auroc, EPS

NG = [1, 2, 3, 5, 10, 20, 50, 100]


def post(pm, T):
    """Temperature applied to an averaged probability vector."""
    return softmax(np.log(pm + EPS), T)


def fit(P_list, y, mode):
    """Temperature minimising the mean NLL over a list of validation sets.
    mode 'pre': each element is a logit array (X, n, K).  mode 'post': each element is an averaged probability array (X, K)."""
    a = np.arange(len(y)); f = (lambda Z, T: softmax(Z, T).mean(1)) if mode == "pre" else post
    def nll(lt): return np.mean([-np.log(f(Z, np.exp(lt))[a, y] + EPS).mean() for Z in P_list])
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 3), method="bounded").x))


TGRID = np.geomspace(0.05, 8.0, 80)


def pre_terms(Z, y, T):
    p = softmax(Z, T)[np.arange(len(y)), :, y]; mu = np.maximum(p.mean(1), EPS); J = np.mean(p.var(1, ddof=1) / (2 * mu ** 2))
    return float(-np.log(mu).mean() - J / p.shape[1]), float(J)


def post_terms(P, y, T):
    """NLL_inf(T) (bias-corrected) and the 1/n coefficient for the temperature applied after averaging. P: (X, N, K) at T = 1."""
    a = 1.0 / T; ix = np.arange(len(y)); mu = np.maximum(P.mean(1), EPS); var = P.var(1, ddof=1); q = post(mu, T)
    lin = np.einsum("xnk,xk->xn", P, q / mu)                                   # sum_c q_c p_c / mu_c for every pass
    J = np.mean(0.5 * (a * var[ix, y] / mu[ix, y] ** 2 + a * (a - 1) * (q * var / mu ** 2).sum(1) - a * a * lin.var(1, ddof=1)))
    return float(-np.log(q[ix, y] + EPS).mean() - J / P.shape[1]), float(J)


def run(path, out, reps_val=10, reps_test=30, seed=0):
    d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(seed)
    Zv, yv, Zt, yt = d["val_logits"].astype(np.float64), d["y_val"], d["test_logits"], d["y_test"]
    Nv, Nt = Zv.shape[1], Zt.shape[1]; at = np.arange(len(yt)); Zo = d["ood_logits"] if "ood_logits" in d.files else None
    Pv = softmax(Zv)                                                  # T = 1 validation probabilities, (X, Nv, K)
    T_pre_pool = fit([Zv], yv, "pre"); T_post_pool = fit([Pv.mean(1)], yv, "post"); rows = []
    tpre = np.array([pre_terms(Zv, yv, t) for t in TGRID]); tpost = np.array([post_terms(Pv, yv, t) for t in TGRID])
    for n in [m for m in NG if m <= Nv // 2]:
        subs = [rng.choice(Nv, n, replace=False) for _ in range(reps_val)]
        T = {"T=1": ("pre", 1.0), "pre_pool": ("pre", T_pre_pool), "pre_n": ("pre", fit([Zv[:, i] for i in subs], yv, "pre")),
             "pre_pred": ("pre", float(TGRID[np.argmin(tpre[:, 0] + tpre[:, 1] / n)])),
             "post_pool": ("post", T_post_pool), "post_n": ("post", fit([Pv[:, i].mean(1) for i in subs], yv, "post")),
             "post_pred": ("post", float(TGRID[np.argmin(tpost[:, 0] + tpost[:, 1] / n)]))}
        acc = {k: [] for k in T}
        for _ in range(reps_test):
            idx = rng.choice(Nt, n, replace=False); Z = Zt[:, idx].astype(np.float64); P1 = softmax(Z).mean(1)
            if Zo is not None: Zoo = Zo[:, idx].astype(np.float64); Po1 = softmax(Zoo).mean(1)
            for k, (mode, t) in T.items():
                pm = softmax(Z, t).mean(1) if mode == "pre" else post(P1, t); wrong = pm.argmax(1) != yt; o = np.nan
                if Zo is not None:
                    pmo = softmax(Zoo, t).mean(1) if mode == "pre" else post(Po1, t)
                    o = auroc(np.r_[entropy(pm), entropy(pmo)], np.r_[np.zeros(len(pm), bool), np.ones(len(pmo), bool)])
                acc[k].append([-np.log(pm[at, yt] + EPS).mean(), ece(pm, yt), auroc(entropy(pm), wrong), 1 - wrong.mean(), o])
        for k, (mode, t) in T.items():
            m = np.mean(acc[k], 0)
            rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], n=n, variant=k, T=t, nll=m[0], ece=m[1], auroc_H=m[2], acc=m[3], auroc_ood_H=m[4]))
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/{name}_placement.csv", index=False); return df


if __name__ == "__main__":
    df = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "summaries_placement")
    print(df.pivot_table(index="variant", columns="n", values="nll").round(4).to_string())
    print(df.pivot_table(index="variant", columns="n", values="T").round(3).to_string())
