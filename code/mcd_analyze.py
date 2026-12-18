"""Analyse stored MC-dropout logits: kurtosis, variance and the number of MC passes needed,
before and after temperature scaling.  Works on any file written by mcd_collect.py.

    python mcd_analyze.py runs/digits_p0.3_s0.npz  out_dir
"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, spearmanr

NGRID = [2, 3, 5, 10, 20, 30, 50, 100, 200]
TGRID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
EPS = 1e-12


def softmax(z, T=1.0):
    z = z / T; z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def entropy(p): return -(p * np.log(p + EPS)).sum(-1)          # nats


def fit_temperature(val_logits, y):
    """T minimising the NLL of the MC-averaged prediction on validation data (mean over passes of softmax(z/T))."""
    def nll(logT):
        pm = softmax(val_logits, np.exp(logT)).mean(1)
        return -np.log(pm[np.arange(len(y)), y] + EPS).mean()
    r = minimize_scalar(nll, bounds=(-4.0, 3.0), method="bounded"); return float(np.exp(r.x))


def auroc(score, positive):
    r = rankdata(score); n1 = positive.sum(); n0 = len(positive) - n1
    return float("nan") if n1 == 0 or n0 == 0 else (r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(pm, y, bins=15):
    conf, pred = pm.max(1), pm.argmax(1); acc = pred == y; e = 0.0
    b = np.minimum((conf * bins).astype(int), bins - 1)
    for i in range(bins):
        m = b == i
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def population(P, y):
    """Per-input 'population' quantities from all N passes. P: (X, N, K) probabilities."""
    X, N, K = P.shape
    pm = P.mean(1); c = pm.argmax(1); pc = P[np.arange(X), :, c]            # (X, N) prob. of the predicted class
    mu = pc.mean(1); d = pc - mu[:, None]; var = (d ** 2).mean(1)
    kurt = (d ** 4).mean(1) / np.maximum(var, 1e-30) ** 2
    skew = (d ** 3).mean(1) / np.maximum(var, 1e-30) ** 1.5
    H = entropy(pm); Hs = entropy(P)                                         # (X,), (X, N)
    MI = H - Hs.mean(1)
    g = -(1 + np.log(pm + EPS))                                              # gradient of H at the mean
    VH = np.einsum("xnk,xk->xn", P, g).var(1)                                # delta-method variance of sqrt(n)*H_n
    # delta-method variance for MI_n = H(mean p) - mean H(p_t):  per-pass influence  g.p_t - H(p_t)
    VMI = (np.einsum("xnk,xk->xn", P, g) - Hs).var(1)
    return dict(c=c, mu=mu, var=var, kurt=kurt, skew=skew, H=H, MI=MI, VH=VH, VMI=VMI, pm=pm, Hs=Hs, pc=pc,
                correct=(c == y))


def subsample_study(P, pop, y, R, rng):
    """Draw R random subsets of n passes (without replacement) for each n; per-input MC error and dataset-level quality."""
    X, N, K = P.shape; ar = np.arange(X)
    per = {k: np.zeros((len(NGRID), X)) for k in ["se_p", "se_H", "se_MI", "se_var", "flip"]}
    ds = {k: np.zeros((len(NGRID), R)) for k in ["acc", "nll", "ece", "auroc_H", "auroc_MI", "rho_H", "rho_MI", "rho_var", "r_H", "r_MI"]}
    wrong_ref = ~pop["correct"]
    for r in range(R):
        perm = rng.permutation(N)
        for i, n in enumerate(NGRID):
            idx = perm[:n]; Pn = P[:, idx]; pm = Pn.mean(1)
            pc = pop["pc"][:, idx]; Hn = entropy(pm); MIn = Hn - pop["Hs"][:, idx].mean(1); vn = pc.var(1, ddof=1)
            per["se_p"][i] += (pc.mean(1) - pop["mu"]) ** 2; per["se_H"][i] += (Hn - pop["H"]) ** 2
            per["se_MI"][i] += (MIn - pop["MI"]) ** 2; per["se_var"][i] += (vn - pop["var"] * N / (N - 1)) ** 2
            pred = pm.argmax(1); per["flip"][i] += pred != pop["c"]
            wrong = pred != y
            ds["acc"][i, r] = 1 - wrong.mean(); ds["nll"][i, r] = -np.log(pm[ar, y] + EPS).mean(); ds["ece"][i, r] = ece(pm, y)
            ds["auroc_H"][i, r] = auroc(Hn, wrong); ds["auroc_MI"][i, r] = auroc(MIn, wrong)
            ds["rho_H"][i, r] = spearmanr(Hn, pop["H"])[0]; ds["rho_MI"][i, r] = spearmanr(MIn, pop["MI"])[0]
            ds["rho_var"][i, r] = spearmanr(vn, pop["var"])[0]
            ds["r_H"][i, r] = np.corrcoef(Hn, pop["H"])[0, 1]; ds["r_MI"][i, r] = np.corrcoef(MIn, pop["MI"])[0, 1]
    for k in per: per[k] /= R                                                 # mean squared error / flip rate per input
    return per, {k: v.mean(1) for k, v in ds.items()}


def adaptive(P, pop, tol, rng, R=20, checkpoints=(5, 10, 20, 30, 50, 100, 200)):
    """Sequential rule: stop at the first checkpoint n where the delta-method s.e. of the entropy is <= tol."""
    X, N, K = P.shape; used = np.zeros(X); se2 = np.zeros(X)
    for r in range(R):
        perm = rng.permutation(N); done = np.zeros(X, bool); Hfin = np.zeros(X); nfin = np.zeros(X)
        for n in checkpoints:
            Pn = P[:, perm[:n]]; pm = Pn.mean(1); g = -(1 + np.log(pm + EPS))
            se = np.sqrt(np.einsum("xnk,xk->xn", Pn, g).var(1, ddof=1) / n)
            stop = (~done) & ((se <= tol) | (n == checkpoints[-1]))
            Hfin[stop] = entropy(pm)[stop]; nfin[stop] = n; done |= stop
        used += nfin; se2 += (Hfin - pop["H"]) ** 2
    return used / R, se2 / R


def analyse(path, out, R=100, seed=0):
    d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(seed)
    y, yv = d["y_test"], d["y_val"]; Z = d["test_logits"].astype(np.float64); X, N, K = Z.shape
    T_mc = fit_temperature(d["val_logits"].astype(np.float64), yv)
    T_det = fit_temperature(d["val_det"].astype(np.float64)[:, None, :], yv)
    S = dict(name=name, X=X, N=N, K=K, T_mc=T_mc, T_det=T_det, ngrid=NGRID, tgrid=TGRID,
             acc_det=float((d["test_det"].argmax(1) == y).mean()),
             ece_det=ece(softmax(d["test_det"].astype(np.float64)), y),
             ece_det_TS=ece(softmax(d["test_det"].astype(np.float64), T_det), y))
    per_input = {}
    for tag, T in [("raw", 1.0), ("ts", T_mc), ("tsdet", T_det)]:
        P = softmax(Z, T); pop = population(P, y); per, ds = subsample_study(P, pop, y, R, rng)
        fpc = np.array([(N - n) / (N - 1) for n in NGRID])[:, None]
        S[tag] = dict(T=T, acc=float(pop["correct"].mean()), ece=ece(pop["pm"], y),
                      nll=float(-np.log(pop["pm"][np.arange(X), y] + EPS).mean()),
                      auroc_H=auroc(pop["H"], ~pop["correct"]), auroc_MI=auroc(pop["MI"], ~pop["correct"]),
                      median_kurt=float(np.median(pop["kurt"])), mean_var=float(pop["var"].mean()),
                      median_var=float(np.median(pop["var"])), frac_kurt_gt3=float((pop["kurt"] > 3).mean()),
                      signal_var_H=float(pop["H"].var()), signal_var_MI=float(pop["MI"].var()),
                      mean_VH=float(pop["VH"].mean()), mean_VMI=float(pop["VMI"].mean()),
                      # dataset-level curves vs n
                      curves={k: v.tolist() for k, v in ds.items()},
                      rmse_p=np.sqrt(per["se_p"].mean(1)).tolist(), rmse_H=np.sqrt(per["se_H"].mean(1)).tolist(),
                      rmse_MI=np.sqrt(per["se_MI"].mean(1)).tolist(), flip=per["flip"].mean(1).tolist(),
                      # check of the two sample-complexity laws at n = 20 (index 4), per input:
                      #   MSE(mean)  ~ var/n ;  relMSE(S^2) ~ (kurt-1)/n + 2/(n(n-1))
                      rho_msep_var=float(spearmanr(per["se_p"][4], pop["var"])[0]),
                      rho_msep_kurt=float(spearmanr(per["se_p"][4], pop["kurt"])[0]),
                      rho_relvar_kurt=float(spearmanr(per["se_var"][4] / np.maximum(pop["var"], 1e-300) ** 2, pop["kurt"])[0]),
                      ratio_msep_theory=float(np.median(per["se_p"][4] / np.maximum(pop["var"] / 20 * fpc[4, 0], 1e-300))))
        for tol in (0.02, 0.05):
            used, se2 = adaptive(P, pop, tol, rng)
            S[tag][f"adaptive_tol{tol}"] = dict(mean_n=float(used.mean()), rmse_H=float(np.sqrt(se2.mean())),
                                                 frac_min=float((used <= 5).mean()))
        per_input[tag] = dict(mu=pop["mu"], var=pop["var"], kurt=pop["kurt"], skew=pop["skew"], H=pop["H"], MI=pop["MI"],
                              VH=pop["VH"], VMI=pop["VMI"], correct=pop["correct"], se_p=per["se_p"], se_H=per["se_H"],
                              se_MI=per["se_MI"], se_var=per["se_var"], flip=per["flip"])
    # Draft Thm 2: does temperature scaling lower the per-input kurtosis?  By confidence of the raw prediction.
    a = per_input["raw"]
    bins = {"conf>=0.99": a["mu"] >= 0.99, "0.9<=conf<0.99": (a["mu"] >= 0.9) & (a["mu"] < 0.99), "conf<0.9": a["mu"] < 0.9,
            "all": np.ones(X, bool)}
    for key, tag in [("kurt_change", "ts"), ("kurt_change_det", "tsdet")]:
        b = per_input[tag]; ok = (a["var"] > 0) & (b["var"] > 0)
        S[key] = {k: dict(n=int((m & ok).sum()),
                          frac_decrease=float((b["kurt"][m & ok] < a["kurt"][m & ok]).mean()) if (m & ok).any() else None,
                          median_raw=float(np.median(a["kurt"][m & ok])) if (m & ok).any() else None,
                          median_ts=float(np.median(b["kurt"][m & ok])) if (m & ok).any() else None,
                          median_var_ratio=float(np.median(b["var"][m & ok] / a["var"][m & ok])) if (m & ok).any() else None,
                          median_cv2_ratio=float(np.median((b["var"] / (1 - b["mu"]) ** 2)[m & ok] / (a["var"] / (1 - a["mu"]) ** 2)[m & ok])) if (m & ok).any() else None)
                  for k, m in bins.items()}
    # temperature sweep of the population quantities (no subsampling)
    sw = []
    for T in TGRID + [T_mc]:
        pop = population(softmax(Z, T), y)
        sw.append(dict(T=T, median_kurt=float(np.median(pop["kurt"])), q90_kurt=float(np.quantile(pop["kurt"], .9)),
                       mean_var=float(pop["var"].mean()), mean_VH=float(pop["VH"].mean()), mean_VMI=float(pop["VMI"].mean()),
                       signal_H=float(pop["H"].var()), signal_MI=float(pop["MI"].var()),
                       mean_kurt_minus1=float(np.mean(pop["kurt"] - 1)), ece=ece(pop["pm"], y),
                       auroc_H=auroc(pop["H"], ~pop["correct"])))
    S["sweep"] = sw
    os.makedirs(out, exist_ok=True)
    json.dump(S, open(f"{out}/{name}_summary.json", "w"), indent=1)
    np.savez_compressed(f"{out}/{name}_perinput.npz", **{f"{t}_{k}": v for t in per_input for k, v in per_input[t].items()})
    return S


if __name__ == "__main__":
    S = analyse(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "analysis_out")
    print(json.dumps({k: S[k] for k in ["name", "T_mc", "T_det", "acc_det", "ece_det", "kurt_change", "kurt_change_det"]}, indent=1))
