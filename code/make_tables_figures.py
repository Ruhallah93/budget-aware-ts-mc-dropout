"""Build results_table.csv, passes_needed.csv and fig2_experiments.png from the summaries written by mcd_analyze.py.

    python make_tables_figures.py summaries
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIMES = {"digits_p0.3": "Digits, MLP (p=0.3)", "mnist1d-mlp_p0.2": "MNIST-1D, MLP (p=0.2)", "mnist1d_p0.3": "MNIST-1D, CNN (p=0.3)"}
VARIANTS = {"raw": "T = 1", "ts": "T fitted on MC mean", "tsdet": "T fitted on deterministic net"}
COL = {"raw": "#3a3a3a", "ts": "#1f6fb4", "tsdet": "#d9822b"}


def first_n(ngrid, curve, ok):
    """Smallest n (log-interpolated on the grid) at which ok(curve) holds from there on; '<2' / '>200' at the ends."""
    good = np.array([ok(v) for v in curve])
    if good.all(): return 1.9
    if not good[-1]: return 201.0
    i = np.max(np.where(~good)[0])                      # last failing grid point
    lo, hi = np.log(ngrid[i]), np.log(ngrid[i + 1]); a, b = curve[i], curve[i + 1]
    # linear interpolation of the curve in log n, bisection for the crossing
    for _ in range(40):
        mid = (lo + hi) / 2; v = a + (b - a) * (mid - np.log(ngrid[i])) / (np.log(ngrid[i + 1]) - np.log(ngrid[i]))
        if ok(v): hi = mid
        else: lo = mid
    return float(np.exp(hi))


def fmt_n(v):
    v = np.asarray(v, float)
    if (v >= 201).all(): return ">200"
    if (v <= 1.9).all(): return "<2"
    s = lambda x: ">200" if x >= 201 else "<2" if x <= 1.9 else f"{x:.0f}"
    return f"{s(np.mean(v))} ({s(v.min())}-{s(v.max())})"


def ms(v, d=3): v = np.asarray(v, float); return f"{v.mean():.{d}f} +- {v.std():.{d}f}"


def build_tables(sdir):
    S = {os.path.basename(f)[:-13]: json.load(open(f)) for f in sorted(glob.glob(f"{sdir}/*_summary.json"))}
    rows, prow = [], []
    for reg, lab in REGIMES.items():
        runs = [S[k] for k in S if k.rsplit("_s", 1)[0] == reg]
        if not runs: continue
        ng = runs[0]["ngrid"]
        for var, vlab in VARIANTS.items():
            g = lambda key: [r[var][key] for r in runs]
            kc = None if var == "raw" else ("kurt_change" if var == "ts" else "kurt_change_det")
            row = {"regime": lab, "temperature": vlab, "seeds": len(runs), "T": ms(g("T"), 2),
                   "accuracy": ms(g("acc")), "ECE": ms(g("ece")), "NLL": ms(g("nll")), "AUROC_entropy": ms(g("auroc_H")),
                   "median_kurtosis": ms(g("median_kurt"), 1), "mean_variance_x1e3": ms(np.array(g("mean_var")) * 1e3, 2),
                   "noise_to_signal_entropy": ms(np.array(g("mean_VH")) / np.array(g("signal_var_H")), 2),
                   "noise_to_signal_MI": ms(np.array(g("mean_VMI")) / np.array(g("signal_var_MI")), 2)}
            if kc:
                for b, name in [("all", "all"), ("conf>=0.99", "conf>=0.99"), ("conf<0.9", "conf<0.9")]:
                    v = [r[kc][b]["frac_decrease"] for r in runs if r[kc][b]["frac_decrease"] is not None]
                    row[f"frac_kurtosis_decreased_{name}"] = ms(v, 2) if v else ""
                v = [r[kc]["conf>=0.99"]["median_var_ratio"] for r in runs if r[kc]["conf>=0.99"]["median_var_ratio"] is not None]
                row["median_variance_ratio_conf>=0.99"] = f"{np.mean(v):.3g}" if v else ""
                v = [r[kc]["conf>=0.99"]["median_cv2_ratio"] for r in runs if r[kc]["conf>=0.99"]["median_cv2_ratio"] is not None]
                row["median_CV2_ratio_conf>=0.99"] = f"{np.mean(v):.3g}" if v else ""
            rows.append(row)
            c = lambda key: [np.array(r[var]["curves"][key]) for r in runs]
            pr = {"regime": lab, "temperature": vlab,
                  "n_spearman_entropy>=0.95": fmt_n([first_n(ng, x, lambda v: v >= 0.95) for x in c("rho_H")]),
                  "n_pearson_entropy>=0.95": fmt_n([first_n(ng, x, lambda v: v >= 0.95) for x in c("r_H")]),
                  "n_pearson_predicted_Prop6": f"{np.mean(np.array(g('mean_VH')) / np.array(g('signal_var_H'))) * 0.95**2 / (1 - 0.95**2):.0f}",
                  "n_spearman_MI>=0.95": fmt_n([first_n(ng, x, lambda v: v >= 0.95) for x in c("rho_MI")]),
                  "n_spearman_variance>=0.95": fmt_n([first_n(ng, x, lambda v: v >= 0.95) for x in c("rho_var")]),
                  "n_NLL_within_2pct": fmt_n([first_n(ng, x, lambda v, a=r[var]["nll"]: v <= 1.02 * a) for x, r in zip(c("nll"), runs)]),
                  "n_AUROC_within_0.005": fmt_n([first_n(ng, x, lambda v, a=r[var]["auroc_H"]: v >= a - 0.005) for x, r in zip(c("auroc_H"), runs)]),
                  "n_RMSE_p<=0.02": fmt_n([first_n(ng, np.array(r[var]["rmse_p"]), lambda v: v <= 0.02) for r in runs]),
                  "n_flip_rate<=1pct": fmt_n([first_n(ng, np.array(r[var]["flip"]), lambda v: v <= 0.01) for r in runs]),
                  "spearman(MSE_mean, variance)": ms(g("rho_msep_var"), 2), "spearman(MSE_mean, kurtosis)": ms(g("rho_msep_kurt"), 2),
                  "spearman(relMSE_variance, kurtosis)": ms(g("rho_relvar_kurt"), 2),
                  "adaptive_tol0.05_mean_n": ms([r[var]["adaptive_tol0.05"]["mean_n"] for r in runs], 1),
                  "adaptive_tol0.05_RMSE_H": ms([r[var]["adaptive_tol0.05"]["rmse_H"] for r in runs]),
                  "fixed_n10_RMSE_H": ms([r[var]["rmse_H"][3] for r in runs]), "fixed_n20_RMSE_H": ms([r[var]["rmse_H"][4] for r in runs])}
            prow.append(pr)
    return S, pd.DataFrame(rows), pd.DataFrame(prow)


def figure(S, sdir, reg="mnist1d-mlp_p0.2", seed=0):
    runs = [S[k] for k in S if k.rsplit("_s", 1)[0] == reg]; ng = np.array(runs[0]["ngrid"])
    d = np.load(f"{sdir}/{reg}_s{seed}_perinput.npz"); Tdet = S[f"{reg}_s{seed}"]["T_det"]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.9))
    conf = d["raw_mu"]; hi = conf >= 0.9; ok = (d["raw_var"] > 0) & (d["tsdet_var"] > 0)
    for a, key, lab in [(ax[0, 0], "kurt", "kurtosis of p"), (ax[0, 1], "var", "variance of p")]:
        for m, c, l in [(hi & ok, "#1f6fb4", "confidence $\\geq$ 0.9"), (~hi & ok, "#d9822b", "confidence < 0.9")]:
            a.scatter(d[f"raw_{key}"][m], d[f"tsdet_{key}"][m], s=3, alpha=0.35, color=c, label=l, linewidths=0, rasterized=True)
        lo, up = min(d[f"raw_{key}"][ok].min(), d[f"tsdet_{key}"][ok].min()), max(d[f"raw_{key}"][ok].max(), d[f"tsdet_{key}"][ok].max())
        a.plot([lo, up], [lo, up], color="0.5", lw=0.7, ls="--"); a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel(f"{lab}, T = 1"); a.set_ylabel(f"{lab}, T = {Tdet:.2f}")
    ax[0, 0].set_title("Kurtosis falls for confident\ninputs, not for uncertain ones"); ax[0, 1].set_title("Variance rises for\nconfident inputs")
    ax[0, 1].legend(loc="lower right", markerscale=3, handletextpad=0.2, borderpad=0.1)
    # law check: relative MSE of the sample variance at n = 20 against kurtosis (T = 1)
    a = ax[0, 2]; k = d["raw_kurt"]; rel = d["raw_se_var"][4] / np.maximum(d["raw_var"], 1e-300) ** 2; m = d["raw_var"] > 0
    a.scatter(k[m], rel[m], s=3, alpha=0.3, color="#3a3a3a", linewidths=0, rasterized=True, label="one test input")
    kk = np.geomspace(max(k[m].min(), 1.05), k[m].max(), 100); a.plot(kk, (kk - 1) / 20 + 2 / (20 * 19), color="#c0392b", lw=1.2, label="($\\kappa$ - 1)/n + 2/(n(n - 1))")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("kurtosis of p (T = 1)"); a.set_ylabel("relative MSE of variance, n = 20")
    a.set_title("Variance estimate: error\nproportional to kurtosis"); a.legend(loc="upper left", markerscale=3, handletextpad=0.3, borderpad=0.1)
    for a, key, yl, ti in [(ax[1, 0], "rho_H", "Spearman corr. with 2000 passes", "Entropy ranking"),
                           (ax[1, 1], "nll", "test NLL (nats)", "Predictive likelihood"),
                           (ax[1, 2], "rmse_p", "RMSE of mean probability", "Absolute error of the mean")]:
        for var in VARIANTS:
            y = np.mean([r[var]["curves"][key] if key in r[var]["curves"] else r[var][key] for r in runs], 0)
            a.plot(ng, y, marker="o", ms=2.5, lw=1.1, color=COL[var], label=f"T = {np.mean([r[var]['T'] for r in runs]):.2f} ({VARIANTS[var][2:]})" if var != "raw" else "T = 1 (uncalibrated)")
        a.set_xscale("log"); a.set_xticks([2, 5, 10, 20, 50, 100, 200]); a.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
        a.set_xlabel("MC-dropout passes n"); a.set_ylabel(yl); a.set_title(ti)
    ax[1, 2].set_yscale("log"); ax[1, 2].set_yticks([0.02, 0.05, 0.1]); ax[1, 2].set_yticklabels(["0.02", "0.05", "0.1"]); ax[1, 2].minorticks_off()
    for a in ax.ravel(): a.margins(0.04)
    fig.tight_layout(w_pad=1.0, h_pad=1.2, rect=(0, 0.06, 1, 1))
    fig.legend(*ax[1, 0].get_legend_handles_labels(), loc="lower center", ncol=3, columnspacing=1.5)
    return fig, ax


if __name__ == "__main__":
    sdir = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "summaries")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    S, T1, T2 = build_tables(sdir); T1.to_csv("results_table.csv", index=False); T2.to_csv("passes_needed.csv", index=False)
    fig, ax = figure(S, sdir)
    for a, l in zip(ax.ravel(), "abcdef"): a.text(-0.2, 1.06, l, transform=a.transAxes, fontweight="bold", fontsize=10)
    fig.savefig("fig2_experiments.png"); print(T1.to_string()); print(T2.to_string())
