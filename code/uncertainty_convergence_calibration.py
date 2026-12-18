"""Does calibration change how fast the MC-dropout predictive entropy converges with the number of passes n?

    python uncertainty_convergence_calibration.py <folder with *.npz logit files> [output folder]
Writes uncertainty_convergence_calibration.csv, uncertainty_convergence_passes.csv and fig5_convergence_calibrated.png.

Three versions of each network: uncalibrated (T = 1); one temperature on every pass; one temperature on the average.
Each temperature is fitted once on all stored validation passes (functions of mcd_placement.py). For each budget n the
same 20 random draws of n test passes are used for the three versions, and the n-pass entropy of every test input is
compared with the same version's entropy from all stored passes.
"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
from mcd_placement import fit
from mcd_analyze import softmax

NS = [1, 2, 3, 5, 10, 20, 50, 100, 200]; R = 20
NAMES = {"digits_p0.3": "Digits MLP", "mnist1d-mlp_p0.2": "MNIST-1D MLP", "mnist1d_p0.3": "MNIST-1D CNN"}
V = [("uncalibrated", "#3a3a3a", "o", "uncalibrated (T = 1)"), ("calibrated, each pass", "#2f6db3", "s", "calibrated, temperature on each pass"),
     ("calibrated, average", "#d9822b", "D", "calibrated, temperature on the average")]


def ent(p): return -(p * np.log(p + 1e-12)).sum(-1)
def sm(Z, T):
    Z = Z / T; Z = Z - Z.max(-1, keepdims=True); P = np.exp(Z); return P / P.sum(-1, keepdims=True)
def post(pm, T): return sm(np.log(pm + 1e-12), T)


def need(ns, v, thr, up):
    """Smallest n (log-interpolated) at which v crosses thr."""
    ns = np.asarray(ns, float); v = np.asarray(v); ok = v >= thr if up else v <= thr
    if ok[0]: return 1.0
    for k in range(1, len(ns)):
        if ok[k]:
            fr = (thr - v[k - 1]) / (v[k] - v[k - 1]); return float(np.exp(np.log(ns[k - 1]) + fr * (np.log(ns[k]) - np.log(ns[k - 1]))))
    return np.nan


def compute(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        d = np.load(path); name = os.path.basename(path)[:-4]; Z = d["test_logits"].astype(np.float32); y = d["y_test"]; N = Z.shape[1]
        Zv = d["val_logits"].astype(np.float64); Tpre = fit([Zv], d["y_val"], "pre"); Tpost = fit([softmax(Zv).mean(1)], d["y_val"], "post")
        for var, T, mode in [("uncalibrated", 1.0, "pre"), ("calibrated, each pass", Tpre, "pre"), ("calibrated, average", Tpost, "post")]:
            rng = np.random.default_rng(0); P = sm(Z, T if mode == "pre" else 1.0)
            f = (lambda pm: pm) if mode == "pre" else (lambda pm: post(pm, T))
            Href = ent(f(P.mean(1)))
            for n in [k for k in NS if k <= N // 2]:
                acc = []
                for _ in range(R):
                    H = ent(f(P[:, rng.choice(N, n, replace=False)].mean(1))); acc.append([H.mean(), np.abs(H - Href).mean(), np.corrcoef(H, Href)[0, 1]])
                m = np.mean(acc, 0)
                rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], variant=var, T=T, n=n, H_mean=m[0], H_ref=Href.mean(), H_abs_err=m[1], H_corr=m[2], H_rel_err=m[1] / Href.mean()))
    C = pd.DataFrame(rows)
    Nd = pd.DataFrame([dict(regime=g.regime.iloc[0], run=run, variant=var, n_corr95=need(g.n, g.H_corr, 0.95, True), n_relerr10=need(g.n, g.H_rel_err, 0.10, False))
                       for (run, var), g in C.sort_values("n").groupby(["run", "variant"])])
    return C, Nd


def draw(C, out):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    regs = [r for r in NAMES if r in set(C.regime)] or sorted(C.regime.unique()); Tm = C.groupby(["regime", "variant"]).T.mean(); fmt = FuncFormatter(lambda v, _: "%g" % v)
    fig, axes = plt.subplots(2, len(regs), figsize=(2.4 * len(regs), 4.9), sharex=True, sharey="row", squeeze=False)
    for j, reg in enumerate(regs):
        g = C[C.regime == reg]
        for i, col in enumerate(["H_corr", "H_rel_err"]):
            for var, c, mk, _ in V:
                h = g[g.variant == var]
                for _, s in h.groupby("run"): axes[i, j].plot(s.n, s[col], color=c, lw=0.6, alpha=0.35)
                m = h.groupby("n")[col].mean(); axes[i, j].plot(m.index, m.values, color=c, lw=1.5, marker=mk, ms=3.5)
            axes[i, j].margins(0.05)
        axes[0, j].set_title("%s\nT: %.2f pass, %.2f average" % (NAMES.get(reg, reg), Tm[(reg, "calibrated, each pass")], Tm[(reg, "calibrated, average")]))
        axes[1, j].set_xscale("log"); axes[1, j].xaxis.set_major_locator(FixedLocator([1, 10, 100])); axes[1, j].xaxis.set_major_formatter(fmt); axes[1, j].set_xlabel("number of passes n")
    axes[1, 0].set_yscale("log"); axes[1, 0].yaxis.set_major_formatter(fmt); axes[1, 0].yaxis.set_minor_formatter(NullFormatter()); axes[0, 0].set_ylim(0.0, 1.03)
    axes[0, 0].set_ylabel("correlation with\nall-pass entropy"); axes[1, 0].set_ylabel("relative error of\nn-pass entropy")
    fig.align_ylabels(axes[:, 0]); fig.tight_layout(rect=(0.03, 0.07, 1, 1), h_pad=1.4, w_pad=0.8)
    for i, l in enumerate("ab"): axes[i, 0].text(-0.44, 1.04, l, transform=axes[i, 0].transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, ms=3.5, lw=1.5, label=lab) for _, c, mk, lab in V], loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=3)
    fig.savefig(os.path.join(out, "fig5_convergence_calibrated.png")); plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    C, Nd = compute(sys.argv[1]); C.to_csv(os.path.join(out, "uncertainty_convergence_calibration.csv"), index=False)
    Nd.to_csv(os.path.join(out, "uncertainty_convergence_passes.csv"), index=False); draw(C, out)
    print(Nd.groupby(["regime", "variant"])[["n_corr95", "n_relerr10"]].mean().round(1).to_string())
