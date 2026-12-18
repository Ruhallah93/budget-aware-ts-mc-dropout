"""How the MC-dropout uncertainty estimates change with the number of passes n (temperature 1).

    python uncertainty_vs_passes.py <folder with *.npz logit files> [output folder]
Writes uncertainty_vs_passes.csv and fig4_uncertainty_vs_passes.png.

For each network and each budget n, n of the stored test passes are drawn at random 20 times. Per input we compute the
predictive entropy of the n-pass average and the mutual information (entropy of the average minus the mean entropy of
the passes), and compare them with the values from all stored passes.
"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

NS = [1, 2, 3, 5, 10, 20, 50, 100, 200]; R = 20
NAMES = {"digits_p0.3": "Digits MLP", "mnist1d-mlp_p0.2": "MNIST-1D MLP", "mnist1d_p0.3": "MNIST-1D CNN"}


def ent(p): return -(p * np.log(p + 1e-12)).sum(-1)


def compute(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(0)
        Z = d["test_logits"].astype(np.float32); y = d["y_test"]; Z -= Z.max(-1, keepdims=True); P = np.exp(Z); P /= P.sum(-1, keepdims=True)
        Hp = ent(P); pm = P.mean(1); Href = ent(pm); MIref = Href - Hp.mean(1); wrong = pm.argmax(1) != y      # reference: all stored passes
        for n in [k for k in NS if k <= P.shape[1] // 2]:
            acc = []
            for _ in range(R):
                i = rng.choice(P.shape[1], n, replace=False); H = ent(P[:, i].mean(1)); MI = H - Hp[:, i].mean(1)
                acc.append([H[~wrong].mean(), H[wrong].mean(), MI[~wrong].mean(), MI[wrong].mean(), np.abs(H - Href).mean(), np.abs(MI - MIref).mean()])
            m = np.mean(acc, 0)
            rows.append(dict(run=name, regime=name.rsplit("_s", 1)[0], n=n, passes_stored=P.shape[1], inputs=len(y), wrong=int(wrong.sum()),
                             H_correct=m[0], H_wrong=m[1], MI_correct=m[2], MI_wrong=m[3], H_abs_err=m[4], MI_abs_err=m[5],
                             H_ref_correct=Href[~wrong].mean(), H_ref_wrong=Href[wrong].mean(), MI_ref_correct=MIref[~wrong].mean(), MI_ref_wrong=MIref[wrong].mean()))
    return pd.DataFrame(rows)


def draw(U, out):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    regs = [r for r in NAMES if r in set(U.regime)] or sorted(U.regime.unique())
    C_OK, C_WR, C_H, C_MI = "#2f6db3", "#d9822b", "#3a3a3a", "#7b4ea3"; fmt = FuncFormatter(lambda v, _: "%g" % v)
    fig, axes = plt.subplots(3, len(regs), figsize=(2.4 * len(regs), 6.3), sharex=True, squeeze=False)
    def series(ax, g, col, color, marker):
        for _, h in g.groupby("run"): ax.plot(h.n, h[col], color=color, lw=0.6, alpha=0.35)
        m = g.groupby("n")[col].mean(); ax.plot(m.index, m.values, color=color, lw=1.5, marker=marker, ms=3.5)
    for j, reg in enumerate(regs):
        g = U[U.regime == reg]
        for i, q in enumerate(["H", "MI"]):
            ax = axes[i, j]
            for grp, c in [("correct", C_OK), ("wrong", C_WR)]:
                ax.axhline(g[f"{q}_ref_{grp}"].mean(), color=c, lw=0.8, ls=(0, (4, 3)), alpha=0.8); series(ax, g, f"{q}_{grp}", c, "o")
            ax.set_ylim(bottom=0); ax.margins(x=0.05)
        ax = axes[2, j]; series(ax, g, "H_abs_err", C_H, "s"); series(ax, g, "MI_abs_err", C_MI, "D"); ax.set_yscale("log"); ax.margins(0.06)
        ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(NullFormatter())
        axes[0, j].set_title(NAMES.get(reg, reg)); ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([1, 10, 100])); ax.xaxis.set_major_formatter(fmt); ax.set_xlabel("number of passes n")
    axes[0, 0].set_ylabel("predictive entropy (nats)"); axes[1, 0].set_ylabel("mutual information (nats)"); axes[2, 0].set_ylabel("mean abs. error of the\nn-pass value (nats)")
    fig.align_ylabels(axes[:, 0]); fig.tight_layout(rect=(0.02, 0.075, 1, 1), h_pad=1.2, w_pad=1.0)
    for i, l in enumerate("abc"): axes[i, 0].text(-0.42, 1.03, l, transform=axes[i, 0].transAxes, fontweight="bold", fontsize=10, va="bottom")
    h1 = [Line2D([], [], color=C_OK, marker="o", ms=3.5, lw=1.5, label="correctly classified inputs"), Line2D([], [], color=C_WR, marker="o", ms=3.5, lw=1.5, label="misclassified inputs"),
          Line2D([], [], color="#777777", lw=0.8, ls=(0, (4, 3)), label="value with all stored passes")]
    h2 = [Line2D([], [], color=C_H, marker="s", ms=3.5, lw=1.5, label="predictive entropy"), Line2D([], [], color=C_MI, marker="D", ms=3.5, lw=1.5, label="mutual information")]
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.07, 0.035), ncol=3, title="panels a, b", title_fontsize=8, alignment="left")
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.07, -0.012), ncol=2, title="panel c", title_fontsize=8, alignment="left")
    fig.savefig(os.path.join(out, "fig4_uncertainty_vs_passes.png")); plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    U = compute(sys.argv[1]); U.to_csv(os.path.join(out, "uncertainty_vs_passes.csv"), index=False); draw(U, out)
