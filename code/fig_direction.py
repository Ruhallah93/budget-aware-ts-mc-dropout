"""Controlled test of the placement rule: which placement of the temperature is better, against the direction of the fit.

    python fig_direction.py [folder with direction_wide.csv, placement5_wide.csv, placement_cifar_wide.csv, resnet2_placement_wide.csv]
Reads also direction_intervals.csv (bootstrap over test inputs, from mcd_intervals.py output) when present.
Writes fig_direction.png and direction_points.csv.

One point per network and budget. x: budget-aware temperature fitted on each pass at that budget (T < 1 sharpens,
T > 1 softens). y: relative NLL advantage of scaling the average over scaling each pass,
(NLL each pass - NLL average) / min of the two, both budget-aware. The rule predicts y > 0 left of T = 1, y < 0 right.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

here = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))


def wide(df):
    df = df.copy(); df["gain"] = (df["nll|pre_n"] - df["nll|post_n"]) / df[["nll|pre_n", "nll|post_n"]].min(axis=1); df["T"] = df["T|pre_n"]; return df


D = wide(pd.read_csv(os.path.join(here, "direction_wide.csv"))); D["group"] = np.where(D.arch == "MLP", "MNIST-1D MLP", "MNIST-1D CNN")
C = wide(pd.read_csv(os.path.join(here, "placement5_wide.csv"))); C["group"] = C.regime.map({"digits_p0.3": "Digits MLP", "mnist1d-mlp_p0.2": "MNIST-1D MLP", "mnist1d_p0.3": "MNIST-1D CNN"}); C["ls"] = 0.0
F = wide(pd.read_csv(os.path.join(here, "placement_cifar_wide.csv"))); F = F[~F.regime.str.contains("-ho")].copy(); F["group"] = "CIFAR VGG / ResNet-18"; F["ls"] = 0.0
r2 = os.path.join(here, "resnet2_placement_wide.csv")   # overnight CIFAR-100 ResNet-18 runs, label smoothing 0 and 0.1
if os.path.exists(r2): G2 = wide(pd.read_csv(r2)); G2["group"] = "CIFAR VGG / ResNet-18"; F = pd.concat([F, G2], ignore_index=True)
P = pd.concat([D.assign(source="controlled"), C.assign(source="core"), F.assign(source="cifar")], ignore_index=True)[["source", "group", "run", "ls", "n", "T", "gain", "nll|pre_n", "nll|post_n"]]
iv = os.path.join(here, "direction_intervals.csv")
if os.path.exists(iv): P = P.merge(pd.read_csv(iv)[["source", "run", "n", "lo", "hi"]], on=["source", "run", "n"], how="left")
else: P["lo"] = np.nan; P["hi"] = np.nan
P.to_csv(os.path.join(here, "direction_points.csv"), index=False)

COL = {"MNIST-1D MLP": "#2f6db3", "MNIST-1D CNN": "#d9822b", "Digits MLP": "#3a8f5c", "CIFAR VGG / ResNet-18": "#7a7a7a"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, n in zip(axes, [5, 50]):
    q = P[P.n == n]
    ax.fill_between([0.05, 1], 0, 200, color="#f1e3d3", alpha=0.45, lw=0); ax.fill_between([1, 4], -40, 0, color="#dbe6f3", alpha=0.45, lw=0)
    ax.axhline(0, color="#9a9a9a", lw=0.6); ax.axvline(1, color="#9a9a9a", lw=0.6)
    for g, c in COL.items():
        for ls_, fc in [(0.0, c), (0.1, "white")]:
            s = q[(q.group == g) & (q.ls == ls_)]
            e = s.dropna(subset=["lo"]); ax.vlines(e["T"], 100 * e.lo, 100 * e.hi, color=c, lw=0.5, alpha=0.6, zorder=2)
            ax.scatter(s["T"], 100 * s.gain, s=16, marker="s" if g.startswith("CIFAR") else "o", facecolor=fc, edgecolor=c, linewidth=0.8, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(0.06, 3.2); ax.set_yscale("symlog", linthresh=5, linscale=1.0); ax.set_ylim(-30, 170)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([-20, -10, -5, 0, 5, 10, 20, 50, 100])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_title("%d passes" % n); ax.set_xlabel("temperature fitted on each pass")
axes[0].set_ylabel("NLL advantage of scaling\nthe average (%)")
axes[0].text(0.068, 135, "left of 1 (sharpening): scaling the average is better", fontsize=8, color="#8a5a2b", va="top"); axes[0].text(0.068, -24, "right of 1 (softening): scaling each pass is better", fontsize=8, color="#2f5d94", va="bottom")
h = [Line2D([], [], marker="s" if g.startswith("CIFAR") else "o", ls="", mfc=c, mec=c, ms=4.5, label=g) for g, c in COL.items()] + [Line2D([], [], marker="o", ls="", mfc="white", mec="#3a3a3a", ms=4.5, label="label smoothing 0.1")]
fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17), handletextpad=0.2, columnspacing=1.2)
fig.savefig(os.path.join(here, "fig_direction.png"))
for n in [2, 5, 10, 50, 100]:
    q = P[P.n == n]; ok = (q["T"] >= 1) == (q.gain < 0); print("n=%d: rule correct %d of %d; worst miss %.1f%%" % (n, ok.sum(), len(q), 100 * q.gain[~ok].abs().max() if (~ok).any() else 0))
