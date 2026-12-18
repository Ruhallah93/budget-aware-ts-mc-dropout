"""Selective prediction: area under the risk-coverage curve against the number of passes.

    python fig_selective.py [folder] [cifar]
Writes fig_selective.png, or with 'cifar' fig_selective_cifar.png from selective_prediction_cifar.csv. The table is written by make_intervals.py (entropy as the uncertainty score; five seeds;
ten random draws of passes per budget).
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

here = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
CIFAR = len(sys.argv) > 2 and sys.argv[2] == "cifar"
S = pd.read_csv(os.path.join(here, "selective_prediction_cifar.csv" if CIFAR else "selective_prediction.csv"))
NAMES = ({"cifar10_p0.3": "C-10 VGG", "cifar10-resnet18_p0.3": "C-10 ResNet", "cifar100_p0.3": "C-100 VGG", "cifar100-resnet18_p0.3": "C-100 ResNet", "cifar100-resnet18-ls0.1_p0.3": "C-100 ResNet, LS"} if CIFAR
         else {"digits_p0.3": "Digits MLP", "mnist1d-mlp_p0.2": "MNIST-1D MLP", "mnist1d_p0.3": "MNIST-1D CNN"})
V = [("T=1", "#3a3a3a", "o", "-", "uncalibrated"), ("pre_pool", "#2f6db3", "s", ":", "each pass, pooled fit"), ("pre_n", "#2f6db3", "s", "-", "each pass, budget-aware fit"),
     ("post_pool", "#d9822b", "D", ":", "average, pooled fit"), ("post_n", "#d9822b", "D", "-", "average, budget-aware fit")]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, len(NAMES), figsize=(6.5 if not CIFAR else 7.2, 2.5), gridspec_kw={"wspace": 0.32 if not CIFAR else 0.42})
for ax, (reg, name) in zip(axes, NAMES.items()):
    for v, c, m, ls, lab in V:
        q = S[(S.regime == reg) & (S.variant == v)].sort_values("n"); ax.plot(q.n, 100 * q.aurc, ls=ls, color=c, marker=m, ms=3.2, lw=1.0, mfc=c if ls == "-" else "white")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(name); ax.set_xlabel("passes n"); ax.margins(0.06)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 50])); ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "%g" % x)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_locator(FixedLocator([]))
    lo, hi = ax.get_ylim(); t = [x for x in [0.02, 0.05, 0.1, 0.2, 0.5, 0.7, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 25, 30] if lo <= x <= hi]
    ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "%g" % x)); ax.yaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_locator(FixedLocator([]))
axes[0].set_ylabel("area under risk-coverage\ncurve (%), lower = better")
h = [Line2D([], [], color=c, ls=ls, marker=m, ms=3.2, lw=1.0, mfc=c if ls == "-" else "white", label=lab) for v, c, m, ls, lab in V]
fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.2), handletextpad=0.4, columnspacing=0.8, handlelength=2.0)
fig.savefig(os.path.join(here, "fig_selective_cifar.png" if CIFAR else "fig_selective.png"))
