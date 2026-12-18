"""Budget-aware temperature scaling under noisy test inputs: aggregate and draw.

Steps that produce the inputs of this script (small benchmarks, CPU):
    for each setting and seed:
        python mcd_collect.py --dataset digits                       --seed S --passes 300 --val_passes 200 --noise 0,0.1,0.2,0.3,0.5,1.0 --out runs_noise
        python mcd_collect.py --dataset mnist1d --arch mlp --p 0.2   --seed S --passes 300 --val_passes 200 --noise 0,0.1,0.2,0.3,0.5,1.0 --out runs_noise
        python mcd_collect.py --dataset mnist1d                      --seed S --passes 300 --val_passes 200 --noise 0,0.1,0.2,0.3,0.5,1.0 --out runs_noise
    (writes runs_noise_clean/*.npz with clean validation passes and runs_noise_matched/*.npz with equally noisy validation passes)
    for each file f:   python mcd_placement.py f summaries_noise_clean     (or summaries_noise_matched)

    python noise_analysis.py [folder containing summaries_noise_clean and summaries_noise_matched]
Writes noise_placement_all.csv and fig7_noise.png next to this script.
"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

here = os.path.dirname(os.path.abspath(__file__)); root = sys.argv[1] if len(sys.argv) > 1 else here


def load(kind):
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, f"summaries_noise_{kind}", "*_placement.csv")))], ignore_index=True)
    D["noise"] = D.run.str.extract(r"-noise([0-9.]+)_p")[0].astype(float); D["setting"] = D.run.str.replace(r"-noise[0-9.]+_p.*", "", regex=True)
    D["seed"] = D.run.str.extract(r"_s(\d+)$")[0].astype(int); D["fit"] = kind; return D


N = pd.concat([load("clean"), load("matched")], ignore_index=True); N.to_csv(os.path.join(here, "noise_placement_all.csv"), index=False)
V = ["T=1", "pre_pool", "pre_n", "post_pool", "post_n"]
for fit in ["clean", "matched"]:
    print(f"NLL at 5 passes, temperatures fitted on {fit} validation data")
    print(N[(N.fit == fit) & (N.n == 5) & N.variant.isin(V)].pivot_table(index=["setting", "variant"], columns="noise", values="nll").round(3).to_string())

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
regs = [("digits", "Digits MLP"), ("mnist1d-mlp", "MNIST-1D MLP"), ("mnist1d", "MNIST-1D CNN")]
ST = [("T=1", "#222222", "o", "uncalibrated (T = 1)"), ("pre_pool", "#8cc0ea", "s", "each pass, pooled"), ("pre_n", "#1f4e8c", "s", "each pass, budget-aware"),
      ("post_pool", "#f0ae5a", "D", "average, pooled"), ("post_n", "#b5521b", "D", "average, budget-aware")]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2), sharex=True); fmt = FuncFormatter(lambda v, _: "%g" % v)
for i, fit in enumerate(["clean", "matched"]):
    for j, (reg, title) in enumerate(regs):
        ax = axes[i, j]; g = N[(N.fit == fit) & (N.setting == reg) & (N.n == 5)]
        for v, c, mk, _ in ST:
            h = g[g.variant == v]
            for _, s in h.groupby("seed"): s = s.sort_values("noise"); ax.plot(s.noise, s.nll, color=c, lw=0.6, alpha=0.3)
            mm = h.groupby("noise").nll.mean(); ax.plot(mm.index, mm.values, color=c, lw=1.5 if v == "T=1" else 1.2, marker=mk, ms=3.5)
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(NullFormatter()); ax.margins(0.06)
        ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]))
        if i == 0: ax.set_title(title)
        if i == 1: ax.set_xlabel("input noise level"); ax.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.5, 1.0])); ax.xaxis.set_major_formatter(fmt)
axes[0, 0].set_ylabel("temperature fitted on\nclean validation data\nNLL at 5 passes"); axes[1, 0].set_ylabel("temperature fitted on\nequally noisy validation data\nNLL at 5 passes")
fig.align_ylabels(axes[:, 0]); fig.tight_layout(rect=(0.03, 0.1, 1, 1), h_pad=1.4, w_pad=1.0)
for i, l in enumerate("ab"): axes[i, 0].text(-0.5, 1.04, l, transform=axes[i, 0].transAxes, fontweight="bold", fontsize=10, va="bottom")
H = lambda ks: [Line2D([], [], color=c, marker=mk, ms=3.5, lw=1.3, label=lab) for v, c, mk, lab in ST if v in ks]
fig.legend(handles=H(["T=1", "pre_pool", "pre_n"]), loc="lower left", bbox_to_anchor=(0.06, 0.045), ncol=3)
fig.legend(handles=H(["post_pool", "post_n"]), loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2)
fig.savefig(os.path.join(here, "fig7_noise.png")); plt.close(fig)
