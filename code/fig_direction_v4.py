#!/usr/bin/env python3
# Figure script for "Budget-Aware Temperature Scaling for Calibrating Monte Carlo Dropout".

# ── cell 1 · run_g5z9wrefc3g7pkrwj589xvzc43 · succeeded ─────────────────────────────────────────────
import os
apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import numpy as np, pandas as pd, glob
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
A=os.environ.get("RESULTS_DIR", "../results/main")
Pold=pd.read_csv(A+"/direction_points.csv")
R=A+"/summaries_reviewer"
Q=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+"/*_placement.csv"))])
W=Q.pivot_table(index=['run','regime','n'],columns='variant',values=['nll','T']).reset_index()
W.columns=['|'.join([c for c in col if c]) for col in W.columns]
W['gain']=(W['nll|pre_n']-W['nll|post_n'])/W[['nll|pre_n','nll|post_n']].min(axis=1); W['T']=W['T|pre_n']
W['group']='CIFAR-100 ResNet-18, mixup or 200 ep.'; W['ls']=0.0; W['source']='large'; W['lo']=np.nan; W['hi']=np.nan
Pn=pd.concat([Pold,W[Pold.columns]],ignore_index=True)
Pn.to_csv('direction_points_v4.csv',index=False)
for n in [5,50]:
    q=W[W.n==n]; print(n, q.groupby('regime')[['T','gain']].agg(['min','max']).round(4).to_string())
pairs=Pn[Pn.n>=2]; ok=(pairs['T']>=1)==(pairs.gain<0); print('pairs',len(pairs),'rule ok',ok.sum(),'max gain %.1f%%'%(100*pairs.gain.max()),'min %.2f%%'%(100*pairs.gain.min()))

# ── cell 2 · run_ewgvb32q36m759qqfpvx7kbjqd · succeeded ─────────────────────────────────────────────
from matplotlib.patches import Patch
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, n in zip(axes, [5, 50]):
    q = P[P.n == n]
    ax.fill_between([0.05, 1], 0, 200, color="#f1e3d3", alpha=0.45, lw=0); ax.fill_between([1, 4], -40, 0, color="#dbe6f3", alpha=0.45, lw=0)
    ax.axhline(0, color="#9a9a9a", lw=0.6); ax.axvline(1, color="#9a9a9a", lw=0.6)
    for g, c in COL.items():
        for ls_, fc in [(0.0, c), (0.1, "white")]:
            s = q[(q.group == g) & (q.ls == ls_)]
            e = s.dropna(subset=["lo"]); ax.vlines(e["T"], 100 * e.lo, 100 * e.hi, color=c, lw=0.5, alpha=0.6, zorder=2)
            ax.scatter(s["T"], 100 * s.gain, s=16, marker=MK.get(g, "o"), facecolor=fc, edgecolor=c, linewidth=0.8, zorder=4 if g in LEG else 3)
    ax.set_xscale("log"); ax.set_xlim(0.06, 3.2); ax.set_yscale("symlog", linthresh=5, linscale=1.0); ax.set_ylim(-30, 170)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([-20, -10, -5, 0, 5, 10, 20, 50, 100])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_title("%d passes" % n); ax.set_xlabel("temperature fitted on each pass")
axes[0].set_ylabel("NLL advantage of scaling\nthe average (%)")
h = [Line2D([], [], marker=MK.get(g, "o"), ls="", mfc=c, mec=c, ms=4.5, label=LEG.get(g, g)) for g, c in COL.items()] + [Line2D([], [], marker="o", ls="", mfc="white", mec="#3a3a3a", ms=4.5, label="label smoothing 0.1")]
h += [Patch(facecolor="#f1e3d3", edgecolor="none", label="sharpening, average better"), Patch(facecolor="#dbe6f3", edgecolor="none", label="softening, each pass better")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.22), handletextpad=0.3, columnspacing=1.0)
# Shows: Placement advantage vs temperature: scatter, per-pass temperature across (log), NLL advantage of scaling the average up (symlog), at 5 and 50 passes, groups by network family. Gains above 10% only in MNIST-1D CNNs; new ResNet-18 points within 0.4% of zero.
# Changed: the two in-panel notes are now legend entries for the shaded regions; y range back to the original.
# Methods:
# 1. One point per network and budget: budget-aware temperatures fitted on validation averages of n passes, for each placement.
# 2. y = (NLL each pass - NLL average) / min of the two, in percent; x = budget-aware per-pass temperature.
# 3. Earlier 69 networks from direction_points.csv; 9 new CIFAR-100 ResNet-18 networks (mixup at dropout 0.3 and 0.5, and 200 epochs) from summaries_reviewer.
# 4. Vertical bars: 95% bootstrap intervals over test inputs where per-input values were stored (none for the new networks).
fig.savefig("figs/fig_direction.png")
check_figure(fig, "figs/fig_direction.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

