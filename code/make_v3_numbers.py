"""Numbers and tables for paper_v3, all computed from result files in this folder.

    python make_v3_numbers.py [paper folder]
Writes numbers_v3.json (every number quoted in the text that is not in a table) and the tables
tab_v3_place.tex, tab_v3_intervals.tex, tab_v3_cifar.tex into the paper folder.
"""
import json, os, sys
import numpy as np, pandas as pd

here = os.path.dirname(os.path.abspath(__file__)); paper = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "paper")
R = lambda f: pd.read_csv(os.path.join(here, f))
N = {}

# ---------- direction / asymmetry (fig_direction) ----------
P = R("direction_points.csv"); m = P[P.n >= 2].copy()
m["correct"] = (m["T"] >= 1) == (m.gain < 0)
# the overnight ResNet-18 runs reuse the run names of the earlier CIFAR-100 ResNet-18 runs, so count CIFAR networks by file
ncif = int(R("placement_cifar_wide.csv").pipe(lambda d: d[~d.regime.str.contains("-ho")]).run.nunique()) + int(R("resnet2_placement_wide.csv").run.nunique())
N["dir_networks_by_source"] = {"controlled": int(P[P.source == "controlled"].run.nunique()), "core": int(P[P.source == "core"].run.nunique()), "cifar": ncif}
N["dir_networks"] = sum(N["dir_networks_by_source"].values())
N["dir_pairs"] = int(len(m)); N["dir_correct"] = int(m.correct.sum())
pp = m[m.gain < 0]; aa = m[m.gain > 0]
N["max_loss_avg_pct"] = round(100 * float(-pp.gain.min()), 1)            # largest advantage of scaling each pass
N["max_gain_avg_pct"] = round(100 * float(aa.gain.max()), 1)             # largest advantage of scaling the average
N["max_gain_avg_T"] = round(float(aa.loc[aa.gain.idxmax(), "T"]), 2)
N["n_gain_avg_over_10pct"] = int((m.gain > 0.10).sum()); N["T_max_when_gain_over_10pct"] = round(float(m[m.gain > 0.10]["T"].max()), 2)
N["max_loss_avg_when_T_below_1_pct"] = round(100 * float(-m[(m["T"] < 1) & (m.gain < 0)].gain.min()), 1)
for n in [5, 50]:
    q = m[m.n == n]; N[f"dir_correct_n{n}"] = int(q.correct.sum()); N[f"dir_pairs_n{n}"] = int(len(q))
c = P[(P.source == "cifar") & (P.n >= 2)]
N["cifar_max_abs_gain_pct"] = round(100 * float(c.gain.abs().max()), 1)
ls = P[(P.source == "cifar") & (P.ls == 0.1) & (P.n >= 2)]
N["resnet_ls_pairs"] = int(len(ls)); N["resnet_ls_each_pass_better"] = int((ls.gain < 0).sum()); N["resnet_ls_max_loss_avg_pct"] = round(100 * float(-ls.gain.min()), 1)
N["resnet_ls_T_range"] = [round(float(ls["T"].min()), 2), round(float(ls["T"].max()), 2)]
# intervals (small benchmarks)
I = R("direction_intervals.csv"); I = I[I.n >= 2].copy(); I["sig"] = (I.lo > 0) | (I.hi < 0); I["correct"] = (I["T"] >= 1) == (I.gain < 0)
N["iv_pairs"] = int(len(I)); N["iv_sig"] = int(I.sig.sum()); N["iv_sig_correct"] = int((I.sig & I.correct).sum())
N["iv_sig_max_each_pass_pct"] = round(100 * float(-I[I.sig].gain.min()), 1); N["iv_sig_max_avg_pct"] = round(100 * float(I[I.sig].gain.max()), 1)
# controlled experiment
D = R("direction_wide.csv"); md = D[D.n > 1]
N["ctrl_pairs"] = int(len(md)); N["ctrl_correct"] = int(((md["T|pre_n"] >= 1) == (md["nll|pre_n"] < md["nll|post_n"])).sum())
g = D.groupby(["arch", "ls", "p"])["T|pre_pool"].mean()
N["mlp_p01_Tpool_ls0"] = round(float(g[("MLP", 0.0, 0.1)]), 2); N["mlp_p01_Tpool_ls01"] = round(float(g[("MLP", 0.1, 0.1)]), 2)
N["cnn_Tpool_range"] = [round(float(g.loc["CNN"].min()), 2), round(float(g.loc["CNN"].max()), 2)]

# ---------- vote limit ----------
L = R("placement_limits.csv"); gl = L.groupby("regime").mean(numeric_only=True)
for reg, key in [("mnist1d_p0.3", "cnn"), ("digits_p0.3", "digits"), ("mnist1d-mlp_p0.2", "mlp")]:
    N[f"lim_{key}"] = {k: round(float(gl.loc[reg, k]), 4) for k in ["nll_T1", "nll_votes", "best_pass", "T_pass", "best_avg", "T_avg"]}
N["lim_cnn_T_pass_max"] = round(float(L[L.regime == "mnist1d_p0.3"].T_pass.max()), 3)

# ---------- placement, core benchmarks, 5 seeds ----------
A = R("placement5_all.csv"); W = R("placement5_wide.csv"); mw = W[W.n > 1]
N["core_seeds"] = int(A.groupby("regime").run.nunique().min())
N["core_rule_correct"] = int(((mw["T|pre_n"] >= 1) == (mw["nll|pre_n"] < mw["nll|post_n"])).sum()); N["core_rule_pairs"] = int(len(mw))
NAMES = [("digits_p0.3", "Digits MLP"), ("mnist1d-mlp_p0.2", "MNIST-1D MLP"), ("mnist1d_p0.3", "MNIST-1D CNN")]
VAR = [("T=1", "$T=1$"), ("pre_pool", "each pass, pooled"), ("pre_n", "each pass, budget-aware"), ("post_pool", "average, pooled"), ("post_n", "average, budget-aware")]
NS = [1, 2, 5, 20, 100]
g = A.groupby(["regime", "variant", "n"]).mean(numeric_only=True)
rows = []
for reg, name in NAMES:
    rows.append("\\multicolumn{8}{l}{\\emph{%s}}\\\\" % name)
    cols = {}
    for n in NS: cols[f"nll{n}"] = {v: g.loc[(reg, v, n), "nll"] for v, _ in VAR}
    cols["ece"] = {v: g.loc[(reg, v, 5), "ece"] for v, _ in VAR}; cols["auc"] = {v: g.loc[(reg, v, 5), "auroc_H"] for v, _ in VAR}
    best = {k: (min(d.values()) if k != "auc" else max(d.values())) for k, d in cols.items()}
    for v, lab in VAR:
        cells = []
        for k in [f"nll{n}" for n in NS] + ["ece", "auc"]:
            s = "%.3f" % cols[k][v]; cells.append("\\textbf{%s}" % s if s == "%.3f" % best[k] else s)
        rows.append(lab + " & " + " & ".join(cells) + "\\\\")
    rows.append("\\addlinespace")
for reg, key in NAMES:
    for v in ["pre_n", "post_n", "pre_pool", "post_pool"]:
        N[f"T_{reg}_{v}"] = {int(n): round(float(g.loc[(reg, v, n), "T"]), 2) for n in [1, 5, 100]}
tab = ("\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n\\caption{Placement and fit of the temperature on the small benchmarks (mean of %d seeds; budget-aware: subsampling estimate). ECE and error-detection AUROC (predictive entropy) at five passes. Bold: best value in the column within a setting. Intervals for the main differences are in Table~\\ref{tab:intervals}.}\\label{tab:place}\n" % N["core_seeds"]
       + "\\begin{tabular}{lccccccc}\\toprule\n & \\multicolumn{5}{c}{NLL at $n$ passes} & ECE & AUROC\\\\\\cmidrule(lr){2-6}\ntemperature on & 1 & 2 & 5 & 20 & 100 & $n{=}5$ & $n{=}5$\\\\\\midrule\n"
       + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open(os.path.join(paper, "tab_v3_place.tex"), "w").write(tab)

# ---------- intervals table ----------
H = R("headline_intervals.csv"); HC = R("headline_intervals_cifar.csv")
def cell(h, reg, comp, n, met="nll"):
    r = h[(h.regime == reg) & (h.comparison == comp) & (h.n == n) & (h.metric == met)].iloc[0]
    f = lambda x: "0.000" if abs(x) < 0.0005 else ("%+.3f" % x).replace("-", "$-$")
    return f(r.difference) + " {\\tiny[" + f(r.lo) + ", " + f(r.hi) + "]}"
COMPS = [("budget-aware vs pooled, each pass", "budget-aware $-$ pooled, each pass"), ("budget-aware vs pooled, average", "budget-aware $-$ pooled, average"),
         ("average vs each pass, budget-aware", "average $-$ each pass, budget-aware"), ("each pass budget-aware vs uncalibrated", "each pass budget-aware $-$ $T{=}1$")]
rows = []
for h, regs in [(H, NAMES), (HC, [("cifar100_p0.3", "CIFAR-100 VGG-style"), ("cifar100-resnet18_p0.3", "CIFAR-100 ResNet-18, earlier networks"), ("cifar100-resnet18-ls0.1_p0.3", "CIFAR-100 ResNet-18, label smoothing 0.1")])]:
    for reg, name in regs:
        rows.append("\\multicolumn{4}{l}{\\emph{%s} (%d seeds)}\\\\" % (name, int(h[h.regime == reg].seeds.iloc[0])))
        for comp, lab in COMPS: rows.append(lab + " & " + " & ".join(cell(h, reg, comp, n) for n in [1, 5, 50]) + "\\\\")
        rows.append("\\addlinespace")
tab = ("\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\caption{Differences in test NLL with 95\\% hierarchical bootstrap intervals (seeds resampled, then test inputs; 400 resamples; first minus second, negative favours the first). $n$: number of test passes.}\\label{tab:intervals}\n"
       + "\\begin{tabular}{lccc}\\toprule\ncomparison & $n=1$ & $n=5$ & $n=50$\\\\\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open(os.path.join(paper, "tab_v3_intervals.tex"), "w").write(tab)
def get(h, reg, comp, n, met="nll"):
    r = h[(h.regime == reg) & (h.comparison == comp) & (h.n == n) & (h.metric == met)].iloc[0]; return [round(float(r.difference), 4), round(float(r.lo), 4), round(float(r.hi), 4)]
N["iv_bud_pool_pass_n1"] = {reg: get(H, reg, "budget-aware vs pooled, each pass", 1) for reg, _ in NAMES}
N["iv_bud_pool_pass_n50"] = {reg: get(H, reg, "budget-aware vs pooled, each pass", 50) for reg, _ in NAMES}
N["iv_avg_pass_n50"] = {reg: get(H, reg, "average vs each pass, budget-aware", 50) for reg, _ in NAMES}
N["iv_cifar_bud_pool_pass_n1"] = {reg: get(HC, reg, "budget-aware vs pooled, each pass", 1) for reg in HC.regime.unique()}
N["iv_cifar_bud_pool_pass_n50"] = {reg: get(HC, reg, "budget-aware vs pooled, each pass", 50) for reg in HC.regime.unique()}
cif = HC[(HC.metric == "nll") & (HC.comparison == "budget-aware vs pooled, each pass") & (HC.n == 1)]
N["cifar_bud_better_n1_all"] = bool((cif.hi < 0).all()); N["cifar_regimes_iv"] = int(HC.regime.nunique())

# ---------- selective prediction ----------
S = R("selective_prediction.csv"); SC = R("selective_prediction_cifar.csv")
def aurc(s, reg, v, n): return round(100 * float(s[(s.regime == reg) & (s.variant == v) & (s.n == n)].aurc.iloc[0]), 3)
for s, regs in [(S, [r for r, _ in NAMES]), (SC, list(SC.regime.unique()))]:
    for reg in regs:
        N[f"aurc_{reg}"] = {v: {n: aurc(s, reg, v, n) for n in [1, 5, 50]} for v in ["T=1", "pre_pool", "pre_n", "post_pool", "post_n"]}
hca = HC[(HC.metric == "aurc") & (HC.comparison == "budget-aware vs pooled, each pass")]
N["cifar_aurc_bud_worse_pairs"] = int((hca.lo > 0).sum()); N["cifar_aurc_pairs"] = int(len(hca))
ha = H[(H.metric == "aurc") & (H.comparison == "budget-aware vs pooled, each pass")]
N["core_aurc_bud_vs_pool_sig_worse"] = int((ha.lo > 0).sum()); N["core_aurc_bud_vs_pool_sig_better"] = int((ha.hi < 0).sum()); N["core_aurc_pairs"] = int(len(ha))

# ---------- ResNet-18 label smoothing (overnight) ----------
RW = R("resnet2_placement_wide.csv"); gr = RW.groupby(["ls", "n"]).mean(numeric_only=True)
for lsv in [0.0, 0.1]:
    k = "ls0" if lsv == 0 else "ls01"
    N[f"r2_{k}"] = {"T_pre_pool": round(float(gr.loc[(lsv, 1), "T|pre_pool"]), 2), "T_post_pool": round(float(gr.loc[(lsv, 1), "T|post_pool"]), 2),
                     "T_pre_n": {n: round(float(gr.loc[(lsv, n), "T|pre_n"]), 2) for n in [1, 5, 50]},
                     "nll": {v: {n: round(float(gr.loc[(lsv, n), f"nll|{v}"]), 3) for n in [1, 5, 50]} for v in ["T=1", "pre_pool", "pre_n", "post_pool", "post_n"]},
                     "acc50": round(float(gr.loc[(lsv, 50), "acc|T=1"]), 3), "gain50_pct": round(100 * float(gr.loc[(lsv, 50), "gain"]), 2)}
RN = R("resnet2_noise_all.csv")
gn = RN[RN.variant.isin(["T=1", "pre_pool", "pre_n", "post_n"])].groupby(["ls", "level", "variant", "n"]).nll.mean()
N["r2_noise"] = {f"ls{lsv}_lv{lv}": {v: {n: round(float(gn[(lsv, lv, v, n)]), 3) for n in [1, 5, 50]} for v in ["T=1", "pre_pool", "pre_n", "post_n"]} for lsv in [0.0, 0.1] for lv in [0.1, 0.2, 0.5]}
wn = RN.pivot_table(index=["ls", "level", "run", "n"], columns="variant", values="nll").reset_index()
z = wn[wn.level > 0]; N["r2_noise_bud_beats_pool"] = int((z.pre_n < z.pre_pool).sum()); N["r2_noise_pairs"] = int(len(z))
N["r2_noise_acc"] = {str(lv): round(float(RN[(RN.level == lv) & (RN.n == 50) & (RN.variant == "T=1")].acc.mean()), 3) for lv in [0.0, 0.1, 0.2, 0.5]}

# ---------- CIFAR placement table ----------
CA = R("placement_cifar_all.csv"); CA = CA[~CA.regime.str.contains("-ho")]
R2 = R("resnet2_placement_all.csv"); R2 = R2[R2.run.str.contains("-ls0.1")]
CA = pd.concat([CA, R2[CA.columns.intersection(R2.columns)]], ignore_index=True); gc = CA.groupby(["regime", "variant", "n"]).mean(numeric_only=True)
CN = [("cifar10_p0.3", "CIFAR-10, VGG-style"), ("cifar100_p0.3", "CIFAR-100, VGG-style"), ("cifar10-resnet18_p0.3", "CIFAR-10, ResNet-18"), ("cifar100-resnet18_p0.3", "CIFAR-100, ResNet-18"), ("cifar100-resnet18-ls0.1_p0.3", "CIFAR-100, ResNet-18, label smoothing 0.1")]
rows = []
for reg, name in CN:
    rows.append("\\multicolumn{8}{l}{\\emph{%s} (%d seeds)}\\\\" % (name, CA[CA.regime == reg].run.nunique()))
    cols = {f"nll{n}": {v: gc.loc[(reg, v, n), "nll"] for v, _ in VAR} for n in [1, 2, 5, 20, 50]}
    cols["ece"] = {v: gc.loc[(reg, v, 5), "ece"] for v, _ in VAR}; cols["auc"] = {v: gc.loc[(reg, v, 5), "auroc_H"] for v, _ in VAR}
    best = {k: (min(d.values()) if k != "auc" else max(d.values())) for k, d in cols.items()}
    for v, lab in VAR:
        cells = []
        for k in ["nll1", "nll2", "nll5", "nll20", "nll50", "ece", "auc"]:
            t = "%.3f" % cols[k][v]; cells.append("\\textbf{%s}" % t if t == "%.3f" % best[k] else t)
        rows.append(lab + " & " + " & ".join(cells) + "\\\\")
    rows.append("\\addlinespace")
tab = ("\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n\\caption{Placement and fit of the temperature on CIFAR (mean over seeds; budget-aware: subsampling estimate). ECE and error-detection AUROC at five passes. Bold: best value in the column within a setting. The ResNet-18 networks with label smoothing were trained separately (3000 test and 2000 validation images, 200 passes each).}\\label{tab:placecifar}\n"
       + "\\begin{tabular}{lccccccc}\\toprule\n & \\multicolumn{5}{c}{NLL at $n$ passes} & ECE & AUROC\\\\\\cmidrule(lr){2-6}\ntemperature on & 1 & 2 & 5 & 20 & 50 & $n{=}5$ & $n{=}5$\\\\\\midrule\n"
       + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open(os.path.join(paper, "tab_v3_cifar.tex"), "w").write(tab)

json.dump(N, open(os.path.join(here, "numbers_v3.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(N, indent=0, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:9000])
