"""Audit of the numbers in paper_v3.tex against the result files.

    python audit_v3.py [paper folder]
Writes number_audit.txt: for each quoted number, the text it appears in, its source and whether they match.
Numbers inside tables written by make_v3_numbers.py are produced from the result files directly and are checked by
regenerating them; numbers in passages carried over unchanged from paper_v2 are listed separately with a spot check.
"""
import json, os, re, sys, subprocess
import numpy as np, pandas as pd

here = os.path.dirname(os.path.abspath(__file__)); paper = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "paper")
N = json.load(open(os.path.join(here, "numbers_v3.json"))); tex = open(os.path.join(paper, "paper_v3.tex")).read()
flat = re.sub(r"\s+", " ", tex)
R = lambda f: pd.read_csv(os.path.join(here, f))
rows = []
def chk(fragment, value, source, fmt="{}"):
    shown = fmt.format(value); present = fragment.replace("{}", shown) in flat
    rows.append((present, fragment.replace("{}", shown), source))

# ---- abstract, introduction, section 5.1 ----
chk("on {} networks", N["dir_networks"], "numbers_v3: dir_networks (36 controlled + 15 core + 18 CIFAR)")
chk("Over {} network--budget pairs", N["dir_pairs"], "direction_points.csv, n>=2 (abstract)")
chk("scaling each pass by at most ${}\\%$", N["max_loss_avg_pct"], "direction_points.csv, min gain (abstract)")
chk("scaling each pass was better by at most ${}\\%$", N["max_loss_avg_pct"], "direction_points.csv")
chk("by at most ${}\\%$ where the temperature sharpened", N["max_loss_avg_when_T_below_1_pct"], "direction_points.csv, T<1")
chk("better by up to ${}\\%$ (at $T=0.08$)", round(N["max_gain_avg_pct"]), "direction_points.csv, max gain")
chk("(at $T={}$)", N["max_gain_avg_T"], "direction_points.csv, T at max gain")
chk("all {} pairs in which it was better by more than $10\\%$", N["n_gain_avg_over_10pct"], "direction_points.csv")
chk("had $T\\le{}$", N["T_max_when_gain_over_10pct"], "direction_points.csv")
chk("($T\\le{}$)", N["T_max_when_gain_over_10pct"], "direction_points.csv (abstract)")
chk("In the {} small-benchmark pairs", N["iv_pairs"], "direction_intervals.csv")
chk("clear of zero in {}", N["iv_sig"], "direction_intervals.csv")
chk("in {} of these the better placement", N["iv_sig_correct"], "direction_intervals.csv")
chk("it holds in {} of the 471 pairs", N["dir_correct"], "direction_points.csv")
chk("in {} of the 252 pairs", N["ctrl_correct"], "direction_wide.csv")
chk("of the {} pairs of the controlled", N["ctrl_pairs"], "direction_wide.csv")
chk("falls from ${}$ to $0.43$", N["mlp_p01_Tpool_ls0"], "direction_wide.csv, MLP p0.1 ls0")
chk("to ${}$ with label smoothing", N["mlp_p01_Tpool_ls01"], "direction_wide.csv, MLP p0.1 ls0.1")
chk("(pooled per-pass temperature ${}$ without", N["r2_ls0"]["T_pre_pool"], "resnet2_placement_wide.csv", "{:.2f}")
chk("without and ${}$ with label smoothing)", N["r2_ls01"]["T_pre_pool"], "resnet2_placement_wide.csv")
chk("all {} of their pairs", N["resnet_ls_each_pass_better"], "resnet2_placement_wide.csv ls0.1, n>=2 (of %d)" % N["resnet_ls_pairs"])
chk("of their pairs with $n\\ge2$, by up to ${}\\%$.", N["resnet_ls_max_loss_avg_pct"], "resnet2_placement_wide.csv ls0.1")
chk("Their temperatures, ${}$", N["resnet_ls_T_range"][0], "resnet2 ls0.1 T|pre_n min", "{:.2f}")
chk("to ${}$, are in", N["resnet_ls_T_range"][1], "resnet2 ls0.1 T|pre_n max", "{:.2f}")
chk("never differed by more than ${}\\%$", N["cifar_max_abs_gain_pct"], "direction_points.csv, CIFAR")
chk("temperatures were ${}$ to", N["cnn_Tpool_range"][0], "direction_wide.csv CNN pooled T min", "{:.2f}")
chk("to ${}$. \\textbf", N["cnn_Tpool_range"][1], "direction_wide.csv CNN pooled T max", "{:.2f}")
# vote limit
L = N["lim_cnn"]
chk("temperatures was ${}$, reached", L["best_pass"], "placement_limits.csv CNN best_pass", "{:.4f}")
chk("($T\\le{}$)", N["lim_cnn_T_pass_max"], "placement_limits.csv max T_pass", "{:.3f}")
chk("vote distribution (${}$)", L["nll_votes"], "placement_limits.csv nll_votes", "{:.4f}")
chk("reached ${}$ at", L["best_avg"], "placement_limits.csv best_avg", "{:.4f}")
chk("at $T={}$, and", L["T_avg"], "placement_limits.csv T_avg", "{:.2f}")
chk("prediction ${}$. Where", L["nll_T1"], "placement_limits.csv nll_T1", "{:.4f}")
chk("optimum: ${}$ against", N["lim_digits"]["best_pass"], "placement_limits.csv Digits", "{:.4f}")
chk("against ${}$ on Digits", N["lim_digits"]["best_avg"], "placement_limits.csv Digits", "{:.4f}")
chk("and ${}$ against 0.5280".replace("against 0.5280", "against $0.5280$"), N["lim_mlp"]["best_pass"], "placement_limits.csv MLP", "{:.4f}")
chk("against ${}$ on the MNIST-1D MLP", N["lim_mlp"]["best_avg"], "placement_limits.csv MLP", "{:.4f}")
chk("vote NLL (${}$)", L["nll_votes"], "abstract", "{:.3f}")
chk("against ${}$ for scaling the average", L["best_avg"], "abstract", "{:.3f}")
# ---- 5.2 budget ----
chk("from ${}$ at one pass to $0.89$", N["T_mnist1d-mlp_p0.2_pre_n"]["1"], "placement5_all.csv MLP pre_n n=1")
chk("to ${}$ at 100, against", N["T_mnist1d-mlp_p0.2_pre_n"]["100"], "placement5_all.csv MLP pre_n n=100")
chk("against a pooled ${}$", N["T_mnist1d-mlp_p0.2_pre_pool"]["1"], "placement5_all.csv MLP pre_pool")
iv = N["iv_bud_pool_pass_n1"]
chk("one-pass NLL by ${}$ [", round(-iv["mnist1d-mlp_p0.2"][0], 3), "headline_intervals.csv MLP n=1", "{:.3f}")
chk("[$0.322$, $0.372$]".replace("$0.322$", "${}$"), round(-iv["mnist1d-mlp_p0.2"][2], 3), "headline_intervals.csv MLP n=1 hi", "{:.3f}")
chk("temperature (${}$) is far", N["T_mnist1d_p0.3_pre_pool"]["1"], "placement5_all.csv CNN pre_pool")
chk("by ${}$ [$0.592$", round(-iv["mnist1d_p0.3"][0], 3), "headline_intervals.csv CNN n=1", "{:.3f}")
chk("[$0.592$, ${}$]", round(-iv["mnist1d_p0.3"][1], 3), "headline_intervals.csv CNN n=1 lo", "{:.3f}")
H_ = R("headline_intervals.csv"); dg = H_[(H_.regime == "digits_p0.3") & (H_.n == 1) & (H_.metric == "nll") & (H_.comparison == "budget-aware vs pooled, each pass")].difference.iloc[0]
chk("(by ${}$ [$0.000$", dg, "headline_intervals.csv Digits n=1 (%.5f)" % dg, "{:.3f}")
chk("[$0.000$, ${}$] at one pass", round(iv["digits_p0.3"][2], 3), "headline_intervals.csv Digits n=1 hi", "{:.3f}")
mx50 = max(abs(v[0]) for v in list(N["iv_bud_pool_pass_n50"].values()) + list(N["iv_cifar_bud_pool_pass_n50"].values()))
rows.append((mx50 < 0.003 and "differ by less than $0.003$ in every setting" in flat, "by 50 passes the two fits differ by less than 0.003 (max %.4f)" % mx50, "headline_intervals*.csv n=50"))
c1 = N["iv_cifar_bud_pool_pass_n1"]
rows.append((N["cifar_bud_better_n1_all"] and N["cifar_regimes_iv"] == 6, "all six CIFAR settings: budget-aware one-pass NLL lower, interval excludes zero", "headline_intervals_cifar.csv"))
chk("by ${}$ on CIFAR-10 ResNet-18", round(-c1["cifar10-resnet18_p0.3"][0], 3), "headline_intervals_cifar.csv", "{:.3f}")
chk("up to ${}$ on CIFAR-100 with", round(-c1["cifar100_p0.3"][0], 3), "headline_intervals_cifar.csv", "{:.3f}")
chk("stable from five passes (${}$ at five", N["T_mnist1d_p0.3_post_n"]["5"], "placement5_all.csv CNN post_n n=5")
chk("$0.45$ at 100), whereas".replace("$0.45$", "${}$"), N["T_mnist1d_p0.3_post_n"]["100"], "placement5_all.csv CNN post_n n=100")
chk("keeps falling (${}$ at five", N["T_mnist1d_p0.3_pre_n"]["5"], "placement5_all.csv CNN pre_n n=5")
chk("$0.15$ at 100).".replace("$0.15$", "${}$"), N["T_mnist1d_p0.3_pre_n"]["100"], "placement5_all.csv CNN pre_n n=100")
# ---- 5.3 selective ----
a = N["aurc_mnist1d_p0.3"]
chk("(AURC ${}\\%$ against", a["post_n"]["5"], "selective_prediction.csv CNN post_n n=5", "{:.3f}")
chk("against ${}\\%$ uncalibrated at five", a["T=1"]["5"], "selective_prediction.csv CNN T=1 n=5", "{:.3f}")
chk("passes, ${}\\%$ against $0.057", a["post_n"]["50"], "selective_prediction.csv CNN post_n n=50", "{:.3f}")
chk("against ${}\\%$ at 50)", a["T=1"]["50"], "selective_prediction.csv CNN T=1 n=50", "{:.3f}")
chk("(${}\\%$ against $0.59", round(a["pre_pool"]["1"], 2), "selective_prediction.csv CNN pre_pool n=1", "{:.2f}")
chk("against ${}\\%$).", round(a["T=1"]["1"], 2), "selective_prediction.csv CNN T=1 n=1", "{:.2f}")
r = N["aurc_cifar100-resnet18_p0.3"]
chk("(${}\\%$ against $8.28", round(r["pre_n"]["1"], 2), "selective_prediction_cifar.csv C100 ResNet pre_n n=1", "{:.2f}")
chk("against ${}\\%$ at one pass for", round(r["T=1"]["1"], 2), "selective_prediction_cifar.csv C100 ResNet T=1 n=1", "{:.2f}")
worse = all(r[v][n] > r["T=1"][n] for v in ["pre_pool", "pre_n", "post_pool", "post_n"] for n in ["1", "5", "50"])
rows.append((worse and "every calibrated variant ranks inputs worse" in flat, "C-100 ResNet-18: every calibrated variant worse than T=1 at n=1,5,50", "selective_prediction_cifar.csv"))
l = N["aurc_cifar100-resnet18-ls0.1_p0.3"]
chk("(${}\\%$ against $9.13", round(l["pre_n"]["1"], 2), "selective_prediction_cifar.csv LS pre_n n=1", "{:.2f}")
chk("against ${}\\%$). On", round(l["T=1"]["1"], 2), "selective_prediction_cifar.csv LS T=1 n=1", "{:.2f}")
v = N["aurc_cifar100_p0.3"]
chk("(${}\\%$ against $25.1", round(min(v["post_n"]["50"], v["post_pool"]["50"]), 1), "selective_prediction_cifar.csv C100 VGG average n=50", "{:.1f}")
chk("against ${}\\%$ uncalibrated", round(v["T=1"]["50"], 1), "selective_prediction_cifar.csv C100 VGG T=1 n=50", "{:.1f}")
chk("and ${}\\%$ for the budget-aware per-pass", round(v["pre_n"]["50"], 1), "selective_prediction_cifar.csv C100 VGG pre_n n=50", "{:.1f}")
rows.append((min(v["post_n"]["50"], v["post_pool"]["50"]) == min(v[k]["50"] for k in v), "C-100 VGG: average placement lowest AURC at 50", "selective_prediction_cifar.csv"))
chk("in {} of 30 setting", N["cifar_aurc_bud_worse_pairs"], "headline_intervals_cifar.csv aurc")
chk("of {} setting--budget pairs, by", N["cifar_aurc_pairs"], "headline_intervals_cifar.csv aurc")
chk("(e.g.\\ ${}\\%$ against $8.48", round(r["pre_n"]["1"], 2), "selective_prediction_cifar.csv", "{:.2f}")
chk("against ${}\\%$ on CIFAR-100 ResNet-18 at one", round(r["pre_pool"]["1"], 2), "selective_prediction_cifar.csv", "{:.2f}")
chk("better in {} of 15", N["core_aurc_bud_vs_pool_sig_better"], "headline_intervals.csv aurc")
rows.append((N["core_aurc_bud_vs_pool_sig_worse"] == 0, "core: budget-aware never significantly worse than pooled in AURC", "headline_intervals.csv aurc"))
# ---- 5.4 noise (ResNet) ----
acc = N["r2_noise_acc"]
for k in ["0.0", "0.1", "0.2", "0.5"]: chk("{}\\%", round(100 * acc[k], 1), "resnet2_noise_all.csv acc, level " + k, "{:.1f}")
chk("in all {} combinations", N["r2_noise_bud_beats_pool"], "resnet2_noise_all.csv (of %d)" % N["r2_noise_pairs"])
z = N["r2_noise"]
chk("level $0.5$: ${}$ against", z["ls0.0_lv0.5"]["pre_n"]["1"], "resnet2_noise ls0 lv0.5 pre_n n=1", "{:.2f}")
chk("against ${}$ uncalibrated)", z["ls0.0_lv0.5"]["T=1"]["1"], "resnet2_noise ls0 lv0.5 T=1 n=1", "{:.2f}")
chk("(one pass: ${}$ against", z["ls0.1_lv0.2"]["pre_n"]["1"], "resnet2_noise ls0.1 lv0.2 pre_n", "{:.2f}")
chk("against ${}$ at level $0.2$", z["ls0.1_lv0.2"]["T=1"]["1"], "resnet2_noise ls0.1 lv0.2 T=1", "{:.2f}")
chk("${}$ against $5.12$", z["ls0.1_lv0.5"]["pre_n"]["1"], "resnet2_noise ls0.1 lv0.5 pre_n", "{:.2f}")
chk("against ${}$ at level $0.5$)", z["ls0.1_lv0.5"]["T=1"]["1"], "resnet2_noise ls0.1 lv0.5 T=1", "{:.2f}")
helped = all(z[f"ls0.0_lv{lv}"][vv][n] < z[f"ls0.0_lv{lv}"]["T=1"][n] for lv in ["0.1", "0.2", "0.5"] for vv in ["pre_pool", "pre_n", "post_n"] for n in ["1", "5", "50"])
rows.append((helped, "ResNet without LS: calibration helped at every level (all variants, n=1,5,50)", "resnet2_noise_all.csv"))
hurt = all(z[f"ls0.1_lv{lv}"][vv][n] > z[f"ls0.1_lv{lv}"]["T=1"][n] for lv in ["0.2", "0.5"] for vv in ["pre_pool", "pre_n", "post_n"] for n in ["1", "5", "50"])
rows.append((hurt, "ResNet with LS: calibration worse than none from level 0.2 (all variants, n=1,5,50)", "resnet2_noise_all.csv"))
# Table 1
t = N["r2_ls0"]["nll"]; u = N["r2_ls01"]["nll"]
for lab, vv in [("NLL, $T=1$", "T=1"), ("NLL, each pass, pooled", "pre_pool"), ("NLL, each pass, budget-aware", "pre_n"), ("NLL, average, pooled", "post_pool"), ("NLL, average, budget-aware", "post_n")]:
    line = lab + " & " + " & ".join("%.3f" % t[vv][n] for n in ["1", "5", "50"]) + " & " + " & ".join("%.3f" % u[vv][n] for n in ["1", "5", "50"])
    rows.append((line in flat, "Table 1: " + line, "resnet2_placement_wide.csv"))
line = "$T$, each pass, budget-aware & " + " & ".join("%.2f" % N["r2_ls0"]["T_pre_n"][n] for n in ["1", "5", "50"]) + " & " + " & ".join("%.2f" % N["r2_ls01"]["T_pre_n"][n] for n in ["1", "5", "50"])
rows.append((line in flat, "Table 1: " + line, "resnet2_placement_wide.csv"))
rows.append(("\\multicolumn{3}{c}{%.2f} & \\multicolumn{3}{c}{%.2f}" % (N["r2_ls0"]["T_post_pool"], N["r2_ls01"]["T_post_pool"]) in flat, "Table 1: average pooled T", "resnet2_placement_wide.csv"))
# carried-over noise and convergence numbers in rewritten text
nz = R("noise_placement_all.csv"); nz = nz[(nz.fit == "clean") & (nz.n == 5)].groupby(["setting", "noise", "variant"]).nll.mean()
for lv, a_, b_ in [(0.0, "0.587", "0.641"), (0.5, "1.72", "2.30"), (1.0, "6.46", "9.11")]:
    key = [k for k in nz.index.levels[0] if "mlp" in k][0]
    pa, pb = nz[(key, lv, "pre_n")], nz[(key, lv, "pre_pool")]; ok = (("%.3f" % pa if lv == 0 else "%.2f" % pa) == a_) and (("%.3f" % pb if lv == 0 else "%.2f" % pb) == b_)
    rows.append((ok and a_ in flat and b_ in flat, "noise MLP level %g: %s against %s (data %.3f, %.3f)" % (lv, a_, b_, pa, pb), "noise_placement_all.csv, clean fit, n=5"))
key = [k for k in nz.index.levels[0] if k.startswith("mnist1d") and "mlp" not in k][0]
vals = (nz[(key, 0.5, "T=1")], nz[(key, 0.5, "pre_n")], nz[(key, 0.5, "pre_pool")])
rows.append((("%.2f, %.2f, %.2f" % vals) == "1.52, 2.21, 4.41", "noise CNN level 0.5: 1.52 / 2.21 / 4.41 (data %.2f, %.2f, %.2f)" % vals, "noise_placement_all.csv"))
uc = R("uncertainty_convergence_passes.csv"); gu = uc.groupby(["regime", "variant"]).n_corr95.mean()
for reg, vv, txt in [("digits_p0.3", "calibrated, each pass", "3.0"), ("digits_p0.3", "uncalibrated", "8.1"), ("digits_p0.3", "calibrated, average", "6.4"), ("mnist1d-mlp_p0.2", "calibrated, each pass", "9.4"), ("mnist1d-mlp_p0.2", "calibrated, average", "8.7"), ("mnist1d-mlp_p0.2", "uncalibrated", "8.1"), ("mnist1d_p0.3", "calibrated, each pass", "55"), ("mnist1d_p0.3", "uncalibrated", "21.5"), ("mnist1d_p0.3", "calibrated, average", "23")]:
    val = gu[(reg, vv)]; shown = ("%.0f" % val) if txt in ("55", "23") else ("%.1f" % val)
    rows.append((shown == txt, "convergence %s %s: %s (data %.2f)" % (reg, vv, txt, val), "uncertainty_convergence_passes.csv"))
# tables generated from data: regenerate and compare
before = {f: open(os.path.join(paper, f)).read() for f in ["tab_v3_place.tex", "tab_v3_intervals.tex", "tab_v3_cifar.tex"]}
subprocess.run([sys.executable, os.path.join(here, "make_v3_numbers.py"), paper], capture_output=True)
for f, s in before.items(): rows.append((open(os.path.join(paper, f)).read() == s, "table file %s regenerated identically from the result files" % f, "make_v3_numbers.py"))

ok = sum(r[0] for r in rows)
with open(os.path.join(here, "number_audit.txt"), "w") as fh:
    fh.write("Number audit of paper_v3.tex, %d checks, %d match, %d mismatch or not found\n" % (len(rows), ok, len(rows) - ok))
    fh.write("Passages carried over unchanged from paper_v2 (appendices A-D, the uncertainty-vs-passes paragraph, Proposition 1) are not re-audited here except where listed.\n\n")
    for good, txt, src in rows: fh.write(("OK    " if good else "CHECK ") + txt + "    <- " + src + "\n")
print(ok, "of", len(rows)); [print("CHECK", t, "<-", s) for g, t, s in rows if not g]
