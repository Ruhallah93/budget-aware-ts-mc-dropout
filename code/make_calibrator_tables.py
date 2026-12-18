"""Aggregate <run>_calibrators.csv files: mean over test subsets within a run, then mean over runs (seeds).

    python make_calibrator_tables.py summaries_calibrators
Writes calibrators_all.csv, calibrators_summary.csv and calibrators_failures.csv next to this script.
"""
import glob, os, sys
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "summaries_calibrators"
here = os.path.dirname(os.path.abspath(__file__))
files = sorted(f for f in glob.glob(os.path.join(src, "*_calibrators.csv")))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv(os.path.join(here, "calibrators_all.csv"), index=False)
M = ["nll", "ece", "acc", "auroc_H", "r_H", "distinct_conf"]
per_run = df.groupby(["regime", "run", "method", "fit", "n"], as_index=False)[M].mean()
summ = per_run.groupby(["regime", "method", "fit", "n"]).agg(**{m: (m, "mean") for m in M}, **{m + "_sd": (m, "std") for m in ["nll", "ece", "auroc_H"]},
                                                           runs=("run", "nunique")).reset_index()
summ.to_csv(os.path.join(here, "calibrators_summary.csv"), index=False)
fl = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(src, "*_calibrators_failures.csv")))]
fails = pd.concat(fl, ignore_index=True) if fl else pd.DataFrame()
fails.to_csv(os.path.join(here, "calibrators_failures.csv"), index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 250)
    order = ["none", "TS", "LC", "BC", "HB", "IR", "ENIR", "BBQ"]
    for reg in sorted(summ.regime.unique()):
        for n in [1, 5, 50]:
            s = summ[(summ.regime == reg) & (summ.n == n)].copy()
            s["method"] = pd.Categorical(s["method"], order, ordered=True)
            print(f"\n=== {reg}  n={n} ===")
            print(s.sort_values(["method", "fit"])[["method", "fit", "nll", "ece", "acc", "auroc_H", "r_H", "distinct_conf", "runs"]].round(4).to_string(index=False))
    print("\nfailures:", len(fails))
    if len(fails): print(fails.groupby(["run", "method", "fit"]).size().to_string())
