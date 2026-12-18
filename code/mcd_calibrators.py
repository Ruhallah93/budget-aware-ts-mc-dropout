"""Other post-hoc calibration methods at different MC-dropout pass budgets.

Methods (netcal implementations, as in Ahmadian et al., Knowledge-Based Systems 2024):
    LC  logistic calibration (Platt)      BC  beta calibration        TS  temperature scaling
    HB  histogram binning                 IR  isotonic regression     ENIR  ensemble of near isotonic regression
    BBQ Bayesian binning into quantiles
All are applied AFTER averaging: the calibrator maps the n-pass average probability vector to a calibrated one.
Two ways of fitting each method:
    pooled   fitted once on the average of all validation passes (the usual practice)
    budget   fitted on validation averages of exactly n passes (three random subsets, concatenated)

    python mcd_calibrators.py runs/digits_p0.3_s0.npz summaries
Writes <name>_calibrators.csv.
"""
import os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from mcd_analyze import softmax, entropy, ece, auroc, EPS

warnings.filterwarnings("ignore")
NG = [1, 2, 5, 10, 20, 50]


def enir_guarded():
    """netcal's ENIR with one change. netcal 1.4.0 drops the first model of the near-isotonic path (the exact fit to the
    labels) and then averages the rest; when a one-vs-rest class is already monotone in its confidence (for instance a
    perfectly separated class) the path has no further model, the list is empty and fit() raises
    'zero-size array to reduction operation minimum'. Here the first model is kept in that case only, so the class gets
    its (already isotonic) step fit. Whenever netcal's ENIR runs, this class returns the same model."""
    from netcal.binning import ENIR, NearIsotonicRegression
    from netcal import AbstractCalibration

    class ENIRGuarded(ENIR):
        def fit(self, X, y):
            X, y = AbstractCalibration.fit(self, X, y)
            if not self._is_binary_classification():
                self._multiclass_instances = self._create_one_vs_all_models(X, y, ENIRGuarded, self.score_function, self.quick_init)
                return self
            X = np.array(X[:, 1]) if len(X.shape) == 2 else np.array(X)
            X, y = self._sort_arrays(X, y)
            iso = NearIsotonicRegression(quick_init=self.quick_init, independent_probabilities=self.independent_probabilities)
            iso.fit(X, y); model_list = [iso]
            while iso is not None:
                iso = iso.get_next_model(); model_list.append(iso)
            model_list.pop()                                   # trailing None marks the end of the path
            if len(model_list) > 1: model_list.pop(0)          # netcal: discard the exact fit; kept only if it is the whole path
            self._model_scores, self._binning_models = self._elbow(X, y, model_list, self.score_function, alpha=0.001)
            return self
    return ENIRGuarded


def methods():
    from netcal.scaling import LogisticCalibration, BetaCalibration, TemperatureScaling
    from netcal.binning import HistogramBinning, IsotonicRegression, BBQ
    return {"TS": TemperatureScaling, "LC": LogisticCalibration, "BC": BetaCalibration, "HB": HistogramBinning,
            "IR": IsotonicRegression, "ENIR": enir_guarded(), "BBQ": BBQ}


def apply(cal, P):
    Q = np.asarray(cal.transform(P), float)
    if Q.ndim == 1: Q = np.stack([1 - Q, Q], 1)
    Q = np.clip(Q, EPS, None); return Q / Q.sum(1, keepdims=True)       # one-vs-rest methods do not return normalised vectors


def run(path, out, reps=3, seed=0, only=None):
    d = np.load(path); name = os.path.basename(path)[:-4]; rng = np.random.default_rng(seed)
    Pv = softmax(d["val_logits"].astype(np.float64)); yv = d["y_val"]; Zt = d["test_logits"]; yt = d["y_test"]
    Nv, Nt = Pv.shape[1], Zt.shape[1]; at = np.arange(len(yt)); M = methods(); rows = []; fails = []
    idx_t = {n: [rng.choice(Nt, n, replace=False) for _ in range(reps)] for n in NG}
    Pt = {n: [softmax(Zt[:, i].astype(np.float64)).mean(1) for i in idx_t[n]] for n in NG}       # uncalibrated n-pass test averages
    Pt_all = softmax(Zt[:, :min(Nt, 1000)].astype(np.float64)).mean(1)
    def score(Q, n, method, fit, Href=None):
        H = entropy(Q); wrong = Q.argmax(1) != yt
        return dict(run=name, regime=name.rsplit("_s", 1)[0], method=method, fit=fit, n=n, nll=-np.log(Q[at, yt] + EPS).mean(), ece=ece(Q, yt),
                    acc=1 - wrong.mean(), auroc_H=auroc(H, wrong), r_H=np.corrcoef(H, Href)[0, 1] if Href is not None else np.nan,
                    distinct_conf=len(np.unique(np.round(Q.max(1), 6))) / len(Q))
    Href0 = entropy(Pt_all)
    for n in NG:
        for P in Pt[n]: rows.append(score(P, n, "none", "none", Href0))
    for m, cls in M.items():
        if only and m not in only: continue
        t0 = time.time()
        # the pooled fit and each budget fit are tried separately, so that one failure (netcal's ENIR stops on a
        # perfectly separated class) does not discard the fits that did work; every failure is logged
        try:
            pooled = cls(); pooled.fit(Pv.mean(1), yv); Href = entropy(apply(pooled, Pt_all))
            for n in NG:
                for P in Pt[n]: rows.append(score(apply(pooled, P), n, m, "pooled", Href))
        except Exception as e:
            fails.append(dict(run=name, method=m, fit="pooled", n=np.nan, error=type(e).__name__ + ": " + str(e)[:150]))
            print("  ", m, "pooled failed:", type(e).__name__, str(e)[:150], flush=True)
        for n in [k for k in NG if k <= Nv // 2]:
            sub = [Pv[:, rng.choice(Nv, n, replace=False)].mean(1) for _ in range(3)]      # drawn before the fit, so a failure leaves the random stream unchanged
            try:
                bud = cls(); bud.fit(np.concatenate(sub), np.concatenate([yv] * 3))
                for P in Pt[n]: rows.append(score(apply(bud, P), n, m, "budget"))
            except Exception as e:
                fails.append(dict(run=name, method=m, fit="budget", n=n, error=type(e).__name__ + ": " + str(e)[:150]))
                print("  ", m, "budget n=%d failed:" % n, type(e).__name__, str(e)[:150], flush=True)
        print("  ", m, "%.0f s" % (time.time() - t0), flush=True)
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/{name}_calibrators.csv", index=False)
    pd.DataFrame(fails, columns=["run", "method", "fit", "n", "error"]).to_csv(f"{out}/{name}_calibrators_failures.csv", index=False)
    return df


if __name__ == "__main__":
    df = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "summaries")
    print(df.groupby(["method", "fit", "n"])[["nll", "ece", "acc", "auroc_H"]].mean().round(4).to_string())
