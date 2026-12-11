"""
P11 - Step 11: exact (Clopper-Pearson) 95% intervals for pooled class-wise coverage.

For each scenario x family x model x alpha (Mondrian), covered windows are pooled over the
folds within a seed, averaged over seeds and rounded to an integer count k out of n.
The intervals treat windows as independent, so they are narrower than the true uncertainty.
The paper reports the S1 spoofing intervals (n = 48: 12 spoofing windows per held-out airframe).
Benign counts are pooled by window, so they weight airframes by flight length and differ
from the fold-averaged benign coverage in Table 2; they are written out but not reported.

Usage:
  python p11_11_clopper_pearson.py --metrics results/metrics.csv --out results
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import beta


def cp(k, n, a=0.05):
    k, n = int(round(k)), int(round(n))
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return k, n, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    m = pd.read_csv(a.metrics)
    mm = m[(m.method == "mondrian") & (m.scenario.isin(["S0", "S1"]))].copy()
    mm["k_spoof"] = mm.cov_gps_spoof * mm.n_test_spoof
    mm["n_benign"] = mm.n_test - mm.n_test_spoof
    mm["k_benign"] = mm.cov_benign * mm.n_benign
    keys = ["scenario", "features", "model", "alpha"]
    g = mm.groupby(keys + ["seed"])[["k_spoof", "n_test_spoof", "k_benign", "n_benign"]].sum().reset_index()
    h = g.groupby(keys)[["k_spoof", "n_test_spoof", "k_benign", "n_benign"]].mean().reset_index()
    rows = []
    for _, r in h.iterrows():
        ks, ns, ls, hs = cp(r.k_spoof, r.n_test_spoof)
        kb, nb, lb, hb = cp(r.k_benign, r.n_benign)
        rows.append(dict(scenario=r.scenario, features=r.features, model=r.model, alpha=r.alpha,
                         k_spoof=ks, n_spoof=ns, cp_spoof_lo=ls, cp_spoof_hi=hs,
                         k_benign=kb, n_benign=nb, cp_benign_lo=lb, cp_benign_hi=hb))
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clopper_pearson.csv", index=False)
    print(df[(df.scenario == "S1") & (df.alpha == 0.1)][["features", "model", "k_spoof", "n_spoof",
          "cp_spoof_lo", "cp_spoof_hi"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
