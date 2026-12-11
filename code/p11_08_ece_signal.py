"""
P11 – ECE and macro-F1 as shift signals (Sections 5.1 and 5.4).

Uses the same S1 units as p11_04_shift_signal.py (Mondrian; fold x model x feature family x alpha,
averaged over seeds; n = 72) and relates ECE, macro-F1 and the empty-set rate to the benign
coverage gap, (1 - alpha) - benign coverage, by Spearman correlation with permutation p-values.

Output (--out): ece_units_S1.csv, ece_correlations.csv

Usage: python p11_08_ece_signal.py --metrics results/conf_v1/metrics.csv --out results/conf_v1 --perm 5000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def perm_test(x, y, n, rng):
    r = spearmanr(x, y).statistic
    hits = sum(abs(spearmanr(rng.permutation(x), y).statistic) >= abs(r) for _ in range(n))
    return r, (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--perm", type=int, default=5000)
    a = ap.parse_args()

    m = pd.read_csv(a.metrics)
    u = (m[(m.scenario == "S1") & (m.method == "mondrian")]
         .groupby(["fold", "model", "features", "alpha"])[["cov_benign", "empty_rate", "ece", "macro_f1", "auroc"]]
         .mean().reset_index())
    u["gap"] = (1 - u.alpha) - u.cov_benign

    rng = np.random.default_rng(0)
    rows = []
    subsets = {"all": u, "trees": u[u.model.isin(["rf", "xgb"])], "gps": u[u.features == "gps"]}
    for name, sub in subsets.items():
        for sig in ["ece", "empty_rate", "macro_f1", "auroc"]:
            r, p = perm_test(sub[sig].to_numpy(), sub.gap.to_numpy(), a.perm, rng)
            rows.append(dict(subset=name, n=len(sub), signal=sig, spearman=r, perm_p=p))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    u.to_csv(out / "ece_units_S1.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(out / "ece_correlations.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
