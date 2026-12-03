"""
P11 – F3: is the empty-set rate a label-free warning of lost coverage?

Unit of analysis: (scenario S1 fold = held-out airframe, model, feature set, alpha), Mondrian,
averaged over seeds. For each unit:
  empty_rate     share of TARGET windows whose prediction set is empty (needs no labels)
  nonsingleton   empty + both-label sets (also label-free)
  cov_gap        (1 - alpha) - class-wise coverage (benign, spoof, and the worse of the two)
Reports Spearman correlations (with permutation p-values) and a scatter plot.

Usage: python p11_04_shift_signal.py --metrics {P11}/results/conf_v1/metrics.csv --out {P11}/results/conf_v1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def perm_p(x, y, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    obs = spearmanr(x, y).statistic
    null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(n)])
    return obs, float((np.abs(null) >= abs(obs)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--perm", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    m = pd.read_csv(a.metrics)
    m = m[(m.scenario == "S1") & (m.method == "mondrian")].copy()
    m["nonsingleton"] = m["empty_rate"] + m["both_rate"]
    u = m.groupby(["fold", "model", "features", "alpha"])[
        ["empty_rate", "nonsingleton", "cov_benign", "cov_gps_spoof", "auroc"]].mean().reset_index()
    u["gap_benign"] = (1 - u.alpha) - u.cov_benign
    u["gap_spoof"] = (1 - u.alpha) - u.cov_gps_spoof
    u["gap_worst"] = u[["gap_benign", "gap_spoof"]].max(axis=1)
    u.to_csv(out / "f3_units.csv", index=False)

    rows = []
    for subset, d in [("all units", u), ("tree models (rf, xgb)", u[u.model.isin(["rf", "xgb"])]),
                      ("lr only", u[u.model == "lr"]), ("gps features", u[u.features == "gps"])]:
        for sig in ("empty_rate", "nonsingleton", "auroc"):
            for gap in ("gap_benign", "gap_spoof", "gap_worst"):
                r, p = perm_p(d[sig].to_numpy(), d[gap].to_numpy(), a.perm)
                rows.append({"subset": subset, "n_units": len(d), "signal": sig, "gap": gap,
                             "spearman": round(r, 3), "perm_p": round(p, 4)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "f3_correlations.csv", index=False)
    print(res.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    marks = {"lr": "o", "rf": "s", "xgb": "^"}
    cols = {"gps": "#1f77b4", "dyn": "#d62728", "all": "#2ca02c"}
    for ax, sig in zip(axes, ("empty_rate", "nonsingleton")):
        for (md, fs), d in u.groupby(["model", "features"]):
            ax.scatter(d[sig], d["gap_benign"], marker=marks[md], color=cols[fs], s=28, alpha=0.8,
                       label=f"{fs}/{md}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(f"{sig} on target airframe (label-free)")
        ax.set_ylabel("benign coverage gap = (1-alpha) - coverage")
    axes[1].legend(fontsize=6, ncol=3)
    fig.suptitle("S1 leave-one-airframe-out, Mondrian; one point = fold x model x features x alpha", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "f3_empty_vs_gap.png", dpi=130)
    print(f"\nSaved f3_units.csv, f3_correlations.csv, f3_empty_vs_gap.png in {out}")


if __name__ == "__main__":
    main()
