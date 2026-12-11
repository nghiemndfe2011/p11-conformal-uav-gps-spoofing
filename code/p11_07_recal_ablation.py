"""
P11 – Re-calibration ablation (Section 5.4): is the weak S1r result at alpha = 0.20 caused by the
take-off segment or by the small size of the re-calibration set?

For each S1 fold (leave one airframe out) the benign Mondrian threshold is re-computed from the
benign windows of one of four target subsets, and the windows of that subset are removed from the
test set:
  first10   first 10% of each target flight (as in S1r)
  random10  the same number of windows per flight, drawn at random across the whole flight
  first20   first 20% of each target flight
  first30   first 30% of each target flight
The spoofing threshold is the source-calibrated one in every variant.

Outputs (--out): recal_ablation_metrics.csv (per seed and fold), recal_ablation_summary.csv

Usage: python p11_07_recal_ablation.py --windows results/win_v1/windows.csv --out results/recal_ablation
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def load_p11_03():
    spec = importlib.util.spec_from_file_location("p11_03", Path(__file__).resolve().parent / "p11_03_conformal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default="recal_ablation")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "xgb"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2])
    ap.add_argument("--cal_frac", type=float, default=0.25)
    a = ap.parse_args()

    p3 = load_p11_03()
    w = p3.load(a.windows)
    fsets = p3.feature_sets(w)
    y_all = w["label"].map({"benign": 0, "gps_spoof": 1}).fillna(-1).astype(int).to_numpy()
    sim = (w.setting == "sim") & w.label.isin(p3.CLASSES)
    spoof_af = sorted(w.loc[sim & (w.label == "gps_spoof"), "airframe"].unique())
    pool = w[sim & w.airframe.isin(spoof_af + ["PX4-H480-SITL"])]

    rows = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(1000 + seed)
        for fs, cols in fsets.items():
            for mdl in a.models:
                for af in spoof_af:
                    src, tgt = pool[pool.airframe != af], pool[pool.airframe == af]
                    ys, yt = y_all[src.index], y_all[tgt.index]
                    tr, cal = p3.split_train_cal(np.arange(len(src)), ys, a.cal_frac, seed)
                    xs = src[cols].to_numpy()
                    m = p3.make_model(mdl, seed)
                    m.fit(xs[tr], ys[tr])
                    pc, pt = m.predict_proba(xs[cal]), m.predict_proba(tgt[cols].to_numpy())
                    head10 = p3.time_head(tgt, 0.10)
                    variants = {"first10": head10, "first20": p3.time_head(tgt, 0.20),
                                "first30": p3.time_head(tgt, 0.30)}
                    rnd = np.zeros(len(tgt), bool)
                    for _, g in tgt.reset_index(drop=True).groupby("flight_id"):
                        k = int(head10[g.index].sum())
                        rnd[rng.choice(g.index.to_numpy(), k, replace=False)] = True
                    variants["random10"] = rnd
                    for vn, mask in variants.items():
                        rc, keep = mask & (yt == 0), ~mask
                        for alpha in a.alphas:
                            q = p3.thresholds(pc, ys[cal], alpha, "mondrian").copy()
                            q[0] = p3.qhat(1 - pt[rc][:, 0], alpha)
                            r = p3.evaluate(pt[keep], yt[keep], p3.pred_sets(pt[keep], q))
                            r.update(variant=vn, alpha=alpha, features=fs, model=mdl, fold=af,
                                     seed=seed, n_recal=int(rc.sum()))
                            rows.append(r)
        print(f"seed {seed} done")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "recal_ablation_metrics.csv", index=False)
    summ = (res.groupby(["features", "model", "variant", "alpha"])
               .agg(cov_benign=("cov_benign", "mean"), empty=("empty_rate", "mean"), n_recal=("n_recal", "mean"))
               .reset_index())
    summ.to_csv(out / "recal_ablation_summary.csv", index=False)
    print(summ.pivot_table(index=["features", "model", "alpha"], columns="variant", values="cov_benign").round(3))


if __name__ == "__main__":
    main()
