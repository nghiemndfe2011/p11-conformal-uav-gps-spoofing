"""
P11 - Step 9: S0b, a blocked random split with purging (leakage check for S0).

Why: with 5 s windows and a 2.5 s step, neighbouring windows overlap by half. In the
plain random split S0, a test window can share half its samples with a training window.
S0b removes this by splitting each flight in contiguous time blocks and purging training
windows that overlap a calibration or test window of the same flight.

Design (fixed before running):
  * Within each flight, consecutive windows with the same label form a "run"
    (benign flights: one run; spoofing flights: benign / spoof / benign runs).
  * Each run is cut into 5 contiguous blocks of near-equal size. Per seed, the 5 blocks
    are randomly assigned 3 -> train, 1 -> calibration, 1 -> test. This keeps the class
    mix of S0 (60/20/20) while keeping time blocks intact.
  * Purge: a training window is dropped if its interval [t_start, t_end) overlaps any
    calibration or test window of the same flight. Calibration and test are not purged,
    so their sizes match S0.
  * Same pool, models, feature families, seeds and alphas as p11_03_conformal.py.

Usage:
  python p11_09_s0_blocked.py --windows windows.csv --out results --seeds 10
Writes: s0_blocked_metrics.csv (per seed), s0_blocked_summary.csv (mean, 2.5-97.5%).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from p11_03_conformal import (CLASSES, evaluate, feature_sets, fit_predict, load,
                              pred_sets, thresholds)

N_BLOCKS, N_TRAIN, N_CAL = 5, 3, 1


def runs_and_blocks(pool):
    """Return an integer block id per window (unique across the pool)."""
    block = np.full(len(pool), -1)
    nxt = 0
    for fid, g in pool.groupby("flight_id", sort=False):
        g = g.sort_values("t_start_s")
        lab = g["label"].to_numpy()
        run_id = np.concatenate([[0], np.cumsum(lab[1:] != lab[:-1])])
        for r in np.unique(run_id):
            pos = g.index[run_id == r]
            for part in np.array_split(pos, N_BLOCKS):
                if len(part):
                    block[pool.index.get_indexer(part)] = nxt
                nxt += 1
    return block


def blocked_split(pool, block, seed):
    """Assign blocks of each run to train/cal/test, then purge train windows."""
    rng = np.random.default_rng(seed)
    role = np.empty(len(pool), dtype=object)
    # blocks are numbered consecutively in groups of N_BLOCKS per run
    for start in range(0, block.max() + 1, N_BLOCKS):
        ids = np.arange(start, start + N_BLOCKS)
        perm = rng.permutation(ids)
        for b, r in zip(perm, ["train"] * N_TRAIN + ["cal"] * N_CAL + ["test"] * (N_BLOCKS - N_TRAIN - N_CAL)):
            role[block == b] = r
    # purge training windows that overlap cal/test windows of the same flight
    keep = np.ones(len(pool), bool)
    fl = pool["flight_id"].to_numpy()
    t0, t1 = pool["t_start_s"].to_numpy(), pool["t_end_s"].to_numpy()
    for f in np.unique(fl):
        m = fl == f
        ev = np.where(m & (role != "train"))[0]
        tr = np.where(m & (role == "train"))[0]
        if len(ev) == 0:
            continue
        for i in tr:
            if np.any((t0[ev] < t1[i]) & (t0[i] < t1[ev])):
                keep[i] = False
    tr = np.where((role == "train") & keep)[0]
    cal = np.where(role == "cal")[0]
    te = np.where(role == "test")[0]
    return tr, cal, te, int((~keep).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "xgb"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2])
    a = ap.parse_args()

    w = load(a.windows)
    fsets = feature_sets(w)
    sim_mask = (w.setting == "sim") & w.label.isin(CLASSES)
    spoof_af = sorted(w.loc[sim_mask & (w.label == "gps_spoof"), "airframe"].unique())
    pool = w[sim_mask & w.airframe.isin(spoof_af + ["PX4-H480-SITL"])]
    y = pool["label"].map({"benign": 0, "gps_spoof": 1}).to_numpy()
    block = runs_and_blocks(pool)

    rows = []
    for seed in range(a.seeds):
        tr, cal, te, n_purged = blocked_split(pool, block, seed)
        for fs, cols in fsets.items():
            X = pool[cols].to_numpy()
            for mdl in a.models:
                pc, pt = fit_predict(mdl, seed, X[tr], y[tr], X[cal], X[te])
                for alpha in a.alphas:
                    for meth in ("split", "mondrian"):
                        q = thresholds(pc, y[cal], alpha, meth)
                        r = evaluate(pt, y[te], pred_sets(pt, q))
                        r.update(scenario="S0b", fold="blocked", seed=seed, features=fs, model=mdl,
                                 method=meth, alpha=alpha, n_train=len(tr), n_purged=n_purged,
                                 n_cal_spoof=int((y[cal] == 1).sum()), q_benign=q[0], q_spoof=q[1])
                        rows.append(r)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "s0_blocked_metrics.csv", index=False)

    keys = ["scenario", "features", "model", "method", "alpha"]
    mets = ["coverage", "cov_benign", "cov_gps_spoof", "empty_rate", "both_rate",
            "macro_f1", "auroc", "ece", "n_cal_spoof", "n_test_spoof", "n_purged"]
    g = df.groupby(keys)[mets]
    s = g.mean().add_suffix("_mean").join(g.quantile(0.025).add_suffix("_lo")).join(
        g.quantile(0.975).add_suffix("_hi")).reset_index()
    s.to_csv(out / "s0_blocked_summary.csv", index=False)
    print(s[s.method == "mondrian"][keys + ["cov_benign_mean", "cov_gps_spoof_mean", "auroc_mean",
                                            "n_cal_spoof_mean", "n_test_spoof_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
