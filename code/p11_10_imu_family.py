"""
P11 - Step 10: an inertial/attitude feature family ("imu") and its conformal coverage.

Why: reviewers asked whether inertial and attitude signals, not only GPS receiver and
actuator signals, carry a transferable spoofing signal.

Topic availability (checked on UAVAttackData.zip, 10/12/2026):
  * vehicle_attitude (quaternion) and vehicle_local_position (ax, ay, az) are present in every
    retained simulated flight and in the three real flights.
  * sensor_combined is missing from PLANE benign and TAIL spoofing; vehicle_angular_velocity
    is missing from TAIL spoofing. Using them would drop two of the eight simulated flights,
    so they are not used.

Signals per sample:
  roll, pitch          from the attitude quaternion q = [w, x, y, z] (PX4 convention)
  yaw_rate             time derivative of the unwrapped yaw angle (rad/s)
  ax, ay, az           EKF-estimated acceleration in the local NED frame (m/s^2)
Window features: mean, std, min, max, delta (last minus first) of each signal, on the same
windows as windows.csv (time origin = first GPS sample of the flight). 6 signals x 5 = 30.

Input subset: imu_raw_subset.csv.gz, columns folder, topic (att | lpos | gps), timestamp,
q[0..3] (att), ax, ay, az (lpos). It holds only these columns of the dataset's own CSVs
(vehicle_attitude_0, vehicle_local_position_0, vehicle_gps_position_0).

Families evaluated: imu, and gps+imu. Scenarios: S0, S1, S1r, S3a, S3ar (p11_03) and S0b (p11_09).

Usage:
  python p11_10_imu_family.py --windows windows.csv --zip UAVAttackData.zip --out results
  (or --subset imu_raw_subset.csv.gz if the subset was already extracted)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import p11_03_conformal as conf
import p11_09_s0_blocked as blk

SIGNALS = ["roll", "pitch", "yaw_rate", "ax", "ay", "az"]
BASE_FEATURE_SETS = conf.feature_sets  # original gps/dyn/all definition


def subset_from_zip(zip_path, out_path):
    """Extract the columns used here from UAVAttackData.zip into a gzip CSV."""
    import io
    import zipfile
    spec = {"vehicle_attitude_0.csv": ("att", ["timestamp", "q[0]", "q[1]", "q[2]", "q[3]"]),
            "vehicle_local_position_0.csv": ("lpos", ["timestamp", "ax", "ay", "az"]),
            "vehicle_gps_position_0.csv": ("gps", ["timestamp"])}
    parts = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            folder, _, base = name.rpartition("/")
            hit = [k for k in spec if base.endswith(k)]
            if not hit or "HITL" in folder or "Ping" in folder or "Processed" in folder:
                continue
            topic, cols = spec[hit[0]]
            df = pd.read_csv(io.BytesIO(z.read(name)), usecols=cols)
            df.insert(0, "topic", topic)
            df.insert(0, "folder", folder)
            parts.append(df)
    pd.concat(parts).to_csv(out_path, index=False, compression="gzip")
    return out_path


def signals(sub):
    att = sub[sub.topic == "att"].sort_values("timestamp")
    w, x, y, z = (att[f"q[{i}]"].to_numpy(float) for i in range(4))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    t = att["timestamp"].to_numpy(float)
    dt = np.diff(t) / 1e6
    yr = np.concatenate([[np.nan], np.diff(yaw) / np.where(dt > 0, dt, np.nan)])
    a = pd.DataFrame({"timestamp": t, "roll": roll, "pitch": pitch, "yaw_rate": yr})
    lp = sub[sub.topic == "lpos"].sort_values("timestamp")[["timestamp", "ax", "ay", "az"]]
    return a, lp


def stats(v):
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return [np.nan] * 5
    return [v.mean(), v.std(), v.min(), v.max(), v[-1] - v[0]]


def build(windows, subset):
    w = pd.read_csv(windows, low_memory=False)
    raw = pd.read_csv(subset, low_memory=False)
    feats = []
    for fid, sub in raw.groupby("folder"):
        gps = sub[sub.topic == "gps"]
        if gps.empty or fid not in set(w.flight_id):
            continue
        t0 = gps["timestamp"].min()
        att, lp = signals(sub)
        ww = w[w.flight_id == fid]
        for idx, r in ww.iterrows():
            a0, a1 = t0 + r.t_start_s * 1e6, t0 + r.t_end_s * 1e6
            row = {"_idx": idx}
            for df, cols, topic in ((att, ["roll", "pitch", "yaw_rate"], "att"), (lp, ["ax", "ay", "az"], "lpos")):
                seg = df[(df.timestamp >= a0) & (df.timestamp < a1)]
                for c in cols:
                    for s, v in zip(("mean", "std", "min", "max", "delta"), stats(seg[c].to_numpy(float))):
                        row[f"imu__{topic}__{c}__{s}"] = v
            feats.append(row)
    f = pd.DataFrame(feats).set_index("_idx")
    return w.join(f)


def imu_sets(w):
    base = BASE_FEATURE_SETS(w)
    sim, live = w[w.setting == "sim"], w[w.setting == "live"]
    cand = [c for c in w.columns if c.startswith("imu__")]
    imu = [c for c in cand if sim[c].notna().all() and live[c].notna().all() and sim[c].nunique() > 1]
    return {"imu": imu, "gps+imu": base["gps"] + imu}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--subset", help="imu_raw_subset.csv.gz (made from --zip if absent)")
    ap.add_argument("--zip", help="UAVAttackData.zip, used to build the subset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    subset = a.subset or subset_from_zip(a.zip, out / "imu_raw_subset.csv.gz")
    wi = build(a.windows, subset)
    wpath = out / "windows_imu.csv"
    wi.to_csv(wpath, index=False)

    # evaluate only the new families with the unchanged pipeline
    conf.feature_sets = imu_sets
    blk.feature_sets = imu_sets
    fs = imu_sets(conf.load(wpath))
    print({k: len(v) for k, v in fs.items()}, flush=True)

    ns = argparse.Namespace(windows=str(wpath), seeds=a.seeds, models=["lr", "rf", "xgb"],
                            alphas=[0.1, 0.2], cal_frac=0.25, recal_frac=0.10)
    df, timeline, _, _ = conf.run(ns)
    df.to_csv(out / "imu_metrics.csv", index=False)
    conf.summarise(df).to_csv(out / "imu_summary.csv", index=False)

    import sys
    sys.argv = ["p11_09", "--windows", str(wpath), "--out", str(out / "imu_s0b"), "--seeds", str(a.seeds)]
    blk.main()


if __name__ == "__main__":
    main()
