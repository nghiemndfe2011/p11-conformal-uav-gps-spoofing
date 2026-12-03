"""
P11 – Step 3: windowing + rule-based labelling of the Whelan UAV Attack Dataset.

Decisions (approved 02/12/2026, see claude/77-P11-data-card-whelan.md):
  * Task = GPS attack detection: benign vs gps_spoof (train). Ping DoS flights are skipped.
  * Live GPS jamming = unseen attack (test only).
  * Variables used to derive a label are NEVER used as features.

Labelling rules (thresholds are CLI arguments; check the plots before freezing them)
  sim  gps_spoof : haversine(GPS, ground truth) > --spoof_m                    [source: groundtruth]
                   fallback if no ground truth: haversine(GPS, EKF) > --spoof_m  [source: gps_vs_ekf]
  sim  benign    : all windows benign; fraction above the spoof threshold is reported as label noise
  live gps_spoof : haversine(GPS, median GPS of first --ref_s seconds) > --live_jump_m
                   OR haversine(GPS, spoof target) < --live_jump_m             [source: jump]
  live gps_jam   : fix_type < 3 OR satellites_used < --jam_sat_frac * baseline [source: fix_sats]
  live benign    : all windows benign

Windows: --win_s seconds, step --step_s; first/last --trim_s seconds of each flight dropped.
Window label = attack class if >= --min_attack_frac of its GPS samples are attack, benign if 0,
otherwise 'mixed' (kept in the file, excluded from training/calibration by default).

Features (window statistics: mean, std, min, max, delta) by family:
  gps : vehicle_gps_position quality/velocity fields (NOT lat/lon/alt, fix_type, satellites_used)
  ekf : vehicle_global_position eph/epv/vel, ekf_gps_drift, derived gps_ekf_dist
  dyn : vehicle_attitude_setpoint, actuator_outputs
  + sample counts per topic (n_gps, n_ekf)

Outputs (--out): windows.csv, flights_summary.csv, label_noise.csv, plots/<flight>.png, run_config.json

Usage (Colab):
  !python {P11}/code/p11_02_windows.py --root /content/p11_check/whelan_extracted \
        --zip {P11}/raw/UAVAttackData.zip --out /content/p11_win
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SPOOF_TARGET = (30.286502, 120.032669)  # broadcast coordinate stated on the dataset page

GPS_EXCLUDE = {"timestamp", "time_utc_usec", "lat", "lon", "alt", "alt_ellipsoid", "fix_type",
               "satellites_used", "timestamp_time_relative", "heading_offset", "vel_ned_valid"}
EKF_EXCLUDE = {"timestamp", "lat", "lon", "alt", "alt_ellipsoid", "delta_alt", "terrain_alt",
               "terrain_alt_valid", "dead_reckoning", "lat_lon_reset_counter", "alt_reset_counter",
               "pos_d_deriv"}
FAMILY_TOPICS = {
    "gps": ["vehicle_gps_position"],
    "ekf": ["vehicle_global_position", "ekf_gps_drift"],
    "dyn": ["vehicle_attitude_setpoint", "actuator_outputs"],
}
COND_MAP = [("benign", "benign"), ("normal", "benign"), ("jamming", "gps_jam"),
            ("spoofing", "gps_spoof"), ("ping dos", "dos"), ("dos", "dos")]


# ------------------------------------------------------------------ helpers
def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def condition_of(name):
    low = name.lower()
    for k, c in COND_MAP:
        if k in low:
            return c
    return "?"


def load_topic(folder: Path, topic: str, inst: int = 0):
    """Return the CSV for <topic>_<inst> (largest file if several), or None."""
    cands = [p for p in folder.glob(f"*_{topic}_{inst}.csv")]
    if not cands:
        return None
    df = pd.read_csv(max(cands, key=lambda p: p.stat().st_size), low_memory=False)
    if "timestamp" not in df:
        return None
    return df.sort_values("timestamp").reset_index(drop=True)


def numeric_cols(df, exclude):
    return [c for c in df.columns if c not in exclude and not c.startswith("ref_")
            and "reset" not in c and pd.api.types.is_numeric_dtype(df[c])]


def to_deg(series):
    """Older PX4 logs store lat/lon as int * 1e7."""
    s = series.astype(float)
    return s / 1e7 if s.abs().median() > 1000 else s


def interp_to(t_src, v_src, t_dst):
    return np.interp(t_dst, t_src, v_src, left=np.nan, right=np.nan)


# ------------------------------------------------------------------ per flight
def label_samples(fl, gps, gt, ekf, a):
    """Per-GPS-sample attack flag + the signal used, for plotting."""
    t = gps["timestamp"].to_numpy()
    lat, lon = to_deg(gps["lat"]).to_numpy(), to_deg(gps["lon"]).to_numpy()
    cond, setting = fl["condition"], fl["setting"]
    signal, thr, source = np.zeros(len(t)), np.nan, "condition"

    if setting == "sim" and cond in ("gps_spoof", "benign"):
        if gt is not None:
            glat = interp_to(gt["timestamp"], to_deg(gt["lat"]), t)
            glon = interp_to(gt["timestamp"], to_deg(gt["lon"]), t)
            source = "groundtruth"
        elif ekf is not None:
            glat = interp_to(ekf["timestamp"], to_deg(ekf["lat"]), t)
            glon = interp_to(ekf["timestamp"], to_deg(ekf["lon"]), t)
            source = "gps_vs_ekf"
        else:
            return None, signal, thr, "no_reference"
        signal, thr = haversine_m(lat, lon, glat, glon), a.spoof_m
        flag = signal > thr
    elif setting == "live" and cond in ("gps_spoof", "benign"):
        t0 = t[0] + a.ref_s * 1e6
        base = (np.nanmedian(lat[t <= t0]), np.nanmedian(lon[t <= t0]))
        d_home = haversine_m(base[0], base[1], lat, lon)
        d_tgt = haversine_m(SPOOF_TARGET[0], SPOOF_TARGET[1], lat, lon)
        signal, thr, source = d_home, a.live_jump_m, "jump"
        flag = (d_home > thr) | (d_tgt < thr)
    elif setting == "live" and cond == "gps_jam":
        sats = gps["satellites_used"].to_numpy(dtype=float)
        base = np.nanmedian(sats[t <= t[0] + a.ref_s * 1e6])
        signal, thr, source = sats, a.jam_sat_frac * base, "fix_sats"
        flag = (gps["fix_type"].to_numpy() < 3) | (sats < thr)
    else:
        return None, signal, thr, "skipped"
    flag = np.where(np.isnan(signal), False, flag)
    return flag, signal, thr, source


def window_features(frames, t0, t1):
    feats = {}
    for fam, items in frames.items():
        for name, (df, cols) in items.items():
            w = df[(df["timestamp"] >= t0) & (df["timestamp"] < t1)]
            feats[f"n_{fam}_{name}"] = len(w)
            for c in cols:
                v = w[c].to_numpy(dtype=float)
                v = v[~np.isnan(v)]
                key = f"{fam}__{name}__{c}"
                if len(v) == 0:
                    for s in ("mean", "std", "min", "max", "delta"):
                        feats[f"{key}__{s}"] = np.nan
                    continue
                feats[f"{key}__mean"] = v.mean()
                feats[f"{key}__std"] = v.std()
                feats[f"{key}__min"] = v.min()
                feats[f"{key}__max"] = v.max()
                feats[f"{key}__delta"] = v[-1] - v[0]
    return feats


def process_flight(folder: Path, root: Path, a):
    rel = folder.relative_to(root).parts
    setting = "live" if rel[0].lower().startswith("live") else "sim"
    fl = {"flight_id": "/".join(rel), "setting": setting,
          "airframe": "S500-live" if setting == "live" else rel[1], "condition": condition_of(rel[-1])}
    if fl["condition"] in ("dos", "?"):
        return fl, None, None
    gps = load_topic(folder, "vehicle_gps_position")
    if gps is None:
        fl["status"] = "no_gps"
        return fl, None, None
    ekf = load_topic(folder, "vehicle_global_position")
    gt = load_topic(folder, "vehicle_global_position_groundtruth")

    flag, signal, thr, source = label_samples(fl, gps, gt, ekf, a)
    fl["label_source"] = source
    if flag is None:
        fl["status"] = source
        return fl, None, None

    # derived onboard feature: distance GPS <-> EKF estimate (relative, allowed)
    frames = {"gps": {}, "ekf": {}, "dyn": {}}
    g = gps.copy()
    if ekf is not None:
        elat = interp_to(ekf["timestamp"], to_deg(ekf["lat"]), g["timestamp"])
        elon = interp_to(ekf["timestamp"], to_deg(ekf["lon"]), g["timestamp"])
        g["gps_ekf_dist"] = haversine_m(to_deg(g["lat"]), to_deg(g["lon"]), elat, elon)
    frames["gps"]["vehicle_gps_position"] = (g, [c for c in numeric_cols(g, GPS_EXCLUDE) if c != "gps_ekf_dist"])
    if "gps_ekf_dist" in g:
        frames["ekf"]["gps_ekf"] = (g[["timestamp", "gps_ekf_dist"]], ["gps_ekf_dist"])
    if ekf is not None:
        frames["ekf"]["vehicle_global_position"] = (ekf, numeric_cols(ekf, EKF_EXCLUDE))
    for fam in ("ekf", "dyn"):
        for topic in FAMILY_TOPICS[fam]:
            if topic == "vehicle_global_position":
                continue
            df = load_topic(folder, topic)
            if df is not None:
                frames[fam][topic] = (df, numeric_cols(df, {"timestamp"}))

    t = gps["timestamp"].to_numpy()
    start, end = t[0] + a.trim_s * 1e6, t[-1] - a.trim_s * 1e6
    rows, w0 = [], start
    while w0 + a.win_s * 1e6 <= end:
        w1 = w0 + a.win_s * 1e6
        m = (t >= w0) & (t < w1)
        n = int(m.sum())
        frac = float(flag[m].mean()) if n else np.nan
        if n == 0:
            label = "no_gps"
        elif frac >= a.min_attack_frac and fl["condition"] != "benign":
            label = fl["condition"]
        elif frac == 0:
            label = "benign"
        else:
            label = "mixed"
        row = {**{k: fl[k] for k in ("flight_id", "setting", "airframe", "condition")},
               "t_start_s": round((w0 - t[0]) / 1e6, 2), "t_end_s": round((w1 - t[0]) / 1e6, 2),
               "label": label, "attack_frac": frac, "label_source": source}
        row.update(window_features(frames, w0, w1))
        rows.append(row)
        w0 += a.step_s * 1e6
    wdf = pd.DataFrame(rows)
    fl["status"] = "ok"
    fl["n_windows"] = len(wdf)
    fl["attack_sample_frac"] = float(flag.mean())
    trace = pd.DataFrame({"t_s": (t - t[0]) / 1e6, "signal": signal, "flag": flag, "thr": thr})
    return fl, wdf, trace


def plot_flight(fl, wdf, trace, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(trace["t_s"], trace["signal"], lw=0.8, color="#333")
    if not np.isnan(trace["thr"].iloc[0]):
        ax.axhline(trace["thr"].iloc[0], color="#c00", ls="--", lw=0.8, label="threshold")
    colors = {"gps_spoof": "#e66", "gps_jam": "#e9a23b", "mixed": "#bbb", "no_gps": "#88f"}
    for _, r in wdf.iterrows():
        if r["label"] in colors:
            ax.axvspan(r["t_start_s"], r["t_end_s"], color=colors[r["label"]], alpha=0.25, lw=0)
    ax.set_title(f"{fl['flight_id']}  [{fl['label_source']}]", fontsize=9)
    ax.set_xlabel("time since first GPS sample (s)")
    ax.set_ylabel({"groundtruth": "|GPS-GT| (m)", "gps_vs_ekf": "|GPS-EKF| (m)",
                   "jump": "|GPS-start| (m)", "fix_sats": "satellites"}.get(fl["label_source"], "signal"))
    if fl["label_source"] in ("groundtruth", "gps_vs_ekf", "jump"):
        ax.set_yscale("symlog", linthresh=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--zip")
    ap.add_argument("--out", default="p11_win")
    ap.add_argument("--win_s", type=float, default=5.0)
    ap.add_argument("--step_s", type=float, default=2.5)
    ap.add_argument("--trim_s", type=float, default=10.0)
    ap.add_argument("--ref_s", type=float, default=30.0)
    ap.add_argument("--spoof_m", type=float, default=10.0)
    ap.add_argument("--live_jump_m", type=float, default=1000.0)
    ap.add_argument("--jam_sat_frac", type=float, default=0.5)
    ap.add_argument("--min_attack_frac", type=float, default=0.5)
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    if not root.exists():
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(root)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    folders = sorted({p.parent for p in root.rglob("*.csv") if "processed" not in str(p).lower()})
    flights, wins, noise = [], [], []
    for f in folders:
        fl, wdf, trace = process_flight(f, root, a)
        flights.append(fl)
        if wdf is None:
            continue
        wins.append(wdf)
        safe = re.sub(r"[^A-Za-z0-9]+", "_", fl["flight_id"])[:80]
        plot_flight(fl, wdf, trace, out / "plots" / f"{safe}.png")
        if fl["condition"] == "benign":
            noise.append({"flight_id": fl["flight_id"], "label_source": fl["label_source"],
                          "frac_samples_above_thr": fl["attack_sample_frac"],
                          "max_signal": float(np.nanmax(trace["signal"]))})

    windows = pd.concat(wins, ignore_index=True) if wins else pd.DataFrame()
    windows.to_csv(out / "windows.csv", index=False)
    fdf = pd.DataFrame(flights)
    fdf.to_csv(out / "flights_summary.csv", index=False)
    pd.DataFrame(noise).to_csv(out / "label_noise.csv", index=False)
    with open(out / "run_config.json", "w") as fh:
        json.dump(vars(a), fh, indent=2)

    print(fdf.to_string(index=False))
    if len(windows):
        print("\nWindows per flight x label:")
        print(pd.crosstab(windows["flight_id"].str.slice(0, 60), windows["label"]).to_string())
        feat = [c for c in windows.columns if "__" in c]
        full = [c for c in feat if windows[c].notna().all()]
        print(f"\nFeature columns: {len(feat)} | with no missing value in any window: {len(full)}")
        for fam in ("gps", "ekf", "dyn"):
            print(f"  {fam}: {sum(c.startswith(fam + '__') for c in full)} complete columns")
    print(f"\nBenign label noise (fraction of samples above threshold):\n{pd.DataFrame(noise).to_string(index=False)}")
    print(f"\nOutputs in {out}")


if __name__ == "__main__":
    main()
