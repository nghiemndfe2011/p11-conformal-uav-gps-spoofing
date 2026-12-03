"""
P11 – Step 1: data inventory and go/no-go check (run on Google Colab).

Datasets
  W = Whelan et al., UAV Attack Dataset, IEEE DataPort, doi:10.21227/00dg-0d12 (CC BY 4.0)
      file: UAVAttackData.zip (~684 MB), PX4 .ulog + .csv (converted with pyulog ulog2csv)
  H = Hassler, Mughal, Ismail, Cyber-Physical Dataset for UAVs, IEEE DataPort,
      doi:10.21227/6f22-py65 (CC BY 4.0)
      file: Dataset_T-ITS.csv (~5.9 MB)

Go/no-go questions this script answers
  Q1  Can W be split by flight (one log = one flight)?           -> S1 for W
  Q2  Does W contain both simulated and live flights, benign+attack? -> S3 (sim -> live)
  Q3  Does H have a label column, and cyber vs physical columns?  -> RQ2
  Q4  Does H have a timestamp / flight / session column?          -> S1 for H
      (if not: S1 on H becomes contiguous time blocks or is dropped)

Usage in Colab
  from google.colab import drive; drive.mount('/content/drive')
  !pip -q install pyulog
  !python p11_01_data_check.py --whelan_zip /content/drive/MyDrive/P11/raw/UAVAttackData.zip \
        --hassler_csv /content/drive/MyDrive/P11/raw/Dataset_T-ITS.csv --out /content/drive/MyDrive/P11/check
Either argument may be omitted if that dataset is not downloaded yet.
"""
import argparse
import hashlib
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

LABEL_HINTS = ("label", "class", "attack", "target", "type")
TIME_HINTS = ("time", "timestamp", "date", "epoch")
ID_HINTS = ("flight", "session", "run", "log", "uav", "drone", "id")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def cols_matching(cols, hints):
    return [c for c in cols if any(h in c.lower() for h in hints)]


# ---------------------------------------------------------------- Whelan (W)
def check_whelan(zip_path, out_dir):
    report = {"file": str(zip_path), "sha256": sha256(zip_path)}
    extract_dir = Path(out_dir) / "whelan_extracted"
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        report["n_files"] = len(names)
        report["extensions"] = dict(Counter(Path(n).suffix.lower() for n in names))
        if not extract_dir.exists():
            z.extractall(extract_dir)
    report["extract_dir"] = str(extract_dir)

    # Directory tree (first 3 levels) so we can see the sim/live and benign/attack layout
    tree = Counter()
    for n in names:
        parts = Path(n).parts
        tree["/".join(parts[:3])] += 1
    report["tree_top3"] = dict(sorted(tree.items()))

    # One .ulog = one flight. Classify each flight by path keywords.
    ulogs = [n for n in names if n.lower().endswith(".ulg") or n.lower().endswith(".ulog")]
    flights = []
    for n in ulogs:
        low = n.lower()
        flights.append({
            "path": n,
            "setting": "live" if "live" in low else ("sim" if re.search(r"sim|sitl|hitl|gazebo", low) else "?"),
            "condition": ("gps_spoof" if "spoof" in low else
                          "gps_jam" if "jam" in low else
                          "dos" if re.search(r"dos|ping", low) else
                          "benign" if re.search(r"benign|normal|clean", low) else "?"),
        })
    fdf = pd.DataFrame(flights)
    report["n_ulog_flights"] = len(fdf)
    if len(fdf):
        report["flights_by_setting_condition"] = (
            fdf.groupby(["setting", "condition"]).size().rename("n").reset_index().to_dict("records"))
        fdf.to_csv(Path(out_dir) / "whelan_flights.csv", index=False)

    # Parse up to 3 ulogs: topics, duration, whether attack onset is marked anywhere
    try:
        from pyulog import ULog
        samples = []
        for n in ulogs[:3]:
            u = ULog(str(extract_dir / n))
            dur_s = (u.last_timestamp - u.start_timestamp) / 1e6
            samples.append({"path": n, "duration_s": round(dur_s, 1),
                            "n_topics": len(u.data_list),
                            "topics": sorted({d.name for d in u.data_list})[:40]})
        report["ulog_samples"] = samples
    except Exception as e:  # pyulog missing or parse error
        report["ulog_samples_error"] = repr(e)

    # CSV side: which topics exist per flight folder (ulog2csv writes <log>_<topic>_<i>.csv)
    csvs = [n for n in names if n.lower().endswith(".csv")]
    per_folder = defaultdict(int)
    topics = Counter()
    for n in csvs:
        per_folder[str(Path(n).parent)] += 1
        m = re.search(r"_(vehicle_[a-z_]+|sensor_[a-z_]+|estimator_[a-z_]+|actuator_[a-z_]+)_\d+\.csv$", n)
        if m:
            topics[m.group(1)] += 1
    report["n_csv"] = len(csvs)
    report["csv_folders"] = len(per_folder)
    report["top_csv_topics"] = topics.most_common(25)
    return report


# ---------------------------------------------------------------- Hassler (H)
def check_hassler(csv_path):
    report = {"file": str(csv_path), "sha256": sha256(csv_path)}
    df = pd.read_csv(csv_path, low_memory=False)
    report["shape"] = list(df.shape)
    report["columns"] = list(df.columns)
    report["dtypes"] = df.dtypes.astype(str).value_counts().to_dict()
    report["n_missing_cells"] = int(df.isna().sum().sum())
    report["n_duplicate_rows"] = int(df.duplicated().sum())

    label_cols = cols_matching(df.columns, LABEL_HINTS)
    report["label_candidates"] = label_cols
    report["label_counts"] = {c: df[c].value_counts(dropna=False).head(15).to_dict()
                              for c in label_cols if df[c].nunique() <= 50}
    report["time_candidates"] = cols_matching(df.columns, TIME_HINTS)
    report["id_candidates"] = [c for c in cols_matching(df.columns, ID_HINTS) if c not in label_cols]

    # Cyber vs physical: the paper reports 37 cyber + 16 physical features.
    # Network-like names -> cyber; flight-state-like names -> physical. Verify manually.
    cyber_re = re.compile(r"frame|wlan|ip|tcp|udp|mac|rssi|signal|channel|len|proto|port|retry|seq", re.I)
    phys_re = re.compile(r"gps|lat|lon|alt|roll|pitch|yaw|gyro|acc|mag|baro|battery|volt|current|speed|vel|imu|motor|rc", re.I)
    feat = [c for c in df.columns if c not in label_cols]
    report["n_cyber_like"] = sum(bool(cyber_re.search(c)) for c in feat)
    report["n_physical_like"] = sum(bool(phys_re.search(c)) for c in feat)
    report["unclassified_cols"] = [c for c in feat if not cyber_re.search(c) and not phys_re.search(c)][:40]
    return report


def go_no_go(w, h):
    out = []
    if w:
        n = w.get("n_ulog_flights", 0)
        settings = {r["setting"] for r in w.get("flights_by_setting_condition", [])}
        out.append(f"Q1 W flight split: {'GO' if n >= 6 else 'CHECK'} ({n} ulog flights)")
        out.append(f"Q2 W sim->live: {'GO' if {'sim', 'live'} <= settings else 'CHECK'} (settings found: {sorted(settings)})")
    if h:
        out.append(f"Q3 H label + cyber/physical: {'GO' if h['label_candidates'] and h['n_physical_like'] > 0 else 'CHECK'} "
                   f"(labels={h['label_candidates']}, cyber-like={h['n_cyber_like']}, physical-like={h['n_physical_like']})")
        has_t = bool(h["time_candidates"] or h["id_candidates"])
        out.append(f"Q4 H flight/time split: {'GO' if has_t else 'NO-GO -> S1 on H dropped or row-order blocks'} "
                   f"(time={h['time_candidates']}, id={h['id_candidates']})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whelan_zip")
    ap.add_argument("--hassler_csv")
    ap.add_argument("--out", default="p11_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    w = check_whelan(a.whelan_zip, a.out) if a.whelan_zip else None
    h = check_hassler(a.hassler_csv) if a.hassler_csv else None
    verdict = go_no_go(w, h)

    with open(Path(a.out) / "p11_data_check.json", "w") as f:
        json.dump({"whelan": w, "hassler": h, "go_no_go": verdict}, f, indent=2, default=str)
    print("\n".join(verdict))
    print(f"\nFull report: {Path(a.out) / 'p11_data_check.json'}  -> send this file back for the data card.")


if __name__ == "__main__":
    main()
