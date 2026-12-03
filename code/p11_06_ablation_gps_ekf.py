"""
P11 – Ablation: the gps feature family with and without the onboard GPS-EKF discrepancy
feature (gps_ekf_dist). Reuses the scenarios, models and conformal code of p11_03_conformal.py
unchanged; only the feature sets differ.

Feature sets
  gps        : the gps family of p11_03 (30 window statistics, incl. gps_ekf_dist)
  gps_noekf  : the same family without the gps_ekf_dist statistics (25)

Output (--out): ablation_gps_ekf_summary.csv (same columns as conf_v1/summary.csv)

Usage: python p11_06_ablation_gps_ekf.py --windows results/win_v1/windows.csv --out results/ablation
"""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def load_p11_03():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("p11_03", here / "p11_03_conformal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default="ablation")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "xgb"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2])
    ap.add_argument("--cal_frac", type=float, default=0.25)
    ap.add_argument("--recal_frac", type=float, default=0.10)
    a = ap.parse_args()

    p3 = load_p11_03()
    base_fs = p3.feature_sets

    def ablation_sets(w):
        g = base_fs(w)["gps"]
        return {"gps": g, "gps_noekf": [c for c in g if "gps_ekf_dist" not in c]}

    p3.feature_sets = ablation_sets
    args = SimpleNamespace(windows=a.windows, seeds=a.seeds, models=a.models, alphas=a.alphas,
                           cal_frac=a.cal_frac, recal_frac=a.recal_frac)
    rows, _timeline, _fsets, _af = p3.run(args)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p3.summarise(rows).to_csv(out / "ablation_gps_ekf_summary.csv", index=False)
    print(f"written {out / 'ablation_gps_ekf_summary.csv'}")


if __name__ == "__main__":
    main()
