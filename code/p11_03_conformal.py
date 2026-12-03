"""
P11 – Step 4/5: conformal intrusion detection under shift (Whelan windows from p11_02_windows.py).

Task: benign vs gps_spoof on 5-s windows. Score s(x, y) = 1 - p_hat(y | x).
Conformal methods
  split    : one threshold from all calibration scores (marginal coverage)
  mondrian : one threshold per class (class-conditional coverage)
  (APS is identical to split for 2 classes up to tie-breaking, so it is not run separately.)

Scenarios
  S0   random split of all usable sim windows (exchangeable reference, NOT a claim)
  S1   leave-one-airframe-out over sim airframes that have spoofing windows
  S1r  S1 + benign recalibration on the first --recal_frac of the target flight time
  S3a  train/cal on all sim, test on the live BENIGN flight only (attack flights may hold
       undetected attack time, so their pre-attack windows are not used as benign ground truth)
  S3ar S3a + benign recalibration on the first --recal_frac of the live benign flight
  S3b  per-window timeline on live spoofing / jamming flights (case study, no coverage claim)

Feature sets (columns complete in every sim and live window; constant columns dropped;
per-topic sample counts excluded because they encode the 5 Hz vs 1 Hz sampling rate)
  gps : gps__* + ekf__gps_ekf__*      dyn : dyn__actuator_outputs__*      all : gps + dyn
Models: logistic regression, random forest, XGBoost (class-balanced).
Alpha: default {0.1, 0.2}. alpha = 0.05 is infeasible for the spoof class: with n_cal ~ 9 spoof windows
per fold the conformal quantile level ceil((n+1)(1-alpha))/n exceeds 1 (needs n >= 19), so the threshold
is infinite and 'spoof' enters every prediction set.

Outputs (--out): metrics.csv (one row per run), summary.csv (mean and 2.5/97.5 % over seeds),
s3b_timeline.csv, plots/*.png, run_config.json

Usage (Colab):
  !pip -q install xgboost
  !python {P11}/code/p11_03_conformal.py --windows {P11}/results/win_v1/windows.csv --out /content/p11_conf
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
CLASSES = ["benign", "gps_spoof"]  # index 0, 1


# ------------------------------------------------------------------ data
def load(path):
    w = pd.read_csv(path, low_memory=False)
    w = w[w["label"].isin(CLASSES + ["gps_jam"]) | (w["setting"] == "live")].reset_index(drop=True)
    return w


def feature_sets(w):
    sim, live = w[w.setting == "sim"], w[w.setting == "live"]
    cand = [c for c in w.columns if "__" in c]
    ok = [c for c in cand if sim[c].notna().all() and live[c].notna().all() and sim[c].nunique() > 1]
    gps = [c for c in ok if c.startswith("gps__") or c.startswith("ekf__gps_ekf__")]
    dyn = [c for c in ok if c.startswith("dyn__actuator_outputs__")]
    return {"gps": gps, "dyn": dyn, "all": gps + dyn}


def make_model(name, seed):
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=30, eval_metric="logloss",
                             n_jobs=2, random_state=seed)
    raise ValueError(name)


# ------------------------------------------------------------------ conformal
def qhat(scores, alpha):
    n = len(scores)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else float(np.quantile(scores, level, method="higher"))


def thresholds(p_cal, y_cal, alpha, method):
    s_true = 1 - p_cal[np.arange(len(y_cal)), y_cal]
    if method == "split":
        q = qhat(s_true, alpha)
        return np.array([q, q])
    return np.array([qhat(s_true[y_cal == k], alpha) for k in (0, 1)])


def pred_sets(p, q):
    return (1 - p) <= q[None, :]  # n x 2 boolean


def ece_binary(p1, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p1, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p1[m].mean() - y[m].mean())
    return e


def evaluate(p, y, sets):
    row = {"n_test": len(y), "n_test_spoof": int((y == 1).sum())}
    covered = sets[np.arange(len(y)), y]
    row["coverage"] = covered.mean()
    for k, name in enumerate(CLASSES):
        m = y == k
        row[f"cov_{name}"] = covered[m].mean() if m.any() else np.nan
    size = sets.sum(1)
    row["set_size"] = size.mean()
    row["empty_rate"] = (size == 0).mean()
    row["both_rate"] = (size == 2).mean()
    row["alarm_rate_benign"] = sets[y == 0, 1].mean() if (y == 0).any() else np.nan  # spoof in set
    pred = p.argmax(1)
    row["macro_f1"] = f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)
    row["auroc"] = roc_auc_score(y, p[:, 1]) if len(np.unique(y)) == 2 else np.nan
    row["ece"] = ece_binary(p[:, 1], y)
    return row


# ------------------------------------------------------------------ scenarios
def fit_predict(model_name, seed, Xtr, ytr, Xcal, Xte):
    m = make_model(model_name, seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xcal), m.predict_proba(Xte)


def split_train_cal(idx, y, frac, seed):
    return train_test_split(idx, test_size=frac, stratify=y, random_state=seed)


def time_head(df, frac):
    """Boolean mask: first `frac` of each flight's windows (by t_start_s)."""
    rank = df.groupby("flight_id")["t_start_s"].rank(pct=True)
    return (rank <= frac).to_numpy()


def run(a):
    w = load(a.windows)
    fsets = feature_sets(w)
    y_all = w["label"].map({"benign": 0, "gps_spoof": 1}).fillna(-1).astype(int).to_numpy()

    sim_mask = (w.setting == "sim") & w.label.isin(CLASSES)
    spoof_af = sorted(w.loc[sim_mask & (w.label == "gps_spoof"), "airframe"].unique())
    pool = w[sim_mask & w.airframe.isin(spoof_af + ["PX4-H480-SITL"])]
    live_benign = w[(w.setting == "live") & (w.condition == "benign") & (w.label == "benign")]
    live_cases = w[(w.setting == "live") & (w.condition != "benign")]

    rows, timeline = [], []
    for seed in range(a.seeds):
        for fs, cols in fsets.items():
            if not cols:
                continue
            for mdl in a.models:
                def record(scn, fold, p_cal, y_cal, p_te, y_te, extra_cal=None):
                    for alpha in a.alphas:
                        for meth in ("split", "mondrian"):
                            q = thresholds(p_cal, y_cal, alpha, meth)
                            if extra_cal is not None:  # benign-only recalibration on target data
                                p_r = extra_cal
                                q = q.copy()
                                q[0] = qhat(1 - p_r[:, 0], alpha)
                                if meth == "split":
                                    q[1] = q[0]
                            r = evaluate(p_te, y_te, pred_sets(p_te, q))
                            r.update(scenario=scn, fold=fold, seed=seed, features=fs, model=mdl,
                                     method=meth, alpha=alpha, q_benign=q[0], q_spoof=q[1])
                            rows.append(r)

                # S0: random split of the whole pool
                idx = np.arange(len(pool))
                yp = y_all[pool.index]
                tr, rest = train_test_split(idx, test_size=0.4, stratify=yp, random_state=seed)
                cal, te = train_test_split(rest, test_size=0.5, stratify=yp[rest], random_state=seed)
                X = pool[cols].to_numpy()
                pc, pt = fit_predict(mdl, seed, X[tr], yp[tr], X[cal], X[te])
                record("S0", "random", pc, yp[cal], pt, yp[te])

                # S1 / S1r: leave one airframe out
                for af in spoof_af:
                    src, tgt = pool[pool.airframe != af], pool[pool.airframe == af]
                    ys, yt = y_all[src.index], y_all[tgt.index]
                    tr, cal = split_train_cal(np.arange(len(src)), ys, a.cal_frac, seed)
                    Xs = src[cols].to_numpy()
                    m = make_model(mdl, seed)
                    m.fit(Xs[tr], ys[tr])
                    pc, pt = m.predict_proba(Xs[cal]), m.predict_proba(tgt[cols].to_numpy())
                    record("S1", af, pc, ys[cal], pt, yt)
                    head = time_head(tgt, a.recal_frac) & (yt == 0)
                    keep = ~time_head(tgt, a.recal_frac)
                    record("S1r", af, pc, ys[cal], pt[keep], yt[keep], extra_cal=pt[head])

                # S3a / S3ar / S3b: all sim -> live
                ys = y_all[pool.index]
                tr, cal = split_train_cal(np.arange(len(pool)), ys, a.cal_frac, seed)
                Xs = pool[cols].to_numpy()
                m = make_model(mdl, seed)
                m.fit(Xs[tr], ys[tr])
                pc = m.predict_proba(Xs[cal])
                pl = m.predict_proba(live_benign[cols].to_numpy())
                yl = np.zeros(len(live_benign), dtype=int)
                record("S3a", "live_benign", pc, ys[cal], pl, yl)
                ref = (live_benign.condition == "benign").to_numpy() & time_head(live_benign, a.recal_frac)
                record("S3ar", "live_benign", pc, ys[cal], pl[~ref], yl[~ref], extra_cal=pl[ref])

                if seed == 0 and len(live_cases):
                    pcase = m.predict_proba(live_cases[cols].to_numpy())
                    for alpha in a.alphas:
                        q = thresholds(pc, ys[cal], alpha, "mondrian")
                        s = pred_sets(pcase, q)
                        timeline.append(pd.DataFrame({
                            "flight_id": live_cases.flight_id.values, "condition": live_cases.condition.values,
                            "t_start_s": live_cases.t_start_s.values, "label": live_cases.label.values,
                            "p_spoof": pcase[:, 1], "in_benign": s[:, 0], "in_spoof": s[:, 1],
                            "features": fs, "model": mdl, "alpha": alpha}))
        print(f"seed {seed} done", flush=True)
    return pd.DataFrame(rows), (pd.concat(timeline) if timeline else pd.DataFrame()), fsets, spoof_af


def summarise(df):
    keys = ["scenario", "features", "model", "method", "alpha"]
    mets = ["coverage", "cov_benign", "cov_gps_spoof", "set_size", "empty_rate", "both_rate",
            "alarm_rate_benign", "macro_f1", "auroc", "ece"]
    # average over folds within a seed first, then summarise across seeds
    per_seed = df.groupby(keys + ["seed"])[mets].mean().reset_index()
    g = per_seed.groupby(keys)[mets]
    out = g.mean().add_suffix("_mean")
    out = out.join(g.quantile(0.025).add_suffix("_lo")).join(g.quantile(0.975).add_suffix("_hi"))
    return out.reset_index()


def plots(summary, timeline, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (out / "plots").mkdir(parents=True, exist_ok=True)
    for alpha in sorted(summary.alpha.unique()):
        s = summary[(summary.alpha == alpha) & (summary.method == "mondrian")]
        scns = ["S0", "S1", "S1r", "S3a", "S3ar"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
        for ax, cls in zip(axes, ["cov_benign", "cov_gps_spoof"]):
            combos = s[["features", "model"]].drop_duplicates().values.tolist()
            width = 0.8 / max(len(combos), 1)
            for i, (fs, md) in enumerate(combos):
                d = s[(s.features == fs) & (s.model == md)].set_index("scenario").reindex(scns)
                x = np.arange(len(scns)) + i * width
                ax.bar(x, d[f"{cls}_mean"], width, label=f"{fs}/{md}")
                ax.errorbar(x, d[f"{cls}_mean"], yerr=[d[f"{cls}_mean"] - d[f"{cls}_lo"],
                            d[f"{cls}_hi"] - d[f"{cls}_mean"]], fmt="none", ecolor="k", lw=0.6)
            ax.axhline(1 - alpha, color="r", ls="--", lw=0.8)
            ax.set_xticks(np.arange(len(scns)) + 0.4 - width / 2)
            ax.set_xticklabels(scns)
            ax.set_title(f"{cls} (Mondrian, alpha={alpha})", fontsize=9)
        axes[0].set_ylim(0, 1.05)
        axes[1].legend(fontsize=6, ncol=3, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / "plots" / f"coverage_alpha{alpha}.png", dpi=120)
        plt.close(fig)
    if len(timeline):
        t = timeline[(timeline.features == "gps") & (timeline.model == "rf") & (timeline.alpha == 0.1)]
        for fid, d in t.groupby("flight_id"):
            fig, ax = plt.subplots(figsize=(10, 2.8))
            ax.plot(d.t_start_s, d.p_spoof, color="#333", lw=1, label="p(spoof)")
            st = np.where(d.in_benign & d.in_spoof, 2, np.where(~d.in_benign & ~d.in_spoof, -1,
                          np.where(d.in_spoof, 1, 0)))
            col = {0: "#9c9", 1: "#e66", 2: "#e9a23b", -1: "#88f"}
            for ts, k in zip(d.t_start_s, st):
                ax.axvspan(ts, ts + 2.5, color=col[k], alpha=0.35, lw=0)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{fid}  (green={{benign}}, red={{spoof}}, orange=both, blue=empty)", fontsize=8)
            ax.set_xlabel("t (s)")
            fig.tight_layout()
            fig.savefig(out / "plots" / f"timeline_{fid.split('/')[-1].replace(' ', '_')}.png", dpi=120)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default="p11_conf")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "xgb"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2])
    ap.add_argument("--cal_frac", type=float, default=0.25)
    ap.add_argument("--recal_frac", type=float, default=0.10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, timeline, fsets, spoof_af = run(a)
    df.to_csv(out / "metrics.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out / "summary.csv", index=False)
    if len(timeline):
        timeline.to_csv(out / "s3b_timeline.csv", index=False)
    plots(summary, timeline, out)
    with open(out / "run_config.json", "w") as fh:
        json.dump({**vars(a), "spoof_airframes": spoof_af,
                   "n_features": {k: len(v) for k, v in fsets.items()}}, fh, indent=2)

    pd.set_option("display.width", 200)
    view = summary[summary.method == "mondrian"][["scenario", "features", "model", "alpha",
            "cov_benign_mean", "cov_gps_spoof_mean", "set_size_mean", "alarm_rate_benign_mean", "auroc_mean"]]
    print(view.round(3).to_string(index=False))
    print(f"\nFeatures: { {k: len(v) for k, v in fsets.items()} } | spoof airframes: {spoof_af}")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
