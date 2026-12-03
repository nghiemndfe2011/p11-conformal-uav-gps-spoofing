"""
P11 – publication figures and LaTeX tables (Springer LNNS, text width ~12.2 cm).

Inputs (from conf_v1): summary.csv, metrics.csv, s3b_timeline.csv, f3_units.csv
Outputs (--out): fig1_coverage.pdf/.png, fig2_empty_vs_gap.pdf/.png, fig3_timeline_spoof.pdf/.png,
                 figA1_timeline_jam.pdf/.png, table2_coverage.tex, table3_split_vs_mondrian.tex

Choices (stated in captions): Mondrian, alpha = 0.1; Fig. 1 uses XGBoost for all feature sets;
Fig. 3/A1 use gps/RF, seed 0 (case study). Error bars = 2.5-97.5 % over 10 seeds.

Usage: python p11_05_figures.py --res {P11}/results/conf_v1 --out {P11}/results/paper_figs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEXTW = 4.8  # inches (~12.2 cm)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
FS_COL = {"gps": "#1f77b4", "dyn": "#d62728", "all": "#2ca02c"}
FS_NAME = {"gps": "GPS receiver", "dyn": "Actuator", "all": "GPS + actuator"}
SCN = ["S0", "S1", "S1r", "S3a"]
SCN_NAME = {"S0": "S0\nrandom", "S1": "S1\nunseen\nairframe", "S1r": "S1r\n+ benign\nrecal.", "S3a": "S3a\nsim→real"}


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1(s, out, model="xgb", alpha=0.1):
    d = s[(s.method == "mondrian") & (s.alpha == alpha) & (s.model == model)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.1), sharey=True)
    for ax, cls, title in zip(axes, ["cov_benign", "cov_gps_spoof"], ["Benign class", "Spoofing class"]):
        width = 0.26
        for i, fs in enumerate(["gps", "dyn", "all"]):
            r = d[d.features == fs].set_index("scenario").reindex(SCN)
            x = np.arange(len(SCN)) + (i - 1) * width
            m = r[f"{cls}_mean"].to_numpy()
            lo, hi = r[f"{cls}_lo"].to_numpy(), r[f"{cls}_hi"].to_numpy()
            ax.bar(x, m, width, color=FS_COL[fs], label=FS_NAME[fs])
            ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor="k", lw=0.6, capsize=1.5)
        ax.axhline(1 - alpha, color="k", ls="--", lw=0.7)
        ax.set_xticks(np.arange(len(SCN)))
        ax.set_xticklabels([SCN_NAME[k] for k in SCN])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        if cls == "cov_gps_spoof":
            ax.text(3, 0.03, "n/a", ha="center", fontsize=7)
    axes[0].set_ylabel("Empirical coverage")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    save(fig, out, "fig1_coverage")


def fig2(u, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.1), sharey=True)
    marks = {"lr": "o", "rf": "s", "xgb": "^"}
    for ax, sig, lab in zip(axes, ["empty_rate", "auroc"], ["Empty-set rate on target (label-free)",
                                                          "AUROC on target"]):
        for (md, fs), g in u.groupby(["model", "features"]):
            ax.scatter(g[sig], g["gap_benign"], marker=marks[md], color=FS_COL[fs], s=14, alpha=0.85,
                       edgecolor="none")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Benign coverage gap\n$(1-\\alpha)$ − coverage")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=FS_COL[f], marker="o", ls="", ms=4, label=FS_NAME[f]) for f in FS_COL] + \
        [Line2D([], [], color="grey", marker=marks[m], ls="", ms=4, label=m.upper()) for m in marks]
    axes[1].legend(handles=h, loc="upper left", frameon=False, ncol=2, fontsize=6)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig2_empty_vs_gap")


def timeline(t, out, flight_key, name, marks, features="gps", model="rf", alpha=0.1):
    d = t[(t.features == features) & (t.model == model) & (t.alpha == alpha) &
          t.flight_id.str.endswith("/" + flight_key)].sort_values("t_start_s")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(TEXTW, 1.9), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(d.t_start_s + 2.5, d.p_spoof, color="k", lw=0.9)
    ax.set_ylabel("$\\hat p$(spoof)")
    ax.set_ylim(0, max(0.25, d.p_spoof.max() * 1.15))
    for (a, b, lab) in marks:
        for axx in (ax, ax2):
            axx.axvspan(a, b, color="0.6", alpha=0.25, lw=0) if axx is ax else axx.axvline(a, color="k", lw=0.8, ls=":")
        ax.text((a + b) / 2, ax.get_ylim()[1] * 0.92, lab, ha="center", va="top", fontsize=6)
    state = np.where(d.in_benign & d.in_spoof, 2, np.where(~d.in_benign & ~d.in_spoof, 3,
                     np.where(d.in_spoof, 1, 0)))
    col = {0: "#9ccf9c", 1: "#d62728", 2: "#f2b134", 3: "#6a6aff"}
    for ts, k in zip(d.t_start_s, state):
        ax2.axvspan(ts + 1.25, ts + 3.75, color=col[k], lw=0)
    ax2.set_yticks([])
    ax2.set_ylabel("set", rotation=0, ha="right", va="center")
    ax2.set_xlabel("Flight time (s, window centre)")
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color=col[0], label="{benign}"), Patch(color=col[1], label="{spoof}"),
                        Patch(color=col[2], label="{benign, spoof}"), Patch(color=col[3], label=r"$\emptyset$ (empty)")],
               loc="upper center", bbox_to_anchor=(0.5, -1.6), ncol=4, frameon=False, fontsize=6)
    fig.tight_layout(h_pad=0.2)
    save(fig, out, name)


def tables(s, out, alpha=0.1):
    def cell(r, c):
        if np.isnan(r[f"{c}_mean"]):
            return "--"
        return f"{r[f'{c}_mean']:.2f} [{r[f'{c}_lo']:.2f}, {r[f'{c}_hi']:.2f}]"

    d = s[(s.method == "mondrian") & (s.alpha == alpha)]
    lines = [r"\begin{tabular}{llllll}", r"\hline",
             r"Scenario & Features/model & Benign cov. & Spoof cov. & Empty & AUROC \\", r"\hline"]
    for scn in ["S0", "S1", "S1r", "S3a"]:
        for fs in ["gps", "all", "dyn"]:
            for md in ["lr", "rf", "xgb"]:
                r = d[(d.scenario == scn) & (d.features == fs) & (d.model == md)].iloc[0]
                au = "--" if np.isnan(r.auroc_mean) else f"{r.auroc_mean:.3f}"
                lines.append(f"{scn} & {fs}/{md.upper()} & {cell(r, 'cov_benign')} & {cell(r, 'cov_gps_spoof')} "
                             f"& {r.empty_rate_mean:.2f} & {au} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    (out / "table2_coverage.tex").write_text("\n".join(lines))

    lines = [r"\begin{tabular}{lllll}", r"\hline",
             r"Scenario & Model & Method & Overall cov. & Benign / spoof cov. \\", r"\hline"]
    for scn in ["S0", "S1"]:
        for md in ["rf", "xgb"]:
            for meth in ["split", "mondrian"]:
                r = s[(s.scenario == scn) & (s.features == "gps") & (s.model == md) & (s.method == meth) &
                      (s.alpha == alpha)].iloc[0]
                lines.append(f"{scn} & {md.upper()} & {meth} & {r.coverage_mean:.2f} & "
                             f"{r.cov_benign_mean:.2f} / {r.cov_gps_spoof_mean:.2f} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    (out / "table3_split_vs_mondrian.tex").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", default="paper_figs")
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(res / "summary.csv")
    t = pd.read_csv(res / "s3b_timeline.csv")
    u = pd.read_csv(res / "f3_units.csv")
    fig1(s, out)
    fig2(u, out)
    timeline(t, out, "GPS Spoofing", "fig3_timeline_spoof", [(118, 136, "GPS offset 10–15 m")])
    timeline(t, out, "GPS Jamming", "figA1_timeline_jam", [(170, 177, "satellites 14→4")])
    tables(s, out)
    print(f"Saved figures and tables in {out}")


if __name__ == "__main__":
    main()
