# When Conformal Guarantees Break: Class-Conditional Coverage of UAV GPS-Spoofing Detectors under Distribution Shift

Code and result tables for the paper of the same title (Nguyen Duy Nghiem, Greenwich Vietnam, FPT University; submitted to IAAA 2027).

The code stress-tests split and Mondrian (class-conditional) conformal GPS-spoofing detectors on the public PX4 **UAV Attack Dataset** under:
- a random split (S0);
- leave-one-airframe-out (S1), with benign re-calibration on the target flight (S1r);
- simulation-to-real transfer (S3a, S3ar);
- a window-by-window case study on real spoofing and jamming flights (S3b).

## Data

The raw data are **not** included. Download the UAV Attack Dataset (Whelan et al., IEEE DataPort, CC BY 4.0) from https://doi.org/10.21227/00dg-0d12 and keep the zip file (`UAVAttackData.zip`).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

Run the scripts from the repository root, in this order:

| Step | Command | Output | Used in the paper |
|---|---|---|---|
| 1. Data check (optional) | `python code/p11_01_data_check.py --whelan_zip UAVAttackData.zip --out results/check` | `p11_data_check.json` | Section 4.1 (flight inventory) |
| 2. Windows and labels | `python code/p11_02_windows.py --root data/whelan --zip UAVAttackData.zip --out results/win_v1` | `windows.csv`, `flights_summary.csv`, `label_noise.csv` | Table 1; Sections 4.2–4.3 |
| 3. Conformal experiments | `python code/p11_03_conformal.py --windows results/win_v1/windows.csv --out results/conf_v1` | `metrics.csv`, `summary.csv`, `s3b_timeline.csv` | Tables 2–3; Sections 5.1–5.5 |
| 4. Empty-set signal | `python code/p11_04_shift_signal.py --metrics results/conf_v1/metrics.csv --out results/conf_v1 --perm 5000` | `f3_correlations.csv`, `f3_units.csv` | Section 5.4; Fig. 2 data |
| 5. Figures and LaTeX tables | `python code/p11_05_figures.py --res results/conf_v1 --out results/paper_figs` | `fig1`–`fig3`, `figA1`, `table2`, `table3` | Figs. 1–3, A1 |
| 6. Ablation of `gps_ekf_dist` | `python code/p11_06_ablation_gps_ekf.py --windows results/win_v1/windows.csv --out results/ablation` | `ablation_gps_ekf_summary.csv` | Table 4; Section 5.3 |
| 7. Re-calibration ablation | `python code/p11_07_recal_ablation.py --windows results/win_v1/windows.csv --out results/recal_ablation` | `recal_ablation_summary.csv`, `recal_ablation_metrics.csv` | Section 5.4 (first 10% vs. random 10% vs. first 20/30%) |
| 8. ECE and macro-F1 as shift signals | `python code/p11_08_ece_signal.py --metrics results/conf_v1/metrics.csv --out results/conf_v1 --perm 5000` | `ece_correlations.csv`, `ece_units_S1.csv` | Sections 5.1 and 5.4 |
| 9. Blocked split with purging (S0b) | `python code/p11_09_s0_blocked.py --windows results/win_v1/windows.csv --out results/s0b` | `s0_blocked_summary.csv`, `s0_blocked_metrics.csv` | Table A2; Section 5.1 |
| 10. Inertial/attitude family (imu, gps+imu) | `python code/p11_10_imu_family.py --windows results/win_v1/windows.csv --zip UAVAttackData.zip --out results/imu` | `imu_summary.csv`, `imu_metrics.csv`, `imu_s0b/` | Table 2 (imu rows); Section 5.3 |
| 11. Clopper–Pearson intervals | `python code/p11_11_clopper_pearson.py --metrics results/conf_v1/metrics.csv --out results/conf_v1` | `clopper_pearson.csv` | Section 5.1 |

In step 2, `--zip` extracts the archive into the `--root` folder; once extracted, the zip is no longer needed.

Default settings follow the paper:
- 5 s windows with a 2.5 s step; the first and last 10 s of each flight are trimmed;
- 10 m spoofing threshold; at least 50% of samples needed for an attack window;
- α ∈ {0.10, 0.20}; calibration fraction 0.25; re-calibration on the first 10% of the target flight;
- 10 seeds.

Steps 3 and 6 take a few minutes on a laptop CPU.

## Included results

The folder `results/` contains the summary files behind the numbers in the paper, so that they can be checked without re-running the code:
- `flights_summary.csv`: retained flights and window counts;
- `summary.csv`: mean and 2.5–97.5% range over 10 seeds for every scenario × feature family × model × method × α;
- `metrics.csv`: per-seed, per-fold results;
- `f3_correlations.csv`: Spearman correlations between the empty-set rate and coverage gaps;
- `s3b_timeline.csv`: per-window prediction sets on the real flights;
- `ablation_gps_ekf_summary.csv`: the gps family with and without `gps_ekf_dist`.
- `recal_ablation_summary.csv`, `recal_ablation_metrics.csv`: benign re-calibration on the first 10%, a random 10%, or the first 20%/30% of the target flight (S1).
- `ece_correlations.csv`, `ece_units_S1.csv`: ECE, macro-F1, empty-set rate and AUROC against the benign coverage gap.
- `s0_blocked_summary.csv`, `s0_blocked_metrics.csv`, `s0_vs_s0b.csv`: blocked random split with purging (S0b) and its comparison with S0 (Table A2).
- `clopper_pearson.csv`: exact 95% intervals for pooled class-wise coverage (Section 5.1).
- `table_A1_alpha020.csv`: Mondrian results at α = 0.20 (Table A1).
- `imu_summary.csv`, `imu_metrics.csv`, `imu_s0b_summary.csv`, `imu_s0b_metrics.csv`: the inertial/attitude family and gps+imu (Table 2 imu rows, Table A2, Section 5.3).

## Notes

- No variable used to compute a label (ground-truth position, absolute position, GPS fix type, satellite count) is used as a feature. `gps_ekf_dist` is the onboard distance between the GPS position and the EKF estimate. It uses no ground truth, but because it is related to the labelling rule, the paper reports an ablation without it.
- Each airframe and condition is a single flight. The seed ranges reflect split and model randomness only, not flight-to-flight variation.
- `p11_01_data_check.py` can also check a second dataset (Hassler et al.) through `--hassler_csv`. That dataset is not used in the paper.

## Citation

If you use this code, please cite the paper (citation to be added after publication) and the dataset:

> Whelan, J., Sangarapillai, T., Minawi, O., Almehmadi, A., El-Khatib, K.: UAV Attack Dataset. IEEE DataPort (2020). https://doi.org/10.21227/00dg-0d12

## License

Code: MIT (see `LICENSE`). The dataset keeps its own CC BY 4.0 licence.
