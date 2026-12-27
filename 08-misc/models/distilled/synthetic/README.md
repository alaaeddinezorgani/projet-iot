# Distillation of the synthetic baselines (4 variants x 3 experiments)

Role C (Distillation). Repeats the real-data distillation study on each synthetic variant (`noise`, `offset`, `gain`, `sensor_failure`) with the baselines from `08-misc/models/synthetic_models/baseline/`.

**Claim tested.** A small student (MLP 128-h-6, h in {32, 16, 8, 4}) trained with the soft labels of the FP32 baseline teacher (MLP 128-256-256-6, 101,382 params) is more accurate under drift than the same student trained alone (baseline, alpha = 1), with the same data and seed.

## Contents

| Path | What |
|---|---|
| `Scenario_C_Distillation_synthetic.ipynb` | the experiment for one (`KIND`, `SCENARIO`) pair, set in the CONFIG cell |
| `run_all.py` | runs the 12 pairs: `python run_all.py --repo <projet-iot checkout>` (`--quick` for a smoke test) |
| `results_<kind>_<scenario>/` | CSVs (per batch, per run, paired stats, tuning grid), `kd_config.json`, figures |
| `runs/` | Model Saving Guide folders for seed 0: `gas_mlp_kd_<kind>_<scenario>_h<hidden>_s0_v1` (distilled) and `gas_mlp_nokd_...` (baseline), 96 in total, for role B |
| `summary/` | cross-variant tables (`all_paired.csv`, `teachers.csv`, `selected.csv`, `b10_global_holm.csv`) and figures |

## Protocol

Three experiments per variant, as on the real data:

| `SCENARIO` | Teacher | Student trains on | Validation | Test |
|---|---|---|---|---|
| `b1` | b1 | batch 1 | batches 2-3 | batches 4-10 |
| `b1to9` | b1to9 | batches 1-9 | batches 1-9 | batch 10 |
| `b1_depuis_b1to9` | b1to9 | batch 1 | batches 2-3 | batches 4-10 |

- **Split by measurement, not by batch.** Batches 2-9 contain the *same* 113 measurements at growing corruption, so a whole validation batch would leak training measurements. Train = rows `val == 0` of the training batches, validation = rows `val == 1`, test = rows `val == 0` of the test batches; the notebook asserts that no `row_id` is shared. Batch 10 (149 rows) is an independent pool.
- Both teachers were trained on **all** rows (including `val == 1`) of their batches (1 for b1, 1-9 for b1to9).
- The student scaler is fitted on the student's own training rows. The teacher scaler is recomputed with the teacher's training formula (mean, std + 1e-8) on all rows of its batches; for the 8 teachers it equals their `scaler.pkl` exactly (checked outside the notebook, without executing the pickle).
- T in {2, 4, 8} x alpha in {0.1, 0.3, 0.5, 0.7} chosen on validation with tuning seeds 100-101, disjoint from the 10 evaluation seeds (0-9). Paired t-test per seed, 95% CI, Holm correction over the 4 tiers.
- Adam 1e-3, batch 64, 40 epochs, best validation epoch kept.

## Teachers

| Variant | Teacher | Epochs (meta.json) | Acc on seen batches | Acc batch 10, measured here | Acc batch 10, reported (metrics.json) |
|---|---|---|---|---|---|
| noise | b1to9 | 2 | 0.640 | 0.476 | 0.510 |
| noise | b1 | 2 | 0.710 | 0.490 | 0.497 |
| offset | b1to9 | 60 | 0.998 | 0.966 | 0.973 |
| offset | b1 | 60 | 0.989 | 0.490 | 0.490 |
| gain | b1to9 | 60 | 0.996 | 0.940 | 0.785 |
| gain | b1 | 60 | 0.989 | 0.242 | 0.201 |
| sensor_failure | b1to9 | 60 | 0.999 | 0.866 | 0.866 |
| sensor_failure | b1 | 60 | 0.989 | 0.617 | 0.510 |

Two things to know about the teachers:
1. The `noise` teachers were trained for **2 epochs** (60 for the others, see `meta.json`), so they are under-trained (about 0.64-0.71 on the batches they were trained on).
2. For 6 of the 8 teachers the accuracy on batches never seen in training, measured with `model.pt` and the CSV in `04-data/synthetic_easier/Datasets_Split/`, differs by 3 to 32 points from the `metrics.json` / `predictions.npz` of the repo (largest for `gain` b1: 0.242 vs 0.201 on batch 10 but up to 32 points on other batches; `gain` b1to9: 0.940 vs 0.785). The other two (`offset` and `sensor_failure` b1to9) match within one point. The training batches match the CSV exactly (scaler statistics identical), so the stored predictions were probably computed on another version of the test batches. The distillation uses `model.pt` and the repo CSV as they are; the teacher owner should confirm which CSV version was used for evaluation.

## Results, `b1to9`, batch 10 (10 seeds)

| Variant | Tier | Baseline | KD | Gain (pt) | 95% CI (pt) | p_holm |
|---|---|---|---|---|---|---|
| noise | S32 | 0.638 | 0.613 | -2.6 | [-5.2; +0.1] | 0.220 |
| noise | S16 | 0.654 | 0.646 | -0.9 | [-3.1; +1.3] | 0.543 |
| noise | S8 | 0.644 | 0.618 | -2.6 | [-5.8; +0.7] | 0.330 |
| noise | S4 | 0.570 | 0.557 | -1.3 | [-3.7; +1.2] | 0.543 |
| offset | S32 | 0.953 | 0.954 | +0.1 | [-0.8; +0.9] | 1.000 |
| offset | S16 | 0.934 | 0.933 | -0.1 | [-0.9; +0.8] | 1.000 |
| offset | S8 | 0.913 | 0.913 | +0.0 | [-1.7; +1.7] | 1.000 |
| offset | S4 | 0.788 | 0.771 | -1.7 | [-4.2; +0.8] | 0.648 |
| gain | S32 | 0.871 | 0.864 | -0.7 | [-2.5; +1.1] | 0.416 |
| gain | S16 | 0.813 | 0.830 | +1.7 | [-1.1; +4.6] | 0.398 |
| gain | S8 | 0.697 | 0.778 | +8.1 | [+4.6; +11.5] | 0.002 |
| gain | S4 | 0.660 | 0.720 | +6.0 | [+1.6; +10.5] | 0.039 |
| sensor_failure | S32 | 0.881 | 0.889 | +0.8 | [+0.3; +1.3] | 0.020 |
| sensor_failure | S16 | 0.861 | 0.865 | +0.4 | [-1.0; +1.8] | 0.520 |
| sensor_failure | S8 | 0.823 | 0.808 | -1.5 | [-2.8; -0.3] | 0.065 |
| sensor_failure | S4 | 0.707 | 0.693 | -1.4 | [-4.0; +1.1] | 0.484 |

Full tables for `b1` and `b1_depuis_b1to9`, batches 4-10 and fidelity are in `results_*/` and `summary/`.

## Limits

- The test set of `b1to9` has 149 rows (10 Acetaldehyde): one row is 0.67 point, so gains of about 1 point are not meaningful in practice.
- The files contain a single corruption realization (`seed = 0`); the 10 seeds vary the student training only.
- The validation set is small (about 40 rows for `b1`, 194 for `b1to9`), so the choice of (T, alpha) is noisy. It selected the most conservative settings almost everywhere (T = 2, alpha = 0.7 or 0.5; T = 4 or 8 only for `noise`), see `summary/selected.csv`.
- 48 tests are reported; Holm is applied within each (variant, experiment) family of 4 tiers. After a global Holm over the 48 tests only one result stays below 0.05: `gain`, `b1to9`, S8 (`summary/b10_global_holm.csv`).
