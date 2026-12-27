# Distillation of the synthetic baselines (4 variants x 3 experiments)

Role C (Distillation). Repeats the real-data distillation study on each synthetic variant (`noise`, `offset`, `gain`, `sensor_failure`) with the baselines from `08-misc/models/synthetic_models/baseline/`.

**Claim tested.** A small student (MLP 128-h-6, h in {32, 16, 8, 4}) trained with the soft labels of the FP32 baseline teacher (MLP 128-256-256-6, 101,382 params) is more accurate under drift than the same student trained alone (baseline, alpha = 1), with the same data and seed.

**Short answer: no, not in general.** Knowledge distillation (KD) helps in a few `noise` cases and hurts in several `sensor_failure` and `offset` cases. Details, including the negative results, are below.

## Summary

- **Teachers verified.** The notebook now builds the teacher with the same architecture as the baseline notebooks (`Linear, BatchNorm1d, GELU, Dropout`, see PR #11). Measured accuracy equals the `metrics.json` value on all 40 reported (teacher, batch) pairs (max gap 0.0 pt) and is 1.0 on the batches each teacher was trained on. The notebook asserts this, so a wrong activation (ReLU and GELU have the same weight shapes, so the state dict loads silently) now stops the run.
- **Positive results (3 of 80 accuracy tests survive a global Holm correction).** Only `noise`, tier S32: +6.0 pt (`b1`, batch 10), +6.9 pt (`b1_depuis_b1to9`, batch 10), +2.1 pt (`b1_depuis_b1to9`, batches 4-10).
- **Negative results (4 of 80 accuracy tests, and 5 of 48 macro-F1 tests, survive the same correction).** `sensor_failure` with the b1to9 teacher on a student trained on batch 1 (`b1_depuis_b1to9`, batches 4-10): S16 -3.2 pt, S32 -1.7 pt, S4 -1.2 pt; `offset`, `b1to9`, S32: -1.1 pt on batch 10. All five macro-F1 results that survive are losses (the four `sensor_failure` / `b1_depuis_b1to9` cases and `offset` / `b1to9` / S32, -1.6 pt).
- **The `b1to9` gains reported in the previous version of this PR do not hold** once the teacher is correct. The only `b1to9` accuracy gain left is `gain`, S8, +3.4 pt (p_holm 0.025 inside its family of 4 tiers, 0.43 after the global correction); `gain` S4 is +3.3 pt and not significant. For `gain`, S32, accuracy looks flat (-2.8 pt, p_holm 0.125) but macro-F1 drops by 7.5 pt (p_holm 0.006 inside the family, 0.067 after the global correction over the 48 macro-F1 tests).
- **KD cannot beat a student that is already as good as the teacher.** On `b1to9`, batch 10, the student trained without KD already matches or exceeds its teacher in 6 of 16 (variant, tier) cells (`noise` S32/S16/S8, `gain` S32/S16, `sensor_failure` S32). The `noise` b1to9 teacher itself is only 0.604.
- **Fidelity is not accuracy.** KD does raise the agreement with the teacher for `noise` (`b1to9`: +3.4 / +6.6 / +5.7 pt on S32 / S16 / S8, p_holm < 0.02) without improving accuracy. For `sensor_failure` it lowers it (all four tiers for `b1_depuis_b1to9`, three tiers for `b1`, batches 4-10).

### Teachers

| Variant | Teacher | Epochs (meta.json) | Acc on seen batches | Acc batch 10, measured here | Acc batch 10, `metrics.json` |
|---|---|---|---|---|---|
| noise | b1to9 | 60 | 1.000 | 0.604 | 0.604 |
| noise | b1 | 60 | 1.000 | 0.463 | 0.463 |
| offset | b1to9 | 60 | 1.000 | 0.973 | 0.973 |
| offset | b1 | 60 | 1.000 | 0.490 | 0.490 |
| gain | b1to9 | 60 | 1.000 | 0.785 | 0.785 |
| gain | b1 | 60 | 1.000 | 0.201 | 0.201 |
| sensor_failure | b1to9 | 60 | 1.000 | 0.866 | 0.866 |
| sensor_failure | b1 | 60 | 1.000 | 0.510 | 0.510 |

The four `b1` teachers are the same `model.pt` file (identical SHA-256, see `summary/teachers.csv`): batch 1 is the same in the four variants. Their batch-10 accuracy differs because the batch-10 data differ. The `noise` teachers were retrained upstream (60 epochs), so the previous remark about under-trained `noise` teachers no longer applies.

### Gain of KD over the baseline student, in points of accuracy

`*` = p_holm < 0.05 inside the family of 4 tiers of that (variant, experiment, test scope); `**` = p_holm < 0.05 after a global Holm over all 80 accuracy tests. 10 seeds, paired t-test.

**`b1to9`, batch 10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | −0.7 | −1.7 | +0.3 | −0.5 |
| offset | −1.1** | −0.6 | −0.7 | −2.8* |
| gain | −2.8 | −0.2 | +3.4* | +3.3 |
| sensor_failure | +0.1 | +0.3 | −0.5 | −1.1 |

**`b1`, batch 10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | +6.0** | +3.9* | +1.0 | +0.1 |
| offset | −0.5 | −1.5 | +1.0 | −0.2 |
| gain | +2.8 | +4.0 | +0.5 | −0.2 |
| sensor_failure | +0.3 | −0.7 | −2.1 | −1.7 |

**`b1_depuis_b1to9`, batch 10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | +6.9** | +4.0* | +2.4 | +1.2 |
| offset | −0.1 | −0.1 | +0.2 | +0.1 |
| gain | −0.3 | −0.9 | −1.1 | −0.4 |
| sensor_failure | −1.9* | −0.5 | −0.8 | −0.3 |

**`b1`, batches 4-10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | +1.7* | +0.7 | −1.2 | −1.0 |
| offset | −0.9 | −1.2 | +0.5 | +0.2 |
| gain | +2.4 | −0.7 | −0.7 | −0.8 |
| sensor_failure | −2.0 | −2.9* | −2.8 | −1.9 |

**`b1_depuis_b1to9`, batches 4-10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | +2.1** | +0.0 | −0.8 | −0.6 |
| offset | +0.1 | −0.3 | +0.3 | +0.1 |
| gain | −0.1 | −3.1 | −2.0 | −2.1 |
| sensor_failure | −1.7** | −3.2** | −3.2* | −1.2** |

All 80 tests, with CI, raw and corrected p-values, fidelity, are in `summary/all_paired.csv`. The ones that survive the global correction are in `summary/global_holm_80.csv`:

| Metric | Variant | Experiment | Tier | Test scope | Change (pt) | 95% CI (pt) | p (raw) | p_holm (4 tiers) | p_holm (global) |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | noise | b1_depuis_b1to9 | S32 | batch 10 | +6.9 | [+5.2; +8.7] | 0.0000 | 0.0000 | 0.0007 |
| accuracy | noise | b1 | S32 | batch 10 | +6.0 | [+4.3; +7.7] | 0.0000 | 0.0001 | 0.0017 |
| accuracy | noise | b1_depuis_b1to9 | S32 | batches 4-10 | +2.1 | [+1.4; +2.9] | 0.0001 | 0.0005 | 0.0102 |
| accuracy | sensor_failure | b1_depuis_b1to9 | S16 | batches 4-10 | −3.2 | [−4.4; −2.0] | 0.0002 | 0.0008 | 0.0153 |
| accuracy | offset | b1to9 | S32 | batch 10 | −1.1 | [−1.6; −0.7] | 0.0003 | 0.0012 | 0.0233 |
| accuracy | sensor_failure | b1_depuis_b1to9 | S32 | batches 4-10 | −1.7 | [−2.4; −1.0] | 0.0004 | 0.0013 | 0.0326 |
| accuracy | sensor_failure | b1_depuis_b1to9 | S4 | batches 4-10 | −1.2 | [−1.7; −0.6] | 0.0007 | 0.0013 | 0.0485 |
| macro_f1 | sensor_failure | b1_depuis_b1to9 | S16 | batches 4-10 | −3.9 | [−5.3; −2.5] | 0.0002 | 0.0006 | 0.0075 |
| macro_f1 | sensor_failure | b1_depuis_b1to9 | S8 | batches 4-10 | −3.4 | [−4.7; −2.0] | 0.0003 | 0.0009 | 0.0146 |
| macro_f1 | offset | b1to9 | S32 | batch 10 | −1.6 | [−2.3; −0.9] | 0.0004 | 0.0018 | 0.0204 |
| macro_f1 | sensor_failure | b1_depuis_b1to9 | S4 | batches 4-10 | −1.3 | [−1.9; −0.8] | 0.0006 | 0.0011 | 0.0252 |
| macro_f1 | sensor_failure | b1_depuis_b1to9 | S32 | batches 4-10 | −1.9 | [−2.8; −1.0] | 0.0010 | 0.0011 | 0.0422 |

### Macro-F1

Macro-F1 is reported on the whole test scope of each experiment (batch 10 for `b1to9`, batches 4-10 pooled for `b1` and `b1_depuis_b1to9`; per-batch macro-F1 is not stored). Same marks, `**` = global Holm over the 48 macro-F1 tests (`summary/macro_f1_paired.csv`).

**`b1to9`, batch 10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | −1.0 | −2.8 | −2.5 | −1.1 |
| offset | −1.6** | −1.6* | −0.1 | −3.7 |
| gain | −7.5* | −2.8 | +3.0* | +1.9 |
| sensor_failure | −2.1 | −0.4 | −1.4 | −0.8 |

**`b1`, batches 4-10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | +0.8 | −0.6 | −2.6 | −1.2 |
| offset | −2.2* | −3.2* | −0.7 | −0.2 |
| gain | +1.9 | −1.5 | −0.9 | −0.6 |
| sensor_failure | −2.7 | −3.8* | −4.3* | −1.7 |

**`b1_depuis_b1to9`, batches 4-10**

| Variant | S32 | S16 | S8 | S4 |
|---|---|---|---|---|
| noise | +1.9* | −1.2 | −1.6 | −0.6 |
| offset | −0.2 | −1.6 | −0.5 | +0.1 |
| gain | −0.4 | −3.7 | −1.9 | −1.8 |
| sensor_failure | −1.9** | −3.9** | −3.4** | −1.3** |

### `b1to9`, batch 10 (10 seeds)

| Variant | Tier | Baseline | KD | Gain (pt) | 95% CI (pt) | p_holm (4 tiers) | p_holm (80 tests) |
|---|---|---|---|---|---|---|---|
| noise | S32 | 0.638 | 0.631 | −0.7 | [−1.9; +0.4] | 0.533 | 1.000 |
| noise | S16 | 0.654 | 0.637 | −1.7 | [−3.6; +0.1] | 0.262 | 1.000 |
| noise | S8 | 0.644 | 0.646 | +0.3 | [−2.2; +2.8] | 1.000 | 1.000 |
| noise | S4 | 0.570 | 0.564 | −0.5 | [−4.0; +2.9] | 1.000 | 1.000 |
| offset | S32 | 0.953 | 0.942 | −1.1 | [−1.6; −0.7] | 0.001 | 0.023 |
| offset | S16 | 0.934 | 0.928 | −0.6 | [−1.3; +0.1] | 0.135 | 1.000 |
| offset | S8 | 0.913 | 0.907 | −0.7 | [−2.1; +0.7] | 0.305 | 1.000 |
| offset | S4 | 0.788 | 0.760 | −2.8 | [−4.8; −0.7] | 0.044 | 0.970 |
| gain | S32 | 0.871 | 0.844 | −2.8 | [−5.4; −0.1] | 0.125 | 1.000 |
| gain | S16 | 0.813 | 0.811 | −0.2 | [−3.3; +2.9] | 0.885 | 1.000 |
| gain | S8 | 0.697 | 0.731 | +3.4 | [+1.2; +5.5] | 0.025 | 0.431 |
| gain | S4 | 0.660 | 0.693 | +3.3 | [−0.4; +6.9] | 0.143 | 1.000 |
| sensor_failure | S32 | 0.881 | 0.881 | +0.1 | [−0.7; +0.8] | 0.892 | 1.000 |
| sensor_failure | S16 | 0.861 | 0.864 | +0.3 | [−0.5; +1.0] | 0.892 | 1.000 |
| sensor_failure | S8 | 0.823 | 0.818 | −0.5 | [−1.0; −0.0] | 0.147 | 1.000 |
| sensor_failure | S4 | 0.707 | 0.697 | −1.1 | [−3.3; +1.1] | 0.892 | 1.000 |

![Baseline and KD students vs teacher](summary/fig_baseline_vs_teacher_b10.png)
![Gain of KD, batch 10](summary/fig_gain_b10.png)
![Gain of KD, batches 4-10](summary/fig_gain_b4_10.png)

## Contents

| Path | What |
|---|---|
| `Scenario_C_Distillation_synthetic.ipynb` | the experiment for one (`KIND`, `SCENARIO`) pair, set in the CONFIG cell |
| `run_all.py` | runs the 12 pairs and then rebuilds `summary/`: `python run_all.py --repo <projet-iot checkout>` (`--quick` smoke test written to `runs_quicktest/`, `--summary-only` to rebuild `summary/` from existing results, `--kinds` / `--scenarios` for a partial run) |
| `make_summary.py` | rebuilds every file of `summary/` from the 12 `results_*/` folders (also runnable alone: `python make_summary.py`) |
| `results_<kind>_<scenario>/` | CSVs (per batch, per run, paired stats, tuning grid), `kd_config.json`, figures |
| `runs/` | Model Saving Guide folders for seed 0: `gas_mlp_kd_<kind>_<scenario>_h<hidden>_s0_v1` (distilled) and `gas_mlp_nokd_...` (baseline), 96 in total, for role B |
| `summary/` | `all_paired.csv` (80 accuracy tests), `macro_f1_paired.csv` (48), `global_holm_80.csv`, `teachers.csv`, `teacher_check.csv` (every reported teacher batch, measured vs `metrics.json`), `selected.csv`, three figures |

`run_all.py` is the only way the folders `results_*/`, `runs/` and `summary/` are produced. Before saving the runs of a pair it deletes the previous runs of that same pair and asserts that exactly 8 are saved; at the end it lists any run folder that does not belong to the 12 pairs (it never deletes those).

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
- Loss: `alpha * CE + (1 - alpha) * T^2 * KL(softmax(teacher / T) || softmax(student / T))`; alpha = 1 is the baseline.
- T in {2, 4, 8} x alpha in {0.1, 0.3, 0.5, 0.7} chosen on validation with tuning seeds 100-101, disjoint from the 10 evaluation seeds (0-9). Paired t-test per seed, 95% CI.
- Multiple testing: Holm inside each family of 4 tiers (`p_holm`), and Holm over all 80 accuracy tests (`p_holm_global80`, 48 batch-10 tests + 32 tests on batches 4-10) or all 48 macro-F1 tests (`p_holm_global48`).
- Adam 1e-3, batch 64, 40 epochs, best validation epoch kept.

## Limits

- The test set of `b1to9` has 149 rows: one row is 0.67 point, so differences of about 1 point are hard to interpret.
- The files contain a single corruption realization (`seed = 0`); the 10 seeds vary the student training only.
- The validation set is small (about 40 rows for `b1`, 194 for `b1to9`) and, for `b1` and `b1_depuis_b1to9`, it covers batches 2-3 (mild corruption) while the test covers batches 4-10, so the choice of (T, alpha) cannot see the harder drift. alpha = 0.7 was selected everywhere and T = 2, 4 or 8 depending on the variant (`summary/selected.csv`). Whether this explains the `sensor_failure` losses was not tested.
- The two `b1` experiments share the same baseline students (same data, same seeds); only the teacher differs, so their baseline columns are identical.
- 80 accuracy tests and 48 macro-F1 tests are reported. Read the `**` results as the reliable ones and the `*` results as suggestive.
