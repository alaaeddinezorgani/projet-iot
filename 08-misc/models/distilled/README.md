# Knowledge distillation under drift (role C)

Distilling the FP32 base models (MLP 128→256→256→6, 101,382 parameters) into much smaller students, on the UCI Gas Sensor Array Drift dataset (13,910 measurements, 128 features, 6 gases, 10 chronological batches). The question: does a distilled student beat the same student trained alone (baseline), and does it matter whether the teacher has seen the drift?

## Claim

- With a teacher that has seen the drift (`b1to9`), distillation clearly helps: **+4.7 points (S32) and +5.2 points (S16)** of accuracy on batch 10, demonstrated over 10 seeds (`p_holm` ≤ 0.005). S16 keeps 95% of the teacher accuracy with 47× fewer parameters.
- With a teacher that never saw the drift (`b1`), gains are small and fragile (S16 on batches 4–10; S16 and S8 on batch 10 only).
- With the student data held fixed (`b1_depuis_b1to9`, same student data as `b1`), no gain is demonstrated: the drift knowledge of the teacher does not transfer when the student only sees batch 1.
- "No gain" is a valid result. All numbers below come from the notebooks and CSVs in this folder.

## Scenarios

| Scenario | Teacher | Student train | Validation | Test |
| --- | --- | --- | --- | --- |
| `b1to9` | `b1to9` (trained on batches 1–9) | batches 1–8 | batch 9 | batch 10 |
| `b1` | `b1` (trained on batch 1 only) | batch 1 | batches 2–3 | batches 4–10 |
| `b1_depuis_b1to9` | `b1to9` | batch 1 | batches 2–3 | batches 4–10 |

`b1_depuis_b1to9` uses exactly the same student data as `b1`, so the only difference with `b1` is the teacher. It separates teacher quality from the amount of student training data.

**Test range.** `b1` and `b1_depuis_b1to9` are tested on batches 4–10, while the quantization base model was tested on batches 2–10. Batches 2–3 are used here as validation, so they cannot also be test batches. For a like-for-like comparison with quantization, use the "batch 10 only" columns (or compare on batches 4–10).

**Unseen data.** The `b1to9` teacher saw batches 1–9 during its own training (batch 9 is only used by the student for validation). **Batch 10 is the only batch unseen by every model**, so it is the cleanest test. The teacher accuracy on batches 4–9 in the `b1to9` models is memorised and does not measure drift. For this reason every scenario also reports "batch 10 only".

## Protocol

- **Loss:** `L = α·CE + (1−α)·T²·KL(softmax(t/T) ‖ softmax(s/T))`. `α = 1` gives the baseline. A sanity check confirms that α = 1 gives weights identical to the baseline (max difference 0) and that α < 1 changes them.
- **Students:** one hidden layer, `Linear(128, h) → ReLU → Linear(h, 6)`.

| Student | Hidden units | Parameters | ONNX size | Smaller than teacher |
| --- | --- | --- | --- | --- |
| S32 | 32 | 4,326 | ≈ 19 KB | 23× |
| S16 | 16 | 2,166 | ≈ 10.5 KB | 47× |
| S8 | 8 | 1,086 | ≈ 6 KB | 93× |
| S4 | 4 | 546 | ≈ 4 KB | 186× |

- **Training:** Adam (lr 1e-3), batch size 64, 40 epochs, best validation epoch kept.
- **Fair comparison:** for each seed, the baseline and the distilled student start from the same weights and see the data in the same order. Only the teacher differs.
- **Scaler:** the student scaler is fitted on the student's own training batches only (no leakage from batch 9). The teacher uses its own scaler.
- **Tuning of (T, α):** grid T ∈ {2, 4, 8} × α ∈ {0.1, 0.3, 0.5, 0.7}, 2 tuning seeds (100, 101), judged on the validation batches. The best pair is then frozen. Tuning seeds are disjoint from evaluation seeds.
- **Evaluation:** 10 seeds (0–9), 4 sizes × 2 methods = 80 trainings per scenario, measured on the test batches.
- **Statistics:** paired difference by seed (distilled − baseline), paired t-test, 95% confidence interval, Holm correction over the 4 sizes. A gain is "demonstrated" only if `p_holm` < 0.05.
- **Fidelity:** percentage of student predictions identical to the teacher's.

## Results

Accuracy is the mean over 10 seeds. Gains are in percentage points with a 95% confidence interval.

### `b1to9` (T = 8, α = 0.7), test: batch 10

Teacher accuracy: **0.764** (0.989 on the batches it has seen).

| Size | Baseline | Distilled | Gain (pt) [95% CI] | `p_holm` | Verdict |
| --- | --- | --- | --- | --- | --- |
| S32 | 0.694 | 0.741 | +4.7 [+2.3; +7.0] | 0.005 | demonstrated |
| S16 | 0.676 | 0.729 | +5.2 [+3.1; +7.4] | 0.001 | demonstrated |
| S8 | 0.681 | 0.712 | +3.1 [−0.8; +7.0] | 0.205 | not demonstrated |
| S4 | 0.675 | 0.697 | +2.2 [−1.5; +5.8] | 0.214 | not demonstrated |

Fidelity to the teacher, baseline → distilled: S32 82.6% → 88.9%, S16 81.3% → 88.1%, S8 79.3% → 86.6%, S4 68.1% → 75.6%.

### `b1` (T = 2, α = 0.7), test: batches 4–10, and batch 10 only

Teacher accuracy: **0.342** on batches 4–10, **0.459** on batch 10 (0.991 on the batch it has seen).

| Size | Baseline (4–10) | Distilled (4–10) | Gain (pt) [95% CI] | `p_holm` | Baseline (b10) | Distilled (b10) | Gain (pt) [95% CI] | `p_holm` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S32 | 0.433 | 0.448 | +1.6 [−0.3; +3.5] | 0.287 | 0.414 | 0.429 | +1.5 [−0.6; +3.6] | 0.280 |
| S16 | 0.425 | 0.439 | +1.4 [+0.5; +2.3] | 0.021 | 0.401 | 0.434 | +3.3 [+1.5; +5.1] | 0.009 |
| S8 | 0.420 | 0.422 | +0.2 [−0.9; +1.2] | 1.000 | 0.415 | 0.441 | +2.6 [+0.8; +4.4] | 0.027 |
| S4 | 0.367 | 0.366 | −0.0 [−4.1; +4.0] | 1.000 | 0.383 | 0.388 | +0.5 [−3.7; +4.7] | 0.794 |

The students do better than their own teacher (0.42–0.43 vs 0.34): a teacher that never saw the drift has little to teach. Fidelity does not improve (S32: 52.3% → 53.8%, `p_holm` = 1.0).

### `b1_depuis_b1to9` (T = 2, α = 0.7), test: batches 4–10, and batch 10 only

Teacher accuracy on batch 10: **0.764**. Its accuracy on batches 4–9 (0.956 overall on batches 4–10) is memorised and not a drift measure.

| Size | Baseline (4–10) | Distilled (4–10) | Gain (pt) [95% CI] | `p_holm` | Baseline (b10) | Distilled (b10) | Gain (pt) [95% CI] | `p_holm` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S32 | 0.433 | 0.435 | +0.2 [−0.4; +0.8] | 0.898 | 0.414 | 0.426 | +1.1 [−0.6; +2.8] | 0.504 |
| S16 | 0.425 | 0.432 | +0.8 [−0.3; +1.8] | 0.605 | 0.401 | 0.426 | +2.5 [+0.6; +4.5] | 0.063 |
| S8 | 0.420 | 0.413 | −0.7 [−2.0; +0.7] | 0.898 | 0.415 | 0.425 | +1.1 [−0.5; +2.6] | 0.504 |
| S4 | 0.367 | 0.360 | −0.7 [−4.4; +3.1] | 0.898 | 0.383 | 0.382 | −0.1 [−3.0; +2.8] | 0.935 |

The baselines are identical to `b1` (same student, same data, same seeds); only the teacher changes. No gain is demonstrated. Fidelity stays low (S32: 42.9% → 43.2%).

### Comparison of the three scenarios

| Question | Answer |
| --- | --- |
| Does a teacher that saw the drift (`b1to9`) help the student? | Yes: S32 and S16 gain +4.7 and +5.2 points on batch 10, demonstrated. |
| Does a teacher that never saw it (`b1`) help? | Barely: S16 on batches 4–10; S16 and S8 on batch 10 only. |
| Is it the teacher or the student data? | With the student data held fixed (`b1_depuis_b1to9`), a drift-aware teacher gives no demonstrated gain. The larger `b1to9` gain is therefore not explained by the teacher alone: that student also trains on batches 1–8 (including drifted data). The `b1to9` and `b1` scenarios also differ in test batches, so compare them on batch 10. |

## Limitations

- **A single fully unseen test batch** (batch 10, 3,600 measurements). The 10 seeds measure training variability, not data variability.
- **The `b1to9` teacher saw batch 9**, which the student uses for validation. Batch 9 is therefore not an independent check of the teacher.
- **Tuning in `b1` and `b1_depuis_b1to9`:** no (T, α) pair beat the baseline on validation (batches 2–3). The notebooks warn about it and keep T = 2, α = 0.7. In these two scenarios, "no gain" is the expected outcome.
- One student architecture, one (T, α) pair for all sizes, 10 seeds. S8 and S4 are inconclusive in `b1to9` (the confidence interval contains 0).
- The teacher `scaler.pkl` was not provided for `b1to9`; the scaler was recomputed on batches 1–9 (the 0.989 accuracy on the batches it has seen confirms it).

## Files

Each scenario has its own folder, with its notebook, its saved models and its results:

```
distilled/
├── README.md
├── scenario_C_distillation_b1to9/
│   ├── scenario-c-distillation-b1to9.ipynb
│   ├── results_b1to9/
│   └── runs/
├── scenario_C_distillation_b1/
│   ├── distillation-b1.ipynb
│   ├── results_b1/
│   └── runs/
└── scenario_C_distillation_b1_depuis_b1to9/
    ├── b1-depuis-b1to9.ipynb
    ├── results_b1_depuis_b1to9/
    └── runs/
```

`runs/` holds one folder per saved model, named `gas_mlp_{kd|nokd}_<scenario>_<size>_s0_v1` (8 per scenario). Each has 10 files: `model.pt`, `model.onnx` (single file, verified identical to the PyTorch outputs), `scaler.pkl`, `config.yaml`, `train_log.csv`, `predictions.npz`, `metrics.json`, `cost.json`, `meta.json`, `env.txt`.

`results_<scenario>/` holds:

| File | Content |
| --- | --- |
| `kd_summary.csv` | baseline vs distilled table |
| `kd_paired_stats.csv` | paired statistics on all test batches |
| `kd_paired_batch10.csv` | paired statistics on batch 10 only (`b1` and `b1_depuis_b1to9`) |
| `kd_per_run.csv`, `kd_per_batch.csv`, `kd_gain_per_batch.csv` | per-seed results, per-batch accuracy, gain by batch |
| `kd_tuning_grid.csv`, `kd_saved_runs.csv`, `kd_config.json` | tuning grid, saved runs, configuration |
| `fig_acc_vs_size.png`, `fig_gain_paired.png`, `fig_drift_per_batch.png`, `fig_tuning_grid.png` | figures |

## How to run

1. Make the two base models (`b1` and `b1to9`, the two `model.pt` files) available to the notebook (on Kaggle, add them as an input dataset). The notebook recognises which is which from their behaviour, whatever their file names.
2. Open the notebook of the scenario and run all cells. Duration on CPU: about 15 minutes for `b1to9`, 1 to 2 minutes for `b1` and `b1_depuis_b1to9`.
3. Results are written to `results_<scenario>/`, models to `runs/`, and everything is zipped as `scenario_C_distillation_<scenario>.zip`.

Next step: quantize the distilled S16 / S32 students (INT8) with role B.
