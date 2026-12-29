# Compression Under Drift — Embedded Systems & IoT Project

> **Team Blueberry Pi** · Tasks board: [Typst project](https://typst.app/project/wCJb8JNikzBuXJQ3c6iR8l)

## Overview

This repository studies **how neural network compression interacts with sensor and dataset drift** in an IoT context. Starting from a compact FP32 MLP classifier trained on gas-sensor array readings, we compare **post-training quantization (INT8)**, **pruning (unstructured & structured)**, and **knowledge distillation** across two training regimes:

- **Fixed baseline (`b1` / `A_fixed`)**: train only on clean batch 1, then evaluate across later drifted batches.
- **Expanding training (`b1to9` / `B_expanding`)**: train on earlier batches (`1..t-1` or `1..9`) and evaluate on future batches (`t` or held-out batch `10`).

### Datasets

1. **Real dataset — UCI Gas Sensor Array Drift (Vergara et al., 2012)**
   13,910 measurements, 128 features (16 metal-oxide sensors × 8 features), 6 gases, 10 chronological batches spanning 36 months.
2. **Synthetic corruption suite** ([`04-data/synthetic_easier/`](04-data/synthetic_easier/GUIDE.md))
   Clean batch-1 rows (445 total) split into non-overlapping `batch1` (183), `middle` (113, batches 2–9), and held-out `batch10` (149) pools, with corruption ramping from batch 1 (clean) to batch 10 (max) across 4 separate datasets:
   - `gain`: sensitivity loss / aging, scaled down up to 95%
   - `noise`: zero-mean per-sample Gaussian noise up to 3σ
   - `offset`: systematic per-sensor baseline shift up to ~3σ
   - `sensor_failure`: dead sensors replaced by clean batch-1 median (up to 8 of 16 sensors)

### Compression Branches

- **Base (FP32)**: `128 → 256 → 256 → 6` MLP with BatchNorm, GELU, Dropout 0.2 (101,382 params).
- **Quantized (INT8)**: post-training static per-tensor, static per-channel, and dynamic quantization (~403 KB → ~114–127 KB ONNX).
- **Pruned**: unstructured global and layer-wise magnitude pruning (50–95%) plus structured neuron removal (hidden widths 192 → 32), with matched fine-tuning epochs against dense controls.
- **Distilled (KD)**: compact `128 → h → 6` ReLU students (`S32`, `S16`, `S8`, `S4`; 4,326 down to 546 params) trained with KL + CE loss on both UCI and all 4 synthetic corruptions.

### Repository Layout

- [`00-team/`](00-team/members.json) — Team roster (`members.json`).
- [`04-data/`](04-data/) — Data exploration notebook, shift/stats handoff, and the 4 synthetic CSV datasets + [`GUIDE.md`](04-data/synthetic_easier/GUIDE.md).
- [`08-misc/models/`](08-misc/models/README.md) — All model checkpoints, ONNX exports, notebooks, and result CSVs (real UCI + synthetic), plus `_archive/` for superseded/sandbox files.
- [`08-misc/state-of-the-art/`](08-misc/state-of-the-art/) — Literature notes per team member.
- [`08-misc/topic-exploration/`](08-misc/topic-exploration/) — Initial domain exploration PDFs.
- [`08-misc/systems/cloud-deployment/`](08-misc/systems/cloud-deployment/) — FastAPI + ONNX Runtime Docker prototype (`app.py`, `Dockerfile`, `docker-compose.yml`).
- `01-report/`, `02-source-code/`, `03-simulation/`, `05-planning/`, `06-presentation/`, `07-video/` — Top-level deliverable folders (currently placeholders).

For detailed branch notes, see:
- [`08-misc/models/README.md`](08-misc/models/README.md)
- [`08-misc/models/quantized/README.txt`](08-misc/models/quantized/README.txt)
- [`08-misc/models/distilled/README.md`](08-misc/models/distilled/README.md)
- [`08-misc/models/synthetic_models/distilled/README.md`](08-misc/models/synthetic_models/distilled/README.md)

---

## LLM & Agent Routing Guide

> Use this section to orient quickly, locate exact model artifacts and result CSVs, and avoid non-canonical or misleading files.

### 1. Project Context & Methodological Spec

- **Research question**: How is model compression (quantization, pruning, distillation) affected by dataset drift on real UCI gas-sensor data and controlled synthetic corruptions?
- **Canonical base architecture**: `Linear(128,256) → BatchNorm1d → GELU → Dropout(0.2) → Linear(256,256) → BatchNorm1d → GELU → Dropout(0.2) → Linear(256,6)` (101,382 params; trained 60 epochs, AdamW `lr=0.002`, `weight_decay=0.01`, `OneCycleLR`, no label smoothing, no augmentation, 10 seeds).
- **Distillation students**: `Linear(128,h) → ReLU → Linear(h,6)` (no BatchNorm) for `h ∈ {32, 16, 8, 4}` (`4,326 / 2,166 / 1,086 / 546` params), Adam `lr=0.001`, batch size 64, 40 epochs, best validation epoch, 10 seeds, Holm-corrected paired t-tests. Three KD setups:
  - `b1to9`: teacher `b1to9`, student train `1–8`, val `9`, test `10`.
  - `b1`: teacher `b1`, student train `1`, val `2–3`, test `4–10` (also reports `b10` separately).
  - `b1_depuis_b1to9`: teacher `b1to9`, student train `1`, val `2–3`, test `4–10` (isolates teacher drift exposure from student data).
- **Synthetic dataset splits**: `synthetic_{gain,noise,offset,sensor_failure}.csv` in `04-data/synthetic_easier/Datasets_Split/` have 1,236 rows each (`batch1`: 183, `batches 2–9`: 113 each sharing measurements with increasing corruption, `batch10`: 149 unseen test rows).

### 2. Exact Routing Table (Models & Results)

All active experiments live under `08-misc/models/`. Let `<k> ∈ {gain, noise, offset, sensor_failure}`:

| Branch | Dataset | Result CSVs & Summary Directory | Checkpoints / ONNX / Runs |
|---|---|---|---|
| **Base (FP32)** | UCI | `08-misc/models/base/uci/baseline/outputs/baseline/` | `08-misc/models/base/uci/baseline/runs/gas_mlp_fp32_{b1,b1to9}_v1/` (`model.pt`, `model.onnx`) + `.pt` ensembles in `outputs/baseline/` |
| **Base (FP32)** | Synthetic `<k>` | `08-misc/models/synthetic_models/baseline/<k>/base_<k>/outputs/baseline_<k>/` | `08-misc/models/synthetic_models/baseline/<k>/base_<k>/runs/gas_mlp_fp32_{b1,b1to9}_v1_<k>/` |
| **Base Scenarios B–G** | UCI | `08-misc/models/base/scenarios-b-to-g/{B..G}/results_scenario_{B..G}/` | `08-misc/models/base/scenarios-b-to-g/G/results_scenario_G/export/{models,onnx,scalers,logits}/` |
| **Base Scenarios B–G** | Synthetic `<k>` | `08-misc/models/synthetic_models/baseline/scenarios-b-to-g/{B..G}/<k>/results_scenario_{B..G}_<k>/` | `.../baseline/scenarios-b-to-g/G/<k>/results_scenario_G_<k>/export/{models,onnx,scalers,logits}/` |
| **Architectures Benchmark** | UCI | `08-misc/models/base/architectures/benchmark_architectures_results/` | `08-misc/models/base/architectures/benchmark_architectures_results/{mlp_baseline,resmlp_ln,cnn1d_grid,dscnn1d_tiny,tiny_transformer}/` |
| **Quantized (INT8)** | UCI | `08-misc/models/quantized/` (`01_Base_Model/`, `02_Best_Model/`, root CSVs) | `08-misc/models/quantized/06_Quantized_ONNX_Models/{Base_b1,Best_b1to9}/` |
| **Quantized (INT8)** | Synthetic `<k>` | `08-misc/models/synthetic_models/quantized/<k>/Compression_Results_<k>/` | `08-misc/models/synthetic_models/quantized/<k>/Compression_Results_<k>/06_Quantized_ONNX_Models/` |
| **Pruned** | UCI | `08-misc/models/pruned/results_prune/outputs/baseline/` | `.../baseline/pruned_pt/`, `.../baseline/pruned_onnx/`, dense `.pt` in `.../baseline/` |
| **Pruned** | Synthetic `<k>` | `08-misc/models/synthetic_models/pruned/<k>/results_prune_<k>/outputs/baseline_pruning_<k>/` | `.../baseline_pruning_<k>/pruned_pt/`, `.../baseline_pruning_<k>/pruned_onnx/` |
| **Distilled (KD)** | UCI | `08-misc/models/distilled/scenario_C_distillation_{b1,b1to9,b1_depuis_b1to9}/results_*/` | `08-misc/models/distilled/scenario_C_distillation_*/runs/gas_mlp_{kd,nokd}_*_v1/` |
| **Distilled (KD)** | Synthetic `<k>` | Cross-variant: `08-misc/models/synthetic_models/distilled/summary/`<br>Per-run: `08-misc/models/synthetic_models/distilled/results_<k>_{b1,b1to9,b1_depuis_b1to9}/` | `08-misc/models/synthetic_models/distilled/runs/gas_mlp_{kd,nokd}_<k>_*_v1/` |

### 3. Which CSV Answers Which Question

- **Base FP32 overall & per-batch metrics**: `reference_overall_full.csv`, `reference_summary_by_batch_full.csv`, `all_methods_per_batch_full.csv`, `results_mlp_fp32_reference_full.csv`.
- **Quantization batch-10 & calibration sweeps**: `04_Final_Summary_Table.csv`, `03_Size_Summary.csv`, `calibration_sweep_both.csv`, `01_Base_Model/quantization_per_batch_v2.csv`, `02_Best_Model/quantization_batch10.csv`.
- **Pruning vs dense controls**: `prune_final_batch10_full.csv`, `prune_comparison_full.csv`, `prune_vs_dense_ft_full.csv`, `results_prune_full.csv`.
- **Distillation (UCI & synthetic per-experiment)**: `kd_summary.csv`, `kd_paired_stats.csv`, `kd_per_batch.csv`, `kd_gain_per_batch.csv`, `kd_per_run.csv`.
- **Distillation synthetic cross-variant synthesis**: `summary/all_paired.csv`, `summary/global_holm_80.csv`, `summary/macro_f1_paired.csv`, `summary/teachers.csv`, `summary/teacher_check.csv`.

### 4. Guardrails & Caveats for Automated Analysis

- **NEVER cite or analyze `08-misc/models/_archive/`**:
  - `_archive/onnx-dummy-benchmark/`: `dummy_mlp_*` toy 3-feature ONNX models, `benchmark_results/`, `evaluation_results/`, `optimized_models/`.
  - `_archive/legacy-scenarios-a-to-g/`: superseded `Scenarios_A_to_G_With_save_thing/` (misnamed compression scenarios; superseded by `base/scenarios-b-to-g/`).
  - `_archive/exploratory/`: early `iot-gas-test.ipynb` exploration notebook.
  - `_archive/offset-misplaced-noise/`: stray `baseline_noise` directory previously located under `synthetic_models/baseline/offset/`.
- **Do not confuse `systems/cloud-deployment/` with the 128-feature gas model**: `08-misc/systems/cloud-deployment/app.py` expects 3 input features (`len(request.features) != 3`) for its prototype `model/model_fp32.onnx`.
- **Legacy path aliases**: older notes may refer to `base/uci/` as `base/baseline (alaaeddine)/`, `base/scenarios-b-to-g/` as `base/scénarios B-G_final/`, and `base/architectures/` as `base/new architectures_iot/`.
- **Fair-comparison caveats**:
  - Compare each compressed branch against its **own FP32 reference** (quantization uses a single model per setting rather than 10-seed means; splits and seeds differ across branches).
  - In `b1to9` distillation, the teacher saw batches 1–9 during training, so **batch 10 is the only unseen test batch** for `b1to9` comparisons.
  - Under `b1` on synthetic `gain`, FP32 accuracy on batch 10 is near chance (`~0.201`), so small positive deltas there are noise.
