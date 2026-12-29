# Models Directory

All experiment artifacts for **Compression Under Drift** (team Blueberry Pi): comparing FP32 baselines against quantized, pruned, and distilled models on both the real **UCI Gas Sensor Array Drift** dataset and 4 synthetic corruptions (`gain`, `noise`, `offset`, `sensor_failure`).

## Structure

```text
08-misc/models/
├── base/
│   ├── uci/                   # Canonical FP32 baseline (10-seed reference + b1 & b1to9 runs)
│   ├── scenarios-b-to-g/      # Corrected drift-study scenarios B–G
│   └── architectures/         # Side benchmark of alternative architectures
├── quantized/                 # UCI post-training INT8 quantization
├── pruned/                    # UCI unstructured & structured pruning
├── distilled/                 # UCI knowledge distillation (S32–S4)
├── synthetic_models/
│   ├── baseline/
│   │   ├── <k>/                   # FP32 baseline per corruption (<k> = gain|noise|offset|sensor_failure)
│   │   └── scenarios-b-to-g/{B..G}/<k>/  # Synthetic drift-study scenarios B–G per corruption
│   ├── quantized/<k>/         # INT8 quantization per corruption
│   ├── pruned/<k>/            # Pruning per corruption
│   └── distilled/             # GELU-corrected synthetic KD (results_*, runs/, summary/)
└── _archive/                  # Non-canonical, exploratory, and legacy files (do not cite in results)
    ├── onnx-dummy-benchmark/  # Self-contained dummy_mlp_* ONNX scripts & outputs
    ├── legacy-scenarios-a-to-g/  # Superseded Scenarios A–G push + loose early notebooks
    ├── exploratory/           # Early Role D FP32 vs INT8 exploration notebook
    └── offset-misplaced-noise/   # Stray baseline_noise run previously inside offset/
```

## Canonical result paths

| Branch | UCI (real) | Synthetic (`<k>` ∈ `gain`, `noise`, `offset`, `sensor_failure`) |
|---|---|---|
| Base (FP32) | `base/uci/baseline/outputs/baseline/` | `synthetic_models/baseline/<k>/base_<k>/outputs/baseline_<k>/` |
| Base Scenarios B–G | `base/scenarios-b-to-g/{B..G}/results_scenario_{B..G}/` | `synthetic_models/baseline/scenarios-b-to-g/{B..G}/<k>/results_scenario_{B..G}_<k>/` |
| Quantized | `quantized/` | `synthetic_models/quantized/<k>/Compression_Results_<k>/` |
| Pruned | `pruned/results_prune/outputs/baseline/` | `synthetic_models/pruned/<k>/results_prune_<k>/outputs/baseline_pruning_<k>/` |
| Distilled | `distilled/scenario_C_distillation_{b1,b1to9,b1_depuis_b1to9}/results_*/` | `synthetic_models/distilled/results_<k>_{b1,b1to9,b1_depuis_b1to9}/` and `summary/` |

## Notes

- Earlier docs/prompts may still reference `base/baseline (alaaeddine)/` (now `base/uci/`), `base/scénarios B-G_final/` (now `base/scenarios-b-to-g/`), or `base/new architectures_iot/` (now `base/architectures/`).
- Ignore everything inside `_archive/` when analyzing project results.
- Duplicate `.zip` archives next to extracted folders in `base/` were verified and removed (full history remains in git).
- Non-duplicate notebooks inside `pruned/` and `synthetic_models/` were kept as-is with their original names to avoid breaking references.
