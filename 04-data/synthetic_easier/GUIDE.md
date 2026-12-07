# Synthetic gas-sensor dataset (10 batches): guide

Project "Compression Under Drift" (team Blueberry Pi), Shift & Stats role.
This guide explains the notebook `syntheticgas-csv_v2.ipynb`, the CSV files it writes, and how to train and test models on them.

**In one sentence:** the notebook takes the clean batch 1 of the UCI Gas Sensor Array Drift data and builds a synthetic dataset with the **same structure as the real one: 10 batches, corruption growing with the batch index, batch 10 = the most corrupted = the test batch.**

---

## 1. What the dataset looks like

| Batch | Corruption strength | Role |
|---|---|---|
| 1 | none (clean) | like the real batch 1: the clean starting point |
| 2 ... 9 | grows in equal steps | intermediate batches |
| 10 | the maximum | the most corrupted batch = the test batch |

Four kinds of corruption, each one a **separate 10-batch dataset** (filter on the `kind` column):

| `kind` | What it imitates | What it does | Strength at batch 1 -> 10 |
|---|---|---|---|
| `noise` | electronic / environmental noise | random noise added to every value, redrawn in every batch | 0 -> 3 sigma (noise std = strength x sigma) |
| `offset` | baseline drift | all values of a sensor shifted by the same amount, always in the same direction, growing with the batch | 0 -> about a 3 sigma median shift |
| `gain` | loss of sensitivity (aging) | values of each sensor multiplied by (1 - loss) | 0 -> 95% loss (about a 1.7 sigma shift) |
| `sensor_failure` | dead sensors | all 8 features of k sensors replaced by the clean batch-1 median; dead sensors stay dead | 0 -> 8 sensors dead (two batches can share the same number) |

sigma = the standard deviation of a feature **inside one gas**, computed on the clean batch-1 rows. `strength` in the CSV is the exact number used for that batch.

### Where the rows come from (important)
Only batch 1 is clean (445 measurements), so we cannot invent ten sets of different clean measurements. The 445 measurements are split **by gas** into three separate pools:

| Pool | Used in | Default share (rows) |
|---|---|---|
| `batch1` | batch 1 (clean) | 40% (183) |
| `middle` | batches 2 to 9: **the same measurements** at growing corruption | 26% (113) |
| `batch10` | batch 10 only: measurements that appear **in no other batch** | 34% (149) |

Consequences you must know:
- A measurement of the `batch10` pool is never in any other batch, so **batch 10 is a fully independent test set**.
- Batches 2 to 9 share the same measurements (corrupted more and more), and they are all different from batch 1.
- A subset of each of the pools `batch1` and `middle` is flagged `val = 1` (20% by default): these are the **validation measurements**. A measurement is validation in **all** the batches where it appears.

---

## 2. The notebook

Two code cells. **Run them in order, every time.**

| Cell | Contains | You |
|---|---|---|
| 1 | `corruptions.py` (the corruption functions) | normally nothing |
| 2 | `make_dataset.py`: settings, split, building of the batches, writing of the files | change the settings here |

Cell 2 ends with:
```python
sys.argv = ["make_dataset.py", "/kaggle/input/datasets/datatou/gas-sensor-array-drift/Dataset", "--out", "/kaggle/working"]
main()
```
The first path is the folder containing `batch1.dat`; `--out` is where the files are written (Kaggle: download them from the Output tab).

### 2.1 Changing the split (which measurements go where)
Two ways, use one:
1. Edit the settings at the top of cell 2:
   ```python
   POOLS = {"batch1": 0.40, "middle": 0.26, "batch10": 0.34}   # shares of the 445 measurements, sum = 1
   VAL_SHARE = 0.2                                             # validation share inside batch1 and middle; 0 = none
   SPLIT_SEED = 0                                              # another random draw of the rows
   ```
2. Or add options to the `sys.argv` line (they win over the settings), for example
   `"--pools", "0.5", "0.2", "0.3", "--val", "0"`.

The script prints the number of rows of each gas in each pool. **Check it**: Acetaldehyde has only 30 rows, so a `batch10` share below 1/3 leaves it with fewer than 10 rows (the script warns you). The test pool (`batch10`) is drawn first: changing `VAL_SHARE` never changes which rows are in batch 10.

### 2.2 Changing the corruption
All in the settings of cell 2:

| You want to... | Change |
|---|---|
| Other shape of the growth (not linear) | `RAMP`, 10 numbers between 0 and 1, the fraction of the maximum used at batches 1..10. Example: `[(b/9)**2 for b in range(10)]` stays mild longer and rises late. |
| A weaker or stronger batch 10 | `MAX_LEVEL`: which level of `LEVELS` batch 10 reaches (for example `"noise": "medium"`), or edit the numbers in `LEVELS`. |
| Fewer / more kinds | add or delete lines in `LEVELS` (kinds known to cell 1: `noise`, `offset`, `gain`, `sensor_failure`, also `transient_only`, `sign_inversion`, `episode`; their strengths are not calibrated) |
| More realizations | `SEEDS` or `"--seeds", "10"`: the file grows 10 times (about 58 MB). Model seed *i* <-> corruption seed *i*. |
| Corrupt only some sensors | in `build_batch`, replace `"all"` by a list of sensor numbers 1..16 or `"group:1"` .. `"group:4"` |

The strengths in `LEVELS` were calibrated on the real batch 1 (levels = about 0.5 / 1 / 2 / 3 sigma). If you change a number, it no longer means that.

**After any change the files are different: do not mix files from different runs**, and tell the team which settings you used.

---

## 3. The files

| File | Content |
|---|---|
| `synthetic_batches.csv` | all rows of all batches and kinds. Default: 4,944 rows x 136 columns, about 6 MB (1,236 rows per kind: batch 1 = 183, batches 2-9 = 113 each, batch 10 = 149) |
| `batch_summary.csv` | one row per kind and batch: the strength, number of rows, the **measured** median shift and KS distance versus batch 1, next to the same numbers of the **real** dataset |

### 3.1 `synthetic_batches.csv`: one row = one measurement in one batch

| Column | Meaning |
|---|---|
| `batch` | 1 to 10 |
| `kind` | `noise`, `offset`, `gain` or `sensor_failure` (batch 1 is identical in all four kinds) |
| `strength` | strength used for this batch (0 at batch 1) |
| `seed` | corruption realization (0 by default) |
| `row_id` | row number of the measurement inside `batch1.dat`. **The same measurement keeps its `row_id` in every batch where it appears.** |
| `val` | 1 = validation measurement, 0 = training measurement (always 0 in batch 10) |
| `label`, `gas` | the gas: 0 Ethanol, 1 Ethylene, 2 Ammonia, 3 Acetaldehyde, 4 Acetone, 5 Toluene |
| `s01_dR` ... `s16_EMAd0.1` | the 128 features (16 sensors x 8), **raw sensor units**, already corrupted for that batch. They live on very different scales: always scale. |

### 3.2 `batch_summary.csv`: does the ramp look like the real dataset?
`median_shift_vs_batch1` and `median_ks_vs_batch1` are measured exactly like the exploration notebook measures the real batches (class-conditional shift in sigma, KS distance). `real_median_shift` and `real_median_ks` are the real dataset's values. Note: the zero-mean `noise` barely moves the means, so look at the KS column for it. Between different measurements the measure has a floor of about 0.2 even without corruption. Real drift is not monotone (its KS goes up and down); ours rises steadily by design.

---

## 4. Training: two protocols (both are supported)

Select rows with `kind`, `batch` and `val`. Fit the scaler / preprocessing on the **training rows only** and apply it, unchanged, to every other row. Never refit it on test rows (that would cancel the shift).

### Protocol A: train on batches 1 to 9, test on batch 10
| Use | Rows |
|---|---|
| Training (weights, scaler, INT8 calibration) | `batch <= 9` and `val == 0` |
| Validation (early stopping, model selection) | `batch <= 9` and `val == 1` |
| **Test** | `batch == 10` |
| Clean baseline | `batch == 1` and `val == 1` (clean and never trained on) |

The model sees corrupted data in training (batches 2-9). Batch 10 is stronger than anything in training and made of different measurements. Do not report scores on batches 2-9: they are training data.

### Protocol B: train on batch 1 only, test on batches 2 to 10 (the real-data protocol)
| Use | Rows |
|---|---|
| Training | `batch == 1` and `val == 0` |
| Validation | `batch == 1` and `val == 1` |
| **Test** | `batch` from 2 to 10, all rows, one score per batch |

Batches 2-10 contain no measurement of batch 1, so no test row was seen in training. The score as a function of the batch index shows how fast the model degrades.

### Code to reuse (both protocols)
```python
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

d = pd.read_csv("synthetic_batches.csv")
FEATS = [c for c in d.columns if c.startswith("s") and "_" in c]            # 128 feature columns
data = d[d.kind == "noise"]                                                 # one kind = one 10-batch dataset

PROTOCOL = "B"                                                              # "A" or "B"
if PROTOCOL == "A":
    train = data[(data.batch <= 9) & (data.val == 0)]; val = data[(data.batch <= 9) & (data.val == 1)]
    test_batches = [10]
else:
    train = data[(data.batch == 1) & (data.val == 0)]; val = data[(data.batch == 1) & (data.val == 1)]
    test_batches = list(range(2, 11))

# ... fit your scaler / model / quantization on train[FEATS], train.label ; use val for early stopping ...

rows = []
for b in [1] + test_batches:                                                # batch 1 (val rows) = clean baseline
    g = data[data.batch == b]
    g = g[g.val == 1] if b == 1 else g
    pred = predict(g[FEATS].values)                                         # your model with the preprocessing fitted on train
    rows.append(dict(kind="noise", batch=b, macro_f1=f1_score(g.label, pred, average="macro")))
results = pd.DataFrame(rows)
```
Rules for a fair comparison: compare models on the **same file and the same protocol**; use **macro-F1**; keep `kind` and `batch` in the results you send back; with several seeds, pair model seed *i* with corruption seed *i*. LogReg and Random Forest were only quick probes during the exploration: the project models are the MLPs.

---

## 5. Where things happen in the code (cell 2)
- `split_pools(...)`: splits the 445 measurements by gas into the three pools and flags the validation measurements. Called in `main()`.
- `build_batch(...)`: applies the corruption of one kind to the pool of one batch, with strength = maximum x `RAMP[batch-1]`. For `offset`, `gain` and `sensor_failure` the seed is the same in every batch, so the same sensors keep drifting and dead sensors stay dead. `noise` is redrawn in every batch.
- sigma and the physical bounds come from the **batch-1 pool** (`fit_reference_stats`); the rules `EMAi >= 0.0001` and `EMAd <= 0` are respected; `dR` may become negative (as in the real batch 10).
- The old two-file layout (`train.csv` + `synthetic_test.csv`, half clean / half corrupted) is replaced by this structure.

## 6. Flags that the Foundation role must know
1. **Batches 2–9 reuse the same measurements**

A "measurement" is one row: the sensors exposed to one gas once. In the real dataset, every batch holds new measurements, taken months apart. We only have 445 clean measurements, all from batch 1. To build batches 2–9, we take the same 113 measurements and corrupt them a bit more each time.

Think of one photo with more and more blur added. Batch 2 is slightly blurred, batch 3 more blurred, and so on. That gives 8 versions of the same 113 photos, not 8 sets of different photos. This has three effects:

- **Batches 2–9 are not independent**. If a model gets measurement #57 wrong, it will probably get it wrong in several batches. You effectively have 113 measurements, not 8 × 113. So don't run statistics that treat the batches as independent samples, such as confidence intervals pooled across them.
- **Under "train on 1–9", scores on batches 2–9 are not valid**. The model trained on those rows. Only batch 10 is a clean test.
Nothing leaks into the real tests. Batch 10 contains measurements that appear nowhere else. Under "train on batch 1, test on 2–10", no test row is in batch 1.

I couldn't avoid this. Cutting the 445 measurements into 10 separate chunks leaves about 44 rows per batch, and only about 3 Acetaldehyde rows each. That is too small to train on. What to tell the director: "same structure as the real dataset, but with only 445 clean measurements, batches 2–9 are corrupted versions of the same measurements."

2. **Batch 10 is harsher than real drift**
- What it measures: how far a typical feature's average moves, in units of its normal spread (σ).
- The comparison: real batches reach about 1.3σ at most, while our batch 10 offset reaches about 3σ.
- Why it's less alarming than it sounds: real drift is structured, so a 1.3σ real shift can hurt a lot. In my probe runs, real batches gave macro-F1 between 0.06 and 0.74, and our batch 10 gave about 0.12 to 0.6. So the damage is comparable, even though the number is bigger.
- If you want it milder: it's one setting, MAX_LEVEL, for example "severe" (2σ).


3. **Sensor failure repeats a value at batches 5 and 6**

The dead-sensor count has to be a whole number. With 8 dead sensors at batch 10, it goes 0, 1, 2, 3, 4, 4, 5, 6, 7, 8. Batch 6 is therefore no more corrupted than batch 5 for that kind, which slightly breaks "each batch is more intense". To make it strictly increasing you'd need 9 dead sensors at batch 10. That is a one-number change if you want it.

4. **Few Acetaldehyde rows in batch 10**

Acetaldehyde is the rarest gas, with only 30 real measurements, and batch 10 gets exactly 10 of them. One mistake changes that gas's accuracy by 10 points, and macro-F1 weights every gas equally, so this adds noise to the headline score. Using more seeds doesn't help, because the rows are the same. Giving batch 10 a larger share helps, but it takes rows from training. For now, treat per-gas results for Acetaldehyde with caution.