# Synthetic gas-sensor dataset: guide

Project "Compression Under Drift" (team Blueberry Pi), Shift & Stats role.
This guide explains the notebook `syntheticgas-csv.ipynb`, the CSV files it writes, and how to use them to train and test models.

**In one sentence:** the notebook takes the clean batch 1 of the UCI Gas Sensor Array Drift data, splits it into rows for **training** and rows for **testing**, and adds to the test rows a set of **artificially corrupted copies** (noise, offset, gain loss, dead sensors) at increasing strength, so that every model is tested on exactly the same shifted data.

---

## 1. The notebook

It has two code cells. **Run them in order, every time** (the second one needs what the first one defines).

| Cell | What it contains | What you do with it |
|---|---|---|
| 1 | `corruptions.py`: the functions that corrupt the data | Normally nothing. Edit only to add a new kind of corruption. |
| 2 | `make_dataset.py`: loads `batch1.dat`, splits it, writes the CSV files | This is where the settings are. The last two lines run it. |

Cell 2 ends with:

```python
sys.argv = ["make_dataset.py", "/kaggle/input/datasets/datatou/gas-sensor-array-drift/Dataset", "--out", "/kaggle/working"]
main()
```

The first path is the folder containing `batch1.dat`, and `--out` is where the CSV files are written (on Kaggle: `/kaggle/working`, then download them from the Output tab). Change these two paths if your data is elsewhere.

### 1.1 If you want another training split

The split is a set of **shares of batch 1** (they must sum to 1). Right now it is 50/50: `train 0.5, val 0.0, test 0.5`.
There are two ways to change it. Use **one** of them.

1. **Edit the settings** at the top of cell 2:
   ```python
   SPLIT = {"train": 0.5, "val": 0.0, "test": 0.5}      # example for train/val/test: 0.5 / 0.1 / 0.4
   SPLIT_SEED = 0                                       # change to get a different random draw of the rows
   ```
2. **Or add arguments** to the `sys.argv` line (they win over the settings above):
   ```python
   sys.argv = ["make_dataset.py", "<data folder>", "--out", "/kaggle/working", "--train", "0.5", "--val", "0.1", "--test", "0.4"]
   ```

What happens when you change it:

- The script prints a table with how many rows of each gas go to train, val and test. **Check it.** Acetaldehyde has only 30 rows in batch 1, so a small test share leaves very few of them (the script warns you if a gas has fewer than 10 test rows).
- A `val` share above 0 makes the script also write `val.csv`. With `val = 0.0` it does **not** write `val.csv`, and it does **not** delete an old one: **delete any old `val.csv`** so nobody uses a stale file.
- The test rows are chosen first. If you keep the same `test` share and only move rows between train and val, the **test rows stay identical**. If you change the `test` share, the test rows change, so **every model has to be re-tested**.
- Sigma (see section 2) is recomputed from the new training rows, so the corruption adapts automatically.
- Tell the team the split you used. Everyone must use files from the **same run**.

### 1.2 If you want to change the corruptions

All corruption settings are in the `LEVELS` dictionary (cell 2) and in `SEEDS`:

```python
LEVELS = {
    "noise":          {"mild": 0.5, "medium": 1.0, "severe": 2.0, "extreme": 3.0},
    "offset":         {"medium": 0.68359375, "severe": 1.484375, "extreme": 2.2265625},
    "gain":           {"medium": 0.5046875, "severe": 0.95},
    "sensor_failure": {"medium": 2, "severe": 4, "extreme": 8},
}
SEEDS = range(10)
```

| You want to... | Do this |
|---|---|
| Change the strength of a level | Change its number in `LEVELS` (units in the table of section 2). |
| Add or remove a level | Add or delete an entry, for example `"mild": 0.3`. The level name is free text and ends up in the `level` column. |
| Remove a whole kind | Delete its line from `LEVELS`. |
| Add another kind | Add a line with one of the kinds known to cell 1: `gain`, `offset`, `noise`, `transient_only` (offset on the 6 EMA features only), `sign_inversion` (a fraction of cells, 0 to 1), `episode`, `sensor_failure`. Its strengths are **not calibrated** until someone calibrates them: say so. |
| Fewer or more random draws | Change `SEEDS` (`range(5)` makes the file half as big). |
| Corrupt only some sensors | In `make_test_table`, replace `"all"` in the `C.corrupt(...)` call by a list of sensor numbers 1 to 16, for example `[1, 2, 9, 10]`, or by `"group:1"` to `"group:4"`. |

Important: the numbers for `offset` and `gain` came from a calibration done on the **50/50 split of the real batch 1**, so that their levels correspond to median shifts of about 0.5 / 1 / 2 / 3 sigma (mild / medium / severe / extreme). They are expressed in sigma, so they stay roughly right for another split, but the exact calibration belongs to the 50/50 split. Levels that changed nothing in the first tests were dropped (no `mild` for offset, gain and sensor failure; no `extreme` for gain, which cannot go beyond about 1.7 sigma). If you change a strength, the level name no longer means "0.5 / 1 / 2 / 3 sigma".

### 1.3 Things to watch

- **Run cell 1 before cell 2**, and again after restarting the notebook.
- The corruptions are **deterministic**: the same settings and the same seeds always give the same files.
- Changing the split, `LEVELS` or `SEEDS` changes the files. Do not mix files from different runs.
- Files are overwritten with the same names. Download them before running a new version.

---

## 2. What the notebook produces

| File | Rows | Columns | Size | Written |
|---|---|---|---|---|
| `train.csv` | 223 | 131 | about 0.3 MB | always |
| `synthetic_test.csv` | 26,862 | 134 | about 31 MB | always |
| `val.csv` | depends on the split | 131 | small | only if the `val` share is above 0 |

(Numbers for the current 50/50 split.)

### 2.1 `train.csv`: clean rows to train on

One row = **one real measurement** (one exposure of the sensor array to one gas) from batch 1. Nothing is modified.

| Column | Meaning |
|---|---|
| `row_id` | row number of this measurement inside `batch1.dat` (starting at 0) |
| `label` | gas class, 0 to 5 |
| `gas` | gas name for that label: 0 Ethanol, 1 Ethylene, 2 Ammonia, 3 Acetaldehyde, 4 Acetone, 5 Toluene |
| `s01_dR` ... `s16_EMAd0.1` | the 128 features: 16 sensors x 8 features, in raw sensor units |

The 8 features of each sensor are: `dR`, `dR_norm`, `EMAi0.001`, `EMAi0.01`, `EMAi0.1`, `EMAd0.001`, `EMAd0.01`, `EMAd0.1`. They live on very different scales (`dR` is in the tens of thousands, the others in single digits or tens), so **always scale before training**.

### 2.2 `synthetic_test.csv`: test rows, clean and corrupted

One row = **one test measurement, in one version**. The version is given by `kind`, `level` and `seed`.

| Column | Meaning |
|---|---|
| `row_id` | row number inside `batch1.dat` of the original measurement. **All versions of the same measurement share the same `row_id`**, so you can pair them. |
| `kind` | `clean`, or the type of corruption: `noise`, `offset`, `gain`, `sensor_failure` |
| `level` | `clean`, or the strength: `mild`, `medium`, `severe`, `extreme` |
| `seed` | which random draw of the corruption (0 to 9). For `clean` it is always 0. |
| `label`, `gas` | same as in `train.csv` |
| 128 feature columns | same as in `train.csv`; for a corrupted row they hold the **corrupted values** |

How the file is organised: 222 test measurements, each present in **121 versions** (1 clean + 12 corruption settings x 10 seeds) = 26,862 rows.

| kind | levels | rows |
|---|---|---|
| clean | clean | 222 |
| noise | mild, medium, severe, extreme | 2,220 each (222 x 10 seeds) |
| offset | medium, severe, extreme | 2,220 each |
| gain | medium, severe | 2,220 each |
| sensor_failure | medium, severe, extreme | 2,220 each |

What each corruption does to a row (sigma = the standard deviation of that feature **inside one gas**, computed on `train.csv`):

| kind | What it imitates | What it does | Strength |
|---|---|---|---|
| `noise` | electronic or environmental noise | adds random noise to every value, different for each value | noise standard deviation = strength x sigma (mild 0.5, medium 1, severe 2, extreme 3 sigma) |
| `offset` | baseline drift | shifts all values of a sensor by the same amount, up or down (direction drawn per sensor and seed), the same for all rows of that seed | calibrated so the median class-conditional shift is about 1 / 2 / 3 sigma (medium / severe / extreme) |
| `gain` | loss of sensitivity with aging | multiplies the values of each sensor by (1 - loss) | medium about 50% average loss, severe about 95%; this is about a 1 and 1.7 sigma shift |
| `sensor_failure` | dead or stuck sensors | all 8 features of k sensors are replaced by the training median | medium 2, severe 4, extreme 8 sensors |

Physical rules are respected: `EMAi` never goes below 0.0001 and `EMAd` never above 0 because of a corruption, and `dR` can become negative (it does in the real batch 10).

An example (same measurement, `row_id` 2, four versions; the values depend on the seed):

| row_id | kind | level | seed | label | gas | s01_dR | s01_EMAd0.1 |
|---|---|---|---|---|---|---|---|
| 2 | clean | clean | 0 | 0 | Ethanol | 42103.6 | -12.2 |
| 2 | noise | mild | 0 | 0 | Ethanol | -10290.1 | -18.7 |
| 2 | offset | medium | 0 | 0 | Ethanol | -14477.9 | -70.6 |
| 2 | sensor_failure | medium | 0 | 0 | Ethanol | 42103.6 | -12.2 |

(In the last row sensor 1 was not one of the failed sensors for that seed, so its values did not change; other sensors did.)

---

## 3. Difference between `train.csv` and `synthetic_test.csv`

| | `train.csv` | `synthetic_test.csv` |
|---|---|---|
| Rows | 223 measurements | the **other** 222 measurements (no row is in both files) |
| Corrupted? | never | clean version + corrupted versions |
| Purpose | fit the model, the scaler, the INT8 calibration | measure how the model behaves, with and without shift |
| Extra columns | none | `kind`, `level`, `seed` |
| Seen by the model during training? | yes | **never** |

Both come from batch 1 (same period, same sensors), so there is **no real drift between them**. All the shift the models see in `synthetic_test.csv` is the synthetic shift we added. The real drift is in the original batches 2 to 10, which are not in these files.

---

## 4. Where the 50/50 split happens and where it is used

**Where it happens:** in cell 2, the function `split_indices(y, split, seed)`, called in `main()` as `tr, va, te = split_indices(y, split)`. It is controlled by `SPLIT` (or the `--train/--val/--test` arguments) and `SPLIT_SEED`. For each gas separately it shuffles the rows of batch 1 with the seed and puts 50% in test and the rest in train, so every gas has about the same share in both sets (stratified). The original row order is kept.

Result for the current run (rows per gas):

| | Ethanol | Ethylene | Ammonia | Acetaldehyde | Acetone | Toluene | total |
|---|---|---|---|---|---|---|---|
| train | 45 | 49 | 42 | 15 | 35 | 37 | 223 |
| test | 45 | 49 | 41 | 15 | 35 | 37 | 222 |

**Where it is used (three places, all in `main()`):**

1. `stats = C.fit_reference_stats(X[tr], y[tr])`: sigma and the physical bounds are computed from the **train** rows only. This is why the corruption strength is expressed in sigma of the clean training data.
2. `train.csv` is written from the **train** rows.
3. `synthetic_test.csv` is built from the **test** rows (`make_test_table(X[te], ...)`): this is the only place where corruptions are applied.

The same 50/50 split (same seed) was used earlier when the strengths of `offset` and `gain` were calibrated, which is why those numbers are in `LEVELS`.

---

## 5. Why `kind = clean` is in `synthetic_test.csv`

The `clean` rows are the **same 222 test measurements without any corruption**. They are the baseline of the comparison:

- **Degradation is always measured against clean.** "The model loses X points at `noise severe`" means: its score on the clean version of those rows minus its score on the corrupted version. Same rows, so the difference comes only from the corruption.
- **Clean test performance must not come from `train.csv`.** The model has seen those rows, so its score there is too optimistic. The clean rows of the test set were never used for training.
- **It shows whether a compressed model is already worse before any shift** (for example INT8 versus FP32 on clean data), and then whether that gap **grows** when the data is shifted. That is the main question of the project.
- **It is only included once** (`seed = 0`): clean data does not depend on the seed, so there are no ten identical copies.

---

## 6. Which tables to use to train models, and how

**Train only on `train.csv`.** Never train, scale, tune, early-stop or calibrate INT8 on `synthetic_test.csv`: its corrupted rows are the examination, not the lesson.

| Need | Use |
|---|---|
| Fit the model weights | `train.csv` |
| Fit the scaler / preprocessing | `train.csv` only (then apply it to the test rows) |
| INT8 calibration data | clean rows of `train.csv` |
| Early stopping / choosing hyperparameters | `val.csv` if it exists; with the 50/50 split there is none, so **carve a validation part out of `train.csv` inside your training code** (for example 20%, stratified by `label`) |
| Baseline score | `synthetic_test.csv` with `kind == "clean"` |
| Score under shift | `synthetic_test.csv`, one `(kind, level, seed)` group at a time |
| Realism check with natural drift | the original batches 2 to 10 (not in these files) |

The team's preprocessing choice (for example arcsinh followed by standardization, or standardization only) is agreed outside this guide; whichever it is, **fit it on the training rows only** and apply it to the raw values of the test rows.

**Baseline score** → `synthetic_test.csv` with **kind == "clean"**
This is the model's score on the 222 test measurements with nothing corrupted. It answers "how good is the model when the data looks like the training data?" It is the reference point for everything else. Score it on these rows, not on `train.csv`, because the model has already seen the training rows and would look too good there.

**Score under shift** →`synthetic_test.csv`, **one (kind, level, seed) group at a time**
This is the same model scored on the corrupted versions of those 222 measurements. Each group is one setting, for example noise at medium level with seed 3. It gives 222 rows, so you get one score per setting. Then:

- Compare it with the baseline from the previous row. The difference is how much that corruption hurts the model.
- Repeat for every group, such as `noise/mild`, `noise/medium` and `offset/severe`, to see how the score falls as the shift gets stronger.
- Keep the seed in your results, because the same setting with seeds 0 to 9 gives ten scores, and their average and spread tell you how stable the result is.

**Realism check with natural drift** → **the original batches 2 to 10**
Our corruptions are artificial. This row checks whether the model also struggles on real drift. Batches 2 to 10 of the original dataset were recorded months to years after batch 1 on the same sensors, so their drift is natural. They are not in `train.csv` or `synthetic_test.csv`, so you take them from the original `batch2.dat` … `batch10.dat`. Apply the same preprocessing you fitted on `train.csv`, then score the model per batch. If a model fails badly on the synthetic data but is fine on the real batches, the synthetic shift is probably harsher than real life. If it fails on both, the synthetic data is a fair stand-in for real drift.

The table says "not in these files" because the notebook only reads `batch1.dat`.

A minimal pattern that every role can reuse:

```python
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

train = pd.read_csv("train.csv")
test  = pd.read_csv("synthetic_test.csv")
FEATS = [c for c in train.columns if c.startswith("s") and "_" in c]     # the 128 feature columns

# 1) train on clean training rows only (build your validation part from `train` if you need one)
X_train, y_train = train[FEATS].values, train["label"].values
# ... fit scaler / model / quantization on X_train, y_train ...

# 2) evaluate on every version of the test rows
rows = []
for (kind, level, seed), g in test.groupby(["kind", "level", "seed"]):
    X, y = g[FEATS].values, g["label"].values
    pred = predict(X)                       # your model: preprocessing fitted on train + prediction
    rows.append(dict(kind=kind, level=level, seed=seed,
                     acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro")))
results = pd.DataFrame(rows)
```

Rules for a fair comparison:

- Use **macro-F1** (the classes are not balanced across batches), not only accuracy.
- Compare models on the **same rows**: `row_id` is the same for every version of a measurement, so paired comparisons are possible.
- Pair **model seed i with corruption seed i**.
- Evaluate **all models you compare** (FP32, INT8, pruned, distilled; every capacity tier) on the **same file from the same run**.
- Keep `kind`, `level` and `seed` columns in the results you send back, so results from different people can be merged.
- LogReg and Random Forest were only quick probes during the exploration. The project models are the MLPs.
