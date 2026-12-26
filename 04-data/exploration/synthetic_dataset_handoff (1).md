# Handoff: building the synthetic (corrupted) dataset

Project: **Compression Under Drift** (team Blueberry Pi). Role: **D, Shift & Stats**.
Use this document to start a new chat. Upload it together with the files listed in section 9, then paste the starting message from section 0.

---

## 0. Starting message to paste in the new chat

> I am the Shift & Stats role (D) of the project "Compression Under Sensor Shift: When Do Quantized, Distilled and Pruned Models Fail, and Can a Cascade Fix It?". I attached a handoff document with everything we established during the data exploration of the UCI Gas Sensor Array Drift dataset. Your task: build a reusable, reproducible module that generates synthetic corruptions of the test data, calibrate its severity levels against the real drift measured in the dataset, validate it, and export what the other roles need. Read the whole document first, list anything unclear or inconsistent, then follow section 7 step by step. I prefer reusable, code-focused patterns: functions with clear signatures, a config file, unit tests. Ask me to run things on Kaggle when you cannot access the data.

---

## 1. Project context

- **Question.** How do quantized (INT8), distilled and pruned models behave when sensor readings drift, depending on model capacity, compression method and shift type? Can a cascade (small model escalating uncertain predictions to a larger one) fix it?
- **Audience / path.** IoT engineers; research path; simulation only (Wokwi / ESP32, Python, PyTorch or TFLite, MQTT and Node-RED for an optional cascade).
- **Roles.** A Training (FP32 models, 10 seeds, per-batch curves), B Compression (INT8, size and latency, pruning), C Distillation, **D Shift & Stats (synthetic corruptions, severity calibration, statistical analysis, reproducibility)**, E Systems (ESP32 / Wokwi demo, cascade), Lead Foundation (data loader, split protocol, baseline, integration).
- **My deliverables as D.** (1) the corruption generator, (2) severity calibration, (3) the statistical analysis of everyone's results (later), (4) reproducibility checks.

## 2. The dataset in 10 lines

- UCI "Gas Sensor Array Drift" (id 224), Vergara et al. 2012, CC BY 4.0. 13,910 measurements, 16 metal-oxide sensors, 6 gases, collected Jan 2007 to Feb 2011 (36 months), split into 10 batches.
- 128 features = 8 per sensor, sensor-major. Column names in our notebook: `s01_dR`, `s01_dR_norm`, `s01_EMAi0.001`, `s01_EMAi0.01`, `s01_EMAi0.1`, `s01_EMAd0.001`, `s01_EMAd0.01`, `s01_EMAd0.1`, then `s02_...` up to `s16_...`. Extra columns: `batch`, `label` (1 to 6), `row_in_file`.
- `dR`: maximal resistance change relative to baseline (response amplitude). `dR_norm`: the same quantity as a ratio to the baseline.
- `EMAi` / `EMAd`: extreme value of an exponential moving average of the **resistance change between consecutive samples** (`y[k] = (1-a) y[k-1] + a (R[k]-R[k-1])`, `y = 0` at start): maximum during the rising phase (`EMAi`), minimum during the decaying phase (`EMAd`); `a` = 0.001, 0.01, 0.1.
- Labels: 1 Ethanol, 2 Ethylene, 3 Ammonia, 4 Acetaldehyde, 5 Acetone, 6 Toluene. No concentration values in this version.
- Batch to months: 1: [1,2], 2: [3,4,8,9,10], 3: [11,12,13], 4: [14,15], 5: [16], 6: [17..20], 7: [21], 8: [22,23], 9: [24,30], 10: [36]. Batches are **not evenly spaced in time**.
- Batch sizes: 445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600.
- Gas counts per batch (Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene): b1 90, 98, 83, 30, 70, 74; b2 164, 334, 100, 109, 532, 5; b3 365, 490, 216, 240, 275, 0; b4 64, 43, 12, 30, 12, 0; b5 28, 40, 20, 46, 63, 0; b6 514, 574, 110, 29, 606, 467; b7 649, 662, 360, 744, 630, 568; b8 30, 30, 40, 33, 143, 18; b9 61, 55, 100, 75, 78, 101; b10 600 each.
- Data quality: 0 NaN, 0 inf, 0 duplicates, no constant columns. No cleaning decided so far.
- Our Kaggle copy is a third-party upload (`/kaggle/input/datasets/datatou/gas-sensor-array-drift/Dataset`). Checked: the last 120 rows of batch 10 (corrupted in the original release) look clean, so it appears to be the corrected file.
- **Rows inside a file are grouped by gas** (the last 120 rows of batch 10 are 60 Acetaldehyde + 60 Acetone; extreme samples are consecutive rows). Never split a batch by row position. Neighbouring rows are near-duplicates (thin single-colour streaks in the PCA) but the leakage is small: inside batch 1, random 5-fold CV versus block CV (whole stretches of each gas held out) gives macro-F1 0.976 vs 0.976 (LogReg) and 0.937 vs 0.908 (RF). Stratified random splits are acceptable; block CV is a sensitivity check. Whether row order is chronological is still unverified.

## 3. What the exploration established (facts the corruptions must respect)

**Scales (median over sensors, by feature type)**

| Type | median mean | median std | min | max | median skew |
|---|---|---|---|---|---|
| dR | 18,822 | 13,383 | -23,661 | 670,687 | 1.3 |
| dR_norm | 5.75 | 4.73 | 0.088 | 31,165 | 4.2 |
| EMAi 0.001 | 6.5 | 4.8 | 0.0001 | 169 | 1.4 |
| EMAi 0.01 | 11.8 | 12.4 | 0.0001 | 731 | 2.0 |
| EMAi 0.1 | 17.5 | 15.9 | 0.0001 | 12,006 | 4.2 |
| EMAd 0.001 | -4.4 | 3.6 | -131 | 0 | -1.7 |
| EMAd 0.01 | -7.1 | 6.7 | -407 | 22 | -2.9 |
| EMAd 0.1 | -15.0 | 19.1 | -2,946 | 117 | -7.2 |

- Scales differ by 3 to 4 orders of magnitude (dR vs the rest) and also between sensors of the same type. **All corruption strengths must be expressed per feature, in standard deviations.**
- Sign structure: EMAi > 0 with a floor of 0.0001 (only 13, 19, 36 values sit on it per EMAi type), EMAd <= 0 in all but 36 cells (16 for EMAd 0.01, 20 for EMAd 0.1). `dR` is negative in 0.4% of cells, **concentrated in batch 10** (185 of the 221 rows with a negative `dR`; about 5% of batch 10), mostly on s11, s03, s09, s04, s12: a late sign change of the main response. So `dR` must **not** be clipped at 0. Clip EMAi at 0.0001 and EMAd at 0 after corrupting.
- Five extreme samples, all in batch 2: rows 220 to 222 (Ethanol) and 379 to 380 (Ethylene) of `batch2.dat`; the worst has PC1 of about 2,000 with plain standardization. They look like short sensor glitches. They are kept but flagged; they inflate std, so use robust statistics or `arcsinh` for `sigma_f` and preprocessing.
- Sensor structure (rank correlation of `dR_norm`): mutual best matches (s03,s04), (s05,s06), (s07,s08), (s09,s10), (s11,s12), (s13,s14), (s15,s16); s01 and s02 are both closest to s09. Hypothesis (to confirm): 4 sensor models x 4 units, groups {1,2,9,10}, {3,4,11,12}, {5,6,13,14}, {7,8,15,16}. The sensors with abrupt batch 10 drift (1, 2, 9, 10) would be one model.
- Heavy tails: 36 of 128 features have |skew| > 5, but 13 of them only because of the 5 glitch rows of batch 2 (23 remain without them; other extreme samples exist, for example `s02_dR_norm`, `s03_EMAi0.1`, `s04_EMAi0.1`). Do not delete extreme values blindly (they may be drift); prefer robust statistics or an `arcsinh` transform. Note the glitch rows are in batch 2, not in the clean training batch 1, so `sigma_f` from batch 1 is not affected; batch-2 means in the drift table are (medians over features make the table robust).
- **Extreme rows come in runs** (task T9; row score = max over features of the robust |z| after `arcsinh`, computed within each (batch, gas) group of at least 10 rows, so gas and batch effects are removed): 1,062 / 768 / 307 rows (7.6% / 5.5% / 2.2%) exceed 10 / 15 / 30. Rows above 15 form 230 bursts of consecutive rows of one gas. *Short* bursts (1 to 11 rows, for example batch 6 rows 959 to 961, batch 8 rows 264 to 266) look like glitches. *Long* bursts (23 to 102 rows, for example batch 9 rows 0 to 42 and 45 to 54, batch 6 rows 825 to 926 and 2200 to 2299) look like a series that differs from the rest of that gas in the batch: possibly a different month inside the batch (batches span up to 5 months), a different concentration range, or a sensor episode (not distinguished yet). 13 of the 15 strongest bursts have their top feature on s01, s02, s09 or s10 (the hypothesised sensor model {1, 2, 9, 10}, also the one with abrupt drift at batch 10). Over all 230 bursts the picture is wider: 44% have their top feature on {1,2,9,10}, at least 41% on {3,4,11,12} (s04 alone 52, s11 31, s12 12), and at most about 14% on the two other hypothesised groups. Episodes therefore concentrate on two sensor models. Most bursts are very short (92% last 1 to 5 rows; only 7 exceed 20 rows) and they are concentrated in batches 6, 8, 9 and 10 (19%, 13%, 10% and 5% of rows flagged versus 2.5% or less in batches 1, 2, 3, 5, 7). Caveat: slow EMA features (alpha 0.001) vary little inside a group, so a small MAD can inflate their z. These rows are real behaviour: keep and flag them, and use robust statistics.
- Redundancy: 474 of 8,128 feature pairs have Spearman |rho| > 0.95 (73 above 0.99); the most correlated are neighbouring sensors of the same feature type (s07/s08, s15/s16). Which sensors are corrupted therefore changes the difficulty.

**Real drift (class-conditional, versus batch 1)**
- Method: for each gas present with at least `MIN_N = 10` samples in both batches, shift = |mean_b - mean_1| / std_1 (within-gas std of batch 1), then average over gases; KS = two-sample KS statistic, averaged over gases. Per-feature values are summarised by medians.
- Anchor table (median and 90th percentile over the 128 features):

| batch | median shift (sigma) | p90 shift | median KS | p90 KS |
|---|---|---|---|---|
| 2 | 0.67 | 1.72 | 0.41 | 0.53 |
| 3 | 0.91 | 2.11 | 0.51 | 0.67 |
| 4 | 1.28 | 3.23 | 0.65 | 0.84 |
| 5 | 1.22 | 3.06 | 0.68 | 0.88 |
| 6 | 1.13 | 2.43 | 0.61 | 0.80 |
| 7 | 1.19 | 2.38 | 0.56 | 0.73 |
| 8 | 1.21 | 1.99 | 0.66 | 0.89 |
| 9 | 1.22 | 1.94 | 0.72 | 0.89 |
| 10 | 1.02 | 2.03 | 0.38 | 0.63 |

- Patterns: EMA features drift more than steady-state ones (EMAi 0.01 / 0.1 up to 3.0 / 2.7 sigma, EMAd 0.1 up to 4.6 sigma at batch 4; dR about 0.6 to 1.3). Faster filters (a = 0.1) drift more. `dR_norm` has a moderate mean shift but KS 0.84 to 0.85 at batches 8 and 9 (spread/shape change).
- Two kinds of drift: **gradual then partial recovery** (`s05_EMAi0.1`, `s13_EMAi0.1`: rise to about 4 to 4.6 sigma at batches 4 to 5 then decline) and **abrupt at the end** (`EMAd0.1` of s01, s02, s09, s10: about 1 sigma until batch 9, then about 7 to 10 sigma at batch 10).
- Drift is not monotonic in the batch index (batch 10 has among the lowest KS of the late batches).
- Caveat: sigma comes from only 30 to 98 samples per gas in batch 1, and shift/KS are per-feature statistics that ignore relations between features.

**Baseline behaviour (exploratory, single seed, StandardScaler + LogReg / RandomForest).** These two classical models were used only as fast, tuning-free probes of how a classifier degrades under drift. They are **not** the project's models: the team trains MLPs of several depths (capacity tiers). The numbers below describe LogReg and RF and must not be quoted as the project baseline.
- In-distribution (5-fold CV inside batch 1): LogReg 0.98, RF 0.964.
- Train on batch 1, test on b: accuracy falls from about 0.8 / 0.7 (batch 2) to 0.25 to 0.45 (batches 5 to 10). Chance is about 0.17.
- Train on b-1, test on b: 0.7 to 0.96, except batch 6 (Toluene absent in batch 5, 20% of batch 6 is Toluene: label shift) and batch 10 (about 0.34 under both protocols).
- Use **macro-F1 or balanced accuracy**, not accuracy, because class mix changes.
- **Batch 10 is not explained by a small feature group**: removing the 4 abrupt-drift features does not help (LogReg macro-F1 0.276 vs 0.277), removing all `EMAd0.1` hurts; steady-state-only features (`dR`, `dR_norm`) give mixed results at batch 10 but raise LogReg from 0.33 to 0.44 mean macro-F1 on batches 2 to 9 (single seed).
- **Preprocessing:** `arcsinh` then StandardScaler beats StandardScaler for LogReg (mean macro-F1 over batches 2 to 10: 0.38 vs 0.32 training on batch 1; 0.73 vs 0.69 training on b-1), better on all 9 batches in the first protocol and never worse than 0.03 otherwise. RF is unaffected. Proposed common preprocessing: `arcsinh` + standardization fitted on training data only (to be agreed). **Tested with LogReg only**: MLPs are scale-sensitive (gradient-based), so the comparison must be repeated with the team's MLPs before adopting it.

## 4. Pending results (to complete before or during the new chat)

Results of `followup_checks.py` (paste the printed report here):

| Task | What it settles | Result |
|---|---|---|
| T1 batch 10 last 120 rows | Is our copy the corrected file? | **Yes, looks clean**: gas-by-gas, 0% extreme cells, max abs z 7.5 (random control 0.5%, max 345). The earlier 3.6% came from comparing two gases with the mix of all six. |
| T2 floors and signs | How many EMAi values sit on 0.0001; where negative dR comes from | Floor: 13 / 19 / 36 values (below 0.02%). Negative `dR`: 221 rows, 185 of them in batch 10; top columns s11, s03, s09, s04, s12. EMAd > 0: 0 / 16 / 20 cells. |
| T3 PCA | Identity of the extreme point(s); readable PCA after arcsinh | Five most extreme samples, all batch 2: rows 220, 221, 222 (Ethanol) and 379, 380 (Ethylene); worst PC1 about 2,033. Arcsinh PCA: 62.8% + 23.3% = 86.1% variance. Worst sample driven by `dR_norm` of s06 (|z| about 14,800), s08 (2,900), s07 (1,500). PCA: Ethylene and Ammonia separate from the other four gases along PC2; later batches (especially batch 10) occupy regions batch 1 never visits; points form single-colour streaks (consecutive rows). |
| T4 batch 10 ablation | Which feature group breaks batch 10 | Hypothesis rejected: no 4-feature or EMAd0.1 group explains it. Steady-state only: mixed at batch 10 (macro-F1 0.19 to 0.42), better for LogReg on batches 2 to 9 (0.33 to 0.44). |
| T5 scaling comparison | Does arcsinh before standardization change the LogReg baseline? | Yes, arcsinh is better: mean macro-F1 0.38 vs 0.32 (train batch 1) and 0.73 vs 0.69 (train b-1). Proposed as common preprocessing. |
| T7 skew without glitch rows | Is the heavy skew of `dR_norm` caused by the 5 batch-2 rows? | Partly: skew of s05 to s08 `dR_norm` falls from 80 to 118 to about 2, features with abs skew > 5 fall from 36 to 23. Other extreme samples remain (`s02_dR_norm` 89, `s03_EMAi0.1` 95, `s04_EMAi0.1` 44 without the 5 rows). |
| T8 random vs block CV | How much does random CV inside a batch overestimate? | Little: LogReg 0.976 vs 0.976, RF 0.937 vs 0.908 (macro-F1, batch 1). |
| T9 other extreme samples | Where are the remaining extreme rows (bursts)? | Extreme rows are common and come in runs: 1,062 / 768 / 307 rows (7.6% / 5.5% / 2.2%) above robust z of 10 / 15 / 30; the rows above 15 form 230 bursts of consecutive rows. Short (1 to 11 rows) and long (23 to 102 rows) bursts exist; 13 of the 15 strongest have their top feature on s01, s02, s09 or s10. Summary (T9b): 92% of bursts last 1 to 5 rows (median 1, 90th percentile 4), 11 last 6 to 20 rows, only 7 last more than 20 (max 102). Flagged-row share is very uneven: batch 6 19.3%, batch 8 13.3%, batch 9 10.4%, batch 10 5.1% (153 bursts, mostly isolated rows), batch 4 6.2%, batches 1, 2, 3, 5 and 7 at most 2.5% (batch 7: 0.1%). Top-feature sensor of the bursts: s04 52, s02 40, s11 31, s09 28, s10 20, s01 14, s12 12, s06 10 (44% on {1,2,9,10}). Peak score: median 22.6, 90th percentile 42.4, 99th percentile 161.6. Full table in `extreme_bursts.csv`. |
| T6 sensor similarity | Which sensors behave alike | Mutual pairs (3,4), (5,6), (7,8), (9,10), (11,12), (13,14), (15,16); s01 and s02 closest to s09. Suggests groups {1,2,9,10}, {3,4,11,12}, {5,6,13,14}, {7,8,15,16} (to confirm). |

## 5. Why synthetic corruptions

The real data contains **one** drift trajectory of one sensor array: we cannot vary its type or strength, nor repeat it. Synthetic corruptions apply a chosen type and strength of shift to the same clean test data, with seeds, so compressed and uncompressed models can be compared in a controlled experiment. The real batches remain the realism check (natural shift).

## 6. Design (proposal to confirm in the new chat)

**Principles**
1. Training data is always clean. Corruptions are applied to the **test side only** (simulated deployment shift).
2. Strength is expressed in **sigma units per feature**: `sigma_f` = within-gas std of the clean reference set (same definition as the drift metric), estimated on training data only.
3. Drift is a **systematic** transformation (same parameters for all samples of the test set), unlike noise, which is independent per sample.
4. A corruption is a pure function of `(X, kind, severity, seed, scope, reference stats)`. Severity 0 returns `X` unchanged. Same inputs give the same output.
5. Corruption randomness uses its own seed, separate from model seeds; the 10 experiment seeds also redraw the corruption.

**Catalogue (first version)**

| Kind | Imitates | Operation | Notes |
|---|---|---|---|
| `gain` | Sensitivity loss with aging | `x' = x * (1 - g_s)` per sensor, `g_s` = severity-scaled factor with per-sensor spread drawn from the seed | Sign-safe. |
| `offset` | Baseline drift | `x' = x + k * sigma_f * d_s`, `d_s` in {-1, +1} drawn per sensor | Clip EMAi at 0.0001 and EMAd at 0 afterwards; do not clip `dR` (it can be negative). |
| `noise` | Electronic or environmental noise | `x' = x + N(0, (k * sigma_f)^2)` per sample; variant: multiplicative lognormal noise | Heavy tails make multiplicative noise worth testing. Clip as above. |
| `transient_only` | The fact that EMA features drift most | Apply `gain` or `offset` to the 6 EMA features only (variant: only a = 0.1) | Leaves `dR` and `dR_norm` intact. |
| `sign_inversion` (optional) | Response that changes sign (seen in `dR` of batch 10) | Flip the sign of `dR` for a fraction of samples on some sensors | Real phenomenon in batch 10, about 5% of rows. |
| `episode` | Sensor excursion lasting a run of consecutive samples (real: bursts of T9) | Apply a gain, offset or spike to a contiguous run of rows of one gas, on 1 to 4 sensors (preferably one sensor-model group) | Run length: heavy-tailed, 92% of 1 to 5 rows, about 5% of 6 to 20 rows, about 3% of more than 20 rows (max 102). Magnitude: match the real peak score (median 22.6, 90th percentile 42.4, 99th percentile 161.6) by applying the corruption and recomputing the T9 score. Frequency: 230 bursts in 13,910 rows overall but very uneven by batch (see T9 row); scope: mostly sensors of groups {1,2,9,10} and {3,4,11,12}. Details in `extreme_bursts.csv`. |
| `sensor_failure` | Dead or stuck sensor | Set all 8 features of `k` sensors to the training median (or 0) | Severity = number of sensors; measured shift reported but not matched in sigma. |
| `schedule` (modifier) | Gradual versus abrupt drift | Ramp: severity grows with a time index; step: severity jumps at `t0` | Needs a time index. Do **not** assume row order inside a batch file is chronological (not verified). |
| `label_shift` (optional) | Class-mix change (real in this dataset) | Resample the test set to change gas proportions | Separate factor: it is not sensor drift. |

**Scope parameter:** all sensors, a random subset of `m` sensors, a named list, or a **sensor-model group** (hypothesis to confirm: {1,2,9,10}, {3,4,11,12}, {5,6,13,14}, {7,8,15,16}; aging plausibly depends on the sensor model, and group {1,2,9,10} is the one with abrupt drift at batch 10).

**Severity levels (starting proposal, to validate):** `clean` (0), `mild` ~0.5 sigma, `medium` ~1 sigma, `severe` ~2 sigma, `extreme` ~3 sigma of **median class-conditional mean shift**, matching the range of the anchor table (median 0.7 to 1.3 sigma; p90 1.7 to 3.2 sigma; single features up to 7 to 10 sigma).

## 7. Work plan for the new chat

1. **Load and reuse.** Use the data and the exported CSVs (section 9). Check the reference stats: per-feature `mean`, `sigma_f` (within-gas std), medians, physical ranges.
2. **Implement the module.** One file with: `fit_reference_stats(X_train, y_train)`, `corrupt(X, kind, severity, seed, scope, stats)`, small helpers for scope and clipping. No hidden global state.
3. **Unit tests.** Identity at severity 0; determinism; shape and dtype preserved; sign constraints; monotonic effect with severity; scope respected (untouched columns identical).
4. **Calibration.** For each kind and level, search the parameter (grid or bisection) so that the measured median class-conditional shift (same code as section 5 of the EDA) hits the target. Reference = clean training data; evaluated on a clean held-out set after corruption. **Measure the noise floor first** (the same metric between clean train and clean test at severity 0) and report it, because a split of batch 1 alone already shows some "shift" by sampling noise. Output `calibration.csv`: kind, level, parameter, measured shift, measured KS.
5. **Difficulty check.** Severity levels are defined from **data statistics only** (shift in sigma, KS, burst scores), so the calibration does not depend on any model. Then, with the team's reference classifiers (the MLP capacity tiers from the Training role; LogReg and RF only as extra sanity checks), measure the macro-F1 drop at each level and compare with the drop on the real batches. Report the drop per model and per level instead of tuning severity to one model. A level called "medium" should hurt about as much as real drift of similar magnitude. If matching sigma and matching difficulty disagree (as batch 10 suggests), keep both numbers in the table and explain.
6. **Validate corrupted data.** Rerun the EDA checks (no NaN/inf, signs, ranges, KDE comparison clean versus corrupted, measured shift versus target).
7. **Export.** The module, `calibration.csv`, a config file (kinds, levels, parameters, seeds), a short README for colleagues, and corrupted test sets as `.npz` or `.csv` for the Systems role (ESP32 / Wokwi demo, MQTT stream).
8. **Reproducibility.** Everything driven by a config and seeds; record library versions; a one-command regeneration.

**Acceptance criteria.** Severity 0 is identity; deterministic given the seed; no impossible values; measured shift within about 10% of target for every calibrated cell; monotone in severity; documented and importable by the other roles.

## 8. Later: statistical analysis plan (second half of role D)

- Factors: model capacity tier, compression method (FP32, INT8, pruned, distilled), shift kind, severity. Metric: macro-F1 (also balanced accuracy). 10 seeds.
- Paired comparisons across seeds (same seed and same corruption draw for FP32 versus compressed), effect sizes with bootstrap confidence intervals, correction for multiple comparisons (for example Holm).
- Headline quantity: the severity at which a compressed model loses clearly more than the FP32 model ("failure threshold"), per shift kind.

## 9. Files to bring to the new chat

- This document.
- The notebook `.ipynb` (with outputs) or at least `data`-loading code and `COLS`, `FEATS`, `GASES` definitions.
- The 10 files `batch1.dat` to `batch10.dat` zipped (about 20 MB). **The assistant's sandbox cannot download from UCI**, so without the upload it can only develop on stand-in data; calibration on the real data must then be run on Kaggle.
- `extreme_bursts.csv` (output of task T9b: one row per burst).
- Exports from section 7 of the notebook: `feature_profile.csv`, `profile_by_feature_type.csv`, `class_by_batch.csv`, `drift_shift_sigma_by_feature.csv`, `drift_ks_by_feature.csv`, `drift_anchor_for_corruption_calibration.csv`, `baseline_degradation_curve.csv`.
- The two project PDFs (team sheet and roles) are already project files if the new chat is created in the same Project.

## 10. Open decisions (to settle with the team)

1. Which set is corrupted (held-out part of batch 1, or later batches as test bases)? Depends on the Foundation role's split protocol.
2. Shared preprocessing: T5 supports `arcsinh` + standardization (fitted on training data only); to be agreed by all roles (Compression to check INT8 ranges; confirm with the MLP tiers, since T5 used LogReg).
3. Which severity levels and how many (budget: kinds x levels x models x 10 seeds).
4. Is `label_shift` part of the study or kept out?
5. Whether corruptions are applied in raw space then preprocessed (recommended, matches deployment) or in preprocessed space.
6. Which MLP configurations are the reference models (layers, widths, training script, preprocessing)? Ask the Training role; the difficulty check (step 5) should use them.
7. Optional checks for the new chat once the data is available: (a) the 183 flagged rows of batch 10 and the 185 batch-10 rows with a negative `dR` are suspiciously close in number: do they coincide? (b) do the 7 long bursts (more than 20 rows) start or end where the batch changes month, which would make them intra-batch drift?
