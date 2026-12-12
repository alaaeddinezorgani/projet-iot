Compression under sensor shift - results package (quantization)
================================================================
01_Base_Model/        CSVs and plots, base model (trained on batch 1, tested on batches 2-10)
02_Best_Model/        CSVs and plots, best model (trained on batches 1-9, tested on batch 10)
calibration_sweep_both.csv, plot_batch10_both_models.csv, batch10_both_models.png  same protocol on both models,
 batch 10, 5 seeds (MinMax and Percentile; Entropy gave the same ranges as MinMax and is not reported)
03_Size_Summary.csv   measured file sizes for both models
04_Final_Summary_Table.csv  batch-10 table for both models. Headline values for static INT8 are
the mean [min-max] over 5 calibration sets of 416 rows (columns acc_b10, agree_b10, flips_b10). The packaged_* columns are the single run of the packaged ONNX files.
06_Quantized_ONNX_Models/  FP32 + 3 INT8 variants + scaler + metadata for each model
07_Code/              the notebook

Key results (batch 10 unless stated):
- NOTE on packaged static models: the best model's static INT8 files (06_Quantized_ONNX_Models/Best_b1to9/static_int8_*.onnx) are calibrated with 416 random training rows (seed 100, indices in calib_indices.npy), a single draw. The headline results are the multi-seed sweep ranges (calibration_sweep_both.csv), not this single draw. The base model's static files are calibrated with all 445 rows of batch 1 (no sampling).
- Both FP32 models reproduce the reference metrics exactly.
- Static INT8 with 64-416 calibration rows: agreement with FP32 0.95-0.97 on both models.
- On the best model, static INT8 has high variance and degrades with very large calibration sets
  (mean agreement 0.944 at 512 rows, 0.907 at 2048 rows, worst set 0.76). The base model is capped at 445 rows.
- Dynamic INT8 (one sample at a time): 99.5% agreement on the best model, accuracy matches FP32 (p = 0.23).
  Run on a whole batch, agreement is lower (best: 95.1%), because the activation range comes from the whole batch.
- Limits: one best model, one test batch (also used to diagnose), 5 seeds.
