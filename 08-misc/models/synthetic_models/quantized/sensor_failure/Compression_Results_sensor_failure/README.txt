Compression under sensor shift - results package (quantization), variant: sensor_failure
================================================================
01_Base_Model/        CSVs and plots, base model (trained on batch 1, tested on batches 2-10)
02_Best_Model/        CSVs and plots, best model (trained on batches 1-9, tested on batch 10)
calibration_sweep_both.csv, plot_batch10_both_models.csv, batch10_both_models.png  same protocol on both models,
 batch 10, 5 seeds (MinMax and Percentile; Entropy gave the same ranges as MinMax on the UCI data and is not reported)
03_Size_Summary.csv   measured file sizes for both models
04_Final_Summary_Table.csv  batch-10 table for both models. Headline values for static INT8 are
the mean [min-max] over 5 calibration sets of 160 rows (columns acc_b10, agree_b10, flips_b10). The packaged_* columns are the single run of the packaged ONNX files.
06_Quantized_ONNX_Models/  FP32 + 3 INT8 variants + scaler + metadata for each model
07_Code/              the notebook

Key results (batch 10 unless stated):
- NOTE on packaged static models: the best model's static INT8 files (06_Quantized_ONNX_Models/Best_b1to9/static_int8_*.onnx) are calibrated with 160 random training rows (seed 100, indices in calib_indices.npy), a single draw. The headline results are the multi-seed sweep ranges (calibration_sweep_both.csv), not this single draw. The base model's static files are calibrated with all 183 rows of batch 1 (no sampling).
- Both FP32 models reproduce the reference metrics exactly.
- Base model: all INT8 versions stay close to FP32 on batch 10 (accuracy 0.505-0.514 vs 0.510). Static INT8 agrees with FP32 on 99.2-99.3% of predictions (1 flip on average); dynamic INT8 matches FP32 exactly.
- Best model: static INT8 mean accuracy 0.874-0.878 (range 0.866-0.886) vs 0.866 for FP32, mean agreement 0.976-0.980, 2 to 3 flips on average. The packaged per-tensor draw has accuracy 0.866 with 2 flips (p = 1.0, not significant). Agreement is highest at 64 calibration rows (about 0.991) and lower at 512-1024 rows (0.966-0.980).
- Dynamic INT8 (one sample at a time) on the best model: matches FP32 exactly (accuracy 0.866, agreement 1.000, 0 flips).
  Run on a whole batch, agreement is 0.993 (accuracy 0.873).
- Data note: batches 5 and 6 of synthetic_sensor_failure.csv give identical results for every model, so they may be duplicated.
- Limits: batch 10 has only 149 rows, it was also used to diagnose, 5 seeds, one model per type.
