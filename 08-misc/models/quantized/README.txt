Compression Under Sensor Shift - Results Package
================================================

Folders:
  Base/          	-> CSVs and plots for the base model (trained on batch 1)
  Best/          	-> CSVs and plots for the best model (trained on batches 1-9)
  Size_summary.csv      -> File size and weight bytes for all variants
  Final_table.csv       -> The 8-row comparison table (FP32 vs Static vs Dynamic)
  six_panel_plot.png    -> 6-panel accuracy comparison
  ONNX models/ 		-> The actual INT8 models ready for Edge deployment
    Base_b1/            -> Base model (FP32 + 3 INT8 variants + scaler + metadata)
    Best_b1to9/         -> Best model (FP32 + 3 INT8 variants + scaler + metadata)
Key numbers:
  - FP32 base:    403 KB, 38.56% accuracy on batch 2-10
  - FP32 best:    403 KB, 72.94% accuracy on batch 10
  - INT8 dynamic: 114 KB, 99.5% agreement with FP32, works on both models
  - INT8 static:  collapses on best model when calibrated on >512 rows
Authors:

Big thanks to Yassino , claude , deepseek 
using AI in the right way is a great talent.
