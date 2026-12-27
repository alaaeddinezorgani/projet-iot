
from pathlib import Path
import onnxruntime as ort

BASE_DIR = Path(".") / "dummy_models"
OUTPUT_DIR = Path(".") / "optimized_models"
OUTPUT_DIR.mkdir(exist_ok=True)

MODELS = [
    "dummy_mlp_fp32_v1",
    "dummy_mlp_fp16_ptq_v1",
    "dummy_mlp_int8_ptq_v1",
    "dummy_mlp_int8_ptq_v2",
]

LEVELS = {
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}

for model_name in MODELS:
    input_path = BASE_DIR / model_name / "model.onnx"

    if not input_path.exists():
        print(f"[SKIP] Model not found: {input_path}")
        continue

    for level_name, level in LEVELS.items():
        output_path = (
            OUTPUT_DIR / f"{model_name}_{level_name}.onnx"
        )

        options = ort.SessionOptions()
        options.graph_optimization_level = level

        # Save the optimized graph during session initialization
        options.optimized_model_filepath = str(output_path)

        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        try:
            session = ort.InferenceSession(
                str(input_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

            size_kb = output_path.stat().st_size / 1024

            print(
                f"[OK] {model_name} | {level_name.upper()} "
                f"| {size_kb:.3f} KB"
            )

        except Exception as error:
            print(
                f"[ERROR] {model_name} | {level_name}: {error}"
            )

print("\nOptimization completed.")
