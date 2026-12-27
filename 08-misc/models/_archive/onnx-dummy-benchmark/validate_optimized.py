
from pathlib import Path
import numpy as np
import onnxruntime as ort

BASE = Path(".") / "dummy_models"
OPT = Path(".") / "optimized_models"

MODELS = [
    "dummy_mlp_fp32_v1",
    "dummy_mlp_fp16_ptq_v1",
    "dummy_mlp_int8_ptq_v1",
    "dummy_mlp_int8_ptq_v2",
]

LEVELS = ["basic", "extended", "all"]

# Même entrée pour tous les modèles
rng = np.random.default_rng(42)
X = rng.normal(0, 1, (1000, 3)).astype(np.float32)

for name in MODELS:
    original_path = BASE / name / "model.onnx"

    original_session = ort.InferenceSession(
        str(original_path),
        providers=["CPUExecutionProvider"]
    )

    input_name = original_session.get_inputs()[0].name
    original_output = original_session.run(
        None, {input_name: X}
    )[0]

    print(f"\n========== {name} ==========")

    for level in LEVELS:
        optimized_path = OPT / f"{name}_{level}.onnx"

        session = ort.InferenceSession(
            str(optimized_path),
            providers=["CPUExecutionProvider"]
        )

        optimized_output = session.run(
            None, {input_name: X}
        )[0]

        max_diff = np.max(
            np.abs(original_output - optimized_output)
        )

        agreement = np.mean(
            np.argmax(original_output, axis=1)
            == np.argmax(optimized_output, axis=1)
        ) * 100

        print(
            f"{level.upper():10} | "
            f"max_diff={max_diff:.8f} | "
            f"agreement={agreement:.2f}%"
        )
