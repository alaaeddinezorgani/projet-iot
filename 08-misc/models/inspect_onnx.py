
import os
import onnx
from collections import Counter

models = {
    "FP32": "dummy_models/dummy_mlp_fp32_v1/model.onnx",
    "FP16": "dummy_models/dummy_mlp_fp16_ptq_v1/model.onnx",
    "INT8_Static": "dummy_models/dummy_mlp_int8_ptq_v1/model.onnx",
    "INT8_Dynamic": "dummy_models/dummy_mlp_int8_ptq_v2/model.onnx"
}

for name, path in models.items():
    model = onnx.load(path)

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("File size:", os.path.getsize(path), "bytes")
    print("ONNX nodes:", len(model.graph.node))

    operators = Counter(
        node.op_type for node in model.graph.node
    )

    print("Operators:")
    for op, count in operators.items():
        print(f"  {op}: {count}")

    print("Initializers:")
    for initializer in model.graph.initializer:
        print(
            initializer.name,
            "shape =", list(initializer.dims),
            "data_type =", initializer.data_type
        )
