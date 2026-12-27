
import csv
import json
from pathlib import Path

import numpy as np


MODELS = {
    "FP32": ("dummy_models/dummy_mlp_fp32_v1/predictions.npz", "logits_onnx"),
    "FP16": ("dummy_models/dummy_mlp_fp16_ptq_v1/predictions.npz", "logits_onnx"),
    "INT8_static": ("dummy_models/dummy_mlp_int8_ptq_v1/predictions.npz", "logits_onnx"),
    "INT8_dynamic": ("dummy_models/dummy_mlp_int8_ptq_v2/predictions.npz", "logits_onnx"),
}

results = []
reference_labels = None
reference_predictions = None


def calculate_metrics(y_true, y_pred):
    classes = np.unique(y_true)

    accuracy = np.mean(y_true == y_pred)

    precisions = []
    recalls = []
    f1_scores = []

    for cls in classes:
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1_scores)),
    }


for model_name, (file_path, logits_key) in MODELS.items():
    data = np.load(file_path)

    logits = data[logits_key]
    labels = data["labels"]

    predictions = np.argmax(logits, axis=1)

    if reference_labels is None:
        reference_labels = labels.copy()
        reference_predictions = predictions.copy()
    else:
        if not np.array_equal(reference_labels, labels):
            raise ValueError(
                f"Labels differ for model {model_name}. "
                "Cannot compare models fairly."
            )

    metrics = calculate_metrics(labels, predictions)

    # Accord avec les prédictions FP32
    agreement = np.mean(predictions == reference_predictions)

    result = {
        "model": model_name,
        **metrics,
        "agreement_with_fp32": float(agreement),
    }

    results.append(result)

    print("\n" + "=" * 55)
    print("MODEL:", model_name)

    for metric, value in metrics.items():
        print(f"{metric:20s}: {value:.4f}")

    print(f"{'agreement_with_fp32':20s}: {agreement:.4f}")


# Sauvegarde CSV
output_dir = Path("evaluation_results")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "classification_metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Sauvegarde JSON
with open(output_dir / "classification_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 55)
print("EVALUATION FINISHED")
print("Number of test samples:", len(reference_labels))
print("Results saved in:", output_dir.resolve())

