
import csv
import gc
import json
import time
import statistics
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


# Configuration du benchmark
MODELS_DIR = Path(".") / "dummy_models"
OUTPUT_DIR = Path("benchmark_results")

WARMUP_RUNS = 100
MEASURED_RUNS = 2000
TRIALS = 3

INTRA_OP_THREADS = 1
INTER_OP_THREADS = 1

MODEL_NAMES = [
    "dummy_mlp_fp32_v1",
    "dummy_mlp_fp16_ptq_v1",
    "dummy_mlp_int8_ptq_v1",
    "dummy_mlp_int8_ptq_v2",
]

OUTPUT_DIR.mkdir(exist_ok=True)

process = psutil.Process()


def get_percentile(values, percentile):
    return float(np.percentile(values, percentile))


def benchmark_model(model_name):
    model_path = MODELS_DIR / model_name / "model.onnx"

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return []

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Configuration ONNX Runtime
    options = ort.SessionOptions()
    options.intra_op_num_threads = INTRA_OP_THREADS
    options.inter_op_num_threads = INTER_OP_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Mémoire avant création de la session
    rss_before = process.memory_info().rss / (1024 ** 2)

    # Temps de chargement
    load_start = time.perf_counter()

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    load_time = (time.perf_counter() - load_start) * 1000

    rss_after_load = process.memory_info().rss / (1024 ** 2)

    input_info = session.get_inputs()[0]
    input_name = input_info.name

    # Entrées déterministes, de forme (1, 3)
    rng = np.random.default_rng(42)
    test_inputs = rng.random((256, 3), dtype=np.float32)

    # Warm-up : exclu des mesures
    for i in range(WARMUP_RUNS):
        x = test_inputs[i % len(test_inputs)].reshape(1, 3)
        session.run(None, {input_name: x})

    trial_results = []

    # Mesures répétées
    for trial in range(1, TRIALS + 1):
        latencies = []

        for i in range(MEASURED_RUNS):
            x = test_inputs[i % len(test_inputs)].reshape(1, 3)

            start = time.perf_counter_ns()
            session.run(None, {input_name: x})
            end = time.perf_counter_ns()

            latency_ms = (end - start) / 1_000_000
            latencies.append(latency_ms)

        total_time = sum(latencies) / 1000

        result = {
            "model": model_name,
            "trial": trial,
            "model_size_kb": model_path.stat().st_size / 1024,
            "load_time_ms": load_time,
            "latency_mean_ms": statistics.mean(latencies),
            "latency_median_ms": statistics.median(latencies),
            "latency_p95_ms": get_percentile(latencies, 95),
            "latency_p99_ms": get_percentile(latencies, 99),
            "latency_min_ms": min(latencies),
            "latency_max_ms": max(latencies),
            "throughput_predictions_per_second": (
                MEASURED_RUNS / total_time if total_time > 0 else 0
            ),
            "rss_before_mb": rss_before,
            "rss_after_load_mb": rss_after_load,
            "rss_delta_mb": rss_after_load - rss_before,
            "warmup_runs": WARMUP_RUNS,
            "measured_runs": MEASURED_RUNS,
            "intra_op_threads": INTRA_OP_THREADS,
            "inter_op_threads": INTER_OP_THREADS,
            "provider": "CPUExecutionProvider",
        }

        trial_results.append(result)

        print(f"\nTrial {trial}/{TRIALS}")
        print(f"Median latency : {result['latency_median_ms']:.6f} ms")
        print(f"P95 latency    : {result['latency_p95_ms']:.6f} ms")
        print(f"Throughput     : {result['throughput_predictions_per_second']:.2f} pred/s")

    del session
    gc.collect()

    return trial_results


def main():
    all_results = []

    print("ONNX Runtime:", ort.__version__)
    print("Provider: CPUExecutionProvider")
    print("Warmup:", WARMUP_RUNS)
    print("Measured runs:", MEASURED_RUNS)
    print("Trials:", TRIALS)

    for model_name in MODEL_NAMES:
        results = benchmark_model(model_name)
        all_results.extend(results)

    if not all_results:
        print("No results generated.")
        return

    # Résultats détaillés : une ligne par modèle et par essai
    detailed_csv = OUTPUT_DIR / "benchmark_detailed.csv"

    with open(detailed_csv, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    # Résumé : médiane des résultats des trois essais
    summary = []

    for model_name in MODEL_NAMES:
        rows = [
            row for row in all_results
            if row["model"] == model_name
        ]

        if not rows:
            continue

        summary.append({
            "model": model_name,
            "model_size_kb": rows[0]["model_size_kb"],
            "load_time_ms": rows[0]["load_time_ms"],
            "median_latency_ms": statistics.median(
                r["latency_median_ms"] for r in rows
            ),
            "mean_latency_ms": statistics.mean(
                r["latency_mean_ms"] for r in rows
            ),
            "p95_latency_ms": statistics.median(
                r["latency_p95_ms"] for r in rows
            ),
            "p99_latency_ms": statistics.median(
                r["latency_p99_ms"] for r in rows
            ),
            "throughput_predictions_per_second": statistics.median(
                r["throughput_predictions_per_second"] for r in rows
            ),
            "rss_after_load_mb": rows[0]["rss_after_load_mb"],
        })

    summary_csv = OUTPUT_DIR / "benchmark_summary.csv"

    with open(summary_csv, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary)

    # Résultats JSON
    metadata = {
        "onnxruntime_version": ort.__version__,
        "provider": "CPUExecutionProvider",
        "warmup_runs": WARMUP_RUNS,
        "measured_runs_per_trial": MEASURED_RUNS,
        "trials": TRIALS,
        "intra_op_threads": INTRA_OP_THREADS,
        "inter_op_threads": INTER_OP_THREADS,
        "input_shape": [1, 3],
        "input_type": "float32",
        "input_data": "deterministic synthetic inputs; performance only",
        "results": summary,
    }

    with open(OUTPUT_DIR / "benchmark_summary.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 60)
    print("BENCHMARK FINISHED")
    print("=" * 60)

    for row in summary:
        print(f"\n{row['model']}")
        print(f"  Size:       {row['model_size_kb']:.2f} KB")
        print(f"  Median:     {row['median_latency_ms']:.6f} ms")
        print(f"  P95:        {row['p95_latency_ms']:.6f} ms")
        print(f"  Throughput: {row['throughput_predictions_per_second']:.2f} pred/s")

    print("\nFiles saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
