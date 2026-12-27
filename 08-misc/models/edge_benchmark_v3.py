
import os
import sys
import csv
import json
import time
import random
import statistics
import subprocess

import numpy as np
import onnxruntime as ort


MODELS = {
    "FP32": "dummy_models/dummy_mlp_fp32_v1/model.onnx",
    "FP16": "dummy_models/dummy_mlp_fp16_ptq_v1/model.onnx",
    "INT8_Static": "dummy_models/dummy_mlp_int8_ptq_v1/model.onnx",
    "INT8_Dynamic": "dummy_models/dummy_mlp_int8_ptq_v2/model.onnx",
}

WARMUP = 1000
RUNS = 20000
TRIALS = 10
SEED = 42
CPU_COUNT = os.cpu_count() or 1


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0


def create_input(node, rng):
    shape = [
        dim if isinstance(dim, int) and dim > 0 else 1
        for dim in node.shape
    ]

    dtype_map = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(int8)": np.int8,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }

    dtype = dtype_map.get(node.type)

    if dtype is None:
        raise ValueError(f"Unsupported input type: {node.type}")

    if dtype == np.bool_:
        data = np.zeros(shape, dtype=dtype)
    elif np.issubdtype(dtype, np.floating):
        data = rng.normal(0, 1, shape).astype(dtype)
    else:
        data = np.zeros(shape, dtype=dtype)

    return data


def worker(model_path, trial):
    rng = np.random.default_rng(SEED)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    rss_before = rss_mb()

    load_start = time.perf_counter()

    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    load_time = (time.perf_counter() - load_start) * 1000
    rss_after_load = rss_mb()

    inputs = {
        node.name: create_input(node, rng)
        for node in session.get_inputs()
    }

    # Warm-up
    for _ in range(WARMUP):
        session.run(None, inputs)

    latencies = []

    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    for _ in range(RUNS):
        start = time.perf_counter_ns()
        session.run(None, inputs)
        end = time.perf_counter_ns()

        latencies.append((end - start) / 1_000_000)

    wall_time = time.perf_counter() - wall_start
    cpu_time = time.process_time() - cpu_start

    # CPU usage relative to one logical CPU
    cpu_one_core = 100 * cpu_time / wall_time

    # CPU usage relative to total machine capacity
    cpu_total_capacity = cpu_one_core / CPU_COUNT

    result = {
        "trial": trial,
        "model_size_kb": os.path.getsize(model_path) / 1024,
        "load_time_ms": load_time,
        "latency_mean_ms": statistics.mean(latencies),
        "latency_median_ms": statistics.median(latencies),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_p99_ms": float(np.percentile(latencies, 99)),
        "latency_min_ms": min(latencies),
        "latency_max_ms": max(latencies),
        "throughput_predictions_per_second": RUNS / wall_time,
        "cpu_one_core_percent": cpu_one_core,
        "cpu_total_capacity_percent": cpu_total_capacity,
        "cpu_logical_count": CPU_COUNT,
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after_load,
        "rss_after_inference_mb": rss_mb(),
        "warmup_runs": WARMUP,
        "measured_runs": RUNS,
        "intra_op_threads": 1,
        "inter_op_threads": 1,
        "provider": "CPUExecutionProvider"
    }

    print(json.dumps(result))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
        return

    output_dir = "benchmark_results/edge_v3"
    os.makedirs(output_dir, exist_ok=True)

    for name, path in MODELS.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing model: {path}")

    print("=" * 60)
    print("EDGE AI BENCHMARK V3")
    print("=" * 60)
    print("ONNX Runtime:", ort.__version__)
    print("CPU logical processors:", CPU_COUNT)
    print("Provider: CPUExecutionProvider")
    print("Warm-up:", WARMUP)
    print("Runs per trial:", RUNS)
    print("Trials per model:", TRIALS)

    detailed = []
    rng = random.Random(SEED)

    # Each round tests all models in a randomized order
    for trial in range(1, TRIALS + 1):
        model_order = list(MODELS.items())
        rng.shuffle(model_order)

        print(f"\n========== ROUND {trial}/{TRIALS} ==========")

        for name, relative_path in model_order:
            model_path = os.path.abspath(relative_path)

            command = [
                sys.executable,
                os.path.abspath(__file__),
                "--worker",
                model_path,
                str(trial)
            ]

            process = subprocess.run(
                command,
                capture_output=True,
                text=True
            )

            if process.returncode != 0:
                print(process.stderr)
                raise RuntimeError(f"Benchmark failed: {name}")

            result = json.loads(
                process.stdout.strip().splitlines()[-1]
            )

            result["model"] = name
            detailed.append(result)

            print(
                f"{name:15} | "
                f"Median: {result['latency_median_ms']:.6f} ms | "
                f"Throughput: "
                f"{result['throughput_predictions_per_second']:.0f} pred/s | "
                f"CPU total: "
                f"{result['cpu_total_capacity_percent']:.2f}%"
            )

    detailed_path = os.path.join(
        output_dir, "edge_v3_detailed.csv"
    )

    with open(detailed_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(detailed[0].keys())
        )
        writer.writeheader()
        writer.writerows(detailed)

    metrics = [
        "model_size_kb",
        "load_time_ms",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "throughput_predictions_per_second",
        "cpu_one_core_percent",
        "cpu_total_capacity_percent",
        "rss_before_mb",
        "rss_after_load_mb",
        "rss_after_inference_mb"
    ]

    summary = []

    for name in MODELS:
        trials = [
            row for row in detailed
            if row["model"] == name
        ]

        result = {"model": name}

        for metric in metrics:
            values = [row[metric] for row in trials]

            result[metric + "_median"] = statistics.median(values)
            result[metric + "_min"] = min(values)
            result[metric + "_max"] = max(values)
            result[metric + "_stdev"] = (
                statistics.stdev(values) if len(values) > 1 else 0
            )

        summary.append(result)

    summary_path = os.path.join(
        output_dir, "edge_v3_summary.csv"
    )

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 60)
    print("EDGE BENCHMARK V3 FINISHED")
    print("=" * 60)

    for row in summary:
        print(
            f"{row['model']:15} | "
            f"Latency: {row['latency_median_ms_median']:.6f} ms | "
            f"Throughput: "
            f"{row['throughput_predictions_per_second_median']:.0f} pred/s"
        )

    print("\nGenerated files:")
    print(detailed_path)
    print(summary_path)


if __name__ == "__main__":
    main()
