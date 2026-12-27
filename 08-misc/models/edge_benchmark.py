

import os
import sys
import csv
import json
import time
import subprocess
import statistics
import resource

import numpy as np
import onnxruntime as ort


MODELS = {
    "FP32": "dummy_models/dummy_mlp_fp32_v1/model.onnx",
    "FP16": "dummy_models/dummy_mlp_fp16_ptq_v1/model.onnx",
    "INT8_Static": "dummy_models/dummy_mlp_int8_ptq_v1/model.onnx",
    "INT8_Dynamic": "dummy_models/dummy_mlp_int8_ptq_v2/model.onnx",
}

WARMUP = 200
RUNS = 10000
TRIALS = 3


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
    rng = np.random.default_rng(42)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    rss_before = rss_mb()

    start = time.perf_counter()

    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    load_time = (time.perf_counter() - start) * 1000
    rss_after_load = rss_mb()

    inputs = {
        node.name: create_input(node, rng)
        for node in session.get_inputs()
    }

    # Warm-up
    for _ in range(WARMUP):
        session.run(None, inputs)

    latencies = []

    cpu_before = time.process_time()
    wall_before = time.perf_counter()

    for _ in range(RUNS):
        start = time.perf_counter_ns()
        session.run(None, inputs)
        end = time.perf_counter_ns()

        latencies.append((end - start) / 1_000_000)

    wall_time = time.perf_counter() - wall_before
    cpu_time = time.process_time() - cpu_before

    latency_mean = statistics.mean(latencies)
    latency_median = statistics.median(latencies)

    result = {
        "trial": trial,
        "model_size_kb": os.path.getsize(model_path) / 1024,
        "load_time_ms": load_time,
        "latency_mean_ms": latency_mean,
        "latency_median_ms": latency_median,
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_p99_ms": float(np.percentile(latencies, 99)),
        "throughput_predictions_per_second": RUNS / wall_time,
        "cpu_usage_percent": 100 * cpu_time / wall_time,
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after_load,
        "rss_after_inference_mb": rss_mb(),
        "peak_rss_mb": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024,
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

    output_dir = "benchmark_results/edge"
    os.makedirs(output_dir, exist_ok=True)

    detailed = []

    print("=" * 55)
    print("EDGE AI BENCHMARK")
    print("=" * 55)
    print("ONNX Runtime:", ort.__version__)
    print("Provider: CPUExecutionProvider")
    print("Warmup:", WARMUP)
    print("Runs per trial:", RUNS)
    print("Trials:", TRIALS)

    for name, relative_path in MODELS.items():
        model_path = os.path.abspath(relative_path)

        if not os.path.isfile(model_path):
            print(f"ERROR: Model not found: {model_path}")
            sys.exit(1)

        print(f"\nTesting {name} ...")

        for trial in range(1, TRIALS + 1):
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
                print("Benchmark failed:")
                print(process.stderr)
                sys.exit(1)

            result = json.loads(process.stdout.strip().splitlines()[-1])
            result["model"] = name
            detailed.append(result)

            print(
                f"  Trial {trial}/{TRIALS}: "
                f"latency={result['latency_median_ms']:.6f} ms | "
                f"CPU={result['cpu_usage_percent']:.1f}%"
            )

    detailed_path = os.path.join(
        output_dir, "edge_benchmark_detailed.csv"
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
        "cpu_usage_percent",
        "rss_before_mb",
        "rss_after_load_mb",
        "rss_after_inference_mb",
        "peak_rss_mb"
    ]

    summary = []

    for name in MODELS:
        trials = [r for r in detailed if r["model"] == name]

        row = {"model": name}

        for metric in metrics:
            row[metric] = statistics.median(
                r[metric] for r in trials
            )

        summary.append(row)

    summary_path = os.path.join(
        output_dir, "edge_benchmark_summary.csv"
    )

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 55)
    print("BENCHMARK FINISHED")
    print("=" * 55)

    for row in summary:
        print(
            f"{row['model']:15} | "
            f"Latency: {row['latency_median_ms']:.6f} ms | "
            f"Throughput: "
            f"{row['throughput_predictions_per_second']:.0f} pred/s"
        )

    print("\nGenerated files:")
    print(detailed_path)
    print(summary_path)


if __name__ == "__main__":
    main()
