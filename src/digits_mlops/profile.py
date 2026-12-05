"""Measure training performance with cProfile and tracemalloc."""

import argparse
import cProfile
import json
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

from digits_mlops.data import load_dataset
from digits_mlops.train import read_config, run_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/digits.npz")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    cfg = replace(read_config(args.params), epochs=2)
    arrays = load_dataset(args.data)
    profiler = cProfile.Profile()
    tracemalloc.start()
    start = time.perf_counter()
    profiler.enable()
    run_training(arrays, cfg, "artifacts/profile_model.pt", "reports/profile_train.json")
    profiler.disable()
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    Path("reports").mkdir(exist_ok=True)
    profiler.dump_stats("reports/training.prof")
    result = {"elapsed_seconds": elapsed, "python_peak_memory_mb": peak / 1048576}
    Path("reports/profile.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
