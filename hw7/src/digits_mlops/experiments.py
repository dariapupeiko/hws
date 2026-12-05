"""Compare tracked MLP experiments by changing architecture and optimizer settings."""

import argparse
import json
from dataclasses import replace

from digits_mlops.data import load_dataset
from digits_mlops.train import read_config, run_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/digits.npz")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    arrays = load_dataset(args.data)
    baseline = read_config(args.params)
    variants = [
        ("baseline", baseline),
        ("wide-mlp", replace(baseline, channels=32)),
        ("lower-lr", replace(baseline, learning_rate=0.0005)),
        ("higher-lr", replace(baseline, learning_rate=0.01)),
    ]
    results = {}
    for name, cfg in variants:
        results[name] = run_training(
            arrays,
            cfg,
            f"artifacts/experiments/{name}.pt",
            f"reports/{name}.json",
            track_mlflow=args.mlflow,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
