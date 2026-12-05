"""Load and deterministically partition the public scikit-learn Digits dataset."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


CLASSES = 10
IMAGE_SIZE = 8


def prepare_dataset(seed: int = 42, test_size: float = 0.2) -> dict[str, np.ndarray]:
    """Return disjoint stratified train/test samples, normalized into [0, 1]."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    digits = load_digits()
    images = np.asarray(digits.images, dtype=np.float32) / 16.0
    labels = np.asarray(digits.target, dtype=np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    return {"x_train": x_train, "x_test": x_test, "y_train": y_train, "y_test": y_test}


def save_dataset(path: str | Path, seed: int = 42, test_size: float = 0.2) -> None:
    """Persist arrays so the same data enter all pipeline stages."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **prepare_dataset(seed, test_size))


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        result = {key: npz[key] for key in ("x_train", "x_test", "y_train", "y_test")}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the Digits dataset")
    parser.add_argument("--output", default="data/digits.npz")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--test-size", type=float)
    args = parser.parse_args()
    with Path(args.params).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)["data"]
    seed = args.seed if args.seed is not None else config["seed"]
    test_size = args.test_size if args.test_size is not None else config["test_size"]
    save_dataset(args.output, seed, test_size)
    print(f"Dataset saved to {args.output}")


if __name__ == "__main__":
    main()
