"""Deterministic CPU training and optional MLflow experiment logging."""

import argparse
import hashlib
import json
import subprocess
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from digits_mlops.data import load_dataset
from digits_mlops.model import DigitMLP


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 12
    batch_size: int = 64
    learning_rate: float = 0.002
    channels: int = 16
    dropout: float = 0.1

    def validate(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("epochs, batch_size and learning_rate must be positive")
        if self.channels < 1 or not (0 <= self.dropout < 1):
            raise ValueError("invalid model hyperparameters")


def read_config(path: str | Path) -> TrainConfig:
    with Path(path).open(encoding="utf-8") as stream:
        params = yaml.safe_load(stream)
    cfg = TrainConfig(**params["train"])
    cfg.validate()
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _loader(images: np.ndarray, labels: np.ndarray, batch: int, seed: int) -> DataLoader:
    x = torch.from_numpy(np.asarray(images, dtype=np.float32)).unsqueeze(1)
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True, generator=generator)


def evaluate_arrays(
    model: DigitMLP, images: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        inputs = torch.from_numpy(np.asarray(images, dtype=np.float32)).unsqueeze(1)
        logits = model(inputs)
        loss = nn.functional.cross_entropy(logits, torch.from_numpy(labels).long()).item()
        predictions = logits.argmax(1).cpu().numpy()
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def run_training(
    arrays: dict[str, np.ndarray],
    cfg: TrainConfig,
    output: str | Path,
    metrics_path: str | Path,
    *,
    track_mlflow: bool = False,
) -> dict[str, float]:
    cfg.validate()
    set_seed(cfg.seed)
    model = DigitMLP(channels=cfg.channels, dropout=cfg.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()
    loader = _loader(arrays["x_train"], arrays["y_train"], cfg.batch_size, cfg.seed)
    mlflow = None
    if track_mlflow:
        import mlflow as _mlflow

        mlflow = _mlflow
        mlflow.set_experiment("digits-cnn")
        mlflow.start_run()
        mlflow.log_params(asdict(cfg))
        for key, command in {
            "git_commit": ["git", "rev-parse", "HEAD"],
            "git_branch": ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        }.items():
            value = subprocess.run(command, capture_output=True, text=True, check=False)
            mlflow.set_tag(key, value.stdout.strip() or "unknown")
        digest = hashlib.sha256()
        for key in sorted(arrays):
            digest.update(arrays[key].tobytes())
        mlflow.set_tag("dataset_sha256", digest.hexdigest())
    try:
        for epoch in range(cfg.epochs):
            model.train()
            total_loss = 0.0
            for batch_images, batch_labels in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_images), batch_labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(batch_labels)
            epoch_loss = total_loss / len(arrays["y_train"])
            if mlflow is not None:
                mlflow.log_metric("train_loss", epoch_loss, step=epoch + 1)
                mlflow.log_metric("train_accuracy", evaluate_arrays(model, arrays["x_train"], arrays["y_train"])["accuracy"], step=epoch + 1)
        test_scores = evaluate_arrays(model, arrays["x_test"], arrays["y_test"])
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)}, out)
        metrics_file = Path(metrics_path)
        metrics_file.parent.mkdir(parents=True, exist_ok=True)
        metrics_file.write_text(json.dumps(test_scores, indent=2) + "\n", encoding="utf-8")
        if mlflow is not None:
            mlflow.log_metrics({f"test_{key}": value for key, value in test_scores.items()})
            mlflow.pytorch.log_model(
                model,
                artifact_path="model",
                input_example=arrays["x_test"][:1, None].astype(np.float32),
            )
            mlflow.log_artifact(str(metrics_file))
        return test_scores
    finally:
        if mlflow is not None:
            mlflow.end_run()


def load_model(checkpoint: str | Path) -> DigitMLP:
    contents = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**contents["config"])
    model = DigitMLP(cfg.channels, cfg.dropout)
    model.load_state_dict(contents["state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a multilayer perceptron digit classifier")
    parser.add_argument("--data", default="data/digits.npz")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--output", default="artifacts/model.pt")
    parser.add_argument("--metrics", default="reports/train_metrics.json")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    scores = run_training(
        load_dataset(args.data),
        read_config(args.params),
        args.output,
        args.metrics,
        track_mlflow=args.mlflow,
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
