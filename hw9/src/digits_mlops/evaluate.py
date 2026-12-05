"""Score an existing checkpoint on the held-out test set."""

import argparse
import json
from pathlib import Path

from sklearn.metrics import confusion_matrix

from digits_mlops.data import load_dataset
from digits_mlops.train import evaluate_arrays, load_model


def evaluate_checkpoint(data_path: str, checkpoint: str, output: str) -> dict:
    import torch

    arrays = load_dataset(data_path)
    model = load_model(checkpoint)
    result = evaluate_arrays(model, arrays["x_test"], arrays["y_test"])
    with torch.inference_mode():
        logits = model(torch.from_numpy(arrays["x_test"]).unsqueeze(1))
        predicted = logits.argmax(dim=1).numpy()
    result["confusion_matrix"] = confusion_matrix(
        arrays["y_test"], predicted, labels=list(range(10))
    ).tolist()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/digits.npz")
    parser.add_argument("--model", default="artifacts/model.pt")
    parser.add_argument("--output", default="reports/evaluation.json")
    args = parser.parse_args()
    print(json.dumps(evaluate_checkpoint(args.data, args.model, args.output), indent=2))


if __name__ == "__main__":
    main()
