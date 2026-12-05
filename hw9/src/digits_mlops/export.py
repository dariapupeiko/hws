"""Export trained MLP to ONNX with batch-size flexibility and parity checks."""

import argparse
from pathlib import Path

import numpy as np
import torch

from digits_mlops.train import load_model


def export_onnx(checkpoint: str, output: str) -> Path:
    import onnx
    import onnxruntime as ort

    model = load_model(checkpoint)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 1, 8, 8, dtype=torch.float32)
    torch.onnx.export(
        model,
        (example,),
        str(destination),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(destination)))
    random = np.random.default_rng(42).random((4, 1, 8, 8)).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(random)).numpy()
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"images": random})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--output", default="artifacts/digits_cnn.onnx")
    args = parser.parse_args()
    print(export_onnx(args.checkpoint, args.output))


if __name__ == "__main__":
    main()
