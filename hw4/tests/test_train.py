import json
from dataclasses import replace

import pytest
import torch

from digits_mlops.data import prepare_dataset
from digits_mlops.train import TrainConfig, load_model, run_training


@pytest.mark.integration
def test_training_saves_model_and_metrics(tmp_path):
    config = TrainConfig(epochs=2, channels=8, batch_size=128)
    output = tmp_path / "model.pt"
    metrics_path = tmp_path / "metrics.json"
    result = run_training(prepare_dataset(), config, output, metrics_path)
    assert output.is_file()
    assert metrics_path.is_file()
    assert 0 <= result["accuracy"] <= 1
    assert json.loads(metrics_path.read_text())["accuracy"] == result["accuracy"]
    with torch.no_grad():
        assert load_model(output)(torch.zeros(2, 1, 8, 8)).shape == (2, 10)


@pytest.mark.unit
def test_invalid_config():
    with pytest.raises(ValueError):
        replace(TrainConfig(), epochs=0).validate()


@pytest.mark.e2e
def test_training_achieves_reasonable_accuracy(tmp_path):
    output = tmp_path / "checkpoint.pt"
    results = run_training(
        prepare_dataset(), TrainConfig(epochs=6, channels=16), output, tmp_path / "scores.json"
    )
    assert results["accuracy"] > 0.75
