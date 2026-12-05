import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from digits_mlops import data, evaluate, experiments, export, profile, registry, train


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "params.yaml").write_text(
        "data: {seed: 42, test_size: 0.2}\ntrain: {epochs: 1, channels: 4}\n"
    )
    monkeypatch.setattr(sys, "argv", ["data"])
    data.main()
    return tmp_path


def test_pipeline(workspace, monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(sys, "argv", ["train"])
    train.main()
    monkeypatch.setattr(sys, "argv", ["evaluate"])
    evaluate.main()
    scores = json.loads((workspace / "reports/evaluation.json").read_text())
    assert sum(map(sum, scores["confusion_matrix"])) == 360
    monkeypatch.setattr(sys, "argv", ["export"])
    export.main()
    assert (workspace / "artifacts/digits_cnn.onnx").is_file()


def test_experiments_and_profile(workspace, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["experiments"])
    experiments.main()
    assert (workspace / "reports/wide-mlp.json").is_file()
    monkeypatch.setattr(sys, "argv", ["profile"])
    profile.main()
    assert (workspace / "reports/training.prof").is_file()


def test_registry(workspace, monkeypatch):
    mlflow = MagicMock()
    client = mlflow.tracking.MlflowClient.return_value
    mlflow.register_model.return_value.version = "2"
    client.search_model_versions.return_value = [
        SimpleNamespace(version="1", run_id="a"),
        SimpleNamespace(version="2", run_id="b"),
    ]
    client.get_run.side_effect = [
        SimpleNamespace(data=SimpleNamespace(metrics={"test_accuracy": 0.8})),
        SimpleNamespace(data=SimpleNamespace(metrics={"test_accuracy": 0.9})),
    ]
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", mlflow.tracking)
    monkeypatch.setattr(sys, "argv", ["registry", "--run-id", "b"])
    registry.main()
    client.set_registered_model_alias.assert_called_once_with("digits-mlp", "champion", "2")


def test_tracking(workspace, monkeypatch):
    mlflow = MagicMock()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setattr(sys, "argv", ["train", "--mlflow"])
    train.main()
    mlflow.pytorch.log_model.assert_called_once()
    mlflow.end_run.assert_called_once()


def test_invalid_config():
    with pytest.raises(ValueError):
        train.TrainConfig(epochs=0).validate()
    with pytest.raises(ValueError):
        train.TrainConfig(channels=0).validate()
    with pytest.raises(ValueError):
        data.prepare_dataset(test_size=0)
