# ДЗ 7. Registry и ONNX

```bash
uv sync --extra mlops
uv run python -m digits_mlops.data
uv run python -m digits_mlops.experiments --mlflow
uv run python -m digits_mlops.registry --run-id <run_id>
uv run python -m digits_mlops.export --checkpoint artifacts/experiments/baseline.pt
```
Регистрацию повторить для второй версии; champion выбирается по accuracy.
