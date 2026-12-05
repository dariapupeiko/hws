# ДЗ 5. MLflow

Сравнение четырёх конфигураций CNN.

```bash
uv sync --extra mlops
uv run python -m digits_mlops.data
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```
В другом терминале: `MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run python -m digits_mlops.experiments --mlflow`.

Результаты запусков: `results/mlflow_runs.csv`.
