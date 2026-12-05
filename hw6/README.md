# ДЗ 6. DVC и профилирование

```bash
uv sync --extra mlops
uv run dvc init --subdir
uv run dvc exp run --queue -S train.learning_rate=0.001
uv run dvc exp run --queue -S train.channels=32
uv run dvc queue start
uv run dvc exp show
uv run python -m digits_mlops.torch_profile
```
Лучший эксперимент: `uv run dvc exp apply <имя>`.
