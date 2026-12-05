# Digits MLOps

Handwritten digit classification using scikit-learn Digits (8×8 grayscale images) and a PyTorch CNN. The project covers HW1–HW11.

## Setup

Python 3.12 and uv are required.

```bash
uv sync --extra mlops
uv run ruff check .
uv run pytest --cov=digits_mlops --cov-report=term-missing --cov-fail-under=85
```

## Coursework

See [assignment overview](docs/assignments.md).

```bash
uv run --extra mlops dvc repro
uv run --extra mlops python -m digits_mlops.experiments --mlflow
uv run --extra mlops python -m digits_mlops.profile
uv run --extra mlops python -m digits_mlops.export
```

## Deployment

```bash
docker compose up --build
```

API: `/health` and `/predict`. Kubernetes manifests are in `k8s/`. The model must be available in the mounted volume before serving.

## Verification

Implementation is present; experimental metrics and infrastructure checks must be recorded from actual runs. See GitHub Actions for CI results. No unverified measurements are reported.
