#!/usr/bin/env bash
set -euo pipefail
uv sync --extra mlops
uv run python -m digits_mlops.data
uv run python -m digits_mlops.train
uv run python -m digits_mlops.export
docker build -t digits-model:0.1.0 -f docker/Dockerfile.model .
docker build -t digits-serve:0.1.0 -f docker/Dockerfile.serve .
kind create cluster --name digits
kind load docker-image digits-model:0.1.0 digits-serve:0.1.0 --name digits
kubectl apply -k k8s
kubectl -n digits-mlops rollout status deployment/digits-api --timeout=300s
