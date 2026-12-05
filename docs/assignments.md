# Этапы MLOps-проекта

| Этап | Функциональность | Проверка |
| --- | --- | --- |
| 1. Окружение | uv-проект, Ruff, pytest | `uv sync --group dev`; `uv run ruff check .` |
| 2. Git | feature-ветки, develop, PR, merge | GitHub Pull Requests |
| 3. Данные | воспроизводимый Digits-датасет, DVC DAG | `uv run dvc repro` |
| 4. Нейросеть и тесты | 2D CNN, test split, unit/integration/e2e | `uv run pytest` |
| 5. Эксперименты | MLflow, сравнение трёх конфигураций | `uv run python -m digits_mlops.experiments --mlflow` |
| 6. Профилирование | cProfile, tracemalloc, DVC experiments | `uv run python -m digits_mlops.profile` |
| 7. Registry и ONNX | модели MLflow, экспорт, ONNX parity | `uv run python -m digits_mlops.export` |
| 8. Docker | разделённые train/serve образы | `docker compose build` |
| 9. Compose | последовательность train → API, общие volumes | `docker compose up --build` |
| 10. Kubernetes | Deployment, Service, PVC | `kubectl apply -k k8s/` |
| 11. Конфигурация | ConfigMap, Secret, ResourceQuota | `kubectl -n digits-mlops describe quota` |

Статусы подтверждаются выполнением команд в соответствующем окружении. Команды с DVC, MLflow, Docker и Kubernetes требуют соответствующих зависимостей и/или запущенных сервисов. Результаты проверки в инфраструктуре не считаются подтверждёнными без логов запуска.
