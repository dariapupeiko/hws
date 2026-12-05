# Digits MLOps — воспроизводимый CNN-классификатор

Проект классифицирует рукописные цифры `0`–`9` по изображениям 8×8 пикселей. Он объединяет обучение PyTorch CNN, управление данными DVC, экспериментальный трекинг MLflow, экспорт ONNX, HTTP-инференс FastAPI, контейнеризацию и Kubernetes-манифесты.

## Задача и данные

- **Источник:** встроенный открытый датасет [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html); 1797 изображений, 10 классов, пиксели 0–16.
- **Разделение:** стратифицированные 80% на обучение и 20% на тест, `seed=42`. Тестовые изображения не используются для обучения.
- **Подготовка:** деление пикселей на 16, форма входа CNN `(batch, 1, 8, 8)`.
- **Модель:** две свёртки `Conv2d` с ReLU и `MaxPool2d`, затем полносвязный классификатор с dropout.
- **Метрики:** accuracy, macro-F1, cross-entropy и матрица ошибок. Фактические значения появляются после запуска пайплайна в `reports/`.

## Стек

Python 3.12, `uv`, PyTorch, scikit-learn, pytest, Ruff, DVC, MLflow, ONNX Runtime, FastAPI, Docker Compose и Kubernetes.

## Быстрый старт

Установите [uv](https://docs.astral.sh/uv/) и выполните из корня репозитория:

```bash
uv sync --extra mlops --group dev
uv run python -m digits_mlops.data
uv run python -m digits_mlops.train
uv run python -m digits_mlops.evaluate
uv run python -m digits_mlops.export
uv run pytest -q
uv run ruff check .
```

Данные и обученные веса генерируются локально и не добавляются в Git. Первый `uv sync` разрешает версии зависимостей; при наличии `uv.lock` воспроизведение возможно с `uv sync --locked`.

## DVC: стадии данных и обучения

```bash
uv run dvc init
uv run dvc repro
uv run dvc dag
uv run dvc metrics show
uv run dvc exp run -S train.learning_rate=0.001
uv run dvc exp show
```

Пайплайн из `dvc.yaml`: `prepare → train → evaluate`, дополнительно `train → export`. DVC фиксирует зависимости стадий и хеши выходов в `dvc.lock` после первого `dvc repro`. Для обмена данными можно настроить внешний DVC remote; локальные результаты не хранятся в Git.

## MLflow и сравнение экспериментов

Локальный MLflow может работать без отдельного сервера; для интерфейса:

```bash
uv run mlflow ui --port 5000
```

В другой консоли:

```bash
uv run python -m digits_mlops.train --mlflow
uv run python -m digits_mlops.experiments --mlflow
uv run python -m digits_mlops.profile
```

Скрипт экспериментов сравнивает базовую CNN, более широкую CNN и меньший learning rate. Тренировка записывает параметры, потери по эпохам, итоговые метрики и MLflow-модель. Регистрация после выбора запуска:

```bash
uv run python -m digits_mlops.registry --run-id RUN_ID --alias candidate
```

Фактические результаты прогонов не подменяются заранее придуманными числами.

## ONNX и API

После экспорта модели:

```bash
uv run uvicorn digits_mlops.api:app --host 127.0.0.1 --port 8000
```

- `GET /health` — проверка загрузки ONNX-модели.
- `POST /predict` — JSON: `{"images": [[[0,0,0,0,0,0,0,0], ... ещё 7 строк ... ]]}`. Каждый элемент батча — матрица 8×8, значения в `[0, 16]`.
- `MODEL_PATH` — расположение ONNX-модели (по умолчанию `artifacts/digits_cnn.onnx`).
- `API_KEY` или `API_KEY_FILE` — необязательная защита заголовком `X-API-Key`.

Ответ: `{"classes": [3], "confidence": [0.91]}` (пример формата, не результат реального запроса).

## Docker Compose

```bash
docker compose up --build
# после завершения обучения: http://localhost:8000/docs
docker compose down -v
```

Два образа разделены по назначению. `train` включает PyTorch и сохраняет ONNX в именованный том. `api` содержит ONNX Runtime без PyTorch и читает модель из тома только для чтения. Compose запускает API лишь после успешного завершения обучения.

## Kubernetes

В `k8s/` представлены Namespace, ConfigMap, PVC, Deployment, Service, ResourceQuota. Deployment использует один экземпляр и стратегию `Recreate`, поскольку стандартный RWO PVC нельзя гарантированно одновременно смонтировать разными узлами. Перед применением **необходимо самостоятельно разместить ONNX-модель в PVC** и загрузить образ `digits-serve:0.1.0` в кластер. Манифесты не заменяют фактического запуска кластера.

```bash
kubectl apply -k k8s/
kubectl -n digits-mlops get deploy,pods,svc,pvc
kubectl -n digits-mlops port-forward svc/digits-api 8000:80
```

При необходимости создать ключ (не коммитить его в Git):

```bash
kubectl -n digits-mlops create secret generic digits-secret --from-literal=API_KEY=change-me
```

## Проверки и структура

```bash
uv run pytest -m unit
uv run pytest -m integration
uv run pytest -m e2e
uv run pytest --cov=digits_mlops --cov-report=term-missing
```

- `src/digits_mlops/data.py` — датасет и стратификация.
- `model.py`, `train.py`, `evaluate.py` — CNN, обучение и проверка.
- `experiments.py`, `profile.py`, `registry.py` — эксперименты и MLOps.
- `export.py`, `api.py` — ONNX и сервер инференса.
- `tests/` — unit-, integration-, e2e- и API-тесты.
- `docker/`, `compose.yaml`, `k8s/` — развёртывание.
- `docs/assignments.md` — карта выполненных этапов и команды проверки.

## Gitflow

`main` предназначен для стабильных версий, `develop` — для интеграции. Изменения развиваются в тематических `feature/*` ветках и попадают в `develop` через pull request; релиз попадает в `main` через отдельный PR. В CI запускаются статический анализ и тесты. При пустом GitHub-репозитории первоначальный коммит нужен для создания базовой ветки.
