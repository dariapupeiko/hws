# ДЗ 8. Docker

```bash
docker build -t digits-train:0.1.0 -f docker/Dockerfile.train .
docker build -t digits-serve:0.1.0 -f docker/Dockerfile.serve .
docker volume create digits-models
docker run --rm -v digits-models:/models digits-train:0.1.0
docker run --rm -p 8000:8000 -v digits-models:/models:ro digits-serve:0.1.0
```
