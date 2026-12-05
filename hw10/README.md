# ДЗ 10. Kubernetes

```bash
bash prepare.sh
kubectl -n digits-mlops get pods,svc
kubectl -n digits-mlops rollout restart deployment/digits-api
kubectl -n digits-mlops rollout status deployment/digits-api
kubectl -n digits-mlops rollout undo deployment/digits-api
kubectl -n digits-mlops scale deployment/digits-api --replicas=4
```
