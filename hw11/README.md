# ДЗ 11. ConfigMap, Secret и PVC

```bash
bash prepare.sh
kubectl -n digits-mlops get configmap,secret,pvc
kubectl -n digits-mlops delete pod -l app=digits-api
kubectl -n digits-mlops rollout status deployment/digits-api
kubectl -n digits-mlops exec deploy/digits-api -- ls /models
```
Ключ demo-only-key предназначен только для локальной практики.
