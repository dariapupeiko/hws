"""Register model versions and promote the highest-accuracy candidate."""

import argparse
import json
from pathlib import Path


def main() -> None:
    import mlflow
    from mlflow.tracking import MlflowClient

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--name", default="digits-cnn")
    args = parser.parse_args()
    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{args.run_id}/model", args.name)
    versions = client.search_model_versions(f"name = '{args.name}'")
    scores = {
        v.version: client.get_run(v.run_id).data.metrics["test_accuracy"]
        for v in versions
    }
    champion = max(scores, key=lambda v: (scores[v], int(v)))
    client.set_registered_model_alias(args.name, "champion", champion)
    result = {"registered": version.version, "champion": champion, "accuracy": scores}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/registry.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
