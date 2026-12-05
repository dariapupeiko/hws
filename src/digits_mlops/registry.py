"""Register the latest MLflow model artifact and set its candidate alias."""

import argparse


def main() -> None:
    import mlflow
    from mlflow.tracking import MlflowClient

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--name", default="digits-cnn")
    parser.add_argument("--alias", default="candidate")
    args = parser.parse_args()
    version = mlflow.register_model(f"runs:/{args.run_id}/model", args.name)
    MlflowClient().set_registered_model_alias(args.name, args.alias, version.version)
    print(f"Registered {args.name} version {version.version} as {args.alias}")


if __name__ == "__main__":
    main()
