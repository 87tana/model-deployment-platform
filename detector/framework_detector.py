"""
Framework Detector
Connects to MLflow registry, reads model metadata,
and identifies which framework each model uses.
"""

import mlflow
from mlflow.tracking import MlflowClient

def detect_framework(model_name: str) -> dict:
    """
    Given a registered model name, returns its metadata
    including framework type.
    """
    client = MlflowClient()

    # get latest version of the model
    versions = client.get_latest_versions(model_name)

    if not versions:
        raise ValueError(f"No versions found for model: {model_name}")

    latest = versions[0]

    # get the run that produced this model version
    run = client.get_run(latest.run_id)

    # read framework from logged parameters
    framework = run.data.params.get("framework", "unknown")
    model_type = run.data.params.get("model_type", "unknown")
    accuracy = run.data.metrics.get("accuracy", None)

    return {
        "model_name": model_name,
        "version": latest.version,
        "framework": framework,
        "model_type": model_type,
        "accuracy": accuracy,
        "artifact_uri": latest.source,
        "run_id": latest.run_id,
    }


def detect_all_models() -> list:
    """
    Scans all registered models and returns their metadata.
    """
    client = MlflowClient()
    all_models = client.search_registered_models()

    results = []
    for model in all_models:
        info = detect_framework(model.name)
        results.append(info)
        print(f"Model: {info['model_name']}")
        print(f"  version   : {info['version']}")
        print(f"  framework : {info['framework']}")
        print(f"  type      : {info['model_type']}")
        print(f"  accuracy  : {info['accuracy']:.4f}")
        print(f"  artifacts : {info['artifact_uri']}")
        print()

    return results


if __name__ == "__main__":
    print("Scanning MLflow registry...\n")
    models = detect_all_models()
    print(f"Total models found: {len(models)}")
    print(f"Sklearn models: {sum(1 for m in models if m['framework'] == 'sklearn')}")
    print(f"ONNX models:    {sum(1 for m in models if m['framework'] == 'onnx')}")
