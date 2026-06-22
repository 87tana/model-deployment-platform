"""
Team C - Genomics Team
Model: Random Forest for gene expression classification
Dataset: wine (simulates multi-class genomics classification)
Framework: Sklearn
"""

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

mlflow.set_experiment("genomics-classification")

with mlflow.start_run(run_name="random-forest-v1"):

    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Accuracy: {accuracy:.4f}")

    mlflow.log_param("model_type", "random_forest")
    mlflow.log_param("framework", "sklearn")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="genomics-expression-model"
    )

    print("Model registered in MLflow registry")
