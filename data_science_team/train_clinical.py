"""
Team A - Clinical Team
Model: Logistic Regression for patient risk scoring
Dataset: breast_cancer (simulates clinical binary classification)
Framework: Sklearn
"""

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# start mlflow experiment
mlflow.set_experiment("clinical-risk-scoring")

with mlflow.start_run(run_name="logistic-regression-v1"):

    # load data
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    # train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # evaluate
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Accuracy: {accuracy:.4f}")

    # log to mlflow
    mlflow.log_param("model_type", "logistic_regression")
    mlflow.log_param("framework", "sklearn")
    mlflow.log_metric("accuracy", accuracy)

    # register model in registry
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="clinical-risk-model"
    )

    print("Model registered in MLflow registry")
