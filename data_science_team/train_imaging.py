"""
Team B - Medical Imaging Team
Model: Simple CNN exported to ONNX for image classification
Dataset: digits (simulates medical image classification)
Framework: PyTorch -> ONNX
"""

import mlflow
import mlflow.onnx
import torch
import torch.nn as nn
import onnx
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# simple neural network
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

mlflow.set_experiment("medical-imaging-classification")

with mlflow.start_run(run_name="cnn-onnx-v1"):

    # load data
    data = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    # train
    model = SimpleNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    X_tensor = torch.tensor(X_train)
    y_tensor = torch.tensor(y_train)

    for epoch in range(50):
        optimizer.zero_grad()
        output = model(X_tensor)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()

    # evaluate
    with torch.no_grad():
        preds = model(torch.tensor(X_test)).argmax(dim=1).numpy()
    accuracy = accuracy_score(y_test, preds)
    print(f"Accuracy: {accuracy:.4f}")

    # export to ONNX
    dummy_input = torch.randn(1, 64)
    torch.onnx.export(
        model,
        dummy_input,
        "model.onnx",
        input_names=["input"],
        output_names=["output"]
    )

    # load and register onnx model
    onnx_model = onnx.load("model.onnx")

    mlflow.log_param("model_type", "simple_cnn")
    mlflow.log_param("framework", "onnx")
    mlflow.log_metric("accuracy", accuracy)

    mlflow.onnx.log_model(
        onnx_model=onnx_model,
        artifact_path="model",
        registered_model_name="medical-imaging-model"
    )

    print("ONNX model registered in MLflow registry")
