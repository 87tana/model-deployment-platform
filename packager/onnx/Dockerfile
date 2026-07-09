FROM python:3.11-slim

WORKDIR /app

RUN pip install mlflow==2.13.0 onnx==1.16.0 onnxruntime==1.18.0 fastapi==0.111.0 uvicorn==0.30.0 numpy==1.26.4

COPY packager/onnx/serve.py .

ENV MODEL_URI=""
ENV MODEL_NAME=""
ENV MODEL_VERSION=""

EXPOSE 8080

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
