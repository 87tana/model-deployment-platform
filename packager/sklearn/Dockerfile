FROM python:3.11-slim
WORKDIR /app
RUN pip install mlflow==2.13.0 scikit-learn==1.4.2 fastapi==0.111.0 uvicorn==0.30.0 numpy==1.26.4
COPY packager/sklearn/serve.py .
COPY mlruns /home/tannaz/model-deployment-platform/mlruns
ENV MODEL_URI=""
ENV MODEL_NAME=""
ENV MODEL_VERSION=""
ENV MLFLOW_TRACKING_URI="file:///home/tannaz/model-deployment-platform/mlruns"
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
