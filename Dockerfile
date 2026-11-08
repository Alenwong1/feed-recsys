FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy pandas scikit-learn faiss-cpu onnxruntime fastapi uvicorn
COPY src/ src/
COPY artifacts/ artifacts/
ENV PYTHONPATH=src ARTIFACTS=artifacts
EXPOSE 8000
CMD ["uvicorn", "feedrec.serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
