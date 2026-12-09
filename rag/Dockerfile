FROM python:3.12.12-slim-bookworm

WORKDIR /app

RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers==5.1.2 transformers==4.57.1

COPY check_embeddings.py .

CMD ["python", "check_embeddings.py"]