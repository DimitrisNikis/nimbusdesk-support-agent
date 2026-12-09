FROM python:3.12.12-slim-bookworm

WORKDIR /app

RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers==5.1.2 transformers==4.57.1
RUN pip install --no-cache-dir "psycopg[binary]==3.2.13"

COPY encoder.py check_embeddings.py index_embeddings.py search.py ./

CMD ["python", "check_embeddings.py"]