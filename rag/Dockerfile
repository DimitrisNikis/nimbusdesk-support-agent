FROM python:3.12.12-slim-bookworm

WORKDIR /app

RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers==5.1.2 transformers==4.57.1
RUN pip install --no-cache-dir "psycopg[binary]==3.2.13"
RUN pip install --no-cache-dir openai==2.15.0
RUN pip install --no-cache-dir opentelemetry-sdk==1.38.0 opentelemetry-exporter-otlp-proto-http==1.38.0

COPY encoder.py check_embeddings.py index_embeddings.py search.py agent.py http_agent.py nimbusdesk_client.py confirm.py history.py memory.py llm_calls.py tool_errors.py telemetry.py prompts.py storage_rules.py ./

CMD ["python", "check_embeddings.py"]
