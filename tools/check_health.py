import os
from urllib.request import urlopen

import psycopg
from encoder import MODEL_ID
from llm_calls import configured_model
from openai import OpenAI


def check_index():
    with psycopg.connect(connect_timeout=5, options="-c statement_timeout=5000") as db:
        total, indexed = db.execute(
            """
            SELECT count(*), count(e.embedding)
            FROM rag.embedding_inputs AS i
            LEFT JOIN rag.chunk_embeddings AS e
              ON (e.document_id, e.version, e.chunk_id) =
                 (i.document_id, i.version, i.chunk_id)
             AND e.model_id = %s AND e.input_hash = i.input_hash
            """,
            (MODEL_ID,),
        ).fetchone()
    if not total or indexed != total:
        raise ValueError(f"{indexed}/{total} current chunks indexed")
    return f"{indexed}/{total} current chunks indexed"


def check_http(url):
    with urlopen(url, timeout=5) as response:
        return f"HTTP {response.status}"


def check_llm():
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("OPENAI_API_KEY is not configured")
    model = configured_model()
    with OpenAI(timeout=5.0, max_retries=0) as client:
        client.models.retrieve(model)
    return f"model metadata accessible ({model})"


if __name__ == "__main__":
    failed = False
    for name, check in (
        ("PostgreSQL / pgvector", check_index),
        ("NimbusDesk", lambda: check_http("http://nimbusdesk:8000/health")),
        ("Agent", lambda: check_http("http://agent:8010/health")),
        ("Jaeger", lambda: check_http("http://jaeger:16686/")),
        ("LLM", check_llm),
    ):
        try:
            print(f"{name}: OK ({check()})")
        except Exception as error:
            failed = True
            detail = type(error).__name__
            if isinstance(error, ValueError):
                detail = str(error)
            code = getattr(error, "status_code", None) or getattr(error, "code", None)
            if code:
                detail += f", HTTP {code}"
            print(f"{name}: unavailable ({detail})")
    raise SystemExit(int(failed))
