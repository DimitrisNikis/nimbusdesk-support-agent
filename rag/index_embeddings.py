import json

import psycopg
from psycopg.rows import dict_row

from encoder import MODEL_ID, load_model


with psycopg.connect(connect_timeout=5, row_factory=dict_row) as conn:
    pending = conn.execute(
        """
        SELECT i.document_id, i.version, i.chunk_id, i.passage, i.input_hash
        FROM rag.embedding_inputs AS i
        LEFT JOIN rag.chunk_embeddings AS e
            ON e.document_id = i.document_id
           AND e.version = i.version
           AND e.chunk_id = i.chunk_id
           AND e.model_id = %s
        WHERE e.input_hash IS DISTINCT FROM i.input_hash
        ORDER BY i.document_id, i.version, i.chunk_id
        """,
        (MODEL_ID,),
    ).fetchall()

    written = 0
    if pending:
        model = load_model()
        passages = [row["passage"] for row in pending]
        vectors = model.encode(passages, normalize_embeddings=True)

        for row, vector in zip(pending, vectors, strict=True):
            result = conn.execute(
                """
                INSERT INTO rag.chunk_embeddings AS e
                    (document_id, version, chunk_id, model_id, input_hash, embedding)
                SELECT i.document_id, i.version, i.chunk_id, %s, i.input_hash, %s::vector
                FROM rag.embedding_inputs AS i
                WHERE i.document_id = %s AND i.version = %s
                  AND i.chunk_id = %s AND i.input_hash = %s
                ON CONFLICT (document_id, version, chunk_id, model_id) DO UPDATE
                SET input_hash = EXCLUDED.input_hash,
                    embedding = EXCLUDED.embedding
                WHERE e.input_hash IS DISTINCT FROM EXCLUDED.input_hash
                """,
                (
                    MODEL_ID,
                    json.dumps(vector.tolist()),
                    row["document_id"],
                    row["version"],
                    row["chunk_id"],
                    row["input_hash"],
                ),
            )
            written += result.rowcount

print(f"Pending: {len(pending)}, written: {written}")