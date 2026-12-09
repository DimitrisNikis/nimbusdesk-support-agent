import argparse
import json

import psycopg
from psycopg.rows import dict_row

from encoder import MODEL_ID, load_model


parser = argparse.ArgumentParser()
parser.add_argument("user_id")
parser.add_argument("question")
parser.add_argument("--top-k", type=int, default=3)
args = parser.parse_args()

if args.top_k < 1:
    parser.error("--top-k must be positive")

model = load_model()
query_vector = model.encode(
    f"query: {args.question}",
    normalize_embeddings=True,
)

with psycopg.connect(connect_timeout=5, row_factory=dict_row) as conn:
    rows = conn.execute(
        """
        SELECT document_id, version, chunk_id, score
        FROM rag.search_chunks(%s, %s::vector, %s, %s)
        ORDER BY score DESC, document_id, version, chunk_id
        """,
        (args.user_id, json.dumps(query_vector.tolist()), MODEL_ID, args.top_k),
    ).fetchall()

for rank, row in enumerate(rows, start=1):
    print(
        f"{rank}. {row['document_id']} v{row['version']} "
        f"chunk={row['chunk_id']} score={row['score']:.4f}"
    )