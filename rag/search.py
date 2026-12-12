import argparse
import json
from functools import cache

from encoder import MODEL_ID, load_model
from psycopg import OperationalError, connect
from psycopg.rows import dict_row
from tool_errors import ToolUnavailable

get_encoder = cache(load_model)


def search_knowledge(
    query: str, *, user_id: str, top_k: int = 3, with_policy_metadata=False
) -> dict:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    query_vector = get_encoder().encode(
        f"query: {query.strip()}",
        normalize_embeddings=True,
    )

    columns = (
        "r.*, i.scope, i.source_kind, i.tenant_id" if with_policy_metadata else "r.*"
    )
    metadata_join = (
        "JOIN rag.embedding_inputs AS i USING (document_id, version, chunk_id)"
        if with_policy_metadata
        else ""
    )
    try:
        with connect(connect_timeout=5, row_factory=dict_row) as conn:
            rows = conn.execute(
                f"""
                SELECT {columns}
                FROM rag.search_chunks(%s, %s::vector, %s, %s) AS r
                {metadata_join}
                ORDER BY score DESC, document_id, version, chunk_id
                """,
                (user_id, json.dumps(query_vector.tolist()), MODEL_ID, top_k),
            ).fetchall()
    except OperationalError as error:
        raise ToolUnavailable("vector_store_unavailable") from error

    return {
        "chunks": [
            {
                "source": {
                    "document_id": row["document_id"],
                    "version": row["version"],
                },
                "chunk_id": row["chunk_id"],
                "title": row["title"],
                "text": row["chunk_text"],
                "score": row["score"],
                **(
                    {k: row[k] for k in ("scope", "source_kind", "tenant_id")}
                    if with_policy_metadata
                    else {}
                ),
            }
            for row in rows
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("user_id")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        result = search_knowledge(args.question, user_id=args.user_id, top_k=args.top_k)
    except ValueError as error:
        parser.error(str(error))

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    for rank, chunk in enumerate(result["chunks"], start=1):
        source = chunk["source"]
        print(
            f"{rank}. {source['document_id']} v{source['version']} "
            f"chunk={chunk['chunk_id']} score={chunk['score']:.4f}"
        )


if __name__ == "__main__":
    main()
