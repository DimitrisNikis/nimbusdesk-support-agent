import json

from encoder import MODEL_ID
from search import get_encoder


def memory_vector(text):
    vector = get_encoder().encode(text, normalize_embeddings=True)
    return json.dumps(vector.tolist())


def index_fact(db, memory_id, version, key, value):
    embedding = memory_vector(f"passage: {key}: {value}")
    db.execute(
        """
        INSERT INTO agent.memory_embeddings
            (memory_id, fact_version, model_id, embedding)
        VALUES (%s, %s, %s, %s::vector)
        ON CONFLICT (memory_id) DO UPDATE
        SET fact_version = EXCLUDED.fact_version,
            model_id = EXCLUDED.model_id,
            embedding = EXCLUDED.embedding
        """,
        (memory_id, version, MODEL_ID, embedding),
    )


def remember(db, user_id, key, value):
    key = key.strip()
    value = value.strip()
    if not key or not value:
        raise ValueError("Memory key and value must be non-empty")

    memory_id, version = db.execute(
        """
        INSERT INTO agent.memory_facts AS f (user_id, memory_key, value)
        VALUES (%s, %s, %s)
        ON CONFLICT (user_id, memory_key) DO UPDATE
        SET value = EXCLUDED.value,
            version = CASE
                WHEN f.value = EXCLUDED.value AND NOT f.is_deleted THEN f.version
                ELSE f.version + 1
            END,
            is_deleted = false
        RETURNING memory_id, version
        """,
        (user_id, key, value),
    ).fetchone()

    index_fact(db, memory_id, version, key, value)
    return memory_id, version


def forget(db, user_id, key):
    key = key.strip()
    if not key:
        raise ValueError("Memory key must be non-empty")

    return db.execute(
        """
        UPDATE agent.memory_facts
        SET value = '', is_deleted = true, version = version + 1
        WHERE user_id = %s AND memory_key = %s AND NOT is_deleted
        RETURNING memory_id, version
        """,
        (user_id, key),
    ).fetchone()
    

def recall_memory(db, user_id, query):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Memory query must be a non-empty string")

    embedding = memory_vector(f"query: {query.strip()}")
    rows = db.execute(
        """
        SELECT f.memory_id::text, f.memory_key, f.value, f.version
        FROM agent.memory_facts AS f
        JOIN agent.memory_embeddings AS e
          ON e.memory_id = f.memory_id AND e.fact_version = f.version
        WHERE f.user_id = %s
          AND NOT f.is_deleted
          AND e.model_id = %s
        ORDER BY e.embedding <=> %s::vector, f.memory_id
        LIMIT 3
        """,
        (user_id, MODEL_ID, embedding),
    ).fetchall()

    return {
        "facts": [
            {"memory_id": memory_id, "key": key, "value": value, "version": version}
            for memory_id, key, value, version in rows
        ]
    }
    

def rebuild_memory_index(db):
    pending = db.execute(
        """
        SELECT f.memory_id, f.version, f.memory_key, f.value
        FROM agent.memory_facts AS f
        LEFT JOIN agent.memory_embeddings AS e ON e.memory_id = f.memory_id
        WHERE NOT f.is_deleted
          AND (
              e.fact_version IS DISTINCT FROM f.version
              OR e.model_id IS DISTINCT FROM %s
          )
        ORDER BY f.memory_id
        FOR UPDATE OF f
        """,
        (MODEL_ID,),
    ).fetchall()

    for memory_id, version, key, value in pending:
        index_fact(db, memory_id, version, key, value)

    return len(pending)


if __name__ == "__main__":
    import argparse

    from history import connect_history

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rebuild-index"])
    parser.parse_args()

    with connect_history() as db:
        rebuilt = rebuild_memory_index(db)

    print(f"Memory embeddings rebuilt: {rebuilt}")