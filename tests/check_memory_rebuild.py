import argparse

from encoder import MODEL_ID
from history import connect_history
from memory import forget, recall_memory, remember


def prepare(db):
    active_id, active_version = remember(db, "alice", "client_os", "Linux")
    deleted_id, _ = remember(db, "alice", "private_note", "PRIVATE-REBUILD-NOTE")
    assert forget(db, "alice", "private_note") == (deleted_id, 2)

    rows = db.execute(
        """
        SELECT f.memory_id, f.is_deleted, f.version, e.fact_version
        FROM agent.memory_facts AS f
        JOIN agent.memory_embeddings AS e ON e.memory_id = f.memory_id
        WHERE f.user_id = 'alice'
        ORDER BY f.memory_key
        """
    ).fetchall()
    assert rows == [
        (active_id, False, active_version, 1),
        (deleted_id, True, 2, 1),
    ], rows


def verify(db):
    rows = db.execute(
        """
        SELECT f.memory_id, f.memory_key, f.value, f.version, f.is_deleted,
               e.fact_version, e.model_id
        FROM agent.memory_facts AS f
        LEFT JOIN agent.memory_embeddings AS e ON e.memory_id = f.memory_id
        WHERE f.user_id = 'alice'
        ORDER BY f.memory_key
        """
    ).fetchall()

    assert len(rows) == 2, rows
    active, deleted = rows
    assert active[1:] == ("client_os", "Linux", 1, False, 1, MODEL_ID), active
    assert deleted[1:] == ("private_note", "", 2, True, None, None), deleted

    result = recall_memory(db, "alice", "Для какой ОС я просил инструкции?")
    assert result == {
        "facts": [
            {
                "memory_id": str(active[0]),
                "key": "client_os",
                "value": "Linux",
                "version": 1,
            }
        ]
    }, result


parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["prepare", "verify"])
args = parser.parse_args()

with connect_history() as db:
    if args.phase == "prepare":
        prepare(db)
    else:
        verify(db)

print(f"PASS: memory rebuild {args.phase}")
