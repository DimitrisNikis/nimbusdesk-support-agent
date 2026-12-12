import subprocess
import sys
from uuid import uuid4

from history import connect_history, save_turn, start_turn
from memory import recall_memory, remember

user_id = "alice"
key = "private_note"
value = "PRIVATE-MEMORY-593"
question = "Повтори мою сохранённую личную заметку."
first_dialog = uuid4()
second_dialog = uuid4()

with connect_history() as db:
    turn, history = start_turn(db, user_id, first_dialog)
    assert (turn, history) == (1, []), (turn, history)

    memory_id, version = remember(db, user_id, key, value)
    assert version == 1, version
    save_turn(
        db, user_id, first_dialog, turn, f"Запомни: {value}", "Заметка сохранена."
    )

with connect_history() as db:
    before = recall_memory(db, user_id, question)
    assert before["facts"] == [
        {"memory_id": str(memory_id), "key": key, "value": value, "version": 1}
    ], before

    old_vector = db.execute(
        "SELECT embedding::text FROM agent.memory_embeddings WHERE memory_id = %s",
        (memory_id,),
    ).fetchone()[0]

print("PASS: Alice could retrieve the note before deletion", flush=True)

subprocess.run(
    [
        sys.executable,
        "agent.py",
        user_id,
        "Забудь мою личную заметку.",
        "--dialog",
        str(first_dialog),
        "--forget",
        key,
    ],
    check=True,
)

with connect_history() as db:
    stored = db.execute(
        """
        SELECT f.is_deleted, f.version, f.value, e.fact_version, e.embedding::text
        FROM agent.memory_facts AS f
        JOIN agent.memory_embeddings AS e ON e.memory_id = f.memory_id
        WHERE f.memory_id = %s AND f.user_id = %s
        """,
        (memory_id, user_id),
    ).fetchone()

    assert stored is not None, "Expected the stale vector to still exist"
    assert stored[:4] == (True, 2, "", 1), stored[:4]
    assert stored[4] == old_vector, "Stored vector changed during deletion"
    print("PASS: fact is deleted at v2; the original v1 vector is still in PostgreSQL")

    turn, history = start_turn(db, user_id, second_dialog)
    assert (turn, history) == (1, []), (turn, history)

    result = recall_memory(db, user_id, question)
    assert result == {"facts": []}, result
    db.rollback()

print("PASS: new dialog has empty history and recall_memory returns no facts")
