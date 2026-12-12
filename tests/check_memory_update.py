from uuid import uuid4

from history import connect_history, save_turn, start_turn
from memory import recall_memory, remember

user_id = "alice"
key = "client_os"
first_dialog = uuid4()
second_dialog = uuid4()

with connect_history() as db:
    turn, history = start_turn(db, user_id, first_dialog)
    assert (turn, history) == (1, []), (turn, history)

    original_id, version = remember(db, user_id, key, "Linux")
    assert version == 1, version
    save_turn(
        db, user_id, first_dialog, turn, "Запомни мою ОС: Linux.", "Запомнил: Linux."
    )

with connect_history() as db:
    turn, _ = start_turn(db, user_id, first_dialog)
    assert turn == 2, turn

    updated_id, version = remember(db, user_id, key, "macOS")
    assert updated_id == original_id, (original_id, updated_id)
    assert version == 2, version
    save_turn(
        db, user_id, first_dialog, turn, "Измени мою ОС на macOS.", "Обновлено: macOS."
    )

print(f"PASS: memory_id={original_id} stayed the same; version changed from 1 to 2")

with connect_history() as db:
    stored = db.execute(
        """
        SELECT f.memory_id, f.value, f.version, e.fact_version
        FROM agent.memory_facts AS f
        JOIN agent.memory_embeddings AS e ON e.memory_id = f.memory_id
        WHERE f.user_id = %s AND f.memory_key = %s
        """,
        (user_id, key),
    ).fetchall()
    assert stored == [(original_id, "macOS", 2, 2)], stored
    print("PASS: stored value is macOS; fact and embedding both have version 2")

    turn, history = start_turn(db, user_id, second_dialog)
    assert (turn, history) == (1, []), (turn, history)

    question = "Для какой ОС я просил инструкции?"
    result = recall_memory(db, user_id, question)
    assert result["facts"] == [
        {
            "memory_id": str(original_id),
            "key": key,
            "value": "macOS",
            "version": 2,
        }
    ], result

    db.rollback()

print("PASS: new dialog has empty history and recalls only macOS")
