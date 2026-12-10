import os

import psycopg


HISTORY_TURNS = 6


def connect_history():
    return psycopg.connect(
        user="agent_app",
        password=os.environ["AGENT_DB_PASSWORD"],
        connect_timeout=5,
    )


def start_turn(db, user_id, dialog_id):
    turn_no = db.execute(
        """
        INSERT INTO agent.dialogs AS d (user_id, dialog_id, last_turn)
        VALUES (%s, %s, 1)
        ON CONFLICT (user_id, dialog_id) DO UPDATE
        SET last_turn = d.last_turn + 1
        RETURNING last_turn
        """,
        (user_id, dialog_id),
    ).fetchone()[0]

    rows = db.execute(
        """
        SELECT question, answer
        FROM agent.dialog_turns
        WHERE user_id = %s AND dialog_id = %s
        ORDER BY turn_no DESC
        LIMIT %s
        """,
        (user_id, dialog_id, HISTORY_TURNS),
    ).fetchall()

    messages = []
    for question, answer in reversed(rows):
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer})

    return turn_no, messages


def save_turn(db, user_id, dialog_id, turn_no, question, answer):
    db.execute(
        """
        INSERT INTO agent.dialog_turns
            (user_id, dialog_id, turn_no, question, answer)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (user_id, dialog_id, turn_no, question, answer),
    )