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


def register_request(request_id, user_id, dialog_id):
    with connect_history() as db:
        db.execute(
            """
            INSERT INTO agent.requests (request_id, user_id, dialog_id, status)
            VALUES (%s, %s, %s, 'running')
            """,
            (request_id, user_id, dialog_id),
        )


def finish_request(db, request_id, status, first_text_ms, turn_no=None):
    db.execute(
        """
        UPDATE agent.requests
        SET status = %s,
            finished_at = clock_timestamp(),
            first_text_ms = %s,
            turn_no = %s
        WHERE request_id = %s AND status = 'running'
        """,
        (status, first_text_ms, turn_no, request_id),
    )