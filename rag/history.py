import hashlib
import json
import os
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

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


def register_request(
    user_id,
    requested_dialog_id,
    question,
    key,
    *,
    config_name,
    prompt_version,
    on_new=None,
):
    request_id = uuid4()
    dialog_id = requested_dialog_id or uuid4()

    fingerprint = None
    if key is not None:
        content = {
            "dialog_id": str(requested_dialog_id) if requested_dialog_id else None,
            "question": question,
        }
        encoded = json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
        fingerprint = hashlib.sha256(encoded).hexdigest()

    with connect_history() as db, db.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            INSERT INTO agent.requests
                (request_id, user_id, dialog_id, status, idempotency_key,
                 request_hash, config_name, prompt_version)
            VALUES (%s, %s, %s, 'running', %s, %s, %s, %s)
            ON CONFLICT (user_id, idempotency_key) DO NOTHING
            RETURNING request_id::text, dialog_id
            """,
            (
                request_id,
                user_id,
                dialog_id,
                key,
                fingerprint,
                config_name,
                prompt_version,
            ),
        )
        created = cur.fetchone()
        if created is not None:
            if on_new is not None:
                on_new()
            return "new", created

        cur.execute(
            """
            SELECT r.request_id::text, r.dialog_id, r.request_hash, r.status,
                   r.turn_no, t.answer
            FROM agent.requests AS r
            LEFT JOIN agent.dialog_turns AS t
                USING (user_id, dialog_id, turn_no)
            WHERE r.user_id = %s AND r.idempotency_key = %s
            """,
            (user_id, key),
        )
        existing = cur.fetchone()

    if existing["request_hash"] != fingerprint:
        return "conflict", existing
    return existing["status"], existing


def finish_request(db, request_id, status, first_text_ms, turn_no=None, *, budget=None):
    summary = json.dumps(budget.summary()) if budget is not None else None
    db.execute(
        """
        UPDATE agent.requests
        SET status = %s,
            finished_at = clock_timestamp(),
            first_text_ms = %s,
            turn_no = %s,
            budget_summary = %s::jsonb
        WHERE request_id = %s AND status = 'running'
        """,
        (status, first_text_ms, turn_no, summary, request_id),
    )
