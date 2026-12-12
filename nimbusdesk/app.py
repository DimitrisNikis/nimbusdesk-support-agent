import json
import os

import psycopg
from flask import Flask, abort, request
from psycopg.rows import dict_row

app = Flask(__name__)
USER_BY_TOKEN = json.loads(os.environ.get("NIMBUSDESK_TOKENS") or "{}")


@app.get("/health")
def health():
    try:
        with psycopg.connect(connect_timeout=3) as conn:
            conn.execute("SELECT 1").fetchone()
    except psycopg.Error:
        return {"status": "unavailable", "database": "unavailable"}, 503

    return {"status": "ok", "database": "ok"}, 200


def current_user_id():
    auth = request.authorization
    if auth and auth.type == "bearer" and auth.token:
        user_id = USER_BY_TOKEN.get(auth.token)
        if user_id:
            return user_id
    abort(401)


@app.get("/me")
def get_identity():
    return {"user_id": current_user_id()}


@app.errorhandler(401)
def unauthorized(_error):
    return {"error": "unauthorized"}, 401, {"WWW-Authenticate": "Bearer"}


@app.errorhandler(psycopg.Error)
def database_unavailable(_error):
    return {"error": "database_unavailable"}, 503


def fetch_one(query, params):
    with psycopg.connect(connect_timeout=3, row_factory=dict_row) as conn:
        return conn.execute(query, params).fetchone()


@app.get("/account")
def get_account():
    user_id = current_user_id()
    account = fetch_one(
        """
        SELECT a.tenant_id, a.name, a.plan, a.region,
               a.storage_used_gib, a.storage_limit_gib
        FROM nimbus.identities AS i
        JOIN nimbus.accounts AS a ON a.tenant_id = i.tenant_id
        WHERE i.user_id = %s
        """,
        (user_id,),
    )
    if account is None:
        abort(401)
    return account


@app.get("/services/<service_id>/status")
def get_service_status(service_id):
    user_id = current_user_id()
    result = fetch_one(
        """
        SELECT a.region, s.service_id, s.status, s.incident_id, s.description
        FROM nimbus.identities AS i
        JOIN nimbus.accounts AS a ON a.tenant_id = i.tenant_id
        LEFT JOIN nimbus.service_statuses AS s
            ON s.region = a.region AND s.service_id = %s
        WHERE i.user_id = %s
        """,
        (service_id, user_id),
    )
    if result is None:
        abort(401)
    if result["service_id"] is None:
        return {"error": "service_not_found"}, 404
    return result


@app.get("/tickets/<ticket_id>")
def get_ticket(ticket_id):
    user_id = current_user_id()
    ticket = fetch_one(
        """
        SELECT t.ticket_id, t.user_id, t.tenant_id, t.service_id,
               t.subject, t.description, t.priority, t.status
        FROM nimbus.identities AS i
        LEFT JOIN nimbus.tickets AS t
            ON t.ticket_id = %s
           AND t.tenant_id = i.tenant_id
           AND (t.user_id = i.user_id OR i.role = 'operator')
        WHERE i.user_id = %s
        """,
        (ticket_id, user_id),
    )
    if ticket is None:
        abort(401)
    if ticket["ticket_id"] is None:
        return {"error": "ticket_not_found"}, 404
    return ticket


def lock_active_proposal(conn, proposal_id, user_id):
    proposal = conn.execute(
        """
        SELECT superseded_by
        FROM nimbus.ticket_proposals
        WHERE proposal_id = %s AND user_id = %s
        FOR UPDATE
        """,
        (proposal_id, user_id),
    ).fetchone()

    if proposal is None:
        return {"error": "proposal_not_found"}, 404
    if proposal["superseded_by"] is not None:
        return {"error": "proposal_superseded"}, 409
    return None


@app.post("/ticket-proposals")
@app.post("/dialogs/<uuid:dialog_id>/ticket-proposals")
@app.post("/ticket-proposals/<uuid:proposal_id>/revisions")
def prepare_ticket(proposal_id=None, dialog_id=None):
    user_id = current_user_id()
    data = request.get_json(silent=True)
    fields = ("service_id", "subject", "description", "priority")

    if not isinstance(data, dict) or set(data) != set(fields):
        return {"error": "invalid_proposal_fields"}, 400

    if any(not isinstance(data[key], str) or not data[key].strip() for key in fields):
        return {"error": "invalid_proposal_fields"}, 400

    service_id, subject, description, priority = (data[key].strip() for key in fields)
    if priority not in ("P1", "P2", "P3"):
        return {"error": "invalid_priority"}, 400

    with psycopg.connect(connect_timeout=3, row_factory=dict_row) as conn:
        owner = conn.execute(
            """
            SELECT i.tenant_id, s.status
            FROM nimbus.identities AS i
            JOIN nimbus.accounts AS a ON a.tenant_id = i.tenant_id
            LEFT JOIN nimbus.service_statuses AS s
                ON s.region = a.region AND s.service_id = %s
            WHERE i.user_id = %s
            """,
            (service_id, user_id),
        ).fetchone()

        if owner is None:
            abort(401)
        if owner["status"] is None:
            return {"error": "service_not_found"}, 404
        if priority == "P1" and owner["status"] != "outage":
            return {"error": "outage_required_for_p1"}, 400

        if proposal_id is not None:
            error = lock_active_proposal(conn, proposal_id, user_id)
            if error is not None:
                return error

            confirmed = conn.execute(
                "SELECT 1 FROM nimbus.tickets WHERE proposal_id = %s",
                (proposal_id,),
            ).fetchone()
            if confirmed is not None:
                return {"error": "proposal_already_confirmed"}, 409

        proposal = conn.execute(
            """
            INSERT INTO nimbus.ticket_proposals
                (user_id, tenant_id, service_id, subject, description, priority, dialog_id)
            VALUES (
                %s, %s, %s, %s, %s, %s,
                COALESCE(
                    %s::uuid,
                    (SELECT dialog_id
                     FROM nimbus.ticket_proposals
                     WHERE proposal_id = %s AND user_id = %s)
                )
            )
            RETURNING proposal_id::text, user_id, tenant_id,
                      service_id, subject, description, priority
            """,
            (
                user_id,
                owner["tenant_id"],
                service_id,
                subject,
                description,
                priority,
                dialog_id,
                proposal_id,
                user_id,
            ),
        ).fetchone()

        if proposal_id is not None:
            conn.execute(
                """
                UPDATE nimbus.ticket_proposals
                SET superseded_by = %s
                WHERE proposal_id = %s AND user_id = %s
                """,
                (proposal["proposal_id"], proposal_id, user_id),
            )

    return proposal, 201


@app.get("/dialogs/<uuid:dialog_id>/ticket-proposal")
def get_dialog_proposal(dialog_id):
    user_id = current_user_id()

    with psycopg.connect(connect_timeout=3, row_factory=dict_row) as conn:
        rows = conn.execute(
            """
            SELECT p.proposal_id::text, p.service_id, p.subject,
                   p.description, p.priority
            FROM nimbus.ticket_proposals AS p
            WHERE p.user_id = %s
              AND p.dialog_id = %s
              AND p.superseded_by IS NULL
              AND NOT EXISTS (
                  SELECT 1 FROM nimbus.tickets AS t
                  WHERE t.proposal_id = p.proposal_id
              )
            LIMIT 2
            """,
            (user_id, dialog_id),
        ).fetchall()

    if len(rows) > 1:
        return {"state": "ambiguous"}
    if not rows:
        return {"state": "empty"}
    return {"state": "active", "proposal": rows[0]}


@app.post("/ticket-proposals/<uuid:proposal_id>/confirm")
def confirm_ticket(proposal_id):
    user_id = current_user_id()
    key = request.headers.get("Idempotency-Key", "").strip()

    if not key or len(key) > 128:
        return {"error": "invalid_idempotency_key"}, 400
    if request.get_data():
        return {"error": "confirmation_body_must_be_empty"}, 400

    with psycopg.connect(connect_timeout=3, row_factory=dict_row) as conn:
        error = lock_active_proposal(conn, proposal_id, user_id)
        if error is not None:
            return error

        created = conn.execute(
            """
            INSERT INTO nimbus.tickets (
                ticket_id, user_id, tenant_id, service_id, subject,
                description, priority, status, proposal_id, idempotency_key
            )
            SELECT 'T-' || gen_random_uuid()::text,
                   p.user_id, p.tenant_id, p.service_id, p.subject,
                   p.description, p.priority, 'open', p.proposal_id, %s
            FROM nimbus.ticket_proposals AS p
            WHERE p.proposal_id = %s AND p.user_id = %s
            ON CONFLICT DO NOTHING
            RETURNING ticket_id
            """,
            (key, proposal_id, user_id),
        ).fetchone()

        if created is not None:
            return created, 201

        previous = conn.execute(
            """
            SELECT ticket_id
            FROM nimbus.tickets
            WHERE proposal_id = %s AND user_id = %s AND idempotency_key = %s
            """,
            (proposal_id, user_id, key),
        ).fetchone()

    if previous is None:
        return {"error": "confirmation_conflict"}, 409
    return previous, 200
