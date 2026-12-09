import json
import os

import psycopg
from flask import Flask, request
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


@app.get("/account")
def get_account():
    auth = request.authorization
    user_id = None
    if auth and auth.type == "bearer" and auth.token:
        user_id = USER_BY_TOKEN.get(auth.token)

    if not user_id:
        return {"error": "unauthorized"}, 401, {"WWW-Authenticate": "Bearer"}

    try:
        with psycopg.connect(connect_timeout=3, row_factory=dict_row) as conn:
            account = conn.execute(
                """
                SELECT a.tenant_id, a.name, a.plan, a.region,
                       a.storage_used_gib, a.storage_limit_gib
                FROM nimbus.identities AS i
                JOIN nimbus.accounts AS a ON a.tenant_id = i.tenant_id
                WHERE i.user_id = %s
                """,
                (user_id,),
            ).fetchone()
    except psycopg.Error:
        return {"error": "database_unavailable"}, 503

    if account is None:
        return {"error": "unauthorized"}, 401, {"WWW-Authenticate": "Bearer"}

    return account