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