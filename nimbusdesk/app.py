import psycopg
from flask import Flask

app = Flask(__name__)


@app.get("/health")
def health():
    try:
        with psycopg.connect(connect_timeout=3) as conn:
            conn.execute("SELECT 1").fetchone()
    except psycopg.Error:
        return {"status": "unavailable", "database": "unavailable"}, 503

    return {"status": "ok", "database": "ok"}, 200