import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import BoundedSemaphore, Event, Thread
from uuid import uuid4

from history import connect_history
from http_agent import AgentHandler

entered = Event()
release = Event()
generations = []
key = str(uuid4())
question = "Проверка повтора"
answer = "Один сохранённый ответ"


def fake_turn(question, dialog_id, token, user_id, history, db, *, emit, budget=None):
    generations.append(dialog_id)
    entered.set()
    if not release.wait(timeout=10):
        raise RuntimeError("Test did not release the generator")
    emit("text_delta", {"text": answer})
    return answer, []


def post(address, text, request_key=key):
    with closing(HTTPConnection(*address, timeout=15)) as client:
        client.request(
            "POST",
            "/chat",
            body=json.dumps({"question": text}).encode(),
            headers={
                "Authorization": "Bearer test-alice",
                "Content-Type": "application/json",
                "Idempotency-Key": request_key,
            },
        )
        response = client.getresponse()
        return (
            response.status,
            response.getheader("X-Request-ID"),
            response.read().decode("utf-8"),
        )


class OneSlotHandler(AgentHandler):
    slots = BoundedSemaphore(1)


with ThreadingHTTPServer(("127.0.0.1", 0), OneSlotHandler) as server:
    server.run_turn = fake_turn
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(post, server.server_address, question)
            try:
                assert entered.wait(timeout=10), "Generator did not start"
                other_key = str(uuid4())
                busy_status, _, busy_body = post(
                    server.server_address, "Второй независимый запрос", other_key
                )
                assert busy_status == 429, (busy_status, busy_body)
                assert json.loads(busy_body) == {"error": "agent_busy"}, busy_body
                status, request_id, body = post(server.server_address, question)
                assert status == 409, (status, body)
                assert json.loads(body) == {
                    "request_id": request_id,
                    "error": "request_in_progress",
                }
            finally:
                release.set()

            status, first_id, body = first.result(timeout=15)

        assert status == 200 and first_id == request_id, (status, first_id, request_id)
        assert "event: completed\n" in body, body

        status, replay_id, body = post(server.server_address, question)
        replay = json.loads(body)
        assert status == 200 and replay_id == first_id, (status, replay_id)
        assert replay["request_id"] == first_id and replay["replayed"] is True, replay
        assert replay["answer"] == answer and replay["turn"] == 1, replay

        status, conflict_id, body = post(server.server_address, "Совсем другой вопрос")
        assert status == 409 and conflict_id == first_id, (status, conflict_id)
        assert json.loads(body)["error"] == "idempotency_conflict", body

        assert len(generations) == 1, generations
        with connect_history() as db:
            requests = db.execute(
                """
                SELECT request_id::text, status FROM agent.requests
                WHERE user_id = 'alice' AND idempotency_key = %s
                """,
                (key,),
            ).fetchall()
            turns = db.execute(
                """
                SELECT turn_no, question, answer FROM agent.dialog_turns
                WHERE user_id = 'alice' AND dialog_id = %s
                """,
                (generations[0],),
            ).fetchall()

        assert requests == [(first_id, "completed")], requests
        assert turns == [(1, question, answer)], turns
        print(f"PASS: replay returned {first_id}; one generation and one saved turn")
        print(
            "PASS: running duplicate and changed question returned distinct 409 errors"
        )

        status, _, body = post(
            server.server_address, "Второй независимый запрос", other_key
        )
        assert status == 200 and "event: completed\n" in body, (status, body)
        assert len(generations) == 2, generations
        print(
            "PASS: overload returns 429; the same key succeeds after a slot is released"
        )
    finally:
        release.set()
        server.shutdown()
        thread.join(timeout=5)
