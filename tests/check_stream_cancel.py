import json
import os
import socket
import struct
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

from history import connect_history
from http_agent import AgentHandler

resume = Event()
dialog_id = uuid4()


def slow_turn(question, dialog_id, token, user_id, history, db, *, emit, budget=None):
    emit("text_delta", {"text": "Первая часть ответа."})

    if not resume.wait(timeout=10):
        raise RuntimeError("The test client did not release the generator")

    for _ in range(50):
        emit("text_delta", {"text": " Продолжение."})
        sleep(0.02)

    return "Полный ответ", []


def read_state(request_id):
    with connect_history() as db:
        return db.execute(
            """
            SELECT r.status, r.first_text_ms, r.turn_no,
                   (SELECT count(*) FROM agent.dialog_turns AS t
                    WHERE t.user_id = r.user_id AND t.dialog_id = r.dialog_id)
            FROM agent.requests AS r
            WHERE r.request_id = %s AND r.user_id = 'alice'
            """,
            (request_id,),
        ).fetchone()


with ThreadingHTTPServer(("127.0.0.1", 0), AgentHandler) as server:
    server.run_turn = slow_turn
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with closing(HTTPConnection(*server.server_address, timeout=10)) as client:
            client.request(
                "POST",
                "/chat",
                body=json.dumps(
                    {"question": "Проверка отмены", "dialog_id": str(dialog_id)}
                ),
                headers={
                    "Authorization": f"Bearer {os.environ.get('NIMBUSDESK_USER_TOKEN', 'test-alice')}",
                    "Content-Type": "application/json",
                },
            )

            # В Linux-контейнере закрытие сокета с этими параметрами отправляет TCP RST.
            client.sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )

            with client.getresponse() as response:
                assert response.status == 200, response.status
                request_id = response.getheader("X-Request-ID")
                assert request_id

                if os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
                    trace_id = response.getheader("X-Trace-ID")
                    assert trace_id and len(trace_id) == 32, trace_id
                    print(
                        f"TRACE: request_id={request_id} trace_id={trace_id}",
                        flush=True,
                    )

                event = None
                for raw_line in response:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if line.startswith("event: "):
                        event = line[7:]
                    elif event == "text_delta" and line.startswith("data: "):
                        data = json.loads(line[6:])
                        assert data["request_id"] == request_id, data
                        assert data["text"] == "Первая часть ответа.", data
                        break
                else:
                    raise AssertionError("Stream ended before the first text fragment")

                state = read_state(request_id)
                assert state is not None and state[0] == "running", state
                assert state[2:] == (None, 0), state
                print(f"PASS: request {request_id} is running after the first text")

        # Клиент уже закрыл сокет. Теперь серверу разрешено отправить следующий фрагмент.
        resume.set()

        deadline = monotonic() + 5
        while monotonic() < deadline:
            state = read_state(request_id)
            if state is not None and state[0] != "running":
                break
            sleep(0.05)

        assert state[0] == "cancelled", state
        assert state[1] is not None, state
        assert state[2:] == (None, 0), state
        print("PASS: disconnected request is cancelled; no partial turn was saved")
    finally:
        resume.set()
        server.shutdown()
        thread.join(timeout=5)
