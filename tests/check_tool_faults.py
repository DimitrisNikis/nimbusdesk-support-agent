import json
import socket
from contextlib import closing, contextmanager
from functools import partial
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import psycopg

import agent
import nimbusdesk_client
import search
from history import connect_history
from http_agent import AgentHandler


@contextmanager
def serve(handler, *, run_turn=None):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        if run_turn is not None:
            server.run_turn = run_turn
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join(timeout=5)


class FaultNimbusDesk(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/account":
            self.send_error(503, "Test service unavailable")
            return

        if self.path == "/me":
            data = {"user_id": "alice"}
        elif self.path.startswith("/dialogs/") and self.path.endswith("/ticket-proposal"):
            data = {"state": "empty"}
        else:
            self.send_error(404)
            return

        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def check_fault(address, tool, arguments, expected_code):
    dialog_id = uuid4()
    call = SimpleNamespace(type="function_call", name=tool, arguments=json.dumps(arguments))
    response = SimpleNamespace(status="completed", output=[call])
    model_step = AsyncMock(return_value=(response, ""))

    with patch.object(agent, "AsyncOpenAI"), patch.object(agent, "model_step", model_step):
        with closing(HTTPConnection(*address, timeout=15)) as client:
            client.request(
                "POST", "/chat",
                body=json.dumps({"question": "Проверка сбоя", "dialog_id": str(dialog_id)}),
                headers={
                    "Authorization": "Bearer test-alice",
                    "Content-Type": "application/json",
                },
            )
            reply = client.getresponse()
            assert reply.status == 200, reply.status
            request_id = reply.getheader("X-Request-ID")
            assert request_id
            lines = reply.read().decode().splitlines()

    names = [line[7:] for line in lines if line.startswith("event: ")]
    payloads = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]

    assert names == ["accepted", "tool_started", "error"], names
    assert len(payloads) == 3 and all(p["request_id"] == request_id for p in payloads)
    assert payloads[1]["tool"] == tool, payloads[1]
    assert payloads[2]["code"] == expected_code, payloads[2]
    model_step.assert_awaited_once()

    with connect_history() as db:
        state = db.execute(
            """
            SELECT r.status, r.turn_no, r.first_text_ms,
                   (SELECT count(*) FROM agent.dialog_turns AS t
                    WHERE t.user_id = r.user_id AND t.dialog_id = r.dialog_id)
            FROM agent.requests AS r
            WHERE r.request_id = %s AND r.dialog_id = %s AND r.user_id = 'alice'
            """,
            (request_id, dialog_id),
        ).fetchone()

    assert state == ("failed", None, None, 0), state
    print(f"PASS: {tool} -> {expected_code}; failed request, no text and no saved turn")


with serve(AgentHandler, run_turn=agent.run_turn) as agent_address:
    encoder = Mock()
    encoder.encode.return_value.tolist.return_value = [0.0] * 384

    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        failed_connection = partial(psycopg.connect, host="127.0.0.1", port=port)

        with patch.object(search, "get_encoder", return_value=encoder), \
             patch.object(search, "connect", failed_connection):
            check_fault(
                agent_address, "search_knowledge",
                {"query": "Лимит загрузки"}, "vector_store_unavailable",
            )

    with serve(FaultNimbusDesk) as fault_address:
        with patch.object(nimbusdesk_client, "NIMBUSDESK_ADDRESS", fault_address):
            check_fault(agent_address, "get_account", {}, "http_tool_unavailable")