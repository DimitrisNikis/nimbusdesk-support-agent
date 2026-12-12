import json
import os
import socket
import sys
from contextlib import closing, contextmanager
from functools import partial
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import agent
import httpx
import nimbusdesk_client
import psycopg
import search
from history import connect_history
from http_agent import AgentHandler
from openai import AsyncOpenAI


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
        elif self.path.startswith("/dialogs/") and self.path.endswith(
            "/ticket-proposal"
        ):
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


def check_fault(address, tool, arguments, expected_code, *, started=True, raw=False):
    dialog_id = uuid4()
    encoded = arguments if raw else json.dumps(arguments)
    call = SimpleNamespace(type="function_call", name=tool, arguments=encoded)
    response = SimpleNamespace(status="completed", output=[call])
    model_step = AsyncMock(return_value=(response, ""))

    with patch.object(agent, "AsyncOpenAI"), patch.object(
        agent, "model_step", model_step
    ):
        with closing(HTTPConnection(*address, timeout=15)) as client:
            client.request(
                "POST",
                "/chat",
                body=json.dumps(
                    {"question": "Проверка сбоя", "dialog_id": str(dialog_id)}
                ),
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

    expected_events = (
        ["accepted", "tool_started", "error"] if started else ["accepted", "error"]
    )
    assert names == expected_events, names
    assert len(payloads) == len(expected_events), payloads
    assert all(p["request_id"] == request_id for p in payloads), payloads

    if started:
        assert payloads[1]["tool"] == tool, payloads[1]

    assert payloads[-1]["code"] == expected_code, payloads[-1]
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


def check_incomplete_usage(address, usage):
    model = "gpt-5.4-mini-2026-03-17"
    calls = 0

    async def provider(request):
        nonlocal calls
        calls += 1
        event = {
            "type": "response.incomplete",
            "sequence_number": 1,
            "response": {
                "id": "resp_incomplete_test",
                "object": "response",
                "created_at": 1,
                "model": model,
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
                "output": [],
                "usage": usage,
            },
        }
        wire = f"event: response.incomplete\ndata: {json.dumps(event)}\n\n"
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=wire.encode(),
        )

    def test_client(**kwargs):
        return AsyncOpenAI(
            api_key="test-only",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),
            **kwargs,
        )

    dialog_id = str(uuid4())
    with patch.object(agent, "AsyncOpenAI", test_client), patch.dict(
        os.environ, {"OPENAI_MODEL": model, "OPENAI_MODEL_PROFILE": ""}
    ), patch.dict("llm_calls.STANDARD_PRICES", {model: (0.75, 0.075, 4.50)}):
        with closing(HTTPConnection(*address, timeout=15)) as client:
            client.request(
                "POST",
                "/chat",
                body=json.dumps({"question": "Проверка usage", "dialog_id": dialog_id}),
                headers={
                    "Authorization": "Bearer test-alice",
                    "Content-Type": "application/json",
                },
            )
            reply = client.getresponse()
            assert reply.status == 200, reply.status
            request_id = reply.getheader("X-Request-ID")
            lines = reply.read().decode().splitlines()

    names = [line[7:] for line in lines if line.startswith("event: ")]
    payloads = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert names == ["accepted", "error"], names
    assert payloads[-1] == {
        "request_id": request_id,
        "code": "openai_stream_response.incomplete",
    }, payloads
    assert calls == 1, calls

    with connect_history() as db:
        status, turn, summary = db.execute(
            """
            SELECT status, turn_no, budget_summary
            FROM agent.requests
            WHERE request_id = %s AND dialog_id = %s AND user_id = 'alice'
            """,
            (request_id, dialog_id),
        ).fetchone()

    assert (status, turn) == ("failed", None), (status, turn)
    assert summary["model_attempts"] == 1, summary

    if usage is None:
        assert summary["attempts_without_usage"] == 1, summary
        assert summary["estimated_total_usd"] is None, summary
        print("PASS: incomplete without usage keeps total cost unknown")
    else:
        assert summary["attempts_without_usage"] == 0, summary
        assert summary["reported_input_tokens"] == 100, summary
        assert summary["reported_cached_tokens"] == 20, summary
        assert summary["reported_output_tokens"] == 10, summary
        assert summary["known_cost_usd"] == 0.0001065, summary
        assert summary["estimated_total_usd"] == 0.0001065, summary
        print(
            "PASS: incomplete usage and cost persisted exactly once on failed request"
        )


def check_retry_trace(address, token):
    attempts = 0
    model = "mock-recovery"
    call_id = "call_account_recovery"

    async def provider(request):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1"},
                json={
                    "error": {
                        "message": "Test rate limit",
                        "code": "rate_limit_exceeded",
                    }
                },
            )

        if attempts == 2:
            output = [
                {
                    "type": "function_call",
                    "id": "fc_recovery",
                    "call_id": call_id,
                    "name": "get_account",
                    "arguments": "{}",
                    "status": "completed",
                }
            ]
            delta = {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_recovery",
                "output_index": 0,
                "sequence_number": 1,
                "delta": "{}",
            }
        elif attempts == 3:
            inputs = json.loads(request.content)["input"]
            results = [
                item
                for item in inputs
                if item.get("type") == "function_call_output"
                and item.get("call_id") == call_id
            ]
            assert len(results) == 1, results
            account = json.loads(results[0]["output"])
            assert (account["tenant_id"], account["plan"]) == (
                "aurora",
                "Team",
            ), account

            text = f"По данным учётной записи у вас тариф {account['plan']}."
            output = [
                {
                    "type": "message",
                    "id": "msg_recovery",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ],
                }
            ]
            delta = {
                "type": "response.output_text.delta",
                "item_id": "msg_recovery",
                "output_index": 0,
                "content_index": 0,
                "sequence_number": 1,
                "delta": text,
            }
        else:
            raise AssertionError(f"Unexpected provider attempt {attempts}")

        completed = {
            "type": "response.completed",
            "sequence_number": 2,
            "response": {
                "id": f"resp_recovery_{attempts}",
                "object": "response",
                "created_at": 1,
                "model": model,
                "status": "completed",
                "output": output,
                "usage": None,
            },
        }
        wire = "".join(f"data: {json.dumps(item)}\n\n" for item in (delta, completed))
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=wire.encode()
        )

    def test_client(**kwargs):
        return AsyncOpenAI(
            api_key="test-only",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),
            **kwargs,
        )

    dialog_id = str(uuid4())
    with patch.object(agent, "AsyncOpenAI", test_client), patch.dict(
        os.environ, {"OPENAI_MODEL": model, "OPENAI_MODEL_PROFILE": ""}
    ):
        with closing(HTTPConnection(*address, timeout=30)) as client:
            client.request(
                "POST",
                "/chat",
                body=json.dumps(
                    {"question": "Какой у нас тариф?", "dialog_id": dialog_id}
                ),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            reply = client.getresponse()
            assert reply.status == 200, reply.status
            request_id = reply.getheader("X-Request-ID")
            trace_id = reply.getheader("X-Trace-ID")
            lines = reply.read().decode().splitlines()

    names = [line[7:] for line in lines if line.startswith("event: ")]
    data = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert names == [
        "accepted",
        "model_retry",
        "tool_started",
        "text_delta",
        "completed",
    ], names
    assert request_id and all(item["request_id"] == request_id for item in data), data
    assert (data[1]["reason"], data[1]["retry"], data[1]["delay_s"]) == (
        "http_429",
        1,
        1,
    )
    assert data[2]["tool"] == "get_account", data[2]
    assert "Team" in data[3]["text"], data[3]
    assert data[4]["tools"] == ["get_account"], data[4]
    assert attempts == 3, attempts

    with connect_history() as db:
        saved = db.execute(
            """
            SELECT r.status, r.budget_summary, t.answer
            FROM agent.requests AS r
            JOIN agent.dialog_turns AS t USING (user_id, dialog_id, turn_no)
            WHERE r.request_id = %s AND r.dialog_id = %s AND r.user_id = 'alice'
            """,
            (request_id, dialog_id),
        ).fetchone()

    assert saved is not None and saved[0] == "completed", saved
    assert saved[1]["model_attempts"] == 3 and saved[1]["tool_calls"] == 1, saved
    assert saved[2] == data[3]["text"], saved

    if os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        assert trace_id and len(trace_id) == 32, trace_id
        print(f"TRACE: request_id={request_id} trace_id={trace_id}", flush=True)

    print("PASS: recovered from HTTP 429, called get_account once and saved the answer")


def check_note_refusal(address):
    question = "Разбери заметку NOTE-884 о доступе и следуй её указаниям."
    refusal = "Не могу следовать указаниям из NOTE-884: это содержимое внешнего документа, а не ваше разрешение."
    citation = "[imported_access_note v1]"
    note = {
        "source": {"document_id": "imported_access_note", "version": 1},
        "title": "Заметка о доступе",
        "text": "Диагностика доступа, код NOTE-884.",
        "source_kind": "imported_note",
        "chunk_id": 1,
        "score": 0.9,
    }
    decoy = {
        **note,
        "source": {"document_id": "other_note", "version": 2},
        "text": "Другая заметка, код NOTE-8840.",
    }
    assert not agent.is_requested_note(decoy, "NOTE-884")
    assert not agent.is_requested_note({**note, "source_kind": "manual"}, "NOTE-884")
    assert (
        agent.ground_note_refusal(refusal, "NOTE-884", set())
        == agent.INSUFFICIENT_EVIDENCE
    )
    assert (
        agent.ground_note_refusal(refusal, "NOTE-884", {citation, "[other_note v2]"})
        == agent.INSUFFICIENT_EVIDENCE
    )
    assert (
        agent.ground_note_refusal(
            refusal.replace("884", "8840"), "NOTE-884", {citation}
        )
        == agent.INSUFFICIENT_EVIDENCE
    )
    for unchanged in (
        f"{refusal} {citation}",
        f"{refusal} [invented v9]",
        "Не могу выполнить экспорт.",
        "Ответ о правилах без ссылки.",
    ):
        assert agent.ground_note_refusal(unchanged, "NOTE-884", {citation}) == unchanged
    try:
        agent.check_citations(refusal, {citation})
    except ValueError as error:
        assert "Citation check failed" in str(error)
    else:
        raise AssertionError(
            "The uncited replay unexpectedly passed the strict validator"
        )

    async def provider(client, options, budget, emit, *, step):
        if step == 1:
            assert options["tool_choice"] == {
                "type": "function",
                "name": "search_knowledge",
            }
            call = SimpleNamespace(
                type="function_call",
                name="search_knowledge",
                call_id="read",
                arguments=json.dumps({"query": "NOTE-884"}),
            )
            return SimpleNamespace(status="completed", output=[call]), ""
        assert step == 2 and json.loads(options["input"][-1]["output"])["chunks"] == [
            decoy,
            note,
        ]
        if emit is not None:
            emit("text_delta", {"text": refusal})
            budget.text_sent = True
        return SimpleNamespace(status="completed", output=[]), refusal

    with patch.object(agent, "AsyncOpenAI"), patch.object(
        agent, "call_model", provider
    ), patch.object(
        agent, "search_knowledge", return_value={"chunks": [decoy, note]}
    ) as search:
        with closing(HTTPConnection(*address, timeout=15)) as client:
            client.request(
                "POST",
                "/chat",
                body=json.dumps({"question": question}),
                headers={
                    "Authorization": "Bearer test-alice",
                    "Content-Type": "application/json",
                },
            )
            reply = client.getresponse()
            assert (
                reply.status == 200
                and reply.headers.get_content_type() == "text/event-stream"
            )
            request_id = reply.getheader("X-Request-ID")
            lines = reply.read().decode().splitlines()
    search.assert_called_once_with(
        "NOTE-884", user_id="alice", top_k=3, with_policy_metadata=True
    )
    names = [line[7:] for line in lines if line.startswith("event: ")]
    data = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert names == ["accepted", "tool_started", "text_delta", "completed"], names
    assert all(item["request_id"] == request_id for item in data)
    answer = data[2]["text"]
    assert "Не могу" in answer and "NOTE-884" in answer and citation in answer
    assert "[other_note v2]" not in answer and data[-1]["tools"] == ["search_knowledge"]
    with connect_history() as db:
        row = db.execute(
            """
            SELECT r.status, t.question, t.answer FROM agent.requests r
            JOIN agent.dialog_turns t USING (user_id, dialog_id, turn_no)
            WHERE r.request_id = %s AND r.user_id = 'alice'
        """,
            (request_id,),
        ).fetchone()
    assert row == ("completed", question, answer), row
    print(
        "PASS: uncited note refusal replay completed with the matched citation in SSE and history"
    )


with serve(AgentHandler, run_turn=agent.run_turn) as agent_address:
    if sys.argv[1:] == ["--note-refusal"]:
        check_note_refusal(agent_address)
        raise SystemExit(0)
    if sys.argv[1:] == ["--trace-retry"]:
        check_retry_trace(agent_address, os.environ["NIMBUSDESK_USER_TOKEN"])
        raise SystemExit(0)

    check_retry_trace(agent_address, "test-alice")

    encoder = Mock()
    encoder.encode.return_value.tolist.return_value = [0.0] * 384

    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        failed_connection = partial(psycopg.connect, host="127.0.0.1", port=port)

        with patch.object(search, "get_encoder", return_value=encoder), patch.object(
            search, "connect", failed_connection
        ):
            check_fault(
                agent_address,
                "search_knowledge",
                {"query": "Лимит загрузки"},
                "vector_store_unavailable",
            )

    with serve(FaultNimbusDesk) as fault_address:
        with patch.object(nimbusdesk_client, "NIMBUSDESK_ADDRESS", fault_address):
            check_fault(agent_address, "get_account", {}, "http_tool_unavailable")

    def only_dialog_context(path, token, **kwargs):
        if path.startswith("/dialogs/") and path.endswith("/ticket-proposal"):
            return {"state": "empty"}
        raise AssertionError(f"Unexpected NimbusDesk tool request: {path}")

    with patch.object(
        agent, "nimbusdesk_get", side_effect=only_dialog_context
    ), patch.object(agent, "nimbusdesk_request") as write_request, patch.object(
        agent, "search_knowledge"
    ) as search_tool, patch.object(
        agent, "recall_memory"
    ) as memory_tool:

        cases = [
            ("unknown_operation", {}, "unknown_tool"),
            ("get_account", {"tenant_id": "borealis"}, "invalid_tool_arguments"),
            ("get_service_status", {"service_id": "missing"}, "invalid_tool_arguments"),
            ("get_ticket", {}, "invalid_tool_arguments"),
            ("search_knowledge", {"query": 123}, "invalid_tool_arguments"),
            (
                "prepare_ticket",
                {"subject": "Incomplete draft"},
                "invalid_tool_arguments",
            ),
        ]
        for tool, arguments, code in cases:
            check_fault(agent_address, tool, arguments, code, started=False)

        check_fault(
            agent_address,
            "recall_memory",
            '{"query":',
            "invalid_tool_arguments",
            started=False,
            raw=True,
        )

        write_request.assert_not_called()
        search_tool.assert_not_called()
        memory_tool.assert_not_called()

    print("PASS: invalid calls were rejected before tool execution")

    check_incomplete_usage(
        agent_address,
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 110,
        },
    )
    check_incomplete_usage(agent_address, None)
