import json
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore
from time import perf_counter, time_ns
from uuid import UUID, uuid4

import psycopg
from history import (
    connect_history,
    finish_request,
    register_request,
    save_turn,
    start_turn,
)
from llm_calls import MAX_ACTIVE_REQUESTS, ModelFailure, RequestBudget
from nimbusdesk_client import nimbusdesk_request
from prompts import CONFIG_NAME, PROMPT_VERSION
from telemetry import chat_span
from tool_errors import InvalidToolCall, ToolUnavailable


class ClientGone(Exception):
    pass


class ServerBusy(Exception):
    pass


class AgentHandler(BaseHTTPRequestHandler):
    slots = BoundedSemaphore(MAX_ACTIVE_REQUESTS)

    def send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if payload.get("request_id"):
                self.send_header("X-Request-ID", payload["request_id"])
            if status == 429:
                self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        try:
            with connect_history() as db:
                db.execute("SELECT 1 FROM agent.requests LIMIT 0")
        except psycopg.Error:
            self.send_json(503, {"status": "unavailable", "database": "unavailable"})
            return
        self.send_json(200, {"status": "ok", "database": "ok"})

    def do_POST(self):
        with ExitStack() as cleanup:
            self.handle_chat(cleanup)

    def handle_chat(self, cleanup):
        started = perf_counter()
        started_ns = time_ns()
        budget = RequestBudget()

        if self.path != "/chat":
            self.send_error(404)
            return

        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            self.send_error(401)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32_768:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            question = body["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError
            requested_dialog_id = (
                UUID(body["dialog_id"]) if "dialog_id" in body else None
            )
        except (ValueError, TypeError, KeyError, AttributeError):
            self.send_error(400, "Invalid question or dialog_id")
            return

        try:
            status, identity = nimbusdesk_request(
                "GET", "/me", token, success=(200, 401)
            )
        except (OSError, RuntimeError):
            self.send_error(503, "NimbusDesk unavailable")
            return

        if status != 200:
            self.send_error(401)
            return

        user_id = identity["user_id"]
        key = self.headers.get("Idempotency-Key")
        if key is not None:
            key = key.strip()
            if not key or len(key) > 128:
                self.send_error(400, "Invalid Idempotency-Key")
                return

        def reserve_slot():
            if not self.slots.acquire(blocking=False):
                raise ServerBusy
            cleanup.callback(self.slots.release)

        try:
            action, record = register_request(
                user_id,
                requested_dialog_id,
                question,
                key,
                config_name=CONFIG_NAME,
                prompt_version=PROMPT_VERSION,
                on_new=reserve_slot,
            )
        except ServerBusy:
            self.send_json(429, {"error": "agent_busy"})
            return
        except Exception as error:
            print(f"REGISTER FAILED: {type(error).__name__}", flush=True)
            self.send_error(503, "Request storage unavailable")
            return

        request_id = record["request_id"]
        dialog_id = record["dialog_id"]
        first_text_ms = None

        if action == "completed":
            self.send_json(
                200,
                {
                    "request_id": request_id,
                    "dialog_id": str(dialog_id),
                    "status": "completed",
                    "turn": record["turn_no"],
                    "answer": record["answer"],
                    "replayed": True,
                },
            )
            return

        if action != "new":
            errors = {
                "conflict": "idempotency_conflict",
                "running": "request_in_progress",
                "cancelled": "request_cancelled",
                "failed": "request_failed",
            }
            self.send_json(
                409,
                {
                    "request_id": request_id,
                    "error": errors[action],
                },
            )
            return

        span = cleanup.enter_context(chat_span(request_id, dialog_id, started_ns))
        trace_id = None
        if span is not None:
            trace_id = f"{span.get_span_context().trace_id:032x}"
            span.set_attribute("nimbus.config_name", CONFIG_NAME)
            span.set_attribute("nimbus.prompt_version", PROMPT_VERSION)

        def emit(event, data):
            nonlocal first_text_ms
            payload = {"request_id": request_id, **data}
            frame = (
                f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            )
            try:
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError) as error:
                raise ClientGone from error

            if event == "text_delta" and data["text"].strip() and first_text_ms is None:
                first_text_ms = round((perf_counter() - started) * 1000)

                if span is not None:
                    span.add_event(
                        "first_text", {"nimbus.first_text_ms": first_text_ms}
                    )

            if event == "model_retry" and span is not None:
                span.add_event(
                    "model_retry",
                    {
                        "retry.reason": data["reason"],
                        "retry.number": data["retry"],
                        "retry.delay_s": data["delay_s"],
                    },
                )

        try:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Request-ID", request_id)
                if trace_id is not None:
                    self.send_header("X-Trace-ID", trace_id)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError) as error:
                raise ClientGone from error

            emit("accepted", {"dialog_id": str(dialog_id)})

            with connect_history() as db:
                db.execute(
                    "SELECT set_config('statement_timeout', %s, true)",
                    (f"{max(1, int(budget.remaining() * 1000))}ms",),
                )
                turn, history = start_turn(db, user_id, dialog_id)
                answer, tools = self.server.run_turn(
                    question,
                    dialog_id,
                    token,
                    user_id,
                    history,
                    db,
                    emit=emit,
                    budget=budget,
                )
                if first_text_ms is None:
                    emit("text_delta", {"text": answer})

                budget.remaining()

                save_turn(db, user_id, dialog_id, turn, question, answer)
                finish_request(
                    db, request_id, "completed", first_text_ms, turn, budget=budget
                )

        except ClientGone:
            with connect_history() as db:
                finish_request(
                    db, request_id, "cancelled", first_text_ms, budget=budget
                )

            if span is not None:
                span.set_attribute("nimbus.request.status", "cancelled")

            print(f"CANCELLED: {request_id}", flush=True)
            return

        except Exception as error:
            with connect_history() as db:
                finish_request(db, request_id, "failed", first_text_ms, budget=budget)
            if span is not None:
                span.set_attribute("nimbus.request.status", "failed")
                span.set_attribute("error.type", type(error).__name__)
            print(f"FAILED: {request_id} {type(error).__name__}", flush=True)
            try:
                known_error = isinstance(
                    error, (ModelFailure, ToolUnavailable, InvalidToolCall)
                )
                code = str(error) if known_error else "request_failed"
                emit("error", {"code": code})
            except ClientGone:
                pass
            return

        if span is not None:
            span.set_attribute("nimbus.request.status", "completed")

        try:
            emit(
                "completed",
                {
                    "turn": turn,
                    "tools": tools,
                    "first_text_ms": first_text_ms,
                    "total_ms": round((perf_counter() - started) * 1000),
                },
            )
        except ClientGone:
            pass


if __name__ == "__main__":
    from agent import run_turn

    with ThreadingHTTPServer(("0.0.0.0", 8010), AgentHandler) as server:
        server.run_turn = run_turn
        server.serve_forever()
