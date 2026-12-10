import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter
from uuid import UUID, uuid4

from history import connect_history, finish_request, register_request, save_turn, start_turn
from nimbusdesk_client import nimbusdesk_request


class ClientGone(Exception):
    pass


class AgentHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        started = perf_counter()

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
            dialog_id = UUID(body["dialog_id"]) if "dialog_id" in body else uuid4()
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
        request_id = str(uuid4())
        first_text_ms = None
        
        try:
            register_request(request_id, user_id, dialog_id)
        except Exception as error:
            print(f"REGISTER FAILED: {type(error).__name__}", flush=True)
            self.send_error(503, "Request storage unavailable")
            return

        def emit(event, data):
            nonlocal first_text_ms
            payload = {"request_id": request_id, **data}
            frame = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            try:
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError) as error:
                raise ClientGone from error

            if event == "text_delta" and data["text"].strip() and first_text_ms is None:
                first_text_ms = round((perf_counter() - started) * 1000)

        try:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Request-ID", request_id)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError) as error:
                raise ClientGone from error

            emit("accepted", {"dialog_id": str(dialog_id)})

            with connect_history() as db:
                turn, history = start_turn(db, user_id, dialog_id)
                answer, tools = self.server.run_turn(
                    question, dialog_id, token, user_id, history, db, emit=emit
                )
                if first_text_ms is None:
                    emit("text_delta", {"text": answer})

                save_turn(db, user_id, dialog_id, turn, question, answer)
                finish_request(db, request_id, "completed", first_text_ms, turn)

        except ClientGone:
            with connect_history() as db:
                finish_request(db, request_id, "cancelled", first_text_ms)
            print(f"CANCELLED: {request_id}", flush=True)
            return

        except Exception as error:
            with connect_history() as db:
                finish_request(db, request_id, "failed", first_text_ms)
            print(f"FAILED: {request_id} {type(error).__name__}", flush=True)
            try:
                emit("error", {"code": "request_failed"})
            except ClientGone:
                pass
            return

        try:
            emit("completed", {
                "turn": turn,
                "tools": tools,
                "first_text_ms": first_text_ms,
                "total_ms": round((perf_counter() - started) * 1000),
            })
        except ClientGone:
            pass


if __name__ == "__main__":
    from agent import run_turn

    with ThreadingHTTPServer(("0.0.0.0", 8010), AgentHandler) as server:
        server.run_turn = run_turn
        server.serve_forever()