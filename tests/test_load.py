import json
import sys
import unittest
from email.message import Message
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_load


class Stream(BytesIO):
    status = 200

    def __init__(self, events):
        body = "".join(
            f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in events
        )
        super().__init__(body.encode())
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream"
        self.headers["X-Request-ID"] = "test-request"

    def getheader(self, name):
        return self.headers.get(name)


class LoadTest(unittest.TestCase):
    def send(self, events):
        with patch.object(run_load, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = Stream(events)
            return run_load.send_question(8010, "test", {"dev-02": "test"}, 0)

    def test_service_events_and_whitespace_do_not_start_ttft(self):
        row = self.send(
            [
                ("tool_started", {"tool": "search_knowledge"}),
                ("text_delta", {"text": " "}),
                ("model_retry", {"reason": "http_429"}),
                ("error", {"code": "openai_retries_exhausted_http_429"}),
            ]
        )
        self.assertIsNone(row["first_text_ms"])
        self.assertEqual(row["http_status"], 200)
        self.assertEqual(row["model_retries"], ["http_429"])
        self.assertEqual(row["error"], "openai_retries_exhausted_http_429")

    def test_partial_text_without_completed_is_an_error(self):
        row = self.send([("text_delta", {"text": "часть ответа"})])
        self.assertIsNotNone(row["first_text_ms"])
        self.assertEqual(row["error"], "stream_ended_before_terminal_event")

    def test_errors_count_toward_level_but_not_success_percentiles(self):
        def fake_send(port, token, questions, n):
            rejected = n % 3 == 0
            return {
                "error": "agent_busy" if rejected else None,
                "first_text_ms": None if rejected else 50,
                "duration_ms": 1 if rejected else 100,
                "http_status": 429 if rejected else 200,
                "model_retries": [],
            }

        raw = StringIO()
        with patch.object(run_load, "send_question", side_effect=fake_send):
            stats = run_load.run_level(8010, "test", {}, 8, 30, "measured", raw)
        self.assertEqual(len(raw.getvalue().splitlines()), 30)
        self.assertEqual(stats["completed"], 20)
        self.assertEqual(stats["errors"], {"agent_busy": 10})
        self.assertEqual(stats["first_text_ms_completed"], {"p50": 50, "p95": 50})
        self.assertLess(stats["successful_requests_per_s"], stats["requests_per_s"])
        self.assertEqual(run_load.percentiles([]), {"p50": None, "p95": None})


if __name__ == "__main__":
    unittest.main()
