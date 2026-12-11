import json
import os
import argparse
from contextlib import closing
from http.client import HTTPConnection
from time import perf_counter


parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--idempotency-key")
args = parser.parse_args()

body = json.dumps({"question": args.question}).encode("utf-8")
headers = {
    "Authorization": f"Bearer {os.environ['NIMBUSDESK_USER_TOKEN']}",
    "Content-Type": "application/json",
}

if args.idempotency_key is not None:
    headers["Idempotency-Key"] = args.idempotency_key

with closing(HTTPConnection("127.0.0.1", 8010, timeout=120)) as conn:
    started = perf_counter()
    conn.request("POST", "/chat", body=body, headers=headers)
    response = conn.getresponse()

    if response.status != 200:
        raise SystemExit(f"HTTP {response.status}: {response.read().decode()}")

    trace_id = response.getheader("X-Trace-ID")
    if trace_id:
        print(f"TRACE: request_id={response.getheader('X-Request-ID')} trace_id={trace_id}")

    if response.headers.get_content_type() == "application/json":
        replay = json.load(response)
        print(f"REPLAY: request_id={replay['request_id']} turn={replay['turn']}")
        print(replay["answer"])
        raise SystemExit(0)

    event = None
    first_text_ms = None
    completed = False

    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")

        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])

            if event == "text_delta":
                text = data["text"]
                if text.strip() and first_text_ms is None:
                    first_text_ms = round((perf_counter() - started) * 1000)
                    print(f"\nCLIENT FIRST TEXT: {first_text_ms} ms")
                print(text, end="", flush=True)
            elif event == "error":
                raise SystemExit(f"\nERROR: {data}")
            else:
                print(f"\n{event}: {data}", flush=True)
                if event == "completed":
                    completed = True

    if not completed:
        raise SystemExit("\nStream ended before completed")