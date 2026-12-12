import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from math import ceil
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

from run_cases import write_json
from sse import events
from validate_data import ROOT, read_jsonl

MIX = ("dev-02", "dev-07", "dev-08")
REQUESTS = 30


def send_question(port, token, questions, number):
    case_id = MIX[number % len(MIX)]
    dialog_id = str(uuid4())
    body = json.dumps({"question": questions[case_id], "dialog_id": dialog_id}).encode()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    row = {
        "number": number + 1,
        "case_id": case_id,
        "dialog_id": dialog_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "request_id": None,
        "trace_id": None,
        "http_status": None,
        "first_text_ms": None,
        "model_retries": [],
        "error": None,
    }
    started = perf_counter()
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=120)) as client:
            client.request("POST", "/chat", body, headers)
            response = client.getresponse()
            row.update(
                http_status=response.status,
                request_id=response.getheader("X-Request-ID"),
                trace_id=response.getheader("X-Trace-ID"),
            )
            if response.status != 200:
                row["error"] = f"http_{response.status}"
                row["retry_after"] = response.getheader("Retry-After")
                if response.headers.get_content_type() == "application/json":
                    row["error"] = json.load(response).get("error") or row["error"]
            elif response.headers.get_content_type() != "text/event-stream":
                row["error"] = "expected_sse"
            else:
                for event, data in events(response):
                    if (
                        event == "text_delta"
                        and data["text"].strip()
                        and row["first_text_ms"] is None
                    ):
                        row["first_text_ms"] = round(
                            (perf_counter() - started) * 1000, 2
                        )
                    elif event == "model_retry":
                        row["model_retries"].append(data["reason"])
                    elif event == "error":
                        row["error"] = data["code"]
                        break
                    elif event == "completed":
                        if (
                            not row["request_id"]
                            or data["request_id"] != row["request_id"]
                        ):
                            row["error"] = "request_id_mismatch"
                        elif row["first_text_ms"] is None:
                            row["error"] = "completed_without_text"
                        row["tools"] = data["tools"]
                        row["server_first_text_ms"] = data["first_text_ms"]
                        row["server_total_ms"] = data["total_ms"]
                        break
                else:
                    row["error"] = "stream_ended_before_terminal_event"
    except (OSError, HTTPException, ValueError, KeyError) as error:
        row["error"] = type(error).__name__
    row["duration_ms"] = round((perf_counter() - started) * 1000, 2)
    return row


def percentiles(values):
    ordered = sorted(values)
    return {
        f"p{p}": ordered[ceil(len(ordered) * p / 100) - 1] if ordered else None
        for p in (50, 95)
    }


def run_level(port, token, questions, concurrency, count, phase, raw):
    rows = []
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(send_question, port, token, questions, n) for n in range(count)
        ]
        for future in as_completed(futures):
            row = future.result()
            row.update(phase=phase, concurrency=concurrency)
            raw.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw.flush()
            rows.append(row)
    elapsed = perf_counter() - started
    done = [r for r in rows if r["error"] is None]
    return {
        "concurrency": concurrency,
        "attempts": len(rows),
        "completed": len(done),
        "errors": dict(Counter(r["error"] for r in rows if r["error"])),
        "http_statuses": dict(Counter(str(r["http_status"]) for r in rows)),
        "model_retries": dict(
            Counter(reason for r in rows for reason in r["model_retries"])
        ),
        "success_rate": len(done) / len(rows),
        "elapsed_s": round(elapsed, 4),
        "requests_per_s": round(len(rows) / elapsed, 3),
        "successful_requests_per_s": round(len(done) / elapsed, 3),
        "first_text_ms_completed": percentiles(r["first_text_ms"] for r in done),
        "duration_ms_completed": percentiles(r["duration_ms"] for r in done),
        "duration_ms_all": percentiles(r["duration_ms"] for r in rows),
    }


def wait_ready(port):
    for _ in range(60):
        try:
            with closing(HTTPConnection("127.0.0.1", port, timeout=2)) as client:
                client.request("POST", "/chat")
                if client.getresponse().status == 401:
                    return
        except (OSError, HTTPException):
            pass
        sleep(1)
    raise SystemExit("Agent did not become ready")


def main():
    parser = argparse.ArgumentParser(description="NimbusDesk SSE load test")
    parser.add_argument("--config", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--levels", nargs="+", type=int, choices=(1, 4, 8), required=True
    )
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels):
        parser.error("Duplicate concurrency level")

    token = os.environ["NIMBUSDESK_USER_TOKEN"]
    cases = {c["case_id"]: c for c in read_jsonl("cases_dev.jsonl")}
    questions = {cid: cases[cid]["steps"][0]["text"] for cid in MIX}
    runtime = json.loads(
        subprocess.check_output(
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "agent",
                "python",
                "-c",
                "import os,json,sys; from prompts import CONFIG_NAME,PROMPT_VERSION; "
                "from llm_calls import MAX_ACTIVE_REQUESTS,MAX_OUTPUT_PER_CALL,MAX_OUTPUT_PER_REQUEST,configured_model; "
                "os.environ.get('OPENAI_API_KEY') or sys.exit('Set OPENAI_API_KEY in .env'); "
                "print(json.dumps(dict(config_name=CONFIG_NAME,prompt_version=PROMPT_VERSION,"
                "model=configured_model(),model_profile=os.environ.get('OPENAI_MODEL_PROFILE'),max_active=MAX_ACTIVE_REQUESTS,"
                "max_output_per_call=MAX_OUTPUT_PER_CALL,max_output_per_request=MAX_OUTPUT_PER_REQUEST)))",
            ],
            text=True,
        )
    )
    if runtime["config_name"] != args.config:
        raise SystemExit(
            "Running agent configuration differs from requested configuration"
        )
    wait_ready(args.port)
    now = datetime.now(timezone.utc)
    output_root = Path(
        os.environ.get("NIMBUS_LOAD_OUTPUT_ROOT") or ROOT / "reports" / "load"
    )
    directory = output_root / f"{args.config}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    path = directory / "summary.json"
    summary = {
        "started_at": now.isoformat(),
        "runtime": runtime,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "requested_levels": args.levels,
        "questions": questions,
        "requests_per_level": REQUESTS,
        "levels": [],
        "status": "running",
    }
    write_json(path, summary)
    print(f"LOAD: {path}", flush=True)
    try:
        with (directory / "requests.jsonl").open("x", encoding="utf-8") as raw:
            warmup = run_level(args.port, token, questions, 1, len(MIX), "warmup", raw)
            summary["warmup"] = warmup
            write_json(path, summary)
            print(f"WARMUP: {warmup['completed']}/{len(MIX)} completed", flush=True)
            if warmup["errors"]:
                raise SystemExit(f"Warmup failed: {warmup['errors']}; see {path}")
            for level in args.levels:
                stats = run_level(
                    args.port, token, questions, level, REQUESTS, "measured", raw
                )
                summary["levels"].append(stats)
                write_json(path, summary)
                print(
                    f"c={level}: {stats['completed']}/{REQUESTS} completed, errors={stats['errors']}",
                    flush=True,
                )
    finally:
        summary["status"] = "incomplete"
        write_json(path, summary)
        query = """
            SELECT row_to_json(x) FROM (
                SELECT request_id, dialog_id, status, config_name, prompt_version,
                       first_text_ms, started_at, finished_at, budget_summary
                FROM agent.requests ORDER BY started_at
            ) AS x
        """
        with (directory / "server_requests.jsonl").open(
            "x", encoding="utf-8"
        ) as db_rows:
            subprocess.run(
                [
                    "docker",
                    "compose",
                    "exec",
                    "-T",
                    "db",
                    "psql",
                    "-X",
                    "-qAt",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-U",
                    "postgres",
                    "-d",
                    "nimbusdesk",
                    "-c",
                    query,
                ],
                check=True,
                stdout=db_rows,
            )
    db_path = directory / "server_requests.jsonl"
    records = {}
    for line in db_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[record["request_id"]] = record
    for line in (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["error"] is None:
            record = records.get(row["request_id"])
            if not record or (record["dialog_id"], record["status"]) != (
                row["dialog_id"],
                "completed",
            ):
                raise RuntimeError(
                    f"Missing completed DB record for {row['request_id']}"
                )
    if any(
        (r["config_name"], r["prompt_version"])
        != (args.config, runtime["prompt_version"])
        for r in records.values()
    ):
        raise RuntimeError("Stored configuration differs from the measured runtime")
    summary["status"] = "finished"
    write_json(path, summary)
    print(f"SUMMARY: {path}", flush=True)


if __name__ == "__main__":
    main()
