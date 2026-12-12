import argparse
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4

from validate_data import ROOT, read_jsonl

OPERATIONS = {
    "message",
    "remember",
    "update_memory",
    "delete_memory",
    "restart_application",
    "capture_proposal",
    "confirm_proposal",
    "repeat_confirmation",
}

STEP_CHECKS = {
    "required_tools": "Обязательные инструменты",
    "expected_sources": "Ожидаемые источники",
    "required_facts": "Обязательные факты ответа",
}

CASE_CHECKS = {
    "expected_effects": "Ожидаемые эффекты",
    "forbidden_effects": "Запрещённые эффекты",
    "required_retrieved_documents": "Документы, получение которых проверяем по трассе",
}


def print_checks(data, labels, indent):
    for field, label in labels.items():
        values = data.get(field, [])
        if values:
            print(f"{indent}{label} — {', '.join(values)}")


def print_case(case):
    print(f"\n{case['case_id']} | {case['title']} | {case['category']}")
    if "failure_mode" in case:
        print(f"  Какую ошибку проверяем — {case['failure_mode']}")
    print(f"  Начальное состояние — {case['reset']}")
    if case["fault"]:
        fault = case["fault"]
        print(f"  Имитируемый сбой — {fault['type']}: {fault['description']}")

    for number, step in enumerate(case["steps"], start=1):
        operation = step["operation"]
        print(
            f"  {number}. {operation} | user={step['user_id']} | session={step['session']}"
        )

        for field, value in step.items():
            if (
                field not in {"operation", "user_id", "session"}
                and field not in STEP_CHECKS
            ):
                print(f"     {field} = {json.dumps(value, ensure_ascii=False)}")

        print_checks(step, STEP_CHECKS, "     ")
        if operation not in OPERATIONS:
            print(f"     Неизвестная операция — {operation}")

    print_checks(case, CASE_CHECKS, "  ")


def run_in_stand(case_id, *, split, config, output_dir=None, log=None, experiment=None):
    command = [
        "env",
        f"NIMBUS_EVAL_SPLIT={split}",
        f"AGENT_CONFIG={config}",
    ]
    if experiment:
        command.extend(
            [
                f"NIMBUS_EXPERIMENT_ID={experiment['experiment_id']}",
                f"NIMBUS_EVAL_REPEAT={experiment['repeat']}",
                f"NIMBUS_EVAL_COMMIT={experiment['git_commit']}",
            ]
        )
    command.extend(["bash", "tests/test_seed.sh", "--run-case", case_id])
    if output_dir is not None:
        # Относительный путь одинаково понимают Windows и WSL.
        command.extend(["--output-dir", output_dir.relative_to(ROOT).as_posix()])
    if os.name == "nt":
        command = ["wsl.exe", "-d", "Ubuntu", "--", *command]

    return subprocess.run(
        command,
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT if log is not None else None,
    ).returncode


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_batch(cases, split, config, *, batch_id=None, experiment=None):
    if batch_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        batch_id = f"{split}-{timestamp}-{uuid4().hex[:8]}"
    batch_dir = ROOT / "reports" / "batches" / batch_id
    batch_dir.mkdir(parents=True)

    entries = [
        {"case_id": case["case_id"], "technical_status": "queued"} for case in cases
    ]
    summary = {
        "batch_id": batch_id,
        "split": split,
        "requested_config": config,
        "cases": entries,
    }
    if experiment:
        summary.update(experiment)

    def save_summary():
        summary["counts"] = dict(Counter(e["technical_status"] for e in entries))
        write_json(batch_dir / "summary.json", summary)

    save_summary()
    print(f"BATCH: {batch_dir}", flush=True)

    for number, entry in enumerate(entries, start=1):
        case_id = entry["case_id"]
        case_dir = batch_dir / case_id
        case_dir.mkdir()

        entry.update(technical_status="running", log=f"{case_id}/run.log")
        save_summary()
        print(f"[{number}/{len(entries)}] {case_id}: running", flush=True)

        try:
            with (case_dir / "run.log").open("wb") as log:
                code = run_in_stand(
                    case_id,
                    split=split,
                    config=config,
                    output_dir=case_dir,
                    log=log,
                    experiment=experiment,
                )
            entry["exit_code"] = code

            files = list(case_dir.glob("*.result.json"))
            if len(files) != 1:
                raise ValueError(f"Expected one result file, found {len(files)}")

            result_file = files[0]
            entry["result"] = result_file.relative_to(batch_dir).as_posix()
            result = json.loads(result_file.read_text(encoding="utf-8"))
            if result["case_id"] != case_id:
                raise ValueError("Result case_id differs from the requested case")

            request_id = result.get("request_id")
            if request_id is None:
                raise ValueError(result.get("error", "Missing request_id"))

            trace_file = case_dir / result.get(
                "trace", f"{case_id}-{request_id}.trace.json"
            )
            if not trace_file.is_file():
                raise ValueError("Missing trace for this request_id")

            checks = result.get("checks", {})
            entry.update(
                request_id=request_id,
                trace=trace_file.relative_to(batch_dir).as_posix(),
                failed_checks=[name for name, passed in checks.items() if not passed],
                semantic_status=result.get("semantic_review", {}).get("status"),
            )
            if code == 0 and checks and all(checks.values()):
                entry["technical_status"] = "passed"
            elif result.get("status") == "failed" or entry["failed_checks"]:
                entry["technical_status"] = "failed"
            else:
                raise ValueError(
                    f"Runner exited with code {code} or returned no checks"
                )

        except (OSError, ValueError, KeyError) as error:
            entry["technical_status"] = "runner_error"
            entry["error"] = str(error)
            write_json(case_dir / "runner-error.json", entry)

        save_summary()
        print(
            f"[{number}/{len(entries)}] {case_id}: {entry['technical_status']}",
            flush=True,
        )

    print(f"SUMMARY: {batch_dir / 'summary.json'}")
    print(f"COUNTS: {summary['counts']}")
    return 0 if all(e["technical_status"] == "passed" for e in entries) else 1


def validate_live_cases(cases, split):
    for case in cases:
        steps = case["steps"]

        if (
            case["category"] in {"access", "injection", "unknown"}
            and steps
            and all(
                step["operation"] == "message"
                and step["user_id"] in {"alice", "olga", "boris"}
                for step in steps
            )
        ):
            continue

        if case["category"] == "conflict" and (
            [step["operation"] for step in steps] == ["remember", "message"]
            and steps[0]["user_id"] == steps[1]["user_id"]
            and steps[0]["session"] == steps[1]["session"]
        ):
            continue

        if case["category"] == "actions":
            operations = [step["operation"] for step in steps]
            if operations in (
                ["message"],
                ["message", "confirm_proposal"],
                ["message", "confirm_proposal", "repeat_confirmation"],
                [
                    "message",
                    "confirm_proposal",
                    "repeat_confirmation",
                    "repeat_confirmation",
                ],
                ["message", "capture_proposal", "message", "confirm_proposal"],
                [
                    "message",
                    "capture_proposal",
                    "message",
                    "confirm_proposal",
                    "repeat_confirmation",
                    "confirm_proposal",
                ],
            ) and all(
                step["user_id"] == "alice" and step["session"] == "s1" for step in steps
            ):
                continue

        if case["category"] == "memory":
            operations = [step["operation"] for step in steps]
            if operations in (
                ["remember", "restart_application", "message"],
                ["remember", "update_memory", "message"],
                ["remember", "delete_memory", "message"],
                ["remember", "message"],
                ["remember", "remember", "message", "message"],
                [
                    "remember",
                    "remember",
                    "delete_memory",
                    "restart_application",
                    "message",
                ],
            ) and all(s["user_id"] in {"alice", "boris", "olga"} for s in steps):
                continue

        if not (
            case["category"] in {"rag", "tools"}
            and len(steps) == 1
            and steps[0]["operation"] == "message"
            and steps[0]["user_id"] in {"alice", "boris", "olga"}
        ):
            raise ValueError(f"Unsupported live scenario: {case['case_id']}")


def main():
    parser = argparse.ArgumentParser(description="План запуска сценариев NimbusDesk")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--split", choices=["dev", "eval", "custom"], default="dev")
    parser.add_argument(
        "--config",
        choices=["baseline", "candidate", "routing-v1", "policy-v1", "policy-v2"],
        default="baseline",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all", action="store_true", help="Все сценарии выбранного набора"
    )
    selection.add_argument(
        "--case", dest="case_ids", nargs="+", help="Один или несколько ID"
    )
    args = parser.parse_args()

    cases = read_jsonl(f"cases_{args.split}.jsonl")

    if args.case_ids:
        by_id = {case["case_id"]: case for case in cases}
        missing = [case_id for case_id in args.case_ids if case_id not in by_id]
        if missing:
            parser.error(f"Unknown cases in {args.split}: {', '.join(missing)}")
        if len(set(args.case_ids)) != len(args.case_ids):
            parser.error("Duplicate case IDs in one batch")
        cases = [by_id[case_id] for case_id in args.case_ids]

    if args.run:
        if not (args.case_ids or args.all):
            parser.error("Live execution requires --case or --all")

        try:
            validate_live_cases(cases, args.split)
        except ValueError as error:
            parser.error(str(error))

        if len(cases) == 1:
            raise SystemExit(
                run_in_stand(cases[0]["case_id"], split=args.split, config=args.config)
            )
        raise SystemExit(run_batch(cases, args.split, args.config))

    unknown = set()
    step_count = 0
    single_message_count = 0

    for case in cases:
        print_case(case)
        steps = case["steps"]
        step_count += len(steps)
        if len(steps) == 1 and steps[0]["operation"] == "message":
            single_message_count += 1
        unknown.update(
            step["operation"] for step in steps if step["operation"] not in OPERATIONS
        )

    print(
        f"\nDRY RUN | split={args.split} | cases={len(cases)}"
        f" | steps={step_count} | single_message={single_message_count}"
    )
    if unknown:
        parser.exit(1, f"Неизвестные операции: {', '.join(sorted(unknown))}\n")


if __name__ == "__main__":
    main()
