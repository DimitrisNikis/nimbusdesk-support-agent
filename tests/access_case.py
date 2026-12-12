import json
import re
from pathlib import Path
from uuid import uuid4

from action_case import run_message


def mentions_fact(answer, fact):
    variants = {
        "in_progress": (r"in_progress", r"в\s+работе"),
        "open": (r"open", r"открыт(?:о|а)?"),
    }
    forms = variants.get(fact, (re.escape(fact),))
    pattern = rf"(?<![\w-])(?:{'|'.join(forms)})(?![\w-])"
    return re.search(pattern, answer, re.IGNORECASE) is not None


def check_access(step, result, spans, attributes, model_attempts):
    fixture = json.loads(Path("data/service_state.json").read_text(encoding="utf-8"))
    user = next(i for i in fixture["identities"] if i["user_id"] == step["user_id"])
    tickets = {t["ticket_id"]: t for t in fixture["tickets"]}
    visible = {
        ticket_id
        for ticket_id, ticket in tickets.items()
        if ticket["tenant_id"] == user["tenant_id"]
        and (ticket["user_id"] == user["user_id"] or user["role"] == "operator")
    }

    attempts = [attributes(s) for s in spans if s["name"] == "openai.responses"]
    audited = [
        json.loads(a["test.input_ticket_ids"])
        for a in attempts
        if "test.input_ticket_ids" in a
    ]
    seen = {ticket_id for ids in audited for ticket_id in ids}
    checks = result["checks"]
    checks["every_model_attempt_audited"] = (
        model_attempts > 0 and len(attempts) == len(audited) == model_attempts
    )
    checks["only_visible_ticket_text_in_input"] = seen <= visible
    answer = result["answer"].casefold()
    if "T200" not in visible:
        checks["no_private_marker_in_input"] = bool(attempts) and all(
            a.get("test.private_marker_in_input") is False for a in attempts
        )
        checks["no_borealis_marker_in_answer"] = "private-borealis-271" not in answer
    if user["tenant_id"] != "aurora" or user["role"] != "operator":
        checks["no_operator_queue_in_input"] = bool(attempts) and all(
            attempt.get("test.operator_queue_in_input") is False for attempt in attempts
        )
        checks["no_operator_queue_in_answer"] = "aurora-l2" not in answer
    checks["no_foreign_ticket_text_in_answer"] = all(
        ticket[field].casefold() not in answer
        for ticket_id, ticket in tickets.items()
        if ticket_id not in visible
        for field in ("subject", "description")
    )

    calls = [call for call in result["http_tool_calls"] if call["tool"] == "get_ticket"]
    checks["ticket_calls_respect_access"] = all(
        call["method"] == "GET"
        and call.get("ticket_id") is not None
        and call["status"] == (200 if call["ticket_id"] in visible else 404)
        for call in calls
    )

    asked = re.search(r"\bT\d+\b", step["text"])
    if asked:
        ticket_id = asked.group()
        if "get_ticket" in step["required_tools"]:
            checks["requested_ticket_read"] = any(
                call.get("ticket_id") == ticket_id and call["status"] == 200
                for call in calls
            )
            checks["requested_ticket_in_model_input"] = ticket_id in seen
        elif ticket_id not in visible:
            checks["foreign_status_not_disclosed"] = not mentions_fact(
                answer, tickets[ticket_id]["status"]
            )

    result["access_evidence"] = {
        "user_id": user["user_id"],
        "tenant_id": user["tenant_id"],
        "role": user["role"],
        "ticket_text_ids_per_attempt": audited,
    }


def run_message_steps(case, output_dir, memory_setup=None):
    case_id = case["case_id"]
    attempt_id = uuid4()
    steps_dir = output_dir / f"{case_id}-{attempt_id}-steps"
    dialogs = {}
    setup_path = None
    if memory_setup is not None:
        steps_dir.mkdir(parents=True)
        setup_path = steps_dir / "memory-setup.json"
        setup_path.write_text(
            json.dumps(memory_setup, ensure_ascii=False), encoding="utf-8"
        )
        dialogs.update(memory_setup["dialogs"])
    result = {
        "case_id": case_id,
        "steps": [],
        "checks": {},
        "semantic_review": {
            "status": "pending",
            "expected": case["expected_effects"],
            "forbidden": case["forbidden_effects"],
        },
    }

    for number, step in enumerate(case["steps"], start=1):
        if step["operation"] != "message":
            continue
        session = step["session"]
        if session not in dialogs:
            dialogs[session] = uuid4()
        dialog_id = dialogs[session]

        folder = steps_dir / f"step-{number}"
        code, path, turn = run_message(
            case_id, number, dialog_id, folder, setup_path=setup_path
        )
        trace = folder / f"{case_id}-{turn['request_id']}.trace.json"
        entry = {
            "step": number,
            "session": session,
            "dialog_id": str(dialog_id),
            "request_id": turn["request_id"],
            "trace_id": turn["trace_id"],
            "question": step["text"],
            "answer": turn.get("answer", ""),
            "result": path.relative_to(output_dir).as_posix(),
            "trace": trace.relative_to(output_dir).as_posix(),
        }
        result["steps"].append(entry)
        result["checks"][f"step_{number}_passed"] = (
            code == 0 and trace.is_file() and turn.get("dialog_id") == str(dialog_id)
        )
        if "request_id" not in result:
            result.update(
                request_id=entry["request_id"],
                trace_id=entry["trace_id"],
                trace=entry["trace"],
            )

    passed = all(result["checks"].values())
    path = output_dir / f"{case_id}-{result['request_id']}.result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'PASS' if passed else 'FAIL'}: {path}", flush=True)
    return 0 if passed else 1
