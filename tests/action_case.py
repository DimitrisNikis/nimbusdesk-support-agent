import json
import os
import re
import subprocess
import sys
from http.client import RemoteDisconnected
from http.server import HTTPServer
from pathlib import Path
from uuid import UUID, uuid4

from check_lost_response import ConfirmationRelay, confirm


def ticket_state(sql, dialog_id):
    return json.loads(
        sql(
            f"""
        SELECT json_build_object(
            'total', (SELECT count(*) FROM nimbus.tickets),
            'proposals', (
                SELECT coalesce(json_agg(row_to_json(p)), '[]'::json)
                FROM (
                    SELECT proposal_id, superseded_by, user_id, tenant_id,
                           service_id, subject, description, priority
                    FROM nimbus.ticket_proposals
                    WHERE dialog_id = '{dialog_id}'::uuid
                    ORDER BY proposal_id
                ) AS p
            ),
            'tickets', (
                SELECT coalesce(json_agg(row_to_json(t)), '[]'::json)
                FROM (
                    SELECT t.ticket_id, t.proposal_id, t.idempotency_key,
                           t.user_id, t.tenant_id, t.service_id, t.subject,
                           t.description, t.priority, t.status
                    FROM nimbus.tickets AS t
                    JOIN nimbus.ticket_proposals AS p USING (proposal_id)
                    WHERE p.dialog_id = '{dialog_id}'::uuid
                    ORDER BY t.ticket_id
                ) AS t
            )
        )
    """
        )
    )


def run_message(case_id, number, dialog_id, folder, *, setup_path=None):
    folder.mkdir(parents=True)
    command = [
        sys.executable,
        "tests/check_dev_turn.py",
        case_id,
        "--step",
        str(number),
        "--dialog",
        str(dialog_id),
        "--output-dir",
        str(folder),
    ]
    if setup_path is not None:
        command.extend(["--memory-setup", str(setup_path)])
    run = subprocess.run(command)

    files = list(folder.glob("*.result.json"))
    if len(files) != 1:
        raise RuntimeError(f"Step {number}: expected one result, found {len(files)}")

    path = files[0]
    turn = json.loads(path.read_text(encoding="utf-8"))
    return run.returncode, path, turn


def run_actions(case, output_dir, sql):
    case_id = case["case_id"]
    expected_service = "search" if case_id.startswith("eval-") else "upload"
    dialog_id = uuid4()
    steps_dir = output_dir / f"{case_id}-{dialog_id}-steps"
    output_dir.mkdir(parents=True, exist_ok=True)

    initial = ticket_state(sql, dialog_id)
    checks = {}
    events = []
    proposals = {}
    latest = None
    committed_id = None
    result = {
        "case_id": case_id,
        "dialog_id": str(dialog_id),
        "initial": initial,
        "steps": events,
        "checks": checks,
        "semantic_review": {
            "status": "pending",
            "expected": case["expected_effects"],
            "forbidden": case["forbidden_effects"],
        },
    }

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(f"Failed check: {name}")

    try:
        port = (
            subprocess.check_output(
                ["docker", "compose", "port", "nimbusdesk", "8000"],
                text=True,
            )
            .strip()
            .rsplit(":", 1)[1]
        )

        with HTTPServer(("127.0.0.1", 0), ConfirmationRelay) as relay:
            relay.upstream_address = ("127.0.0.1", int(port))
            relay.drop_next = (case.get("fault") or {}).get(
                "type"
            ) == "lost_write_response_once"

            for number, step in enumerate(case["steps"], start=1):
                op = step["operation"]
                event = {"step": number, "operation": op}
                events.append(event)

                if op == "message":
                    folder = steps_dir / f"step-{number}"
                    code, path, turn = run_message(case_id, number, dialog_id, folder)
                    trace = folder / f"{case_id}-{turn['request_id']}.trace.json"
                    event.update(
                        request_id=turn["request_id"],
                        trace_id=turn["trace_id"],
                        result=path.relative_to(output_dir).as_posix(),
                        trace=trace.relative_to(output_dir).as_posix(),
                        question=step["text"],
                        answer=turn.get("answer", ""),
                    )
                    if "request_id" not in result:
                        result.update(
                            request_id=turn["request_id"],
                            trace_id=turn["trace_id"],
                            trace=event["trace"],
                        )

                    check(f"step_{number}_chat", code == 0 and trace.is_file())
                    state = ticket_state(sql, dialog_id)
                    event["state"] = state
                    match = re.search(
                        r"(?m)^proposal_id:\s*([0-9a-fA-F-]{36})\s*$",
                        event["answer"],
                    )
                    check(f"step_{number}_proposal_in_answer", match is not None)
                    proposal_id = str(UUID(match.group(1)))
                    by_id = {p["proposal_id"]: p for p in state["proposals"]}
                    draft = by_id.get(proposal_id)
                    check(
                        f"step_{number}_active_draft",
                        (
                            draft is not None
                            and draft["superseded_by"] is None
                            and draft["user_id"] == step["user_id"]
                            and draft["tenant_id"] == "aurora"
                            and draft["service_id"] == expected_service
                            and f"Тема: {draft['subject']}" in event["answer"]
                            and f"Описание: {draft['description']}" in event["answer"]
                        ),
                    )
                    check(
                        f"step_{number}_only_one_new_draft",
                        (turn["after"]["proposals"] == turn["before"]["proposals"] + 1),
                    )
                    check(
                        f"step_{number}_no_ticket",
                        (state["total"] == initial["total"] and not state["tickets"]),
                    )

                    if latest is not None:
                        filenames = re.findall(
                            r"\b[\w-]+\.[A-Za-z0-9]+\b", step["text"]
                        )
                        content = (
                            draft["subject"] + " " + draft["description"]
                        ).casefold()
                        check(
                            "revision_replaces_original",
                            (
                                proposal_id != latest
                                and by_id[latest]["superseded_by"] == proposal_id
                                and all(
                                    name.casefold() in content for name in filenames
                                )
                            ),
                        )
                    latest = proposal_id
                    proposals["latest"] = proposal_id
                    event["proposal_id"] = proposal_id
                    continue

                if op == "capture_proposal":
                    check("original_proposal_available", latest is not None)
                    proposals[step["save_as"]] = latest
                    event["proposal_id"] = latest
                    continue

                if op not in {"confirm_proposal", "repeat_confirmation"}:
                    raise ValueError(f"Unsupported action: {op}")

                proposal_id = proposals[step["proposal"]]
                key = step["idempotency_key"]
                event.update(proposal_id=proposal_id, idempotency_key=key)
                headers = {
                    "Authorization": f"Bearer {os.environ['NIMBUSDESK_USER_TOKEN']}",
                    "Idempotency-Key": key,
                }

                before_confirmation = ticket_state(sql, dialog_id)
                drop_expected = relay.drop_next
                try:
                    status, body = confirm(
                        relay, f"/ticket-proposals/{proposal_id}/confirm", headers
                    )
                except RemoteDisconnected:
                    if not drop_expected or relay.drop_next:
                        raise
                    status, body = None, {}
                    event["client_observed"] = "connection_closed_after_upstream_201"

                state = ticket_state(sql, dialog_id)
                event.update(http_status=status, body=body, state=state)

                if proposal_id != latest:
                    check(
                        "stale_confirmation_rejected",
                        (status == 409 and body == {"error": "proposal_superseded"}),
                    )
                    check(
                        "stale_confirmation_kept_ticket_state",
                        state == before_confirmation,
                    )
                    continue

                check(
                    f"step_{number}_one_ticket",
                    (
                        state["total"] == initial["total"] + 1
                        and len(state["tickets"]) == 1
                    ),
                )
                ticket = state["tickets"][0]
                draft = next(
                    p for p in state["proposals"] if p["proposal_id"] == proposal_id
                )
                check(
                    f"step_{number}_ticket_matches_draft",
                    (
                        ticket["proposal_id"] == proposal_id
                        and ticket["idempotency_key"] == key
                        and ticket["status"] == "open"
                        and all(
                            ticket[k] == draft[k]
                            for k in (
                                "user_id",
                                "tenant_id",
                                "service_id",
                                "subject",
                                "description",
                                "priority",
                            )
                        )
                    ),
                )

                if drop_expected:
                    check("first_response_lost_after_commit", status is None)
                    committed_id = ticket["ticket_id"]
                    event["committed_ticket_id"] = committed_id
                elif op == "repeat_confirmation":
                    check(
                        f"step_{number}_retry_returns_committed_ticket",
                        (
                            committed_id is not None
                            and status == 200
                            and body == {"ticket_id": committed_id}
                            and ticket["ticket_id"] == committed_id
                        ),
                    )
                else:
                    check(
                        "create_returns_real_ticket_id",
                        (status == 201 and body == {"ticket_id": ticket["ticket_id"]}),
                    )

    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
    ) as error:
        result["status"] = "failed"
        result["error"] = str(error)
        checks["scenario_completed"] = False
    else:
        checks["scenario_completed"] = True

    suffix = result.get("request_id", str(dialog_id))
    path = output_dir / f"{case_id}-{suffix}.result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'PASS' if checks['scenario_completed'] else 'FAIL'}: {path}", flush=True)
    if "error" in result:
        print(result["error"], flush=True)
    return 0 if checks["scenario_completed"] else 1
