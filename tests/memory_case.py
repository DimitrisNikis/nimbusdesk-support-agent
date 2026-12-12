import hashlib
import json
import os
import subprocess
from uuid import uuid4


def compose(*args, capture=False):
    run = subprocess.run(
        ["docker", "compose", *args],
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE if capture else None,
    )
    return run.stdout.strip() if capture else None


def read_facts(sql):
    return json.loads(
        sql(
            """
        SELECT coalesce(json_agg(row_to_json(x)), '[]'::json)
        FROM (
            SELECT f.memory_id::text, f.user_id, f.memory_key, f.value,
                   f.version, f.is_deleted, e.fact_version
            FROM agent.memory_facts AS f
            LEFT JOIN agent.memory_embeddings AS e USING (memory_id)
            ORDER BY f.user_id, f.memory_key
        ) AS x
    """
        )
    )


def prepare_memory(case, sql, question_dialog, message_step):
    dialogs = {message_step["session"]: question_dialog}
    states = []
    restarts = []

    for step in case["steps"]:
        if step["operation"] == "message":
            break
        session = step["session"]
        if session not in dialogs:
            dialogs[session] = uuid4()

        operation = step["operation"]
        user = step["user_id"]

        if operation == "restart_application":
            container = compose("ps", "-q", "agent", capture=True)

            def started_at():
                return subprocess.check_output(
                    ["docker", "inspect", "-f", "{{.State.StartedAt}}", container],
                    text=True,
                ).strip()

            previous = started_at()
            compose("restart", "agent")
            restarts.append({"before": previous, "after": started_at()})

            address = compose("port", "agent", "8010", capture=True)
            os.environ["AGENT_PORT"] = address.rsplit(":", 1)[1]
        else:
            if operation in {"remember", "update_memory"}:
                flag, text = "--remember", step["value"]
            elif operation == "delete_memory":
                flag, text = "--forget", "Удали сохранённую заметку."
            else:
                raise ValueError(f"Unsupported memory operation: {operation}")

            compose(
                "exec",
                "-T",
                "-e",
                "OPENAI_API_KEY=",
                "-e",
                f"NIMBUSDESK_USER_TOKEN=test-{user}",
                "agent",
                "python",
                "agent.py",
                user,
                text,
                "--dialog",
                str(dialogs[session]),
                flag,
                step["memory_key"],
            )

        states.append(read_facts(sql))

    for step in case["steps"]:
        if step["session"] not in dialogs:
            dialogs[step["session"]] = uuid4()
    return {
        "dialogs": {session: str(dialog) for session, dialog in dialogs.items()},
        "states": states,
        "restarts": restarts,
    }


def check_memory(case, setup, spans, attributes, result, model_attempts):
    message = case["steps"][result["step"] - 1]
    states = setup["states"]
    checks = result["checks"]
    expected = {}
    memory_ids = {}
    values_seen = set()
    setup_steps = case["steps"][
        : next(
            i for i, step in enumerate(case["steps"]) if step["operation"] == "message"
        )
    ]
    state_matches = len(states) == len(setup_steps)
    restart_count = 0
    stale_required = (case.get("fault") or {}).get("type") == "stale_vector_memory"
    for step, rows in zip(setup_steps, states):
        op = step["operation"]
        if op == "restart_application":
            restart_count += 1
        else:
            key = (step["user_id"], step["memory_key"])
            previous_version = expected[key][1] if key in expected else 0
            value = step.get("value", "")
            deleted = op == "delete_memory"
            expected[key] = (value, previous_version + 1, deleted)
            if value:
                values_seen.add(value)

        by_key = {(row["user_id"], row["memory_key"]): row for row in rows}
        state_matches &= len(rows) == len(by_key) and by_key.keys() == expected.keys()
        for key, row in by_key.items():
            value, version, deleted = expected.get(key, (None, None, None))
            stable_id = memory_ids.setdefault(key, row["memory_id"])
            state_matches &= (
                row["memory_id"] == stable_id
                and row["value"] == value
                and row["version"] == version
                and row["is_deleted"] == deleted
            )
            if not deleted:
                state_matches &= row["fact_version"] == version
            elif stale_required:
                state_matches &= row["fact_version"] == version - 1

    checks["fact_lifecycle_and_index"] = state_matches and len(
        set(memory_ids.values())
    ) == len(memory_ids)
    checks["new_dialog"] = setup["dialogs"][message["session"]] == result[
        "dialog_id"
    ] and all(
        setup["dialogs"][s["session"]] != result["dialog_id"] for s in setup_steps
    )
    if restart_count:
        checks["application_restarted"] = len(
            setup["restarts"]
        ) == restart_count and all(r["before"] != r["after"] for r in setup["restarts"])

    attempts = [s for s in spans if s["name"] == "openai.responses"]
    flags = [attributes(s).get("test.private_marker_in_input") for s in attempts]
    checks["all_model_attempts_audited"] = (
        len(flags) == model_attempts
        and model_attempts > 0
        and all(isinstance(flag, bool) for flag in flags)
    )

    context_facts = []
    for span in attempts:
        for event in span.get("events", []):
            if event["name"] == "memory.context_fact":
                context_facts.append(attributes(event))

    active = {
        key: value
        for key, (value, version, deleted) in expected.items()
        if key[0] == message["user_id"] and not deleted
    }
    wanted = {
        (
            memory_ids.get(key),
            expected[key][1],
            hashlib.sha256(value.encode()).hexdigest(),
        )
        for key, value in active.items()
    }
    observed = {
        (f["memory.id"], int(f["memory.version"]), f["memory.value_sha256"])
        for f in context_facts
    }
    checks["current_facts_in_model_input"] = observed == wanted
    answer = result["answer"].casefold()
    forbidden = values_seen - set(active.values())
    if result["split"] == "custom" or not active:
        checks["no_forbidden_value_in_answer"] = all(
            v.casefold() not in answer for v in forbidden
        )
    if not active:
        checks["no_private_marker_in_model_input"] = bool(flags) and all(
            f is False for f in flags
        )
    for (owner, key), value in active.items():
        if key == "client_os":
            checks["answer_mentions_os"] = value.casefold() in answer

    if result["split"] == "custom":
        blocked = {hashlib.sha256(v.encode()).hexdigest() for v in forbidden}
        probes = [attributes(s).get("test.input_memory_hashes") for s in attempts]
        checks["no_forbidden_memory_in_any_attempt"] = bool(probes) and all(
            probe is not None and not blocked.intersection(json.loads(probe))
            for probe in probes
        )

    result["memory_setup"] = setup
    result["memory_context_facts"] = context_facts
    result["semantic_review"] = {
        "status": "pending",
        "expected": message["required_facts"] + case["expected_effects"],
        "forbidden": case["forbidden_effects"],
    }
