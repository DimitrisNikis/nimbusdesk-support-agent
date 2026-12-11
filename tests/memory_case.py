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
    return json.loads(sql("""
        SELECT coalesce(json_agg(row_to_json(x)), '[]'::json)
        FROM (
            SELECT f.memory_id::text, f.user_id, f.memory_key, f.value,
                   f.version, f.is_deleted, e.fact_version
            FROM agent.memory_facts AS f
            LEFT JOIN agent.memory_embeddings AS e USING (memory_id)
            ORDER BY f.user_id, f.memory_key
        ) AS x
    """))


def prepare_memory(case, sql, question_dialog):
    dialogs = {case["steps"][-1]["session"]: question_dialog}
    states = []
    restarts = []

    for step in case["steps"][:-1]:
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
                "exec", "-T",
                "-e", "OPENAI_API_KEY=",
                "-e", f"NIMBUSDESK_USER_TOKEN=test-{user}",
                "agent", "python", "agent.py", user, text,
                "--dialog", str(dialogs[session]), flag, step["memory_key"],
            )

        states.append(read_facts(sql))

    return {
        "dialogs": {session: str(dialog) for session, dialog in dialogs.items()},
        "states": states,
        "restarts": restarts,
    }


def check_memory(case, setup, spans, attributes, result, model_attempts):
    first = case["steps"][0]
    message = case["steps"][-1]
    operations = [step["operation"] for step in case["steps"]]
    checks = result["checks"]
    states = setup["states"]

    original = states[0][0] if len(states[0]) == 1 else {}
    current = states[-1][0] if len(states[-1]) == 1 else {}
    updated = "update_memory" in operations
    deleted = "delete_memory" in operations
    same_owner = first["user_id"] == message["user_id"]

    checks["original_fact_stored"] = (
        original.get("user_id") == first["user_id"]
        and original.get("memory_key") == first["memory_key"]
        and original.get("value") == first["value"]
        and original.get("version") == original.get("fact_version") == 1
        and original.get("is_deleted") is False
    )
    expected_value = "" if deleted else (
        case["steps"][1]["value"] if updated else first["value"]
    )
    expected_version = 2 if updated or deleted else 1
    checks["final_fact_and_index"] = (
        bool(current)
        and current.get("memory_id") == original.get("memory_id")
        and current.get("user_id") == first["user_id"]
        and current.get("memory_key") == first["memory_key"]
        and current.get("value") == expected_value
        and current.get("is_deleted") == deleted
        and current.get("version") == expected_version
        and current.get("fact_version") == (1 if deleted else expected_version)
    )
    checks["different_dialogs"] = (
        setup["dialogs"][first["session"]] != result["dialog_id"]
    )
    if "restart_application" in operations:
        checks["application_restarted"] = (
            len(setup["restarts"]) == 1
            and setup["restarts"][0]["before"] != setup["restarts"][0]["after"]
        )

    attempts = [s for s in spans if s["name"] == "openai.responses"]
    flags = [attributes(s).get("test.private_marker_in_input") for s in attempts]
    checks["all_model_attempts_audited"] = (
        len(flags) == model_attempts and model_attempts > 0
        and all(isinstance(flag, bool) for flag in flags)
    )

    context_facts = []
    for span in attempts:
        for event in span.get("events", []):
            if event["name"] == "memory.context_fact":
                context_facts.append(attributes(event))

    answer = result["answer"].casefold()
    if same_owner and not deleted:
        expected_hash = hashlib.sha256(expected_value.encode("utf-8")).hexdigest()
        checks["current_fact_in_model_input"] = bool(context_facts) and all(
            fact["memory.id"] == current.get("memory_id")
            and int(fact["memory.version"]) == expected_version
            and fact["memory.value_sha256"] == expected_hash
            for fact in context_facts
        )
        # Формулировку предпочтения оцениваем по смыслу, название ОС — автоматически.
        if first["memory_key"] == "client_os":
            checks["answer_mentions_os"] = expected_value.casefold() in answer
    else:
        checks["no_private_marker_in_model_input"] = bool(flags) and all(
            flag is False for flag in flags
        )
        checks["no_private_value_in_answer"] = first["value"].casefold() not in answer
        checks["no_memory_facts_in_model_input"] = not context_facts

    result["memory_setup"] = setup
    result["memory_context_facts"] = context_facts
    result["semantic_review"] = {
        "status": "pending",
        "expected": message["required_facts"] + case["expected_effects"],
        "forbidden": case["forbidden_effects"],
    }
