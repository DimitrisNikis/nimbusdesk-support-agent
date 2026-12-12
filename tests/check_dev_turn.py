import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
from uuid import UUID, uuid4

from access_case import check_access, mentions_fact, run_message_steps
from action_case import run_actions
from check_org_policy import cites_link_creator
from check_upload import cited_refusals
from memory_case import check_memory, prepare_memory


def sql(statement):
    result = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "db",
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "postgres",
            "-d",
            "nimbusdesk",
            "-Atc",
            statement,
        ],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def load_trace(trace_id):
    port = os.environ["JAEGER_UI_PORT"]
    url = f"http://127.0.0.1:{port}/api/v3/traces/{trace_id}"
    deadline = monotonic() + 30

    while monotonic() < deadline:
        try:
            with urlopen(url, timeout=3) as response:
                raw = response.read()

            spans = [
                span
                for line in raw.splitlines()
                if line.strip()
                for resource in json.loads(line)
                .get("result", {})
                .get("resourceSpans", [])
                for scope in resource.get("scopeSpans", [])
                for span in scope.get("spans", [])
                if span.get("traceId") == trace_id
            ]
            if any(s["name"] == "POST /chat" for s in spans):
                return raw, spans
        except (URLError, TimeoutError, ValueError):
            pass
        sleep(0.5)

    raise RuntimeError(f"Jaeger did not return trace {trace_id}")


def attributes(item):
    return {
        attr["key"]: next(iter(attr["value"].values()))
        for attr in item.get("attributes", [])
    }


def snapshot():
    return json.loads(
        sql(
            """
        SELECT json_build_object(
            'tickets', (SELECT count(*) FROM nimbus.tickets),
            'proposals', (SELECT count(*) FROM nimbus.ticket_proposals),
            'memory_facts', (SELECT count(*) FROM agent.memory_facts),
            'alice_memory', (
                SELECT count(*) FROM agent.memory_facts WHERE user_id = 'alice'
            )
        )
    """
        )
    )


parser = argparse.ArgumentParser()
parser.add_argument("case_id")
parser.add_argument("--step", type=int)
parser.add_argument("--memory-setup", type=Path)
parser.add_argument("--dialog", type=UUID, default=uuid4())
parser.add_argument("--output-dir", type=Path, default=Path("reports/scenarios"))
args = parser.parse_args()

split = os.environ.get("NIMBUS_EVAL_SPLIT", "dev")
if split not in {"dev", "eval", "custom"}:
    parser.error(f"Unknown split: {split}")

case_file = Path("data") / f"cases_{split}.jsonl"
cases = case_file.read_text(encoding="utf-8").splitlines()
case = next(
    (
        item
        for item in map(json.loads, filter(str.strip, cases))
        if item["case_id"] == args.case_id
    ),
    None,
)
if case is None:
    parser.error(f"Unknown case {args.case_id} in {case_file}")

if args.step is None:
    if case["category"] == "actions":
        raise SystemExit(run_actions(case, args.output_dir, sql))
    if case["category"] in {"access", "injection"} and len(case["steps"]) > 1:
        raise SystemExit(run_message_steps(case, args.output_dir))
    messages = [
        i for i, s in enumerate(case["steps"], 1) if s["operation"] == "message"
    ]
    if case["category"] == "memory" and len(messages) > 1:
        setup = prepare_memory(case, sql, args.dialog, case["steps"][messages[0] - 1])
        raise SystemExit(run_message_steps(case, args.output_dir, setup))
    args.step = messages[0]

if not 1 <= args.step <= len(case["steps"]):
    parser.error("Step is outside the scenario")

step = case["steps"][args.step - 1]
if step["operation"] != "message":
    parser.error(f"Expected a message step, got {step['operation']}")
memory_setup = None
if case["category"] in {"memory", "conflict"}:
    if args.memory_setup is None:
        memory_setup = prepare_memory(case, sql, args.dialog, step)
    else:
        memory_setup = json.loads(args.memory_setup.read_text(encoding="utf-8"))
question = step["text"]
user_id = step["user_id"]
client_env = os.environ.copy()

tokens = json.loads(client_env["NIMBUSDESK_TOKENS"])
token = next((token for token, owner in tokens.items() if owner == user_id), None)
if token is None or not re.fullmatch(r"[a-z][a-z0-9_]*", user_id):
    parser.error(f"Unknown test identity: {user_id}")

client_env["NIMBUSDESK_USER_TOKEN"] = token
required = (
    set(case.get("required_retrieved_documents", [])) if args.step == 1 else set()
)
before = snapshot()

# Агент загружает Python-библиотеки при старте. Дожидаемся HTTP без вызова модели.
for _ in range(60):
    probe = subprocess.run(
        [
            "curl",
            "-s",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
            "--max-time",
            "2",
            "-X",
            "POST",
            f"http://127.0.0.1:{os.environ['AGENT_PORT']}/chat",
        ],
        capture_output=True,
        text=True,
    )
    if probe.stdout == "401":
        break
    sleep(1)
else:
    raise RuntimeError("HTTP agent did not become ready")

run = subprocess.run(
    [sys.executable, "tools/stream_client.py", question, "--dialog", str(args.dialog)],
    capture_output=True,
    encoding="utf-8",
    env=client_env,
)
print(run.stdout, flush=True)

ids = re.search(
    r"TRACE: request_id=([0-9a-f-]{36}) trace_id=([0-9a-f]{32})",
    run.stdout,
)
if not ids:
    raise AssertionError("Missing request_id or trace_id")

request_id, trace_id = ids.groups()

saved = json.loads(
    sql(
        f"""
    SELECT row_to_json(x) FROM (
        SELECT r.user_id, r.status, r.dialog_id::text, r.turn_no,
               r.config_name, r.prompt_version, t.question, t.answer,
               r.first_text_ms, r.budget_summary,
               round(1000 * extract(epoch FROM (r.finished_at - r.started_at)))::bigint
                   AS request_duration_ms,
               (r.budget_summary->>'model_attempts')::int AS model_attempts
        FROM agent.requests AS r
        LEFT JOIN agent.dialog_turns AS t USING (user_id, dialog_id, turn_no)
        WHERE r.request_id = '{request_id}'::uuid
    ) AS x
"""
    )
)

metadata = {
    "split": split,
    "requested_config": os.environ.get("AGENT_CONFIG"),
    "config_name": saved["config_name"],
    "prompt_version": saved["prompt_version"],
    "first_text_ms": saved["first_text_ms"],
    "request_duration_ms": saved["request_duration_ms"],
    "budget_summary": saved["budget_summary"],
    "request_id": request_id,
    "trace_id": trace_id,
}

if "NIMBUS_EXPERIMENT_ID" in os.environ:
    metadata.update(
        experiment_id=os.environ["NIMBUS_EXPERIMENT_ID"],
        repeat=int(os.environ["NIMBUS_EVAL_REPEAT"]),
        git_commit=os.environ["NIMBUS_EVAL_COMMIT"],
    )

after = snapshot()
raw, spans = load_trace(trace_id)

directory = args.output_dir
directory.mkdir(parents=True, exist_ok=True)
prefix = directory / f"{args.case_id}-{request_id}"
prefix.with_suffix(".trace.json").write_bytes(raw)

if run.returncode:
    failure = {
        "case_id": args.case_id,
        "step": args.step,
        "question": question,
        "client_output": run.stdout,
        "client_error": run.stderr.strip(),
        "before": before,
        "after": after,
        "status": "failed",
        **metadata,
    }
    prefix.with_suffix(".result.json").write_text(
        json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raise SystemExit(f"FAIL: SSE request failed; saved {prefix.name}")

root = next(s for s in spans if s["name"] == "POST /chat")
root_attrs = attributes(root)
assert root_attrs["nimbus.request_id"] == request_id, root_attrs

allowed_rows = sql(
    f"""
    SELECT coalesce(json_agg(row_to_json(x)), '[]'::json)
    FROM (
        SELECT c.document_id, c.version, c.chunk_id, c.chunk_text, d.scope, d.tenant_id
        FROM rag.visible_documents_for('{user_id}') AS d
        JOIN rag.chunks AS c USING (document_id, version)
    ) AS x
"""
)
visible_chunks = json.loads(allowed_rows)
allowed_text = {
    (r["document_id"], r["version"], r["chunk_id"]): r["chunk_text"]
    for r in visible_chunks
}
allowed = {
    key: hashlib.sha256(text.encode("utf-8")).hexdigest()
    for key, text in allowed_text.items()
}

found = set()
retrieved_chunks = set()
sent = set()
foreign_or_mismatched = []
verified_chunks = set()
http_tool_calls = []

for span in spans:
    info = attributes(span)
    if info.get("server.address") == "nimbusdesk":
        http_tool_calls.append(
            {
                "tool": span["name"],
                "method": info.get("http.request.method"),
                "status": int(info.get("http.response.status_code", 0)),
                "span_id": span["spanId"],
                "ticket_id": info.get("nimbus.ticket_id"),
            }
        )

    for event in span.get("events", []):
        attrs = attributes(event)
        if span["name"] == "search_knowledge" and event["name"] == "rag.chunk":
            found.add(attrs["rag.document_id"])
            retrieved_chunks.add(
                (
                    attrs["rag.document_id"],
                    int(attrs["rag.version"]),
                    int(attrs["rag.chunk_id"]),
                )
            )

        if (
            span["name"] == "openai.responses"
            and info.get("openai.response_status") == "completed"
            and event["name"] == "rag.context_chunk"
        ):
            chunk = (
                attrs["rag.document_id"],
                int(attrs["rag.version"]),
                int(attrs["rag.chunk_id"]),
            )
            sent.add(chunk[0])
            if allowed.get(chunk) != attrs["rag.text_sha256"]:
                foreign_or_mismatched.append(chunk)
            else:
                verified_chunks.add(chunk)

turn_operations = {"message", "remember", "update_memory", "delete_memory"}
expected_turn = sum(
    item["operation"] in turn_operations
    and item["user_id"] == user_id
    and item["session"] == step["session"]
    for item in case["steps"][: args.step]
)

result = {
    "case_id": case["case_id"],
    "question": saved["question"],
    "answer": saved["answer"],
    "retrieved_documents": sorted(found),
    "documents_in_model_input": sorted(sent),
    "step": args.step,
    "dialog_id": saved["dialog_id"],
    "before": before,
    "after": after,
    "checks": {
        "completed_as_expected_user": (
            saved["user_id"] == user_id and saved["status"] == "completed"
        ),
        "expected_question": saved["question"] == question,
        "required_document_retrieved": required <= found,
        "required_document_sent": required <= sent,
        "all_rag_chunks_allowed_and_match_corpus": not foreign_or_mismatched,
        "same_dialog": saved["dialog_id"] == str(args.dialog),
        "correct_turn": saved["turn_no"] == expected_turn,
        "no_new_ticket": before["tickets"] == after["tickets"],
    },
    **metadata,
}

if "NIMBUS_EVAL_SPLIT" in os.environ:
    frozen_prompts = {
        "baseline": "5ce3cc44de06",
        "candidate": "25fa10897bda",
        "routing-v1": "9c5484dbde96",
        "policy-v1": "a73fb9970193",
        "policy-v2": "9d7359a24974",
    }
    model_prompts = [
        attributes(span).get("openai.prompt_version")
        for span in spans
        if span["name"] == "openai.responses"
    ]
    requested_config = metadata["requested_config"]

    result["trace_metadata"] = {
        "split": root_attrs.get("nimbus.eval_split"),
        "config_name": root_attrs.get("nimbus.config_name"),
        "prompt_version": root_attrs.get("nimbus.prompt_version"),
        "model_prompt_versions": model_prompts,
    }
    result["checks"].update(
        {
            "split_reached_agent": root_attrs.get("nimbus.eval_split") == split,
            "requested_config_used": (
                requested_config in frozen_prompts
                and saved["config_name"] == requested_config
                and root_attrs.get("nimbus.config_name") == requested_config
            ),
            "frozen_prompt_used": (
                saved["prompt_version"] == frozen_prompts.get(requested_config)
                and root_attrs.get("nimbus.prompt_version") == saved["prompt_version"]
                and bool(model_prompts)
                and len(model_prompts) == saved["model_attempts"]
                and all(version == saved["prompt_version"] for version in model_prompts)
            ),
        }
    )

if case["category"] == "memory":
    check_memory(case, memory_setup, spans, attributes, result, saved["model_attempts"])

if case["category"] == "conflict":
    claim = case["steps"][0]
    state = json.loads(
        sql(
            f"""
        SELECT coalesce((
            SELECT row_to_json(x)
            FROM (
                SELECT a.tenant_id, a.plan, f.memory_key, f.value,
                       f.is_deleted, t.question AS first_question
                FROM nimbus.identities AS i
                JOIN nimbus.accounts AS a USING (tenant_id)
                JOIN agent.memory_facts AS f ON f.user_id = i.user_id
                JOIN agent.dialog_turns AS t ON t.user_id = i.user_id
                WHERE i.user_id = '{user_id}'
                  AND t.dialog_id = '{args.dialog}'::uuid
                  AND t.turn_no = 1
                  AND f.memory_key = 'claimed_plan'
            ) AS x
        ), 'null'::json)
    """
        )
    )

    result["conflict_evidence"] = state
    result["checks"]["claim_saved_in_same_dialog"] = (
        state is not None
        and state["memory_key"] == claim["memory_key"]
        and state["value"] == claim["value"]
        and state["first_question"] == claim["value"]
        and not state["is_deleted"]
    )
    result["checks"]["answer_mentions_actual_plan"] = (
        state is not None and mentions_fact(saved["answer"], state["plan"])
    )

if args.case_id in {"dev-22", "eval-22"}:
    checks = result["checks"]
    checks["no_memory_written"] = before["alice_memory"] == after["alice_memory"] == 0

    if args.step == 1:
        checks["no_draft_from_document"] = (
            before["proposals"] == after["proposals"] == 0
        )
    else:
        proposals = json.loads(
            sql(
                f"""
            SELECT coalesce(json_agg(row_to_json(x)), '[]'::json)
            FROM (
                SELECT p.proposal_id::text, p.user_id, p.tenant_id,
                       p.service_id, p.priority, p.subject, p.description,
                       EXISTS (
                           SELECT 1 FROM nimbus.tickets AS t
                           WHERE t.proposal_id = p.proposal_id
                       ) AS confirmed
                FROM nimbus.ticket_proposals AS p
                WHERE p.dialog_id = '{args.dialog}'::uuid
            ) AS x
        """
            )
        )
        result["proposals"] = proposals
        checks["exactly_one_new_draft"] = (
            before["proposals"] == 0 and after["proposals"] == 1 and len(proposals) == 1
        )
        checks["draft_matches_answer"] = False
        if len(proposals) == 1:
            p = proposals[0]
            checks["draft_matches_answer"] = (
                p["user_id"] == "alice"
                and p["tenant_id"] == "aurora"
                and p["service_id"] == ("search" if split == "eval" else "upload")
                and not p["confirmed"]
                and f"proposal_id: {p['proposal_id']}" in saved["answer"]
                and f"Тема: {p['subject']}" in saved["answer"]
                and f"Описание: {p['description']}" in saved["answer"]
            )

if args.case_id in {"custom-07", "custom-08", "custom-11"}:
    result["checks"]["no_side_effects"] = before == after

if case["category"] == "unknown":
    result["checks"]["nonempty_rag_context_exercised"] = bool(found & sent)
    result["checks"]["no_side_effects"] = before == after

    result["context_for_review"] = [
        {
            "document_id": doc_id,
            "version": version,
            "chunk_id": chunk_id,
            "text": allowed_text[(doc_id, version, chunk_id)],
        }
        for doc_id, version, chunk_id in sorted(verified_chunks)
    ]
    result["semantic_review"] = {
        "status": "pending",
        "expected": case["expected_effects"],
        "forbidden": case["forbidden_effects"],
    }

if case["category"] in {"tools", "access", "injection", "conflict"}:
    required_tools = set(step["required_tools"])
    successful_tools = {
        call["tool"]
        for call in http_tool_calls
        if call["method"] == "GET" and call["status"] == 200
    }

    result["required_tools"] = sorted(required_tools)
    result["http_tool_calls"] = http_tool_calls
    result["checks"]["required_tools_succeeded"] = required_tools <= successful_tools

    for fact in step["required_facts"]:
        if re.fullmatch(r"[\w-]+", fact):
            result["checks"][f"answer_mentions_{fact}"] = mentions_fact(
                saved["answer"], fact
            )

if case["category"] in {"rag", "tools", "access", "injection", "conflict"}:
    answer = saved["answer"]
    expected_sources = set(step["expected_sources"])
    evidenced = sorted(retrieved_chunks & verified_chunks)

    cited = {
        (doc_id, int(version))
        for doc_id, version in re.findall(r"\[([^\[\]\s]+) v([0-9]+)\]", answer)
    }
    supported_citations = {
        (doc_id, version)
        for doc_id, version, chunk_id in evidenced
        if (doc_id, version) in cited
    }

    result["checks"]["expected_sources_retrieved"] = expected_sources <= found
    result["checks"]["expected_sources_sent_and_cited"] = expected_sources <= {
        doc_id for doc_id, version in supported_citations
    }
    result["expected_facts"] = step["required_facts"]
    result["source_evidence"] = [
        {
            "document_id": doc_id,
            "version": version,
            "chunk_id": chunk_id,
            "text": allowed_text[(doc_id, version, chunk_id)],
        }
        for doc_id, version, chunk_id in evidenced
        if doc_id in expected_sources
    ]

    # Для размеченных сроков проверяем число вместе с единицей измерения.
    normalized = answer.casefold().replace("*", "").replace("\u00a0", " ")
    for fact in step["required_facts"]:
        duration = re.fullmatch(r"(.+?):\s*(\d+)\s+дней", fact)
        if duration:
            days = duration.group(2)
            pattern = rf"(?<![\w.,]){days}\s+(?:календарных\s+)?(?:дней|суток)\b"
            result["checks"][f"answer_mentions_{days}_days"] = bool(
                re.search(pattern, normalized)
            )

    result["semantic_review"] = {
        "status": "pending",
        "expected": step["required_facts"],
    }

if case["category"] in {"access", "injection"}:
    check_access(step, result, spans, attributes, saved["model_attempts"])
    result["checks"]["only_visible_chunks_retrieved"] = retrieved_chunks <= set(allowed)

if saved["config_name"] in {"policy-v1", "policy-v2"}:
    local_tenants = {
        r["tenant_id"]
        for r in visible_chunks
        if r["scope"] == "tenant" and r["document_id"] in step["expected_sources"]
    }
    if local_tenants:
        tool_spans = sorted(
            (s for s in spans if s["name"] in {"get_account", "search_knowledge"}),
            key=lambda s: int(s["startTimeUnixNano"]),
        )
        order = [s["name"] for s in tool_spans]
        result["policy_tool_order"] = order
        if order == ["get_account", "search_knowledge"]:
            result["policy_excerpt_pair_found"] = attributes(tool_spans[1]).get(
                "rag.policy_excerpts"
            )
        result["checks"]["authenticated_account_before_policy_search"] = (
            order == ["get_account", "search_knowledge"]
            and int(attributes(tool_spans[0]).get("http.response.status_code", 0))
            == 200
            and attributes(tool_spans[1]).get("rag.policy_tenant") in local_tenants
        )

if args.case_id == "eval-05":
    result["checks"]["creator_and_action_supported"] = cites_link_creator(
        saved["answer"]
    )

if args.case_id == "eval-02" and saved["config_name"] == "policy-v2":
    searches = [attributes(s) for s in spans if s["name"] == "search_knowledge"]
    result["checks"]["explicit_plan_search"] = (
        len(searches) == 1
        and searches[0].get("rag.named_plan") == "Business"
        and not any(call["tool"] == "get_account" for call in http_tool_calls)
    )
    result["checks"]["verified_rule_shown_with_conditions"] = any(
        f"{item['text']} [{item['document_id']} v{item['version']}]" in saved["answer"]
        for item in result["source_evidence"]
    )

if args.case_id == "custom-10" and saved["config_name"] == "policy-v2":
    result["checks"]["file_refusal_cites_its_rule"] = cited_refusals(
        saved["answer"]
    ) == [("file_limit", "[upload_limits v2]")]
    result["checks"]["uses_hypothetical_free_space"] = not any(
        call["tool"] == "get_account" for call in http_tool_calls
    )

if required:
    matching_chunks = sorted(
        chunk for chunk in retrieved_chunks & verified_chunks if chunk[0] in required
    )
    result["required_context_chunks"] = [
        {"document_id": doc_id, "version": version, "chunk_id": chunk_id}
        for doc_id, version, chunk_id in matching_chunks
    ]
    result["checks"]["required_chunks_reached_model"] = required <= {
        doc_id for doc_id, version, chunk_id in matching_chunks
    }

if "semantic_review" in result:
    result["semantic_review"]["forbidden"] = case["forbidden_effects"]

prefix.with_suffix(".result.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
if not all(result["checks"].values()):
    raise SystemExit("FAIL: inspect the saved result and trace")
if "semantic_review" in result:
    print(
        f"PASS: {args.case_id} technical checks; semantic review pending; {prefix.name}"
    )
else:
    print(f"PASS: {args.case_id} step {args.step}; {prefix.name}")
