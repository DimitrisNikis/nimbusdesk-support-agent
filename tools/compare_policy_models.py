"""Compare final answers on the retrieved evidence from one recorded policy-v2 turn."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from agent import check_citations, model_step
from check_org_policy import cites_link_creator
from llm_calls import (
    MAX_TOOL_CALLS,
    MODEL_PROFILES,
    STANDARD_PRICES,
    RequestBudget,
    configured_model,
)
from openai import AsyncOpenAI
from prompts import CONFIG_NAME, PROMPT_VERSION

SOURCE = Path("/evidence/eval-05-9ee5c252-59bc-4df9-86ae-eaa4f2ec2204.result.json")


def attrs(item):
    return {
        a["key"]: next(iter(a["value"].values())) for a in item.get("attributes", [])
    }


def fixed_context():
    record = json.loads(SOURCE.read_text(encoding="utf-8"))
    if CONFIG_NAME != "policy-v2" or (CONFIG_NAME, PROMPT_VERSION) != (
        record["config_name"],
        record["prompt_version"],
    ):
        raise ValueError("The prompt differs from the policy-v2 reference")
    trace = SOURCE.with_name(SOURCE.name.replace(".result.", ".trace."))
    spans = [
        span
        for line in trace.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for resource in json.loads(line)["result"]["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
        if span["traceId"] == record["trace_id"]
    ]
    (root,) = (s for s in spans if s["name"] == "POST /chat")
    assert attrs(root)["nimbus.request_id"] == record["request_id"]
    (search,) = (s for s in spans if s["name"] == "search_knowledge")
    final = max(
        (s for s in spans if s["name"] == "openai.responses"),
        key=lambda s: int(s["startTimeUnixNano"]),
    )
    assert attrs(final)["openai.prompt_version"] == PROMPT_VERSION
    hashes = {
        (a["rag.document_id"], int(a["rag.version"]), int(a["rag.chunk_id"])): a[
            "rag.text_sha256"
        ]
        for e in final["events"]
        if e["name"] == "rag.context_chunk"
        for a in [attrs(e)]
    }
    lines = Path("/fixtures/knowledge.jsonl").read_text(encoding="utf-8").splitlines()
    docs = {(d["document_id"], d["version"]): d for d in map(json.loads, lines)}
    ranked = [attrs(e) for e in search["events"] if e["name"] == "rag.chunk"]
    chunks = []
    for a in sorted(ranked, key=lambda a: int(a["rag.rank"])):
        doc_id, version, chunk_id = (
            a["rag.document_id"],
            int(a["rag.version"]),
            int(a["rag.chunk_id"]),
        )
        doc = docs[doc_id, version]
        if (
            hashlib.sha256(doc["text"].encode()).hexdigest()
            != hashes[doc_id, version, chunk_id]
        ):
            raise ValueError(f"Corpus differs from the observed chunk of {doc_id}")
        chunks.append(
            {
                "source": {"document_id": doc_id, "version": version},
                "chunk_id": chunk_id,
                "title": doc["title"],
                "text": doc["text"],
                "score": float(a["rag.score"]),
            }
        )
    assert len(chunks) == len(hashes) == int(attrs(search)["rag.result_count"]) == 3
    state = json.loads(Path("/fixtures/service_state.json").read_text(encoding="utf-8"))
    account = next(
        a
        for a in state["accounts"]
        if a["tenant_id"] == attrs(search)["rag.policy_tenant"]
    )
    assert account["plan"] == attrs(search)["rag.policy_plan"]
    question = record["question"]
    query = f"{question} Локальные правила организации {account['name']}. Общие правила тарифа {account['plan']}."
    inputs = [{"role": "user", "content": question}]
    for name, args, data in [
        ("get_account", {}, account),
        ("search_knowledge", {"query": query}, {"chunks": chunks}),
    ]:
        call_id = f"fixed_{name}"
        inputs.extend(
            [
                {
                    "type": "function_call",
                    "name": name,
                    "call_id": call_id,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(data, ensure_ascii=False),
                },
            ]
        )
    sources = {f"[{doc_id} v{version}]" for doc_id, version, _ in hashes}
    return record["request_id"], inputs, sources


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--profiles", nargs=2, choices=MODEL_PROFILES, default=("mini", "full")
    )
    args = parser.parse_args()
    if len(set(args.profiles)) != 2:
        parser.error("Choose two distinct model profiles")
    request_id, inputs, sources = fixed_context()
    digest = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    models = {p: MODEL_PROFILES[p] for p in args.profiles}
    print(
        f"{CONFIG_NAME} {PROMPT_VERSION} | input_sha256={digest} | 3 repeats x {models}",
        flush=True,
    )
    if not args.live:
        return
    directory = Path("/results") / f"eval-05-{uuid4()}"
    directory.mkdir(parents=True)
    print(f"RESULTS: reports/model-comparison/{directory.name}", flush=True)
    (directory / "context.json").write_text(
        json.dumps(
            {
                "source_request_id": request_id,
                "fixed_inputs": inputs,
                "input_sha256": digest,
                "config_name": CONFIG_NAME,
                "prompt_version": PROMPT_VERSION,
                "model_profiles": models,
                "standard_usd_per_million_input_cached_output": {
                    model: STANDARD_PRICES[model] for model in models.values()
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    attempts = []
    async with AsyncOpenAI(max_retries=0) as client:
        for repeat in range(1, 4):
            for profile in args.profiles if repeat % 2 else reversed(args.profiles):
                os.environ["OPENAI_MODEL_PROFILE"] = profile
                model = configured_model()
                budget = RequestBudget()
                started = perf_counter()
                result = {
                    "repeat": repeat,
                    "model_profile": profile,
                    "model": model,
                    "input_sha256": digest,
                    "config_name": CONFIG_NAME,
                    "prompt_version": PROMPT_VERSION,
                    "semantic_review": {"status": "pending"},
                }
                try:
                    response, answer = await model_step(
                        client, inputs, MAX_TOOL_CALLS, None, budget
                    )
                    result.update(
                        response_id=response.id,
                        returned_model=response.model,
                        response_status=response.status,
                        answer=answer,
                    )
                    if response.status != "completed" or not answer.strip():
                        raise ValueError("No complete answer")
                    check_citations(answer, sources)
                    result["creator_and_action_supported"] = cites_link_creator(answer)
                except Exception as error:
                    result["error"] = (
                        str(error)
                        if isinstance(error, (RuntimeError, ValueError))
                        else type(error).__name__
                    )
                result["duration_ms"] = round((perf_counter() - started) * 1000)
                result["budget_summary"] = budget.summary()
                attempts.append(result)
                (directory / f"r{repeat}-{model}.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(
                    repeat, model, result.get("error") or result["answer"], flush=True
                )
                if result.get("error") in {
                    "openai_http_401",
                    "openai_http_403",
                    "openai_http_404",
                    "openai_insufficient_quota",
                }:
                    raise SystemExit(result["error"])
    for model in models.values():
        rows = [r for r in attempts if r["model"] == model]
        role_hits = sum(r.get("creator_and_action_supported", False) for r in rows)
        errors = sum("error" in r for r in rows)
        print(
            f"{model}: creation role cited in {role_hits}/{len(rows)}; errors={errors}"
        )


if __name__ == "__main__":
    asyncio.run(main())
