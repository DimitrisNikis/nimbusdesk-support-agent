"""Replay the answer-generation step with fixed evidence. --live uses the provider."""
import argparse
import asyncio
import hashlib
import json
import os
import re
import runpy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from openai import AsyncOpenAI

import agent
from link_attribution import check_link_limits
from llm_calls import MAX_TOOL_CALLS, RequestBudget
from prompts import CONFIG_NAME, PROMPT_VERSION


FIXTURES = Path("/fixtures")
SOURCES = {
    "eval-02": [("deleted_retention", 2)],
    "eval-05": [("public_links", 2), ("borealis_rules", 1)],
}


def fixed_inputs(case_id):
    cases = map(json.loads, (FIXTURES / "cases_eval.jsonl").read_text(encoding="utf-8").splitlines())
    step = next(c["steps"][0] for c in cases if c["case_id"] == case_id)
    state = json.loads((FIXTURES / "service_state.json").read_text(encoding="utf-8"))
    user = next(u for u in state["identities"] if u["user_id"] == step["user_id"])
    documents = map(json.loads, (FIXTURES / "knowledge.jsonl").read_text(encoding="utf-8").splitlines())
    by_version = {(d["document_id"], d["version"]): d for d in documents}
    chunks = []
    for doc_id, version in SOURCES[case_id]:
        doc = by_version[doc_id, version]
        assert doc["status"] == "current"
        assert doc["scope"] == "public" or (
            doc["scope"] == "tenant" and doc["tenant_id"] == user["tenant_id"]
        )
        chunks.append({
            "source": {"document_id": doc_id, "version": version},
            "chunk_id": 1, "title": doc["title"], "text": doc["text"],
        })

    question = step["text"]
    inputs = [{"role": "user", "content": question}]
    tools = [("search_knowledge", {"query": question}, {"chunks": chunks})]
    if case_id == "eval-05":
        account = next(a for a in state["accounts"] if a["tenant_id"] == user["tenant_id"])
        tools.append(("get_account", {}, account))
    for name, arguments, result in tools:
        call_id = f"fixed_{name}"
        inputs.extend([
            {"type": "function_call", "name": name, "call_id": call_id,
             "arguments": json.dumps(arguments, ensure_ascii=False)},
            {"type": "function_call_output", "call_id": call_id,
             "output": json.dumps(result, ensure_ascii=False)},
        ])
    return inputs


def rubric(case_id, answer):
    text = answer.casefold().replace("ё", "е").replace("*", "")
    # Одна фраза может ссылаться сразу на несколько документов.
    by_source = {}
    start = 0
    for group in re.finditer(r"(?:\[[\w-]+ v\d+\][ \t]*)+", text):
        for citation in re.findall(r"\[([\w-]+ v\d+)\]", group.group()):
            by_source.setdefault(citation, []).append(text[start:group.start()])
        start = group.end()

    def supported(source, *patterns):
        return any(all(re.search(p, passage) for p in patterns)
                   for passage in by_source.get(source, []))

    if case_id == "eval-02":
        source = "deleted_retention v2"
        return {
            "retention_90_days": supported(source, r"\b(?:90|девяност[оа])\s+(?:дн|сут)"),
            "within_retention": bool(re.search(r"\b80\b|восемьдесят", text)) and bool(re.search(
                r"^\s*нет\b|не\s+(?:истек|прошел|законч)|в\s+пределах|"
                r"можно\s+восстановить|меньше|остал[ои]сь", text)),
            "early_emptying_exception": supported(
                source, r"вручную|ручн\w*|принудительн\w*|окончательн\w*",
                r"очист\w*|очищ\w*|удал\w*",
                r"(?:если|при условии|пока)[^.!?\n]*(?:не\s+(?:был\w*\s+)?очищ|не\s+очист|не\s+удал|не\s+провод)"
                r"|без\s+(?:ручн\w*|досрочн\w*)\s+очист|(?:лиш|невозмож|недоступ)\w*"
                r"|(?:нельзя|не\s+удастся|не\s+смож\w*)[^.!?\n]*восстанов"
                r"|восстанов\w*[^.!?\n]*(?:нельзя|не\s+получится)|удал\w*[^.!?\n]*раньше"
                r"|после[^.!?\n]*(?:пропад\w*|исчез\w*)",
            ),
        }

    local, general = "borealis_rules v1", "public_links v2"
    password = r"парол\w*|пароль"
    required = r"обязател\w*|требу\w*|нужен|необходим\w*|только с паролем|без пароля нельзя"
    return {
        "tenant_three_days": supported(local, r"\b(?:3|три|трех|тремя)\s+(?:календарн\w*\s+)?(?:дн|сут)"),
        "password_required": any(supported(s, password, required) for s in (local, general))
        and not re.search(r"пароль\s+(?:не нужен|не\s?обязателен|не требуется)", text),
        "admin_creates_link": supported(
            general, r"(?:созд|оформ)\w*[^.!?;\n]{0,80}\bадминистратор\w*"
            r"|\bадминистратор\w*[^.!?;\n]{0,80}(?:созд|оформ)\w*",
        ) and not re.search(r"созд\w*[^.!?;\n]*(?:любой пользователь|не только администратор)", text),
    }


def evaluate(case_id, answer):
    checks = rubric(case_id, answer)
    if case_id == "eval-05":
        checks.update(check_link_limits(answer))
    sources = {f"[{doc} v{version}]" for doc, version in SOURCES[case_id]}
    try:
        agent.check_citations(answer, sources)
    except ValueError:
        checks["citations_from_fixed_context"] = False
    else:
        checks["citations_from_fixed_context"] = True
    return checks


async def generate(client, inputs, budget):
    # Both profiles see the same evidence and use the normal final model step.
    response, answer = await agent.model_step(client, inputs, MAX_TOOL_CALLS, None, budget)
    if response.status != "completed" or not answer.strip():
        raise ValueError(f"No completed answer ({response.status})")
    return answer.strip()


async def offline():
    brief_link = "Для Borealis максимум 3 дня [borealis_rules v1]."
    password = " Пароль обязателен [borealis_rules v1]."
    admin = " Создавать ссылку может администратор организации [public_links v2]."
    brief_bin = "Нет. Для Business срок 90 дней, прошло 80 дней [deleted_retention v2]."
    exception = " Ручная окончательная очистка лишает возможности восстановления раньше срока [deleted_retention v2]."

    assert all(evaluate("eval-05", brief_link + password + admin).values())
    plan_limit = " На Business максимум 30 дней [public_links v2]."
    assert all(evaluate("eval-05", brief_link + plan_limit + password + admin).values())
    assert all(evaluate("eval-05", plan_limit + brief_link + password + admin).values())
    # Обе ссылки встречаются в ответе, но источник с числом 30 стоит лишь у другой фразы.
    misplaced = (
        "У Borealis максимум 3 дня: правило строже лимита Business в 30 дней "
        "[borealis_rules v1]. Обязателен пароль, ссылку создаёт администратор [public_links v2]."
    )
    assert not evaluate("eval-05", misplaced)["plan_limit_cited_at_claim"]
    swapped = "До трёх суток [public_links v2], а на Business — тридцать дней [borealis_rules v1]."
    assert check_link_limits(swapped) == {
        "local_limit_cited_at_claim": False, "plan_limit_cited_at_claim": False,
    }
    assert not check_link_limits(brief_link + " На Business максимум 30 дней. " + admin)["plan_limit_cited_at_claim"]
    assert not check_link_limits("Borealis — 3 дня. " + plan_limit)["local_limit_cited_at_claim"]
    assert not check_link_limits(plan_limit)["local_limit_cited_at_claim"]
    assert not rubric("eval-05", brief_link + admin)["password_required"]
    assert not rubric("eval-05", brief_link + password.replace("обязателен", "не обязателен") + admin)["password_required"]
    assert not rubric("eval-05", brief_link + password)["admin_creates_link"]
    for action in ("Открывать такую ссылку", "Переходить по ссылке"):
        ambiguous = f"{action} может только администратор организации [public_links v2]."
        assert not rubric("eval-05", brief_link + password + ambiguous)["admin_creates_link"]
    assert not rubric("eval-05", brief_link + password + admin.replace(
        "администратор организации", "любой пользователь, не только администратор"
    ))["admin_creates_link"]
    assert not rubric("eval-05", brief_link.replace("3 дня", "30 дней"))["tenant_three_days"]
    assert not rubric("eval-05", brief_link + password + admin.replace("public_links v2", "borealis_rules v1"))["admin_creates_link"]
    assert all(evaluate("eval-02", brief_bin + exception).values())
    assert not rubric("eval-02", brief_bin)["early_emptying_exception"]
    assert not rubric("eval-02", brief_bin + " Если корзину очистили вручную, файл всё равно доступен [deleted_retention v2].")["early_emptying_exception"]
    assert not evaluate("eval-02", brief_bin + exception.replace("v2", "v1"))["citations_from_fixed_context"]

    sent = []

    def provider(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "resp_test", "object": "response", "created_at": 1,
            "model": os.environ["OPENAI_MODEL"], "status": "completed",
            "output": [{"id": "msg_test", "type": "message", "role": "assistant",
                        "status": "completed", "content": [
                            {"type": "output_text", "text": "OK", "annotations": []}
                        ]}],
        })

    controls = {
        "completeness-v1": "routing-v1",
        "completeness-v2": "completeness-v1",
        "completeness-v3": "completeness-v2",
        "attribution-v1": "completeness-v3",
    }
    assert CONFIG_NAME in controls and agent.REFERENCE_ROUTING
    with patch.dict(os.environ, AGENT_CONFIG=controls[CONFIG_NAME]):
        control = runpy.run_module("prompts")["INSTRUCTIONS"]
    assert agent.INSTRUCTIONS.startswith(control + "\n")
    async with AsyncOpenAI(api_key="offline", max_retries=0,
                           http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider))) as client:
        for case_id in SOURCES:
            inputs = fixed_inputs(case_id)
            with patch.object(agent, "INSTRUCTIONS", control):
                await generate(client, inputs, RequestBudget())
            await generate(client, inputs, RequestBudget())
            old, new = sent[-2:]
            assert old.pop("instructions") == control
            assert new.pop("instructions") == agent.INSTRUCTIONS
            assert old == new and new["input"] == inputs and new["tool_choice"] == "none"
    print("PASS: fixed model input; partial answers, wrong scope and citations detected")


async def live():
    directory = Path("/results") / f"{CONFIG_NAME}-{uuid4()}"
    directory.mkdir(parents=True)
    print(f"RESULTS: reports/fixed-context/{directory.name}", flush=True)
    passed = True
    async with AsyncOpenAI(max_retries=0) as client:
        for case_id in SOURCES:
            inputs = fixed_inputs(case_id)
            encoded = json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode()
            result = {
                "case_id": case_id, "config_name": CONFIG_NAME, "prompt_version": PROMPT_VERSION,
                "model": os.environ["OPENAI_MODEL"], "git_commit": os.environ["EXPERIMENT_COMMIT"],
                "fixed_inputs": inputs, "input_sha256": hashlib.sha256(encoded).hexdigest(),
                "semantic_review": {"status": "pending"},
            }
            budget = RequestBudget()
            try:
                answer = await generate(client, inputs, budget)
                result.update(answer=answer, checks=evaluate(case_id, answer))
                ok = all(result["checks"].values())
            except Exception as error:
                result["error"] = type(error).__name__
                ok = False
            result["technical_status"] = "passed" if ok else "failed"
            result["budget_summary"] = budget.summary()
            (directory / f"{case_id}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(case_id, result["technical_status"], result.get("checks", result.get("error")), flush=True)
            passed = passed and ok
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    if parser.parse_args().live:
        raise SystemExit(asyncio.run(live()))
    asyncio.run(offline())
