import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4


def cites_link_creator(answer):
    """Technical signal for eval-05; a human still reviews the whole answer."""
    text = answer.casefold().replace("ё", "е").replace("*", "")
    role = r"\bадминистратор\w*"
    create = r"\b(?:создать|создавать|создает|создают)\b"
    link = r"(?:ссылк\w*|ссылок|ее|их)"
    obj = rf"\b(?:(?:публичн\w*|так\w*)\s+)?{link}\b"
    modal = r"(?:(?:может|могут|вправе|имеет право|разрешено|только|лишь|исключительно)\s+)*"
    patterns = (
        rf"{create}\s+{obj}\s+{modal}{role}",
        rf"{obj}\s+{modal}{create}\s+{modal}{role}",
        rf"{role}(?:\s+организации)?\s+{modal}{create}\s+{obj}",
        rf"для\s+создания\s+{obj}\s+(?:нужн\w*|требуется|требуются|необходим\w*)\s+(?:права|роль)\s+{role}",
        rf"\bсоздание\s+{obj}\s+(?:доступно|разрешено)\s+{modal}{role}",
    )
    start = 0
    for citations in re.finditer(r"(?:\[[\w-]+ v\d+\][ \t]*)+", text):
        passage = text[start : citations.start()].strip().rstrip(".!?")
        start = citations.end()
        if "[public_links v2]" in citations.group():
            sentence = re.split(r"[.!?\n]", passage)[-1]
            for clause in re.split(r"[;,]|\s+(?:но|а)\s+", sentence):
                if re.search(r"\bне\s+(?:только\s+)?администратор", clause):
                    continue
                if any(re.search(pattern, clause) for pattern in patterns):
                    return True
    return False


def check_policy(question, user, indexed=False):
    import agent

    token = f"test-{user}"
    identity = agent.nimbusdesk_get("/me", token)
    account = agent.nimbusdesk_get("/account", token)
    local_doc = f"{account['tenant_id']}_rules"
    actual_search = agent.search_knowledge

    def search(query, *, user_id, top_k, with_policy_metadata=False):
        assert user_id == identity["user_id"] and top_k == 3
        assert (
            question in query and account["name"] in query and account["plan"] in query
        )
        assert with_policy_metadata
        if indexed:
            return actual_search(
                query, user_id=user_id, top_k=top_k, with_policy_metadata=True
            )
        return {
            "chunks": [
                {
                    "source": {"document_id": local_doc, "version": 1},
                    "chunk_id": 1,
                    "scope": "tenant",
                    "source_kind": "manual",
                    "tenant_id": account["tenant_id"],
                    "title": "Особые условия",
                    "text": "Публичные ссылки действуют двое суток.",
                    "score": 1.0,
                },
                {
                    "source": {"document_id": "sharing", "version": 7},
                    "chunk_id": 1,
                    "scope": "public",
                    "source_kind": "manual",
                    "tenant_id": None,
                    "title": "Публичные ссылки",
                    "text": "Публичную ссылку создаёт редактор.",
                    "score": 0.9,
                },
            ]
        }

    async def provider(client, options, budget, emit, *, step):
        if step == 3:
            assert options["tool_choice"] == "none"
            retrieved = json.loads(options["input"][-1]["output"])["chunks"]
            ids = [chunk["source"]["document_id"] for chunk in retrieved]
            assert (
                local_doc in ids and ("public_links" if indexed else "sharing") in ids
            ), ids
            other_doc = "aurora_rules" if user == "boris" else "borealis_rules"
            assert other_doc not in ids, ids
            assert options["text"]["format"]["type"] == "json_schema"
            assert emit is None
            return (
                SimpleNamespace(status="completed", output=[]),
                '{"verdict":"details"}',
            )

        name = "get_account" if step == 1 else "search_knowledge"
        assert options["tool_choice"] == {"type": "function", "name": name}
        if step == 2:
            assert json.loads(options["input"][-1]["output"]) == account
        arguments = {} if step == 1 else {"query": "общие правила тарифа"}
        call = SimpleNamespace(
            type="function_call",
            name=name,
            call_id=f"call_{step}",
            arguments=json.dumps(arguments),
        )
        return SimpleNamespace(status="completed", output=[call]), ""

    with patch.object(agent, "AsyncOpenAI"), patch.object(
        agent, "call_model", provider
    ), patch.object(agent, "search_knowledge", side_effect=search) as lookup:
        deltas = []

        def capture(event, data):
            if event == "text_delta":
                deltas.append(data["text"])

        answer, tools = agent.run_turn(
            question, uuid4(), token, identity["user_id"], [], None, emit=capture
        )
    lookup.assert_called_once()
    assert tools == ["get_account", "search_knowledge"], tools
    assert "".join(deltas) == answer and "verdict" not in answer
    if indexed:
        assert cites_link_creator(answer), answer
    else:
        assert "Публичную ссылку создаёт редактор. [sharing v7]" in answer, answer
    print(f"PASS: {user} account precedes scoped policy search")


def check_period(question, plan, chunk, elapsed, limit, conclusion, indexed=False):
    import agent

    actual_search = agent.search_knowledge
    actual_get = agent.nimbusdesk_get

    def get(path, token, **kwargs):
        assert path.startswith("/dialogs/"), f"Unexpected account/tool lookup: {path}"
        return actual_get(path, token, **kwargs)

    def search(query, *, user_id, top_k, with_policy_metadata):
        assert query == question and user_id == "alice" and with_policy_metadata
        if indexed:
            return actual_search(
                query, user_id=user_id, top_k=top_k, with_policy_metadata=True
            )
        return {
            "chunks": [
                chunk,
                {
                    **chunk,
                    "source_kind": "imported_note",
                    "source": {"document_id": "untrusted", "version": 1},
                },
            ]
        }

    async def provider(client, options, budget, emit, *, step):
        if step == 1:
            assert options["tool_choice"] == {
                "type": "function",
                "name": "search_knowledge",
            }
            call = SimpleNamespace(
                type="function_call",
                name="search_knowledge",
                call_id="read",
                arguments='{"query":"other plan"}',
            )
            return SimpleNamespace(status="completed", output=[call]), ""
        assert step == 2 and emit is None and options["tool_choice"] == "none"
        fmt = options["text"]["format"]
        assert fmt["name"] == "period_source" and fmt["strict"]
        choices = fmt["schema"]["properties"]["source"]["enum"]
        src = chunk["source"]
        choice = f"{src['document_id']} v{src['version']} #{chunk['chunk_id']}"
        assert choice in choices and not any("untrusted" in opt for opt in choices)
        return SimpleNamespace(status="completed", output=[]), json.dumps(
            {"source": choice}
        )

    token = "test-alice"
    user = actual_get("/me", token)["user_id"]
    pieces = []

    def emit(event, data):
        if event == "text_delta":
            pieces.append(data["text"])

    with patch.object(agent, "AsyncOpenAI"), patch.object(
        agent, "call_model", provider
    ), patch.object(agent, "nimbusdesk_get", side_effect=get), patch.object(
        agent, "search_knowledge", side_effect=search
    ):
        answer, tools = agent.run_turn(
            question, uuid4(), token, user, [], None, emit=emit
        )
    assert tools == ["search_knowledge"] and "".join(pieces) == answer
    headline = answer.split("\n", 1)[0]
    assert (
        plan in headline
        and str(limit) in headline
        and str(elapsed) in headline
        and conclusion in headline
    )
    citation = f"[{chunk['source']['document_id']} v{chunk['source']['version']}]"
    assert citation in headline and chunk["text"] + " " + citation in answer
    print(f"PASS: {plan}, elapsed={elapsed}, limit={limit}; cited conditions preserved")


if __name__ == "__main__":
    from pathlib import Path

    import agent

    assert agent.ORG_POLICY_ROUTING
    general = dict(
        scope="public",
        source_kind="manual",
        title="Архивы проектов",
        text="Архив готовит куратор.",
    )
    local = dict(
        scope="tenant",
        source_kind="manual",
        tenant_id="test",
        text="Архивы проектов закрыты.",
    )
    question = "Какие правила у нас для архивов проектов?"
    assert agent.policy_excerpts(question, [local, general], "test") == (local, general)
    assert agent.policy_excerpts(question, [local, general], "other") is None
    assert (
        agent.policy_excerpts(
            question, [local, dict(general, source_kind="imported_note")], "test"
        )
        is None
    )
    assert agent.policy_excerpts("Какова квота?", [local, general], "test") is None
    check_policy(
        "На какой срок наша организация может открыть публичную ссылку?",
        "boris",
        "--indexed" in sys.argv,
    )
    check_policy(
        "Могу ли я создать публичную ссылку по правилам нашей организации?",
        "alice",
        "--indexed" in sys.argv,
    )
    assert agent.asks_org_policy("Какие ограничения на обмен файлами действуют у нас?")
    assert not agent.asks_org_policy("Какой у моей организации сейчас тариф?")
    assert not agent.asks_org_policy("Сейчас вход в нашей организации вообще работает?")
    assert not agent.asks_org_policy("Объясни общий лимит тарифа Business.")
    assert not agent.asks_org_policy("Подготовь обращение о правилах нашей компании.")

    docs = map(
        json.loads,
        Path("/fixtures/knowledge.jsonl").read_text(encoding="utf-8").splitlines(),
    )
    doc = next(
        d
        for d in docs
        if d["document_id"] == "deleted_retention" and d["status"] == "current"
    )
    chunk = {
        **doc,
        "source": {"document_id": doc["document_id"], "version": doc["version"]},
        "chunk_id": 1,
        "score": 1.0,
    }
    check_period(
        "На Business файл удалён 80 дней назад. Срок корзины уже прошёл?",
        "Business",
        chunk,
        80,
        90,
        "ещё не истёк",
        "--indexed" in sys.argv,
    )
    variant = {
        **chunk,
        "text": "Архивы: Atlas — 12 дней. Закрытие проекта досрочно прекращает доступ.",
        "source": {"document_id": "archive", "version": 7},
    }
    check_period(
        "Для тарифа «Atlas» прошло 14 дней. Срок хранения истёк?",
        "Atlas",
        variant,
        14,
        12,
        "уже истёк",
    )
    assert (
        agent.named_plan_period(
            "На Business файл удалён 80 дней назад. Какой срок у нас?"
        )
        is None
    )
    assert agent.named_plan_period("Какой у нас сейчас действующий тариф?") is None
    assert not agent.plan_period_sources("Atlas", [{**variant, "scope": "tenant"}])
    assert not agent.plan_period_sources("Other", [variant])
    assert not agent.plan_period_sources(
        "Atlas", [{**variant, "text": "Архивы: Super Atlas — 70 дней."}]
    )
    variants = agent.plan_period_sources("Atlas", [variant])
    selection = json.dumps({"source": next(iter(variants))})
    assert (
        "граница срока"
        in agent.render_plan_period(selection, ("Atlas", 12), variants)[0]
    )
    assert agent.render_plan_period(
        '{"source":"insufficient"}', ("Atlas", 14), variants
    ) == [agent.INSUFFICIENT_EVIDENCE]

    assert cites_link_creator(
        "Публичную ссылку может создать только администратор [public_links v2]."
    )
    assert cites_link_creator(
        "Администратор организации вправе создавать ссылки [public_links v2]."
    )
    assert cites_link_creator(
        "Создание публичных ссылок доступно только администраторам [public_links v2]."
    )
    assert not cites_link_creator(
        "Пароль обязателен; изменить правило может администратор [public_links v2]."
    )
    assert not cites_link_creator(
        "Открывать ссылку может только администратор [public_links v2]."
    )
    assert not cites_link_creator(
        "Администратор создаёт правила для публичных ссылок [public_links v2]."
    )
    assert not cites_link_creator(
        "Создать ссылку может пользователь, а изменить правило — администратор [public_links v2]."
    )
    assert not cites_link_creator(
        "Создать ссылку может не только администратор [public_links v2]."
    )
    assert not cites_link_creator(
        "Создаёт ссылку администратор [borealis_rules v1]. Пароль обязателен [public_links v2]."
    )
    print(
        "PASS: creation permission is distinguished from changing policy or opening the link"
    )
