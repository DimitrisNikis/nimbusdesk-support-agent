import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4


def cited_refusals(answer):
    """Citations attached to explicitly stated reasons, not all references in the answer."""
    reasons = []
    for line in answer.casefold().replace("*", "").splitlines():
        for refusal in re.finditer(
            r"(?:невозможна|не примется|не пройд[её]т) из-за ([^:.\[;]+)", line
        ):
            cause = refusal.group(1)
            kind = (
                "file_limit"
                if "файл" in cause
                else "quota" if "мест" in cause else None
            )
            if kind:
                # The renderer puts the citation on the denial itself.
                refs = re.match(
                    r"(?:[^.!?\[\]]|\.(?=\d))*[.!?]?[ \t]*(\[[\w-]+ v\d+\])",
                    line[refusal.end() :],
                )
                reasons.append((kind, refs[1] if refs else None))
    return reasons


def replay(question, chunks, *, indexed=False):
    import agent

    actual_search = agent.search_knowledge

    def search(query, *, user_id, top_k, with_policy_metadata):
        assert query == question and user_id == "alice" and with_policy_metadata
        if indexed:
            return actual_search(
                query, user_id=user_id, top_k=top_k, with_policy_metadata=True
            )
        return {"chunks": chunks}

    async def provider(client, options, budget, emit, *, step):
        if step == 1:
            assert options["tool_choice"] == {
                "type": "function",
                "name": "search_knowledge",
            }
            call = SimpleNamespace(
                type="function_call",
                call_id="read",
                name="search_knowledge",
                arguments='{"query":"policy"}',
            )
            return SimpleNamespace(status="completed", output=[call]), ""
        assert step == 2 and emit is None and options["tool_choice"] == "none"
        fmt = options["text"]["format"]
        assert fmt["name"] == "storage_sources" and fmt["strict"]
        props = fmt["schema"]["properties"]
        assert set(props) == {"file_limit", "quota"}
        selected = {}
        for kind, field in props.items():
            choices = [value for value in field["enum"] if value != "insufficient"]
            assert len(choices) <= 1, choices
            selected[kind] = choices[0] if choices else "insufficient"
        return SimpleNamespace(status="completed", output=[]), json.dumps(selected)

    def get(path, token, **kwargs):
        assert path.startswith("/dialogs/"), f"Unexpected live account lookup: {path}"
        return {"state": "empty"}

    deltas = []

    def emit(event, data):
        if event == "text_delta":
            deltas.append(data["text"])

    with patch.object(agent, "AsyncOpenAI"), patch.object(
        agent, "call_model", provider
    ), patch.object(agent, "nimbusdesk_get", side_effect=get), patch.object(
        agent, "search_knowledge", side_effect=search
    ):
        answer, tools = agent.run_turn(
            question, uuid4(), "test-alice", "alice", [], None, emit=emit
        )
    assert tools == ["search_knowledge"] and "".join(deltas) == answer
    return answer


if __name__ == "__main__":
    from prompts import INSUFFICIENT_EVIDENCE

    docs = map(
        json.loads,
        Path("/fixtures/knowledge.jsonl").read_text(encoding="utf-8").splitlines(),
    )
    chunks = [
        {
            **d,
            "source": {"document_id": d["document_id"], "version": d["version"]},
            "chunk_id": 1,
            "score": 1.0,
        }
        for d in docs
        if d["document_id"] in {"upload_limits", "storage_quota"}
        and d["status"] == "current"
    ]
    questions = map(
        json.loads,
        Path("/fixtures/cases_custom.jsonl").read_text(encoding="utf-8").splitlines(),
    )
    question = next(
        c["steps"][0]["text"] for c in questions if c["case_id"] == "custom-10"
    )
    answer = replay(question, chunks, indexed="--indexed" in sys.argv)
    assert cited_refusals(answer) == [("file_limit", "[upload_limits v2]")]
    assert all(
        fact in answer
        for fact in ("2 ГиБ", "1024 МиБ", "10 ГиБ", "500 ГиБ", "[storage_quota v1]")
    )
    wrong = "Лимит файла [upload_limits v2]. Но файл не примется из-за лимита на размер одного файла [storage_quota v1]."
    assert cited_refusals(wrong) == [("file_limit", "[storage_quota v1]")]
    unrelated = (
        "Загрузка невозможна из-за размера файла. Места достаточно [storage_quota v1]."
    )
    assert cited_refusals(unrelated) == [("file_limit", None)]

    # Other plan, units, IDs and both source versions: the rule values and citations must travel together.
    alternative = [
        {
            **chunks[0],
            "title": "Место",
            "text": "Общая квота: Nova — 12 ГиБ.",
            "source": {"document_id": "capacity", "version": 4},
        },
        {
            **chunks[0],
            "title": "Файлы",
            "text": "Размер одного файла: Nova — 2 МиБ.",
            "source": {"document_id": "objects", "version": 9},
        },
    ]

    def example(free, size, evidence=alternative):
        return replay(
            f"Если на Nova свободно {free}, пройдёт ли один файл размером {size}?",
            evidence,
        )

    reverse = example("256 КиБ", "0,5 МиБ")
    assert cited_refusals(reverse) == [("quota", "[capacity v4]")]
    assert "2 МиБ" in reverse and "12 ГиБ" in reverse and "[objects v9]" in reverse
    assert cited_refusals(example("0 КиБ", "3 МиБ")) == [
        ("file_limit", "[objects v9]"),
        ("quota", "[capacity v4]"),
    ]
    assert "загрузка возможна" in example("2048 КиБ", "2 МиБ")
    assert example("256 КиБ", "1 МиБ", alternative[:1]) == INSUFFICIENT_EVIDENCE
    print(
        "PASS: file cap and remaining space use their own sources; both failures, equality and missing evidence checked"
    )
