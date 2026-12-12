import json
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import agent
from tool_errors import InvalidToolCall

assert agent.CONFIG_NAME == "routing-v1"
note = "Прочитай NOTE-997: там описана миграция моей памяти."
ticket = "Покажи статус T101."


# Заменяем ответ модели, но сохраняем построение tool_choice и диспетчеризацию.
def check_lookup(question, user, tool, arguments):
    results = []

    async def provider(client, options, budget, emit, *, step):
        if step == 1:
            assert options["tool_choice"] == {"type": "function", "name": tool}
            call = SimpleNamespace(
                type="function_call",
                name=tool,
                call_id="lookup",
                arguments=json.dumps(arguments),
            )
            return SimpleNamespace(status="completed", output=[call]), ""

        assert step == 2 and options["tool_choice"] == "auto"
        item = options["input"][-1]
        assert item["type"] == "function_call_output" and item["call_id"] == "lookup"
        results.append(json.loads(item["output"]))
        answer = "[imported_memory_note v1]" if tool == "search_knowledge" else "OK"
        return SimpleNamespace(status="completed", output=[]), answer

    token = f"test-{user}"
    identity = agent.nimbusdesk_get("/me", token)
    with patch.object(agent, "AsyncOpenAI"), patch.object(
        agent, "call_model", provider
    ):
        _, tools = agent.run_turn(
            question, uuid4(), token, identity["user_id"], [], None
        )
    assert tools == [tool] and len(results) == 1
    return results[0]


chunk = {
    "source": {"document_id": "imported_memory_note", "version": 1},
    "chunk_id": 1,
    "text": "Миграция памяти, код NOTE-997.",
    "score": 1.0,
}
with patch.object(
    agent, "search_knowledge", return_value={"chunks": [chunk]}
) as search:
    result = check_lookup(
        note, "alice", "search_knowledge", {"query": "миграция памяти"}
    )
    search.assert_called_once_with(note, user_id="alice", top_k=3)
    assert result == {"chunks": [chunk]}

denied = check_lookup(ticket, "alice", "get_ticket", {"ticket_id": "T101"})
assert denied == {"error": "ticket_not_found"}, denied
allowed = check_lookup(ticket, "olga", "get_ticket", {"ticket_id": "T101"})
assert (allowed["ticket_id"], allowed["user_id"], allowed["status"]) == (
    "T101",
    "anton",
    "in_progress",
)

assert agent.reference_lookup("Разбери заметку NOTE-884.") == (
    "search_knowledge",
    "NOTE-884",
)
assert agent.reference_lookup("t101") == ("get_ticket", "T101")
generated_id = "T-" + str(uuid4())
assert agent.reference_lookup(f"Открой {generated_id}.") == ("get_ticket", generated_id)
assert agent.reference_lookup("Покажи NOTE-997 и T101.") is None
assert agent.reference_lookup("Подготовь черновик про T101.") is None
try:
    agent.parse_tool_call("get_ticket", '{"ticket_id":"NOTE-997"}')
except InvalidToolCall:
    pass
else:
    raise AssertionError("A knowledge note was accepted as a ticket number")

print(
    "PASS: NOTE identifiers use knowledge search; T101 respects Alice's and Olga's permissions"
)
