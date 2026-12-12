import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import llm_calls
from llm_calls import ModelFailure, RequestBudget, call_model


def expect_limit(code, operation):
    try:
        operation()
    except ModelFailure as error:
        assert str(error) == code, (str(error), code)
    else:
        raise AssertionError(f"Expected {code}")


model = "gpt-5.4-mini-2026-03-17"
with patch.dict(
    os.environ, {"OPENAI_MODEL": "test-provider", "OPENAI_MODEL_PROFILE": ""}
):
    assert llm_calls.configured_model() == "test-provider"
    for profile, snapshot in llm_calls.MODEL_PROFILES.items():
        os.environ["OPENAI_MODEL_PROFILE"] = profile
        assert llm_calls.configured_model() == snapshot
        assert snapshot in llm_calls.STANDARD_PRICES
    os.environ["OPENAI_MODEL_PROFILE"] = "missing"
    try:
        llm_calls.configured_model()
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown model profile was accepted")

options = {"model": model, "input": "hello", "max_output_tokens": 1000}

budget = RequestBudget()
expect_limit(
    "model_input_too_large",
    lambda: budget.reserve_attempt({**options, "input": "я" * 70_000}),
)
assert budget.model_attempts == 0

with patch.object(llm_calls, "MAX_INPUT_BYTES_PER_REQUEST", 25):
    budget.reserve_attempt(options)
    expect_limit(
        "request_input_budget_exceeded", lambda: budget.reserve_attempt(options)
    )
print(
    "PASS: oversized and cumulative inputs are rejected before the next provider call"
)

budget = RequestBudget()
with patch.object(llm_calls, "MAX_MODEL_ATTEMPTS", 1):
    budget.reserve_attempt(options)
    expect_limit("model_attempt_limit", lambda: budget.reserve_attempt(options))

with patch.object(llm_calls, "MAX_OUTPUT_PER_REQUEST", 1000):
    budget = RequestBudget()
    budget.reserve_attempt(options)
    expect_limit(
        "request_output_budget_exceeded", lambda: budget.reserve_attempt(options)
    )
print(
    "PASS: physical attempts are capped and an unknown outcome keeps its output reservation"
)

budget = RequestBudget()
budget.start_tool("get_account", {})
expect_limit("repeated_tool_call", lambda: budget.start_tool("get_account", {}))
budget.start_tool("search_knowledge", {"query": "limits"})
expect_limit(
    "tool_call_limit", lambda: budget.start_tool("get_ticket", {"ticket_id": "T100"})
)
print("PASS: duplicate tools and excess tool calls are rejected before execution")


async def check_usage():
    usage = SimpleNamespace(
        input_tokens=100,
        input_tokens_details=SimpleNamespace(cached_tokens=20),
        output_tokens=10,
    )
    response = SimpleNamespace(usage=usage)
    fake_attempt = AsyncMock(return_value=(response, "ok"))
    budget = RequestBudget()

    with (
        patch.object(llm_calls, "one_attempt", fake_attempt),
        patch.dict(llm_calls.STANDARD_PRICES, {model: (0.75, 0.075, 4.50)}),
    ):
        _, text = await call_model(None, options, budget)

    assert text == "ok" and fake_attempt.await_count == 1
    assert budget.output_left == llm_calls.MAX_OUTPUT_PER_REQUEST - 10
    summary = budget.summary()
    assert summary["model_attempts"] == 1
    assert summary["attempts_without_usage"] == 0
    assert summary["reported_input_tokens"] == 100
    assert summary["reported_cached_tokens"] == 20
    assert summary["reported_output_tokens"] == 10
    assert summary["estimated_total_usd"] == 0.0001065, summary
    print(
        "PASS: actual usage releases unused output and separates cached-input pricing"
    )


asyncio.run(check_usage())
