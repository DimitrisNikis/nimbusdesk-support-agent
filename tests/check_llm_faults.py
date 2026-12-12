import asyncio
import json

import httpx
from llm_calls import ModelFailure, RequestBudget, call_model
from openai import AsyncOpenAI

OPTIONS = {"model": "test-model", "input": "test"}


def success():
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 1,
            "model": "test-model",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_test",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "ok", "annotations": []}
                    ],
                }
            ],
        },
    )


def failure(status, delay="0"):
    return httpx.Response(
        status,
        headers={"Retry-After": delay},
        json={"error": {"message": "test failure", "code": "test_failure"}},
    )


class PartialStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        event = {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "sequence_number": 1,
            "delta": "часть",
        }
        yield f"data: {json.dumps(event)}\n\n".encode()
        raise httpx.ReadTimeout("test timeout after first text")


async def scenario(
    name,
    steps,
    expected_calls,
    expected_error=None,
    *,
    stream=False,
    seconds=3,
    attempt_seconds=1,
    retries=2,
):
    calls = 0
    events = []

    async def handler(request):
        nonlocal calls
        step = steps[calls]
        calls += 1
        if step == "slow":
            await asyncio.sleep(10)
            raise AssertionError("slow request was not interrupted")
        if step == "partial":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=PartialStream(),
            )
        return step

    transport = httpx.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="test-only",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=transport),
    ) as client:
        budget = RequestBudget(seconds, attempt_seconds, retries)
        emit = (lambda event, data: events.append((event, data))) if stream else None

        try:
            _, text = await call_model(client, OPTIONS, budget, emit)
        except ModelFailure as error:
            assert str(error) == expected_error, (name, str(error), expected_error)
        else:
            assert expected_error is None and text == "ok", (name, text)

    assert calls == expected_calls, (name, calls, expected_calls)
    if stream:
        assert events == [("text_delta", {"text": "часть"})], events
    print(f"PASS: {name}; provider calls={calls}")


async def main():
    await scenario("429 then success", [failure(429), success()], 2)
    await scenario("503 then success", [failure(503), success()], 2)
    await scenario("timeout then success", ["slow", success()], 2, attempt_seconds=0.1)
    await scenario(
        "retry cap", [failure(500)] * 3, 3, "openai_retries_exhausted_http_500"
    )
    await scenario("401 is terminal", [failure(401)], 1, "openai_http_401")
    await scenario(
        "Retry-After exceeds budget",
        [failure(429, "120")],
        1,
        "retry_exceeds_request_deadline",
    )
    await scenario(
        "overall deadline",
        ["slow"],
        1,
        "request_deadline_exceeded",
        seconds=0.15,
        attempt_seconds=2,
    )
    await scenario(
        "partial text is never replayed",
        ["partial"],
        1,
        "partial_response_timeout",
        stream=True,
    )


asyncio.run(main())
