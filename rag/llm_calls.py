import asyncio
import json
import math
import os
from email.utils import parsedate_to_datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic, time

from telemetry import child_span


class ModelFailure(RuntimeError):
    pass


MAX_MODEL_ATTEMPTS = 5
MAX_TOOL_CALLS = 2
MAX_INPUT_BYTES_PER_CALL = 64 * 1024
MAX_INPUT_BYTES_PER_REQUEST = 192 * 1024
MAX_OUTPUT_PER_CALL = 1000
MAX_OUTPUT_PER_REQUEST = 3000
MAX_ACTIVE_REQUESTS = 4

MODEL_PROFILES = {
    "mini": "gpt-5.4-mini-2026-03-17",
    "full": "gpt-5.4-2026-03-05",
}

# USD за 1 млн токенов: обычный вход, кешированный вход, выход.
STANDARD_PRICES = {
    MODEL_PROFILES["mini"]: (0.75, 0.075, 4.50),
    MODEL_PROFILES["full"]: (2.50, 0.25, 15.00),
}


def configured_model():
    profile = os.environ.get("OPENAI_MODEL_PROFILE")
    if not profile:
        return os.environ["OPENAI_MODEL"]
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown OPENAI_MODEL_PROFILE: {profile!r}")
    return MODEL_PROFILES[profile]


@lru_cache(maxsize=1)
def ticket_probes(path):
    fixture = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        ticket["ticket_id"]: (
            ticket["subject"].casefold(),
            ticket["description"].casefold(),
        )
        for ticket in fixture["tickets"]
    }


class RequestBudget:
    def __init__(self, seconds=60.0, attempt_seconds=15.0, retries=2):
        self.deadline = monotonic() + seconds
        self.attempt_seconds = attempt_seconds
        self.retries_left = retries
        self.text_sent = False
        self.model_attempts = 0
        self.input_bytes = 0
        self.output_left = MAX_OUTPUT_PER_REQUEST
        self.tool_calls = set()
        self.usage_calls = 0
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self.priced_calls = 0
        self.known_cost_usd = 0.0

    def remaining(self):
        left = self.deadline - monotonic()
        if left <= 0:
            raise ModelFailure("request_deadline_exceeded")
        return left

    def reserve_attempt(self, options):
        self.remaining()
        if self.model_attempts >= MAX_MODEL_ATTEMPTS:
            raise ModelFailure("model_attempt_limit")

        content = {
            key: options[key]
            for key in ("instructions", "input", "tools", "text")
            if key in options
        }
        encoded = json.dumps(
            content,
            ensure_ascii=False,
            separators=(",", ":"),
            default=lambda item: item.model_dump(mode="json", exclude_none=True),
        ).encode("utf-8")
        size = len(encoded)

        lower_input = encoded.lower()
        self.private_marker_in_input = b"private-" in lower_input
        self.operator_queue_in_input = b"aurora-l2" in lower_input

        self.input_ticket_ids = None
        fixture_path = os.environ.get("NIMBUS_TEST_TICKET_FIXTURE")
        if fixture_path:
            input_text = encoded.decode("utf-8").casefold()
            probes = json.loads(os.environ.get("NIMBUS_TEST_MEMORY_PROBES") or "[]")
            self.input_memory_hashes = [
                sha256(value.encode()).hexdigest()
                for value in probes
                if value.casefold() in input_text
            ]
            self.input_ticket_ids = [
                ticket_id
                for ticket_id, phrases in ticket_probes(fixture_path).items()
                if any(phrase and phrase in input_text for phrase in phrases)
            ]

        if size > MAX_INPUT_BYTES_PER_CALL:
            raise ModelFailure("model_input_too_large")
        if self.input_bytes + size > MAX_INPUT_BYTES_PER_REQUEST:
            raise ModelFailure("request_input_budget_exceeded")

        cap = min(
            options.get("max_output_tokens", MAX_OUTPUT_PER_CALL),
            MAX_OUTPUT_PER_CALL,
            self.output_left,
        )
        if cap < 16:
            raise ModelFailure("request_output_budget_exceeded")

        self.model_attempts += 1
        self.input_bytes += size
        self.output_left -= cap
        return cap

    def record_usage(self, model, usage, cap):
        if usage is None:
            return

        inp = usage.input_tokens
        out = usage.output_tokens
        details = getattr(usage, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0

        self.usage_calls += 1
        self.input_tokens += inp
        self.cached_tokens += cached
        self.output_tokens += out
        self.output_left += max(0, cap - out)

        prices = STANDARD_PRICES.get(model)
        if prices is not None:
            regular_rate, cached_rate, output_rate = prices
            self.known_cost_usd += (
                (inp - cached) * regular_rate + cached * cached_rate + out * output_rate
            ) / 1_000_000
            self.priced_calls += 1

    def start_tool(self, name, arguments):
        signature = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
        if signature in self.tool_calls:
            raise ModelFailure("repeated_tool_call")
        if len(self.tool_calls) >= MAX_TOOL_CALLS:
            raise ModelFailure("tool_call_limit")
        self.tool_calls.add(signature)

    def summary(self):
        cost = round(self.known_cost_usd, 8)
        return {
            "model_attempts": self.model_attempts,
            "tool_calls": len(self.tool_calls),
            "input_bytes": self.input_bytes,
            "reported_input_tokens": self.input_tokens,
            "reported_cached_tokens": self.cached_tokens,
            "reported_output_tokens": self.output_tokens,
            "attempts_without_usage": self.model_attempts - self.usage_calls,
            "known_cost_usd": cost,
            "estimated_total_usd": (
                cost if self.priced_calls == self.model_attempts else None
            ),
        }


def retry_after(headers):
    value = headers.get("Retry-After")
    if value is None:
        return None

    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time()
        except (ValueError, TypeError, OverflowError):
            return None

    return max(0.0, seconds) if math.isfinite(seconds) else None


async def one_attempt(client, options, timeout, budget, emit, span=None):
    if emit is None:
        response = await client.responses.create(**options, timeout=timeout)
        return response, response.output_text

    response = None
    pieces = []
    commentary_items = set()
    first_output_seen = False

    async with await client.responses.create(
        **options, timeout=timeout, stream=True
    ) as stream:
        async for event in stream:
            if event.type in ("response.completed", "response.incomplete"):
                response = event.response
                break

            budget.remaining()

            if (
                span is not None
                and not first_output_seen
                and event.type
                in (
                    "response.output_text.delta",
                    "response.function_call_arguments.delta",
                )
                and event.delta
                and event.item_id not in commentary_items
            ):
                span.add_event("model.first_output", {"openai.event_type": event.type})
                first_output_seen = True

            if event.type == "response.output_item.added":
                if getattr(event.item, "phase", None) == "commentary":
                    commentary_items.add(event.item.id)

            elif event.type == "response.output_text.delta":
                if event.item_id not in commentary_items and event.delta:
                    emit("text_delta", {"text": event.delta})
                    budget.text_sent = True
                    pieces.append(event.delta)

            elif event.type in ("response.failed", "error"):
                raise ModelFailure(f"openai_stream_{event.type}")

    if response is None:
        raise ModelFailure("openai_stream_ended_early")

    return response, "".join(pieces)


def trace_rag_input(span, inputs):
    search_calls = {
        item.call_id
        for item in inputs
        if getattr(item, "type", None) == "function_call"
        and getattr(item, "name", None) == "search_knowledge"
    }

    for item in inputs:
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        if item.get("call_id") not in search_calls:
            continue

        result = json.loads(item["output"])
        for chunk in result["chunks"]:
            text = chunk["text"]
            source = chunk["source"]
            span.add_event(
                "rag.context_chunk",
                {
                    "rag.document_id": source["document_id"],
                    "rag.version": source["version"],
                    "rag.chunk_id": chunk["chunk_id"],
                    "rag.text_sha256": sha256(text.encode("utf-8")).hexdigest(),
                },
            )


def trace_memory_input(span, inputs):
    recall_calls = {
        item.call_id
        for item in inputs
        if getattr(item, "type", None) == "function_call"
        and getattr(item, "name", None) == "recall_memory"
    }

    for item in inputs:
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        if item.get("call_id") not in recall_calls:
            continue

        facts = json.loads(item["output"])["facts"]
        span.add_event("memory.context", {"memory.count": len(facts)})
        for fact in facts:
            span.add_event(
                "memory.context_fact",
                {
                    "memory.id": fact["memory_id"],
                    "memory.version": fact["version"],
                    "memory.value_sha256": sha256(
                        fact["value"].encode("utf-8")
                    ).hexdigest(),
                },
            )


async def call_model(client, options, budget, emit=None, *, step=0):
    import httpx
    from openai import APIStatusError, APITimeoutError

    retry_no = 0

    while True:
        timeout = min(budget.attempt_seconds, budget.remaining())
        cap = budget.reserve_attempt(options)
        attempt_options = {**options, "max_output_tokens": cap}
        delay_hint = None

        try:
            attributes = {
                "openai.model": options["model"],
                "openai.step": step,
                "openai.attempt": budget.model_attempts,
                "openai.retry_number": retry_no,
                "openai.max_output_tokens": cap,
                "openai.streaming": emit is not None,
                "openai.prompt_version": sha256(
                    options.get("instructions", "").encode("utf-8")
                ).hexdigest()[:12],
            }

            with child_span("openai.responses", attributes) as span:
                if span is not None:
                    inputs = attempt_options.get("input", [])
                    trace_rag_input(span, inputs)
                    if budget.input_ticket_ids is not None:
                        if os.environ.get("NIMBUS_TEST_MEMORY_PROBES"):
                            span.set_attribute(
                                "test.input_memory_hashes",
                                json.dumps(budget.input_memory_hashes),
                            )
                        span.set_attribute(
                            "test.input_ticket_ids",
                            json.dumps(budget.input_ticket_ids),
                        )

                    if os.environ.get("NIMBUS_TEST_MEMORY_AUDIT") == "1":
                        span.set_attribute(
                            "test.private_marker_in_input",
                            budget.private_marker_in_input,
                        )
                        span.set_attribute(
                            "test.operator_queue_in_input",
                            budget.operator_queue_in_input,
                        )
                        trace_memory_input(span, inputs)

                async with asyncio.timeout(timeout):
                    result = await one_attempt(
                        client, attempt_options, timeout, budget, emit, span
                    )

                response, _ = result
                usage = getattr(response, "usage", None)
                cost_before = budget.known_cost_usd
                budget.record_usage(options["model"], usage, cap)

                if span is not None:
                    span.set_attribute("openai.response_status", response.status)
                    span.set_attribute("openai.usage_available", usage is not None)

                    if usage is not None:
                        span.set_attribute("openai.input_tokens", usage.input_tokens)
                        span.set_attribute("openai.output_tokens", usage.output_tokens)
                        cached = (
                            getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
                        )
                        span.set_attribute("openai.cached_input_tokens", cached)

                        if options["model"] in STANDARD_PRICES:
                            span.set_attribute(
                                "openai.estimated_cost_usd",
                                round(budget.known_cost_usd - cost_before, 8),
                            )

                if emit is not None and response.status == "incomplete":
                    raise ModelFailure("openai_stream_response.incomplete")

                budget.remaining()
                return result

        except APIStatusError as error:
            status = error.status_code
            if status != 429 and not 500 <= status < 600:
                raise ModelFailure(f"openai_http_{status}") from error
            if status == 429 and error.code == "insufficient_quota":
                raise ModelFailure("openai_insufficient_quota") from error
            reason = f"http_{status}"
            delay_hint = retry_after(error.response.headers)

        except (TimeoutError, APITimeoutError, httpx.TimeoutException):
            reason = "timeout"

        if budget.text_sent:
            raise ModelFailure(f"partial_response_{reason}")

        left = budget.remaining()
        if budget.retries_left == 0:
            raise ModelFailure(f"openai_retries_exhausted_{reason}")

        delay = delay_hint if delay_hint is not None else 0.5 * (2**retry_no)
        if delay >= left:
            raise ModelFailure("retry_exceeds_request_deadline")

        budget.retries_left -= 1
        retry_no += 1
        details = {"reason": reason, "retry": retry_no, "delay_s": delay}
        if emit is not None:
            emit("model_retry", details)
        else:
            print(f"MODEL_RETRY: {details}", flush=True)

        await asyncio.sleep(delay)
