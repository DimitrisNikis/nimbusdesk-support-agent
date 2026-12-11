import asyncio
import math
from email.utils import parsedate_to_datetime
from time import monotonic, time


class ModelFailure(RuntimeError):
    pass


class RequestBudget:
    def __init__(self, seconds=60.0, attempt_seconds=15.0, retries=2):
        self.deadline = monotonic() + seconds
        self.attempt_seconds = attempt_seconds
        self.retries_left = retries
        self.text_sent = False

    def remaining(self):
        left = self.deadline - monotonic()
        if left <= 0:
            raise ModelFailure("request_deadline_exceeded")
        return left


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


async def one_attempt(client, options, timeout, budget, emit):
    if emit is None:
        response = await client.responses.create(**options, timeout=timeout)
        return response, response.output_text

    response = None
    pieces = []
    commentary_items = set()

    async with await client.responses.create(
        **options, timeout=timeout, stream=True
    ) as stream:
        async for event in stream:
            budget.remaining()

            if event.type == "response.output_item.added":
                if getattr(event.item, "phase", None) == "commentary":
                    commentary_items.add(event.item.id)

            elif event.type == "response.output_text.delta":
                if event.item_id not in commentary_items and event.delta:
                    emit("text_delta", {"text": event.delta})
                    budget.text_sent = True
                    pieces.append(event.delta)

            elif event.type == "response.completed":
                response = event.response

            elif event.type in ("response.failed", "response.incomplete", "error"):
                raise ModelFailure(f"openai_stream_{event.type}")

    if response is None:
        raise ModelFailure("openai_stream_ended_early")

    return response, "".join(pieces)


async def call_model(client, options, budget, emit=None):
    import httpx
    from openai import APIStatusError, APITimeoutError

    retry_no = 0

    while True:
        timeout = min(budget.attempt_seconds, budget.remaining())
        delay_hint = None

        try:
            async with asyncio.timeout(timeout):
                result = await one_attempt(client, options, timeout, budget, emit)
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

        delay = delay_hint if delay_hint is not None else 0.5 * (2 ** retry_no)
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