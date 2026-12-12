import json
from contextlib import closing, nullcontext
from http.client import HTTPConnection, HTTPException

from telemetry import child_span
from tool_errors import ToolUnavailable

NIMBUSDESK_ADDRESS = ("nimbusdesk", 8000)


def nimbusdesk_request(
    method,
    path,
    token,
    *,
    payload=None,
    success=(200,),
    not_found_error=None,
    idempotency_key=None,
    tool_name=None,
):
    headers = {"Authorization": f"Bearer {token}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key

    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    span_context = (
        child_span(
            tool_name, {"http.request.method": method, "server.address": "nimbusdesk"}
        )
        if tool_name
        else nullcontext(None)
    )
    with span_context as span, closing(
        HTTPConnection(*NIMBUSDESK_ADDRESS, timeout=5)
    ) as conn:
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        if span is not None:
            span.set_attribute("http.response.status_code", response.status)
            if tool_name == "get_ticket":
                span.set_attribute("nimbus.ticket_id", path.rsplit("/", 1)[-1])

        if method == "GET" and 500 <= response.status < 600:
            raise ToolUnavailable("http_tool_unavailable")

        data = None
        if response.headers.get_content_type() == "application/json":
            data = json.load(response)

        if response.status in success and isinstance(data, dict):
            return response.status, data

        if response.status == 404 and not_found_error is not None:
            if data == {"error": not_found_error}:
                return response.status, data

        detail = (
            data.get("error", "unexpected_response")
            if isinstance(data, dict)
            else "unexpected_response"
        )
        raise RuntimeError(
            f"NimbusDesk {method} {path}: HTTP {response.status} ({detail})"
        )


def nimbusdesk_get(path, token, *, not_found_error=None, tool_name=None):
    try:
        _, data = nimbusdesk_request(
            "GET",
            path,
            token,
            not_found_error=not_found_error,
            tool_name=tool_name,
        )
    except (OSError, HTTPException) as error:
        raise ToolUnavailable("http_tool_unavailable") from error
    return data
