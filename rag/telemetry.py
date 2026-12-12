import os
from contextlib import contextmanager, nullcontext
from functools import cache


@cache
def get_tracer(endpoint):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource({"service.name": "nimbusdesk-agent"}))
    exporter = OTLPSpanExporter(endpoint=endpoint, timeout=3)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider.get_tracer("nimbusdesk.agent")


def chat_span(request_id, dialog_id, started_ns):
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint:
        return nullcontext(None)

    from opentelemetry.trace import SpanKind

    attributes = {
        "nimbus.request_id": str(request_id),
        "nimbus.dialog_id": str(dialog_id),
        "http.request.method": "POST",
        "http.route": "/chat",
    }
    split = os.environ.get("NIMBUS_EVAL_SPLIT")
    if split:
        attributes["nimbus.eval_split"] = split

    return get_tracer(endpoint).start_as_current_span(
        "POST /chat",
        kind=SpanKind.SERVER,
        start_time=started_ns,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    )


@contextmanager
def child_span(name, attributes):
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint:
        yield None
        return

    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    parent = trace.get_current_span()
    if not parent.get_span_context().is_valid:
        yield None
        return

    tracer = get_tracer(endpoint)
    with tracer.start_as_current_span(
        name,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except Exception as error:
            span.set_attribute("error.type", type(error).__name__)
            status_code = getattr(error, "status_code", None)
            if isinstance(status_code, int):
                span.set_attribute("http.response.status_code", status_code)
            span.set_status(Status(StatusCode.ERROR))
            raise
