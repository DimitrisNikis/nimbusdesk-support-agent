import os
from contextlib import nullcontext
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

    return get_tracer(endpoint).start_as_current_span(
        "POST /chat",
        kind=SpanKind.SERVER,
        start_time=started_ns,
        attributes={
            "nimbus.request_id": str(request_id),
            "nimbus.dialog_id": str(dialog_id),
            "http.request.method": "POST",
            "http.route": "/chat",
        },
        record_exception=False,
        set_status_on_exception=False,
    )