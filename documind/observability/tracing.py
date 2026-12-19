"""OpenTelemetry tracing and the `stage()` helper that times every pipeline step.

A stage is recorded three ways at once, so they always agree:
  - an OpenTelemetry span (where the time went inside one request)
  - the documind_stage_latency_seconds histogram (p50/p95 across requests)
  - a milliseconds entry in a dict that goes back in the API response / eval result
"""

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter

from documind.observability.metrics import STAGE_LATENCY

log = logging.getLogger(__name__)
tracer = trace.get_tracer("documind")


def setup_tracing(service_name: str, exporter: str) -> TracerProvider | None:
    """exporter: "otlp" (sends to OTEL_EXPORTER_OTLP_ENDPOINT), "console", or "none".

    With "none" the API's no-op tracer stays in place and spans cost almost nothing.
    """
    if exporter == "none":
        return None
    span_exporter: SpanExporter
    if exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        span_exporter = OTLPSpanExporter()  # reads OTEL_EXPORTER_OTLP_ENDPOINT, default localhost:4318
    else:
        span_exporter = ConsoleSpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)
    log.info("tracing to %s (%s)", exporter, os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "default endpoint"))
    return provider


@contextmanager
def stage(name: str, timings: dict[str, int] | None = None, **attributes: str | float | bool) -> Iterator[trace.Span]:
    start = time.perf_counter()
    with tracer.start_as_current_span(name, attributes=attributes) as span:
        try:
            yield span
        finally:
            elapsed = time.perf_counter() - start
            STAGE_LATENCY.labels(stage=name).observe(elapsed)
            if timings is not None:
                timings[name] = round(elapsed * 1000)
