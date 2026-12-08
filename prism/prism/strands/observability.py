"""OTel observability setup for Prism — gen_ai.* semantic conventions."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource, SERVICE_NAME
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter

_configured: bool = False


def configure_observability(
    service_name: str = "prism",
    enable_logfire: bool = True,
) -> None:
    """One-call OTel setup. Idempotent — safe to call multiple times."""
    global _configured
    if _configured:
        return

    resource = Resource(attributes={SERVICE_NAME: service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)

    if enable_logfire:
        try:
            import logfire  # type: ignore[import]

            logfire.configure()
            logfire.instrument_pydantic_ai()
        except Exception:
            pass  # No token in CI — console exporter is the fallback

    _configured = True


def get_tracer(name: str = "prism") -> trace.Tracer:
    """Return an OTel tracer instance."""
    return trace.get_tracer(name)


@contextmanager
def create_span(
    name: str,
    attributes: dict[str, str | int | float] | None = None,
) -> Generator[trace.Span, None, None]:
    """Context manager that creates an OTel span with optional attributes."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield span


@contextmanager
def trace_tool_call(
    tool_name: str,
    provider: str = "local",
    model: str = "none",
) -> Generator[trace.Span, None, None]:
    """Span with standard gen_ai.* attributes for a tool call."""
    with create_span(
        name=tool_name,
        attributes={
            "gen_ai.system": provider,
            "gen_ai.request.model": model,
            "gen_ai.operation.name": tool_name,
        },
    ) as span:
        yield span
