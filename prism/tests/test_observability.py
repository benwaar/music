"""Tests for prism/strands/observability.py."""

from __future__ import annotations

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

import prism.strands.observability as obs

# Install a single in-memory provider for the whole test module.
# OTel only allows set_tracer_provider once per process — multiple calls are
# silently dropped, so we set it up here before any test or configure() call.
_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))
trace.set_tracer_provider(_PROVIDER)


@pytest.fixture(autouse=True)
def _reset() -> None:  # type: ignore[return]
    """Clear spans and idempotency flag between tests."""
    _EXPORTER.clear()
    obs._configured = False


# ---------------------------------------------------------------------------
# configure_observability
# ---------------------------------------------------------------------------


def test_configure_observability_idempotent() -> None:
    obs.configure_observability(enable_logfire=False)
    obs.configure_observability(enable_logfire=False)  # second call must not raise


def test_configure_observability_without_logfire() -> None:
    obs.configure_observability(service_name="test-prism", enable_logfire=False)
    assert obs._configured is True


# ---------------------------------------------------------------------------
# create_span
# ---------------------------------------------------------------------------


def test_create_span_context_manager() -> None:
    with obs.create_span("test-span") as span:
        assert span is not None


def test_create_span_with_attributes() -> None:
    with obs.create_span("attr-span", attributes={"foo": "bar", "count": 3}):
        pass
    spans = _EXPORTER.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes is not None
    assert spans[0].attributes.get("foo") == "bar"
    assert spans[0].attributes.get("count") == 3


# ---------------------------------------------------------------------------
# trace_tool_call
# ---------------------------------------------------------------------------


def test_trace_tool_call_sets_attributes() -> None:
    with obs.trace_tool_call("my_tool", provider="ollama", model="llama3"):
        pass
    spans = _EXPORTER.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs.get("gen_ai.system") == "ollama"
    assert attrs.get("gen_ai.request.model") == "llama3"
    assert attrs.get("gen_ai.operation.name") == "my_tool"


def test_trace_tool_call_defaults() -> None:
    with obs.trace_tool_call("default_tool"):
        pass
    spans = _EXPORTER.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs.get("gen_ai.system") == "local"
    assert attrs.get("gen_ai.request.model") == "none"


# ---------------------------------------------------------------------------
# get_tracer
# ---------------------------------------------------------------------------


def test_get_tracer_returns_tracer() -> None:
    tracer = obs.get_tracer("prism")
    assert isinstance(tracer, trace.Tracer)


def test_get_tracer_custom_name() -> None:
    tracer = obs.get_tracer("custom-module")
    assert isinstance(tracer, trace.Tracer)
