"""Tests for ChatGPTProvider.request_budget (synchronous, no eager OAuth)."""

from __future__ import annotations

import inspect

import pytest
from amplifier_core.message_models import ChatRequest, ImageBlock, Message, TextBlock

from amplifier_module_provider_openai_chatgpt.provider import ChatGPTProvider


def test_chatgpt_request_budget_uses_known_limits_and_strips_base64_images() -> None:
    provider = ChatGPTProvider(config={"default_model": "gpt-5.6-sol"})
    req = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    TextBlock(text="check screenshot"),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "Z" * 1_500_000,
                        }
                    ),
                ],
            )
        ]
    )
    decision = provider.request_budget(req, context_estimate=400)
    assert not inspect.isawaitable(decision)
    assert isinstance(decision, dict)
    assert decision["context_window_tokens"] > 0
    # ChatGPT context_window (272K) is already net of output; do not double-subtract 128K.
    assert decision["input_limit_tokens"] == decision["context_window_tokens"] - min(
        4096, max(1, decision["context_window_tokens"] // 16)
    )
    assert decision["estimated_input_tokens"] < 1000


def test_chatgpt_request_budget_rejects_invalid_context_estimate() -> None:
    provider = ChatGPTProvider(config={"default_model": "gpt-5.6-sol"})
    req = ChatRequest(messages=[Message(role="user", content="hi")])
    with pytest.raises(ValueError, match="nonnegative integer"):
        provider.request_budget(req, context_estimate=-1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        provider.request_budget(req, context_estimate=True)  # type: ignore[arg-type]


def test_chatgpt_request_budget_handles_union_json_schema_and_unknown_explicit_model() -> None:
    """JSON Schema union types (list) must not crash, and unknown explicit models return None."""
    from amplifier_core.message_models import ToolSpec

    provider = ChatGPTProvider(config={"default_model": "gpt-5.6-sol"})
    req_with_union_schema = ChatRequest(
        messages=[Message(role="user", content="call tool")],
        tools=[
            ToolSpec(
                name="nullable_tool",
                description="Tool with JSON Schema union type",
                parameters={
                    "type": "object",
                    "properties": {
                        "opt": {"type": ["string", "null"]},
                    },
                },
            )
        ],
    )
    decision = provider.request_budget(req_with_union_schema, context_estimate=100)
    assert isinstance(decision, dict)
    assert decision["context_window_tokens"] > 0

    # Explicit unknown model must return None instead of silently using default model limits.
    unknown_req = ChatRequest(
        messages=[Message(role="user", content="hi")],
        model="unknown-nonexistent-model-xyz",
    )
    assert provider.request_budget(unknown_req, context_estimate=100) is None
