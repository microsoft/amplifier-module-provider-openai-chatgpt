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
    assert decision["input_limit_tokens"] > 0
    assert decision["estimated_input_tokens"] < 1000


def test_chatgpt_request_budget_rejects_invalid_context_estimate() -> None:
    provider = ChatGPTProvider(config={"default_model": "gpt-5.6-sol"})
    req = ChatRequest(messages=[Message(role="user", content="hi")])
    with pytest.raises(ValueError, match="nonnegative integer"):
        provider.request_budget(req, context_estimate=-1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        provider.request_budget(req, context_estimate=True)  # type: ignore[arg-type]
