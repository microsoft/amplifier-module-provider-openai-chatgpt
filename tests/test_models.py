"""Tests for models.py — model catalog fetch and conversion."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_get_mock(
    status_code: int,
    json_data: dict | None = None,
    text: str = "",
) -> MagicMock:
    """Return a mock for patching httpx.AsyncClient with a single GET response.

    Args:
        status_code: HTTP status code the mock response reports.
        json_data: If provided, ``resp.json()`` returns this dict.
        text: Value for ``resp.text`` (used for non-200 error body inspection).

    Returns:
        A MagicMock that, when called, returns an async context manager
        whose ``__aenter__`` yields a client where ``client.get`` is an
        AsyncMock returning the mock response.
    """
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.text = text
    if json_data is not None:
        mock_resp.json.return_value = json_data

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    return MagicMock(return_value=mock_client)


def _make_entry(
    slug: str,
    *,
    visibility: str = "visible",
    supported_in_api: bool = True,
    display_name: str | None = None,
    context_window: int = 128000,
    speed_tiers: list[str] | None = None,
) -> dict:
    """Build a minimal model entry dict that matches the API shape."""
    return {
        "slug": slug,
        "display_name": display_name or slug.upper(),
        "context_window": context_window,
        "supported_in_api": supported_in_api,
        "visibility": visibility,
        "additional_speed_tiers": speed_tiers or [],
        "supported_reasoning_levels": [],
        "default_reasoning_level": None,
    }


# ---------------------------------------------------------------------------
# TestFetchModels — fetch_models()
# ---------------------------------------------------------------------------


class TestFetchModels:
    """Verify fetch_models() HTTP behaviour, filtering, and error handling."""

    @pytest.mark.asyncio
    async def test_fetch_models_filters_correctly(self) -> None:
        """Only models with visibility!='hide' AND supported_in_api=True pass through."""
        from amplifier_module_provider_openai_chatgpt.models import fetch_models

        json_data = {
            "models": [
                # Filtered out: visibility == "hide"
                _make_entry("hidden-model", visibility="hide"),
                # Filtered out: supported_in_api == False
                _make_entry("no-api-model", supported_in_api=False),
                # Passes: visible and API-supported
                _make_entry("valid-model"),
            ]
        }

        mock_async_client = _make_get_mock(200, json_data=json_data)

        with patch(
            "amplifier_module_provider_openai_chatgpt.models.httpx.AsyncClient",
            mock_async_client,
        ):
            result = await fetch_models(access_token="tok", account_id="acct")

        assert len(result) == 1
        assert result[0]["slug"] == "valid-model"

    @pytest.mark.asyncio
    async def test_fetch_models_sends_correct_request(self) -> None:
        """GET must target MODELS_ENDPOINT with client_version param and correct headers."""
        from amplifier_module_provider_openai_chatgpt.models import (
            MODELS_CLIENT_VERSION,
            MODELS_ENDPOINT,
            fetch_models,
        )

        mock_async_client = _make_get_mock(200, json_data={"models": []})

        with patch(
            "amplifier_module_provider_openai_chatgpt.models.httpx.AsyncClient",
            mock_async_client,
        ):
            await fetch_models(access_token="test-token", account_id="acct-789")

        mock_client = mock_async_client.return_value
        assert mock_client.get.called

        call = mock_client.get.call_args
        url = call.args[0]
        params = call.kwargs.get("params", {})
        headers = call.kwargs.get("headers", {})

        assert url == MODELS_ENDPOINT
        assert params.get("client_version") == MODELS_CLIENT_VERSION

        assert headers["Authorization"] == "Bearer test-token"
        assert headers["ChatGPT-Account-Id"] == "acct-789"
        assert headers["OpenAI-Beta"] == "responses=v1"
        assert headers["OpenAI-Originator"] == "codex"
        assert headers["accept"] == "application/json"

    @pytest.mark.asyncio
    async def test_fetch_models_raises_on_non_200(self) -> None:
        """Non-200 response raises ValueError containing the status code."""
        from amplifier_module_provider_openai_chatgpt.models import fetch_models

        mock_async_client = _make_get_mock(401, text="Unauthorized request")

        with patch(
            "amplifier_module_provider_openai_chatgpt.models.httpx.AsyncClient",
            mock_async_client,
        ):
            with pytest.raises(ValueError, match="401"):
                await fetch_models(access_token="bad-tok", account_id="acct")


# ---------------------------------------------------------------------------
# TestToModelInfos — to_model_infos()
# ---------------------------------------------------------------------------


class TestToModelInfos:
    """Verify to_model_infos() ModelInfo construction and fast-variant emission."""

    def test_to_model_infos_emits_fast_variant(self) -> None:
        """Entry with 'fast' in additional_speed_tiers produces two ModelInfos."""
        from amplifier_module_provider_openai_chatgpt.models import to_model_infos

        entries = [_make_entry("gpt-5.2", context_window=272000, speed_tiers=["fast"])]
        result = to_model_infos(entries)

        assert len(result) == 2
        ids = [m.id for m in result]
        assert "gpt-5.2" in ids
        assert "gpt-5.2-fast" in ids

        fast = next(m for m in result if m.id == "gpt-5.2-fast")
        assert "(fast)" in fast.display_name

    def test_to_model_infos_preserves_valid_output_limit_for_fast_variants(self) -> None:
        """Raw catalog output limits remain model-specific for both variants."""
        from amplifier_module_provider_openai_chatgpt.models import to_model_infos

        entry = _make_entry("gpt-5.2", context_window=272000, speed_tiers=["fast"])
        entry["max_output_tokens"] = 64_000

        result = to_model_infos([entry])

        assert {model.max_output_tokens for model in result} == {64_000}

    @pytest.mark.parametrize("max_output_tokens", [None, 0, True])
    def test_to_model_infos_uses_fallback_for_absent_or_invalid_output_limit(
        self, max_output_tokens: int | bool | None
    ) -> None:
        """Missing, non-positive, and boolean raw limits use the planning fallback."""
        from amplifier_module_provider_openai_chatgpt.models import (
            DEFAULT_MAX_OUTPUT_TOKENS,
            to_model_infos,
        )

        entry = _make_entry("gpt-5.2", speed_tiers=["fast"])
        if max_output_tokens is not None:
            entry["max_output_tokens"] = max_output_tokens

        result = to_model_infos([entry])

        assert {model.max_output_tokens for model in result} == {
            DEFAULT_MAX_OUTPUT_TOKENS
        }

    def test_to_model_infos_no_fast_when_absent(self) -> None:
        """Entry without 'fast' in speed_tiers produces exactly one ModelInfo."""
        from amplifier_module_provider_openai_chatgpt.models import to_model_infos

        entries = [_make_entry("gpt-4o", context_window=128000)]
        result = to_model_infos(entries)

        assert len(result) == 1
        assert result[0].id == "gpt-4o"

    def test_fallback_first_entry_is_gpt_61_sol(self) -> None:
        """FALLBACK_MODELS first entry must be gpt-6.1-sol (current flagship).

        Load-bearing beyond "which model is listed first": it is also the
        value ChatGPTProvider's "latest" sentinel resolves to when the live
        catalog can't be reached -- see
        test_config_hygiene.py::test_default_model_sentinel_and_fallback_first_entry_match.
        """
        from amplifier_module_provider_openai_chatgpt.models import FALLBACK_MODELS

        assert len(FALLBACK_MODELS) > 0, "FALLBACK_MODELS must not be empty"
        assert FALLBACK_MODELS[0]["slug"] == "gpt-6.1-sol", (
            f"Expected gpt-6.1-sol as first fallback entry, got {FALLBACK_MODELS[0]['slug']!r}"
        )

    def test_fallback_models_round_trip(self) -> None:
        """FALLBACK_MODELS through to_model_infos produces valid ModelInfo objects."""
        from amplifier_core import ModelInfo

        from amplifier_module_provider_openai_chatgpt.models import (
            FALLBACK_MODELS,
            to_model_infos,
        )

        result = to_model_infos(FALLBACK_MODELS)

        assert len(result) > 0
        for m in result:
            assert isinstance(m, ModelInfo)
            assert m.id, f"ModelInfo missing id: {m}"
            assert m.display_name, f"ModelInfo missing display_name: {m}"
            assert m.context_window > 0, f"ModelInfo missing context_window: {m}"
            assert m.max_output_tokens > 0, f"ModelInfo missing max_output_tokens: {m}"


@pytest.mark.parametrize("levels,default,expected", [
    (None, "low", []),
    ([], "low", []),
    ("high", "high", []),
    ([{"effort": "persistent"}, {"effort": "ultra"}], "persistent", []),
    ([None, {}, {"effort": []}, True, "future-mode"], "high", []),
    (["high", "high", {"effort": "max"}], "high", ["high", "max"]),
])
def test_reasoning_metadata_only_exposes_fixed_backend_choices(levels, default, expected):
    from amplifier_module_provider_openai_chatgpt.models import reasoning_efforts, to_model_infos

    entry = _make_entry("account-slug", speed_tiers=["fast"])
    entry.update(supported_reasoning_levels=levels, default_reasoning_level=default,
                 input_modalities=["text", "audio", "video"])
    assert reasoning_efforts(entry) == expected
    rows = to_model_infos([entry])
    assert [row.capabilities for row in rows] == [
        ["reasoning"] if expected else [],
    ] * 2
    assert rows[0].defaults == (
        {"reasoning_effort": default} if default in expected else {}
    )
    rows[0].defaults["reasoning_effort"] = "mutated"
    assert rows[1].defaults.get("reasoning_effort") != "mutated"


@pytest.mark.parametrize("model", [
    "gpt-6.2-astra", "gpt-6.2-astra-fast", "gpt-6.2-sol", "gpt-6.2-sol-fast",
    "gpt-6.3-astra", "gpt-6.3-astra-fast",
])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("levels,default,expected", [
    (["none", "low"], "none", ["low"]),
    ([{"effort": "none"}, {"effort": "low"}], "none", ["low"]),
    (["none"], "none", []),
    (["none", "low"], "low", ["low"]),
])
def test_conversion_omits_no_none_model_choices_and_defaults(
    model, strict, levels, default, expected,
):
    from copy import deepcopy
    from amplifier_module_provider_openai_chatgpt.models import reasoning_efforts, to_model_infos

    entry = _make_entry(model, speed_tiers=["fast"])
    entry.update(supported_reasoning_levels=levels, default_reasoning_level=default,
                 input_modalities=["text"])
    original = deepcopy(entry)
    assert reasoning_efforts(entry) == expected
    rows = to_model_infos([entry], strict=strict)
    for row in rows:  # The legacy synthetic speed row must agree as well.
        assert row.capabilities == (["reasoning"] if expected else [])
        assert row.defaults == ({"reasoning_effort": "low"} if default == "low" else {})
    assert entry == original


@pytest.mark.parametrize("model", [
    "account-model", "gpt-6-astra", "gpt-6.2-astra-preview",
    "gpt-6.3-astra-2026-12-11", "gpt-6.3-astra-pro", "gpt-6.3-astra-ultrafast",
])
def test_no_none_metadata_restriction_does_not_expand_to_unmatched_ids(model):
    from amplifier_module_provider_openai_chatgpt.models import reasoning_efforts, to_model_infos

    entry = _make_entry(model)
    entry.update(supported_reasoning_levels=["none", "low"], default_reasoning_level="none")
    assert reasoning_efforts(entry) == ["none", "low"]
    assert to_model_infos([entry], strict=True)[0].defaults == {"reasoning_effort": "none"}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("slug", [
    "gpt-6-luna",
    "gpt-5.6-luna",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "o4-mini",
    "gpt-6-luna-2026-10-01",
])
def test_fast_tier_models_advertise_fast_and_cheap_capabilities(slug: str, strict: bool) -> None:
    from amplifier_module_provider_openai_chatgpt.models import to_model_infos

    entry = _make_entry(slug, speed_tiers=["fast"])
    rows = to_model_infos([entry], strict=strict)
    base = next(row for row in rows if row.id == slug)
    assert "fast" in base.capabilities
    assert "cheap" in base.capabilities

    # Synthetic priority -fast speed-tier variants do not advertise fast/cheap.
    speed_variant = next(row for row in rows if row.id == f"{slug}-fast")
    assert "fast" not in speed_variant.capabilities
    assert "cheap" not in speed_variant.capabilities


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("slug", [
    "gpt-6.2-sol",
    "gpt-6.2-sol-fast",
    "gpt-6.1-sol",
    "gpt-6.1-sol-fast",
    "gpt-6.3-astra",
    "gpt-6.3-astra-fast",
    "gpt-5.6-terra",
    "gpt-5.5",
    "gpt-6-luna-fast",
])
def test_flagship_and_speed_tier_models_omit_fast_and_cheap_capabilities(
    slug: str, strict: bool,
) -> None:
    from amplifier_module_provider_openai_chatgpt.models import to_model_infos

    entry = _make_entry(slug, speed_tiers=["fast"])
    for row in to_model_infos([entry], strict=strict):
        assert "fast" not in row.capabilities
        assert "cheap" not in row.capabilities


def test_fallback_models_fast_and_cheap_capabilities() -> None:
    from amplifier_module_provider_openai_chatgpt.models import FALLBACK_MODELS, to_model_infos

    by_id = {m.id: m for m in to_model_infos(FALLBACK_MODELS)}
    for fast_id in ("gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini"):
        assert "fast" in by_id[fast_id].capabilities
        assert "cheap" in by_id[fast_id].capabilities
    for non_fast_id in ("gpt-6.1-sol", "gpt-6.1-sol-fast", "gpt-5.6-sol", "gpt-5.6-terra"):
        assert "fast" not in by_id[non_fast_id].capabilities
        assert "cheap" not in by_id[non_fast_id].capabilities
