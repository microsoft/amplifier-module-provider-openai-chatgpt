"""Tests for Track-latest family glob support and family_tracks metadata."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from amplifier_core import llm_errors
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_openai_chatgpt import (
    mount,
    plan_auth,
    provider as provider_module,
)
from amplifier_module_provider_openai_chatgpt._model_listing import (
    is_model_pattern,
    resolve_model_pattern,
)
from amplifier_module_provider_openai_chatgpt.models import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    FALLBACK_MODELS,
)
from amplifier_module_provider_openai_chatgpt.provider import (
    CODEX_MODE,
    ChatGPTProvider,
)

_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture(autouse=True)
def forbid_external_io(monkeypatch):
    """Fail loudly if any test touches real HTTP or credential files."""
    monkeypatch.setattr(
        httpx, "AsyncClient", Mock(side_effect=AssertionError("HTTP must be stubbed"))
    )
    monkeypatch.setattr(
        provider_module,
        "load_tokens",
        Mock(side_effect=AssertionError("Credential reads must be stubbed")),
    )
    monkeypatch.setattr(
        provider_module,
        "refresh_tokens",
        AsyncMock(side_effect=AssertionError("Credential refresh must be stubbed")),
    )
    monkeypatch.setattr(
        provider_module,
        "refresh_tokens_strict",
        AsyncMock(side_effect=AssertionError("Strict refresh must be stubbed")),
    )
    monkeypatch.setattr(
        plan_auth,
        "ensure_tokens",
        AsyncMock(side_effect=AssertionError("Plan authentication must be stubbed")),
    )


def _entry(slug: str, **extra) -> dict:
    return {
        "slug": slug,
        "display_name": f"Display {slug}",
        "visibility": "list",
        "supported_in_api": True,
        "context_window": 272_000,
        "max_output_tokens": 128_000,
        **extra,
    }


def _tokens(mode: str, account: str = "acct-1") -> dict:
    return {
        "auth_mode": mode,
        "access_token": f"token-{account}",
        "account_id": account,
        "expires_at": "2999-01-01T00:00:00+00:00",
    }


def _make_provider(
    mode: str,
    *,
    default_model: str | None = None,
    extra_config: dict | None = None,
    with_tokens: bool = True,
    stub_auth: bool = True,
) -> ChatGPTProvider:
    config: dict = {"auth_mode": mode, "max_retries": 0}
    if default_model is not None:
        config["default_model"] = default_model
    if extra_config:
        config.update(extra_config)
    coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=AsyncMock()))
    p = ChatGPTProvider(
        config,
        coordinator=coordinator,
        tokens=_tokens(mode) if with_tokens else None,
    )
    if stub_auth:
        p._ensure_valid_tokens = AsyncMock()
    return p


def _install_transport(monkeypatch, handler):
    requests: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    def client(**kwargs):
        return _ASYNC_CLIENT(transport=httpx.MockTransport(wrapped), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return requests


def _sse_completed(model: str, text: str = "ok") -> str:
    events = [
        {"type": "response.output_text.delta", "delta": text},
        {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "content": [{"type": "output_text", "text": text}],
            },
        },
        {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "model": model,
                "output": [],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        },
    ]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


# ---------------------------------------------------------------------------
# Pure pattern detection & ranking (_model_listing.py)
# ---------------------------------------------------------------------------


class TestPatternMatchingAndRanking:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("gpt-*-astra", True),
            ("gpt-6.?-astra", True),
            ("gpt-6.[23]-astra", True),
            ("gpt-6.3-astra", False),
            ("latest", False),
            ("", False),
        ],
    )
    def test_is_model_pattern(self, value, expected):
        assert is_model_pattern(value) is expected

    def test_ranks_by_numeric_major_minor_version(self):
        candidates = [
            "gpt-6-astra",
            "gpt-6.2-astra",
            "gpt-6.10-astra",
            "gpt-6.3-astra",
            "gpt-10-astra",
        ]
        assert resolve_model_pattern("gpt-*-astra", candidates) == "gpt-10-astra"
        assert (
            resolve_model_pattern("gpt-6*-astra", candidates) == "gpt-6.10-astra"
        )
        assert (
            resolve_model_pattern("gpt-6.?-astra", candidates) == "gpt-6.3-astra"
        )

    def test_ranks_stable_over_preview_alpha_beta(self):
        candidates = [
            "gpt-6.3-astra-preview",
            "gpt-6.3-astra-alpha",
            "gpt-6.3-astra-beta",
            "gpt-6.3-astra",
        ]
        assert resolve_model_pattern("gpt-6.3-astra*", candidates) == "gpt-6.3-astra"

        # Prerelease token inside the middle segment also loses to stable.
        assert (
            resolve_model_pattern(
                "gpt-*-astra",
                ["gpt-6.3-preview-astra", "gpt-6.3-alpha-astra", "gpt-6.3-astra"],
            )
            == "gpt-6.3-astra"
        )

    def test_ranks_stable_over_higher_version_prerelease(self):
        # A higher-version prerelease must NEVER outrank a stable release.
        assert (
            resolve_model_pattern(
                "gpt-*-astra*",
                ["gpt-6.3-astra", "gpt-6.4-astra-preview", "gpt-7-astra-alpha"],
            )
            == "gpt-6.3-astra"
        )
        assert (
            resolve_model_pattern(
                "gpt-*-astra",
                ["gpt-6.3-astra", "gpt-6.4-preview-astra", "gpt-7-beta-astra"],
            )
            == "gpt-6.3-astra"
        )
        # When only prereleases exist, the higher numeric version still wins.
        assert (
            resolve_model_pattern(
                "gpt-*-astra*",
                ["gpt-6.3-astra-preview", "gpt-6.4-astra-preview"],
            )
            == "gpt-6.4-astra-preview"
        )

    def test_ranks_undated_over_dated_and_newer_date_over_older(self):
        dated_only = [
            "gpt-6.3-astra-2026-10-01",
            "gpt-6.3-astra-2026-11-15",
            "gpt-6.3-astra-2026-11-01",
        ]
        assert (
            resolve_model_pattern("gpt-6.3-astra*", dated_only)
            == "gpt-6.3-astra-2026-11-15"
        )
        with_undated = [*dated_only, "gpt-6.3-astra"]
        assert (
            resolve_model_pattern("gpt-6.3-astra*", with_undated)
            == "gpt-6.3-astra"
        )

    def test_fast_speed_variants_excluded_from_base_family_globs(self):
        assert (
            resolve_model_pattern("gpt-*-astra", ["gpt-6.3-astra-fast"]) is None
        )
        assert (
            resolve_model_pattern("gpt-*-sol", ["gpt-6.2-sol-fast"]) is None
        )
        assert (
            resolve_model_pattern("gpt-*-luna", ["gpt-6-luna-fast"]) is None
        )
        assert (
            resolve_model_pattern(
                "gpt-*-astra", ["gpt-6.3-astra-fast", "gpt-6.2-astra"]
            )
            == "gpt-6.2-astra"
        )

    def test_case_insensitive_preserves_original_casing_and_ignores_glob_candidates(
        self,
    ):
        assert (
            resolve_model_pattern(
                "GPT-*-ASTRA", ["gpt-*-astra", "GpT-6.3-Astra"]
            )
            == "GpT-6.3-Astra"
        )

    def test_character_class_and_unmatched_return_none(self):
        assert (
            resolve_model_pattern(
                "gpt-6.[12]-sol", ["gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.3-sol"]
            )
            == "gpt-6.2-sol"
        )
        assert resolve_model_pattern("gpt-*-nonexistent", ["gpt-6.3-astra"]) is None
        assert resolve_model_pattern("", ["gpt-6.3-astra"]) is None
        assert resolve_model_pattern("   ", ["gpt-6.3-astra"]) is None


# ---------------------------------------------------------------------------
# family_tracks metadata: Plan vs Codex, static vs live, -fast, clearing
# ---------------------------------------------------------------------------


class TestFamilyTracksMetadata:
    def test_pre_discovery_plan_emits_empty_tracks_without_io_or_auth(self):
        p = _make_provider(plan_auth.MODE, with_tokens=False, stub_auth=False)
        info = p.get_model_list_info()
        assert info["family_tracks"] == []
        assert info["request_reasoning_efforts"] == {}
        httpx.AsyncClient.assert_not_called()

    def test_pre_discovery_codex_resolves_static_fallback_without_io_or_auth(self):
        p = _make_provider(CODEX_MODE, with_tokens=False, stub_auth=False)
        info = p.get_model_list_info()
        assert info["request_reasoning_efforts"] == {}
        assert info["family_tracks"] == [
            {
                "id": "latest",
                "family": "latest",
                "display_name": "Latest ChatGPT",
                "resolved_model": FALLBACK_MODELS[0]["slug"],
                "source": "static",
            },
            {
                "id": "gpt-*-sol",
                "family": "sol",
                "display_name": "Latest Sol",
                "resolved_model": "gpt-6.1-sol",
                "source": "static",
            },
            {
                "id": "gpt-*-luna",
                "family": "luna",
                "display_name": "Latest Luna",
                "resolved_model": "gpt-6-luna",
                "source": "static",
            },
        ]
        # No Astra model exists in FALLBACK_MODELS -> must be omitted (never empty resolved_model).
        assert all(t["family"] != "astra" for t in info["family_tracks"])
        assert all(t["resolved_model"] for t in info["family_tracks"])
        httpx.AsyncClient.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_live_discovery_populates_live_tracks_and_excludes_fast_variants(
        self, monkeypatch, mode
    ):
        entries = [
            _entry("gpt-6-astra"),
            _entry("gpt-6.2-astra"),
            _entry("gpt-6.3-astra", supported_reasoning_levels=["low", "high", "max"]),
            _entry("gpt-6.3-astra-fast", supported_reasoning_levels=["low"]),
            _entry("gpt-6.1-sol"),
            _entry("gpt-6.2-sol", supported_reasoning_levels=["medium", "high"]),
            _entry("gpt-6.2-sol-fast"),
            _entry("gpt-6-luna", supported_reasoning_levels=["low", "medium"]),
        ]
        _install_transport(
            monkeypatch, lambda _: httpx.Response(200, json={"models": entries})
        )
        p = _make_provider(mode)
        await p.list_models()

        info = p.get_model_list_info()
        assert info["family_tracks"] == [
            {
                "id": "latest",
                "family": "latest",
                "display_name": "Latest ChatGPT",
                "resolved_model": "gpt-6.3-astra",
                "source": "live",
            },
            {
                "id": "gpt-*-astra",
                "family": "astra",
                "display_name": "Latest Astra",
                "resolved_model": "gpt-6.3-astra",
                "source": "live",
            },
            {
                "id": "gpt-*-sol",
                "family": "sol",
                "display_name": "Latest Sol",
                "resolved_model": "gpt-6.2-sol",
                "source": "live",
            },
            {
                "id": "gpt-*-luna",
                "family": "luna",
                "display_name": "Latest Luna",
                "resolved_model": "gpt-6-luna",
                "source": "live",
            },
        ]
        efforts = info["request_reasoning_efforts"]
        assert efforts["latest"] == ["low", "high", "max"]
        assert efforts["gpt-*-astra"] == ["low", "high", "max"]
        assert efforts["gpt-*-sol"] == ["medium", "high"]
        assert efforts["gpt-*-luna"] == ["low", "medium"]

        # Detached lists: mutating one key must not affect any sibling or later call.
        efforts["gpt-*-astra"].append("ultra")
        efforts["latest"].clear()
        fresh = p.get_model_list_info()["request_reasoning_efforts"]
        assert fresh["gpt-*-astra"] == ["low", "high", "max"]
        assert fresh["latest"] == ["low", "high", "max"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_fast_only_astra_never_matches_gpt_star_astra_track(
        self, monkeypatch, mode
    ):
        entries = [
            _entry("gpt-6.3-astra-fast", supported_reasoning_levels=["high"]),
            _entry("gpt-6.2-sol", supported_reasoning_levels=["medium"]),
        ]
        _install_transport(
            monkeypatch, lambda _: httpx.Response(200, json={"models": entries})
        )
        p = _make_provider(mode)
        await p.list_models()
        info = p.get_model_list_info()
        tracks_by_id = {t["id"]: t for t in info["family_tracks"]}

        assert "gpt-*-astra" not in tracks_by_id
        assert "gpt-*-astra" not in info["request_reasoning_efforts"]
        assert tracks_by_id["gpt-*-sol"]["resolved_model"] == "gpt-6.2-sol"
        # Codex skips -fast variant for "latest"; Plan takes first non-superseded model.
        expected_latest = (
            "gpt-6.3-astra-fast" if mode == plan_auth.MODE else "gpt-6.2-sol"
        )
        assert tracks_by_id["latest"]["resolved_model"] == expected_latest

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_failed_and_empty_list_models_clear_live_tracks(
        self, monkeypatch, mode
    ):
        responses = [
            httpx.Response(
                200,
                json={
                    "models": [
                        _entry("gpt-6.3-astra", supported_reasoning_levels=["high"]),
                        _entry("gpt-6.2-sol", supported_reasoning_levels=["medium"]),
                    ]
                },
            ),
            httpx.Response(200, json={"models": []}),
            httpx.Response(
                200,
                json={
                    "models": [
                        _entry("gpt-6.3-astra", supported_reasoning_levels=["high"]),
                    ]
                },
            ),
            httpx.Response(503, json={"detail": "unavailable"}),
        ]
        _install_transport(monkeypatch, lambda _: responses.pop(0))
        p = _make_provider(mode)

        # 1. Live discovery succeeds -> live tracks + efforts present.
        await p.list_models()
        info = p.get_model_list_info()
        assert any(t["id"] == "gpt-*-astra" and t["source"] == "live" for t in info["family_tracks"])
        assert info["request_reasoning_efforts"]["gpt-*-astra"] == ["high"]

        # 2. Successful empty catalog clears live tracks & efforts (no static fabrication).
        assert await p.list_models() == []
        empty_info = p.get_model_list_info()
        assert empty_info["family_tracks"] == []
        assert empty_info["request_reasoning_efforts"] == {}

        # 3. Re-populate live tracks.
        await p.list_models()
        assert any(t["id"] == "gpt-*-astra" for t in p.get_model_list_info()["family_tracks"])

        # 4. Failed list_models() clears live tracks & efforts.
        with pytest.raises(llm_errors.ProviderUnavailableError):
            await p.list_models()
        after_fail = p.get_model_list_info()
        assert after_fail["request_reasoning_efforts"] == {}
        assert all(t["source"] != "live" for t in after_fail["family_tracks"])
        assert all(t["id"] != "gpt-*-astra" for t in after_fail["family_tracks"])
        if mode == plan_auth.MODE:
            assert after_fail["family_tracks"] == []
        else:
            assert all(t["source"] == "static" for t in after_fail["family_tracks"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_live_tracks_bound_to_account_and_ttl(self, monkeypatch, mode):
        _install_transport(
            monkeypatch,
            lambda _: httpx.Response(
                200,
                json={"models": [_entry("gpt-6.3-astra", supported_reasoning_levels=["high"])]},
            ),
        )
        p = _make_provider(mode)
        await p.list_models()
        assert any(t["source"] == "live" for t in p.get_model_list_info()["family_tracks"])

        # Account swap invalidates live observation.
        p._tokens["account_id"] = "other-account"
        swapped = p.get_model_list_info()
        assert all(t["source"] != "live" for t in swapped["family_tracks"])
        assert swapped["request_reasoning_efforts"] == {}

        # Restoring account restores observation while within TTL.
        p._tokens["account_id"] = "acct-1"
        assert any(t["source"] == "live" for t in p.get_model_list_info()["family_tracks"])

        # Expired TTL invalidates live observation.
        p._models_cache_ttl = 0
        expired = p.get_model_list_info()
        assert all(t["source"] != "live" for t in expired["family_tracks"])
        assert expired["request_reasoning_efforts"] == {}

    @pytest.mark.asyncio
    async def test_custom_glob_default_model_gets_live_reasoning_efforts(
        self, monkeypatch
    ):
        _install_transport(
            monkeypatch,
            lambda _: httpx.Response(
                200,
                json={
                    "models": [
                        _entry("gpt-6.3-astra", supported_reasoning_levels=["low", "max"])
                    ]
                },
            ),
        )
        p = _make_provider(CODEX_MODE, default_model="gpt-6.?-astra")
        await p.list_models()
        efforts = p.get_model_list_info()["request_reasoning_efforts"]
        assert efforts["gpt-6.?-astra"] == ["low", "max"]


# ---------------------------------------------------------------------------
# Session-pinned runtime resolution & fail-closed guarantees
# ---------------------------------------------------------------------------


class TestRuntimeResolutionAndPinning:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_mount_with_glob_default_model_performs_zero_io(self, mode):
        coordinator = SimpleNamespace(mount=AsyncMock())
        close_fn = await mount(
            coordinator,
            config={"auth_mode": mode, "default_model": "gpt-*-astra"},
        )
        assert callable(close_fn)
        coordinator.mount.assert_awaited_once()
        mounted = coordinator.mount.await_args.args[1]
        assert mounted.default_model == "gpt-*-astra"
        assert mounted._resolved_default_model is None
        assert mounted._resolved_model_patterns == {}
        httpx.AsyncClient.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_default_model_glob_resolves_lazily_and_pins_for_session(
        self, monkeypatch, mode, caplog
    ):
        catalog_models = [
            _entry("gpt-6.2-astra"),
            _entry("gpt-6.3-astra"),
            _entry("gpt-6.3-astra-fast"),
            _entry("gpt-6.3-astra-preview"),
        ]
        sent_bodies: list[dict] = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"models": catalog_models})
            body = json.loads(request.content)
            sent_bodies.append(body)
            return httpx.Response(200, text=_sse_completed(body["model"]))

        requests = _install_transport(monkeypatch, handle)
        p = _make_provider(mode, default_model="gpt-*-astra")

        with caplog.at_level(logging.INFO):
            await p.complete(ChatRequest(messages=[Message(role="user", content="first")]))
            # Mutate backend catalog and expire catalog cache: session pin must hold!
            catalog_models.append(_entry("gpt-6.4-astra"))
            p._models_cache = (time.monotonic() - 99999, p._models_cache[1])
            await p.complete(ChatRequest(messages=[Message(role="user", content="second")]))

        assert [b["model"] for b in sent_bodies] == ["gpt-6.3-astra", "gpt-6.3-astra"]
        assert p.default_model == "gpt-*-astra"
        assert p._resolved_default_model == "gpt-6.3-astra"
        assert p._resolved_model_patterns["gpt-*-astra"] == "gpt-6.3-astra"
        assert p.get_info().defaults["model"] == "gpt-6.3-astra"
        # Only ONE GET /models across both completions.
        assert [r.method for r in requests] == ["GET", "POST", "POST"]
        # Exactly one INFO log line for the pattern resolution.
        info_logs = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.INFO and "gpt-*-astra" in r.getMessage()
        ]
        assert len(info_logs) == 1

        # Verify hooks received concrete resolved model, never the glob.
        emitted = [
            (call.args[0], call.args[1])
            for call in p._coordinator.hooks.emit.await_args_list
        ]
        req_events = [data for name, data in emitted if name == "llm:request"]
        assert [ev["model"] for ev in req_events] == ["gpt-6.3-astra", "gpt-6.3-astra"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_per_request_model_and_kwargs_model_globs_and_latest(
        self, monkeypatch, mode
    ):
        catalog_models = [
            _entry("gpt-6.3-astra"),
            _entry("gpt-6.2-sol"),
            _entry("gpt-6-luna"),
        ]
        sent_models: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"models": catalog_models})
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        requests = _install_transport(monkeypatch, handle)
        p = _make_provider(mode, default_model="gpt-6.1-sol")

        req_glob = ChatRequest(
            messages=[Message(role="user", content="via request.model")],
            model="gpt-*-astra",
        )
        await p.complete(req_glob)
        # Caller's ChatRequest must not be mutated.
        assert req_glob.model == "gpt-*-astra"

        # Via kwargs["model"] glob.
        await p.complete(
            ChatRequest(messages=[Message(role="user", content="via kwargs")]),
            model="gpt-*-sol",
        )

        # Via request_options={"model": ...} glob.
        await p.complete(
            ChatRequest(messages=[Message(role="user", content="via options")]),
            request_options={"model": "gpt-*-luna"},
        )

        # Via per-request "latest" sentinel when default_model is concrete.
        await p.complete(
            ChatRequest(
                messages=[Message(role="user", content="via request latest")],
                model="latest",
            )
        )

        assert sent_models == [
            "gpt-6.3-astra",
            "gpt-6.2-sol",
            "gpt-6-luna",
            "gpt-6.3-astra",
        ]
        # Catalog fetched only once and reused across all four resolutions.
        assert [r.method for r in requests] == ["GET", "POST", "POST", "POST", "POST"]
        assert p.default_model == "gpt-6.1-sol"
        assert p._resolved_model_patterns == {
            "gpt-*-astra": "gpt-6.3-astra",
            "gpt-*-sol": "gpt-6.2-sol",
            "gpt-*-luna": "gpt-6-luna",
            "latest": "gpt-6.3-astra",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_concrete_model_passes_through_with_zero_extra_network_calls(
        self, monkeypatch, mode
    ):
        sent_models: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST", "Concrete model must never fetch /models"
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        requests = _install_transport(monkeypatch, handle)

        # Concrete default_model.
        p1 = _make_provider(mode, default_model="gpt-6.2-sol")
        await p1.complete(ChatRequest(messages=[Message(role="user", content="hi")]))

        # Concrete request.model even when default_model is "latest" or an unmatched glob.
        p2 = _make_provider(mode, default_model="latest")
        await p2.complete(
            ChatRequest(
                messages=[Message(role="user", content="hi")],
                model="gpt-6.3-astra",
            )
        )

        p3 = _make_provider(mode, default_model="gpt-*-nonexistent")
        await p3.complete(
            ChatRequest(messages=[Message(role="user", content="hi")]),
            model="gpt-6-luna",
        )

        assert sent_models == ["gpt-6.2-sol", "gpt-6.3-astra", "gpt-6-luna"]
        assert [r.method for r in requests] == ["POST", "POST", "POST"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    @pytest.mark.parametrize("source", ["default", "request", "kwargs", "extra"])
    async def test_unmatched_glob_fails_closed_never_sending_wildcard(
        self, monkeypatch, mode, source
    ):
        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200, json={"models": [_entry("gpt-6.2-sol"), _entry("gpt-6-luna")]}
                )
            raise AssertionError("Unmatched glob must NEVER POST to the backend")

        requests = _install_transport(monkeypatch, handle)
        default_model = "gpt-*-astra" if source == "default" else "gpt-6.2-sol"
        extra_config = (
            {"extra_request_params": {"model": "gpt-*-astra"}}
            if source == "extra"
            else None
        )
        p = _make_provider(mode, default_model=default_model, extra_config=extra_config)

        req = ChatRequest(
            messages=[Message(role="user", content="hi")],
            model="gpt-*-astra" if source == "request" else None,
        )
        kwargs = {"model": "gpt-*-astra"} if source == "kwargs" else {}

        with pytest.raises(llm_errors.InvalidRequestError) as exc_info:
            await p.complete(req, **kwargs)

        err = exc_info.value
        assert err.retryable is False
        assert err.status_code == 400
        assert err.provider == "openai-chatgpt"
        assert "gpt-*-astra" in str(err)
        assert all(r.method == "GET" for r in requests)
        assert "gpt-*-astra" not in p._resolved_model_patterns

    def test_build_payload_direct_call_fails_closed_on_unresolved_glob(self):
        p = _make_provider(CODEX_MODE, default_model="gpt-*-astra")
        with pytest.raises(llm_errors.InvalidRequestError) as exc_info:
            p._build_payload(ChatRequest(messages=[Message(role="user", content="hi")]))
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_concurrent_pattern_resolution_fetches_catalog_once(
        self, monkeypatch
    ):
        get_count = 0
        started = asyncio.Event()
        release = asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            nonlocal get_count
            if request.method == "GET":
                get_count += 1
                started.set()
                await release.wait()
                return httpx.Response(200, json={"models": [_entry("gpt-6.3-astra")]})
            raise AssertionError("unexpected POST")

        _install_transport(monkeypatch, handle)
        p = _make_provider(CODEX_MODE, default_model="gpt-*-astra")

        t1 = asyncio.create_task(p._resolve_model_pattern("gpt-*-astra"))
        await started.wait()
        t2 = asyncio.create_task(p._resolve_model_pattern("gpt-*-astra"))
        await asyncio.sleep(0)
        release.set()
        r1, r2 = await asyncio.gather(t1, t2)

        assert r1 == r2 == "gpt-6.3-astra"
        assert get_count == 1

    @pytest.mark.asyncio
    async def test_reuses_live_list_models_without_second_get_and_fails_closed_when_empty(
        self, monkeypatch
    ):
        catalogs = [
            {"models": [_entry("gpt-6.3-astra")]},
            {"models": []},
        ]

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json=catalogs.pop(0))
            body = json.loads(request.content)
            return httpx.Response(200, text=_sse_completed(body["model"]))

        requests = _install_transport(monkeypatch, handle)
        p = _make_provider(CODEX_MODE, default_model="gpt-*-astra")

        await p.list_models()
        await p.complete(ChatRequest(messages=[Message(role="user", content="hi")]))
        assert [r.method for r in requests] == ["GET", "POST"]

        # Second provider whose live list_models() returned empty must fail closed
        # rather than silently falling back to FALLBACK_MODELS.
        p2 = _make_provider(CODEX_MODE, default_model="gpt-*-sol")
        assert await p2.list_models() == []
        with pytest.raises(llm_errors.InvalidRequestError) as exc_info:
            await p2.complete(ChatRequest(messages=[Message(role="user", content="hi")]))
        assert exc_info.value.retryable is False

    @pytest.mark.asyncio
    async def test_unauthenticated_glob_resolution_codex_fallback_vs_plan_auth_error(
        self, monkeypatch
    ):
        auth_err = llm_errors.AuthenticationError(
            "Sign in required", provider="openai-chatgpt", retryable=False
        )

        # Codex: falls back to FALLBACK_MODELS for matching family; fails closed for unmatched.
        codex = _make_provider(CODEX_MODE, default_model="gpt-*-sol", with_tokens=False)
        codex._ensure_valid_tokens = AsyncMock(side_effect=auth_err)
        assert await codex._resolve_default_model() == "gpt-6.1-sol"

        codex_unmatched = _make_provider(
            CODEX_MODE, default_model="gpt-*-astra", with_tokens=False
        )
        codex_unmatched._ensure_valid_tokens = AsyncMock(side_effect=auth_err)
        with pytest.raises(llm_errors.InvalidRequestError) as exc_info:
            await codex_unmatched._resolve_default_model()
        assert exc_info.value.retryable is False

        # Plan: never invents fallback models; AuthenticationError propagates.
        plan = _make_provider(plan_auth.MODE, default_model="gpt-*-sol", with_tokens=False)
        plan._ensure_valid_tokens = AsyncMock(side_effect=auth_err)
        with pytest.raises(llm_errors.AuthenticationError):
            await plan._resolve_default_model()

    def test_request_budget_supports_glob_synchronously_without_io(self):
        codex = _make_provider(
            CODEX_MODE, default_model="gpt-*-sol", with_tokens=False, stub_auth=False
        )
        budget = codex.request_budget(
            ChatRequest(messages=[Message(role="user", content="hi")]),
            context_estimate=100,
        )
        assert isinstance(budget, dict)
        assert budget["context_window_tokens"] == 272_000

        # Plan mode never fabricates fallback limits before live discovery.
        plan = _make_provider(
            plan_auth.MODE, default_model="gpt-*-sol", with_tokens=False, stub_auth=False
        )
        assert (
            plan.request_budget(
                ChatRequest(messages=[Message(role="user", content="hi")]),
                context_estimate=100,
            )
            is None
        )
        httpx.AsyncClient.assert_not_called()

    @pytest.mark.asyncio
    async def test_pattern_resolution_consistent_before_and_after_list_models_including_fast(
        self, monkeypatch
    ):
        entries = [
            _entry("gpt-6.2-sol", additional_speed_tiers=["fast"]),
            _entry("gpt-6.3-astra", additional_speed_tiers=["fast"]),
        ]
        _install_transport(
            monkeypatch, lambda _: httpx.Response(200, json={"models": entries})
        )

        # Without list_models() first (resolves via _get_catalog_outcome live fetch).
        p_direct = _make_provider(CODEX_MODE)
        assert await p_direct._resolve_model_pattern("gpt-*-sol-fast") == "gpt-6.2-sol-fast"
        assert await p_direct._resolve_model_pattern("gpt-*-sol") == "gpt-6.2-sol"

        # With list_models() first (resolves via live discovery): identical results,
        # while list_models() itself still returns only literal slugs and base tracks
        # exclude -fast.
        p_after = _make_provider(CODEX_MODE)
        listed = await p_after.list_models()
        assert [m.id for m in listed] == ["gpt-6.2-sol", "gpt-6.3-astra"]
        assert await p_after._resolve_model_pattern("gpt-*-sol-fast") == "gpt-6.2-sol-fast"
        assert await p_after._resolve_model_pattern("gpt-*-sol") == "gpt-6.2-sol"
        tracks = {t["id"]: t["resolved_model"] for t in p_after.get_model_list_info()["family_tracks"]}
        assert tracks["gpt-*-sol"] == "gpt-6.2-sol"
        assert tracks["gpt-*-astra"] == "gpt-6.3-astra"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    @pytest.mark.parametrize("pattern", ["gpt-*-sol", "gpt-*-astra", "latest"])
    async def test_direct_completion_against_http_200_empty_catalog_fails_closed(
        self, monkeypatch, mode, pattern
    ):
        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"models": []})
            raise AssertionError("Empty live catalog must NEVER send a POST")

        requests = _install_transport(monkeypatch, handle)
        p = _make_provider(mode, default_model=pattern)

        with pytest.raises(llm_errors.InvalidRequestError) as exc_info:
            await p.complete(ChatRequest(messages=[Message(role="user", content="hi")]))

        err = exc_info.value
        assert err.retryable is False
        assert err.status_code == 400
        assert err.provider == "openai-chatgpt"
        assert [r.method for r in requests] == ["GET"]
        assert p._resolved_default_model is None
        assert p._resolved_model_patterns == {}

    @pytest.mark.asyncio
    async def test_transient_models_outage_codex_does_not_pin_and_unmatched_is_retryable(
        self, monkeypatch
    ):
        # 1. Unmatched pattern (gpt-*-astra) on 503 outage -> retryable ProviderUnavailableError
        # (never a non-retryable 400 InvalidRequestError) and never pins anything.
        catalog_responses: list[httpx.Response] = [
            httpx.Response(503, json={"detail": "temporarily unavailable"}),
            httpx.Response(200, json={"models": [_entry("gpt-6.3-astra")]}),
        ]
        sent_models: list[str] = []

        def handle_astra(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return catalog_responses.pop(0)
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle_astra)
        p_astra = _make_provider(CODEX_MODE, default_model="gpt-*-astra")

        with pytest.raises(llm_errors.ProviderUnavailableError) as exc_info:
            await p_astra.complete(ChatRequest(messages=[Message(role="user", content="first")]))
        assert exc_info.value.retryable is True
        assert p_astra._models_cache is None
        assert p_astra._resolved_default_model is None
        assert p_astra._resolved_model_patterns == {}

        # Once /models recovers, the next call resolves and pins the live Astra model.
        await p_astra.complete(ChatRequest(messages=[Message(role="user", content="second")]))
        assert sent_models == ["gpt-6.3-astra"]
        assert p_astra._resolved_default_model == "gpt-6.3-astra"

        # 2. Matching fallback pattern (gpt-*-sol) on network outage: uses temporary
        # fallback WITHOUT pinning, then pins live gpt-6.2-sol once /models recovers.
        sol_attempts = 0
        sol_sent: list[str] = []

        def handle_sol(request: httpx.Request) -> httpx.Response:
            nonlocal sol_attempts
            if request.method == "GET":
                sol_attempts += 1
                if sol_attempts == 1:
                    raise httpx.ConnectError("transient outage", request=request)
                return httpx.Response(200, json={"models": [_entry("gpt-6.2-sol")]})
            body = json.loads(request.content)
            sol_sent.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle_sol)
        p_sol = _make_provider(CODEX_MODE, default_model="gpt-*-sol")

        await p_sol.complete(ChatRequest(messages=[Message(role="user", content="during outage")]))
        assert sol_sent == ["gpt-6.1-sol"]
        assert p_sol._models_cache is None
        assert p_sol._resolved_default_model is None
        assert p_sol._resolved_model_patterns == {}

        await p_sol.complete(ChatRequest(messages=[Message(role="user", content="after recovery")]))
        assert sol_sent == ["gpt-6.1-sol", "gpt-6.2-sol"]
        assert p_sol._resolved_default_model == "gpt-6.2-sol"
        assert p_sol._resolved_model_patterns["gpt-*-sol"] == "gpt-6.2-sol"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_live_discovery_limits_override_static_and_unresolved_glob_omits_get_info_limits(
        self, monkeypatch, mode
    ):
        # Before discovery or pinning, get_info() omits guessed static limits for an
        # unresolved glob default_model in BOTH Codex and Plan modes.
        p = _make_provider(mode, default_model="gpt-*-sol")
        before = p.get_info().defaults
        assert "context_window" not in before
        assert "max_output_tokens" not in before

        # Live discovery returns limits differing from static FALLBACK_MODELS (272K / 128K).
        _install_transport(
            monkeypatch,
            lambda _: httpx.Response(
                200,
                json={
                    "models": [
                        _entry(
                            "gpt-6.1-sol",
                            context_window=512_000,
                            max_output_tokens=64_000,
                        ),
                    ]
                },
            ),
        )
        await p.list_models()

        after = p.get_info().defaults
        assert after["context_window"] == 512_000
        assert after["max_output_tokens"] == 64_000

        budget = p.request_budget(
            ChatRequest(messages=[Message(role="user", content="hi")]),
            context_estimate=100,
        )
        assert budget is not None
        assert budget["context_window_tokens"] == 512_000
        assert budget["max_output_tokens"] == 64_000

        # Concrete default_model also picks up fresher live-discovered limits.
        p_concrete = _make_provider(mode, default_model="gpt-6.1-sol")
        await p_concrete.list_models()
        assert p_concrete.get_info().defaults["context_window"] == 512_000
        assert p_concrete.get_info().defaults["max_output_tokens"] == 64_000
        concrete_budget = p_concrete.request_budget(
            ChatRequest(messages=[Message(role="user", content="hi")]),
            context_estimate=100,
        )
        assert concrete_budget is not None
        assert concrete_budget["context_window_tokens"] == 512_000
        assert concrete_budget["max_output_tokens"] == 64_000

    @pytest.mark.asyncio
    async def test_request_budget_per_request_latest_with_concrete_default(
        self, monkeypatch
    ):
        entries = [
            _entry("gpt-6.3-astra", context_window=500_000, max_output_tokens=64_000),
            _entry("gpt-5.4", context_window=272_000, max_output_tokens=128_000),
        ]

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"models": entries})
            body = json.loads(request.content)
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle)
        p = _make_provider(CODEX_MODE, default_model="gpt-5.4")

        req_latest = ChatRequest(
            messages=[Message(role="user", content="hi")], model="latest"
        )
        # Before "latest" is pinned, must return None -- NEVER the concrete default's 272K!
        assert p.request_budget(req_latest, context_estimate=100) is None
        # Default request still reports gpt-5.4's limits.
        default_budget = p.request_budget(
            ChatRequest(messages=[Message(role="user", content="hi")]),
            context_estimate=100,
        )
        assert default_budget is not None
        assert default_budget["context_window_tokens"] == 272_000

        # Resolve and pin per-request "latest" via complete().
        await p.complete(req_latest)
        assert p._resolved_model_patterns["latest"] == "gpt-6.3-astra"
        assert p._resolved_default_model is None

        # Now request_budget(model="latest") uses the pinned target's live limits (500K / 64K).
        latest_budget = p.request_budget(req_latest, context_estimate=100)
        assert latest_budget is not None
        assert latest_budget["context_window_tokens"] == 500_000
        assert latest_budget["max_output_tokens"] == 64_000

    @pytest.mark.asyncio
    async def test_extra_request_params_model_fast_glob_normalizes_and_aligns_hooks(
        self, monkeypatch
    ):
        sent_bodies: list[dict] = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            _entry("gpt-6.3-astra", additional_speed_tiers=["fast"]),
                        ]
                    },
                )
            body = json.loads(request.content)
            sent_bodies.append(body)
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle)
        # Unused unmatched default glob must NOT fail when extra_request_params["model"] wins.
        p = _make_provider(
            CODEX_MODE,
            default_model="gpt-*-nonexistent",
            extra_config={"extra_request_params": {"model": "gpt-*-astra-fast"}},
        )

        await p.complete(ChatRequest(messages=[Message(role="user", content="fast")]))

        assert len(sent_bodies) == 1
        assert sent_bodies[0]["model"] == "gpt-6.3-astra"
        assert sent_bodies[0]["service_tier"] == "priority"

        emitted = [
            (call.args[0], call.args[1])
            for call in p._coordinator.hooks.emit.await_args_list
        ]
        req_events = [data for name, data in emitted if name == "llm:request"]
        resp_events = [data for name, data in emitted if name == "llm:response"]
        assert [ev["model"] for ev in req_events] == ["gpt-6.3-astra"]
        assert [ev["model"] for ev in resp_events] == ["gpt-6.3-astra"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_concrete_extra_request_params_model_succeeds_with_unmatched_default_glob(
        self, monkeypatch, mode
    ):
        sent_models: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST", "Concrete extra model must not fetch /models"
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        requests = _install_transport(monkeypatch, handle)
        p = _make_provider(
            mode,
            default_model="gpt-*-nonexistent",
            extra_config={"extra_request_params": {"model": "gpt-6.3-astra"}},
        )
        await p.complete(ChatRequest(messages=[Message(role="user", content="hi")]))
        assert sent_models == ["gpt-6.3-astra"]
        assert [r.method for r in requests] == ["POST"]

    @pytest.mark.asyncio
    async def test_login_clears_pins_and_discards_in_flight_pre_login_catalog_and_discovery(
        self, monkeypatch
    ):
        # 1. Established pins cleared by login().
        acct1_catalog = [_entry("gpt-6.2-astra")]
        acct2_catalog = [_entry("gpt-6.3-astra")]
        sent_models: list[str] = []

        def handle_seq(request: httpx.Request) -> httpx.Response:
            auth_header = request.headers.get("authorization", "")
            if request.method == "GET":
                models = acct2_catalog if "acct-2" in auth_header else acct1_catalog
                return httpx.Response(200, json={"models": models})
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle_seq)
        monkeypatch.setattr(provider_module, "load_tokens", Mock(return_value=None))
        monkeypatch.setattr(
            provider_module,
            "oauth_login",
            AsyncMock(return_value=_tokens(CODEX_MODE, account="acct-2")),
        )

        p = _make_provider(CODEX_MODE, default_model="gpt-*-astra")
        await p.complete(ChatRequest(messages=[Message(role="user", content="acct1")]))
        assert p._resolved_default_model == "gpt-6.2-astra"
        assert p._resolved_model_patterns == {"gpt-*-astra": "gpt-6.2-astra"}

        await p.login()
        assert p._resolved_default_model is None
        assert p._resolved_model_patterns == {}
        assert p._models_cache is None
        assert p._discovered_models is None

        await p.complete(ChatRequest(messages=[Message(role="user", content="acct2")]))
        assert sent_models == ["gpt-6.2-astra", "gpt-6.3-astra"]
        assert p._resolved_default_model == "gpt-6.3-astra"

        # 2. login() racing with an in-flight catalog fetch / pattern resolution AND
        #    in-flight list_models(): stale pre-login results must NEVER poison post-login state.
        in_flight_acct1 = 0
        both_started = asyncio.Event()
        release = asyncio.Event()

        async def handle_race(request: httpx.Request) -> httpx.Response:
            nonlocal in_flight_acct1
            auth_header = request.headers.get("authorization", "")
            if request.method == "GET" and "acct-1" in auth_header:
                in_flight_acct1 += 1
                if in_flight_acct1 == 2:
                    both_started.set()
                await release.wait()
                return httpx.Response(200, json={"models": [_entry("gpt-6.2-astra")]})
            if request.method == "GET":
                return httpx.Response(200, json={"models": [_entry("gpt-6.3-astra")]})
            body = json.loads(request.content)
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle_race)
        p_race = _make_provider(CODEX_MODE, default_model="gpt-*-astra")

        resolve_task = asyncio.create_task(p_race._resolve_default_model())
        list_task = asyncio.create_task(p_race.list_models())
        await both_started.wait()

        # Login switches to acct-2 while both acct-1 fetches are in flight.
        await p_race.login()

        # Release both stale acct-1 responses.
        release.set()
        await asyncio.gather(resolve_task, list_task)

        # Neither cache, discovery snapshot, nor session pin was polluted by acct-1.
        assert p_race._models_cache is None
        assert p_race._discovered_models is None
        assert p_race._resolved_default_model is None
        assert p_race._resolved_model_patterns == {}

        # Post-login resolution fetches acct-2's live catalog and pins gpt-6.3-astra.
        assert await p_race._resolve_default_model() == "gpt-6.3-astra"
        assert p_race._resolved_default_model == "gpt-6.3-astra"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    @pytest.mark.parametrize("source", ["default", "request", "options"])
    async def test_media_guard_refuses_unresolved_glob_pattern(self, mode, source):
        witness = SimpleNamespace(version=1, validate=Mock(return_value={"valid": True}))
        p = _make_provider(
            mode,
            default_model="gpt-*-astra" if source == "default" else "gpt-6.1-sol",
        )
        p._coordinator = SimpleNamespace(
            hooks=SimpleNamespace(emit=AsyncMock()),
            get_capability=lambda ns: witness if ns == "experimental.media.v1" else None,
        )
        req = ChatRequest(
            messages=[
                Message(
                    role="user",
                    content="look",
                    metadata={"experimental.media.v1": {"refs": []}},
                )
            ],
            model="gpt-*-astra" if source == "request" else None,
        )
        kwargs = (
            {"request_options": {"model": "gpt-*-astra"}} if source == "options" else {}
        )

        with pytest.raises(llm_errors.InvalidRequestError) as exc_info:
            await p.complete(req, **kwargs)

        assert exc_info.value.retryable is False
        witness.validate.assert_not_called()
        httpx.AsyncClient.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_media_guard_concrete_override_succeeds_with_unmatched_default_glob(
        self, monkeypatch, mode
    ):
        witness = SimpleNamespace(version=1, validate=Mock(return_value={"valid": True}))
        sent_models: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST", "Concrete media override must not fetch /models"
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle)
        p = _make_provider(mode, default_model="gpt-*-nonexistent")
        p._coordinator = SimpleNamespace(
            hooks=SimpleNamespace(emit=AsyncMock()),
            get_capability=lambda ns: witness if ns == "experimental.media.v1" else None,
        )
        req = ChatRequest(
            messages=[
                Message(
                    role="user",
                    content="look",
                    metadata={"experimental.media.v1": {"refs": []}},
                )
            ],
            model="gpt-6.1-sol",
        )
        await p.complete(req, request_options={"model": "gpt-6.1-sol"})
        assert sent_models == ["gpt-6.1-sol"]
        assert witness.validate.call_count >= 1


class TestRound2ReviewRegressions:
    """Surgical regression tests for PR #42 Round-2 review findings."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    @pytest.mark.parametrize("call_order", ["complete_then_list", "list_then_complete"])
    async def test_official_shape_rows_omitting_max_output_tokens_retain_limits_both_orders(
        self, monkeypatch, mode, call_order
    ):
        official_row = {
            "slug": "gpt-6.3-astra",
            "display_name": "GPT-6.3 Astra",
            "visibility": "list",
            "supported_in_api": True,
            "context_window": 272_000,
            # Official subscription /models rows omit max_output_tokens.
            "supported_reasoning_levels": [
                {"effort": "medium"},
                {"effort": "high"},
            ],
        }
        null_limit_row = {
            "slug": "gpt-6.3-sol",
            "display_name": "GPT-6.3 Sol",
            "visibility": "list",
            "supported_in_api": True,
            "context_window": None,
            "max_output_tokens": None,
        }

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200, json={"models": [official_row, null_limit_row]}
                )
            body = json.loads(request.content)
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle)
        p = _make_provider(mode, default_model="gpt-*-astra")
        req = ChatRequest(messages=[Message(role="user", content="hi")])

        if call_order == "complete_then_list":
            await p.complete(req)
            listed = await p.list_models()
        else:
            listed = await p.list_models()
            await p.complete(req)

        # Strict list_models() return value still reports unknown max_output_tokens as 0.
        listed_by_id = {m.id: m for m in listed}
        assert listed_by_id["gpt-6.3-astra"].context_window == 272_000
        assert listed_by_id["gpt-6.3-astra"].max_output_tokens == 0
        assert listed_by_id["gpt-6.3-sol"].context_window == 0
        assert listed_by_id["gpt-6.3-sol"].max_output_tokens == 0

        # Meanwhile _discovered_models uses non-strict conversion so get_info()
        # and request_budget() retain valid planning limits in BOTH call orders.
        info = p.get_info()
        assert info.defaults["model"] == "gpt-6.3-astra"
        assert info.defaults["context_window"] == 272_000
        assert info.defaults["max_output_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS

        budget = p.request_budget(req, context_estimate=100)
        assert budget is not None
        assert budget["context_window_tokens"] == 272_000
        assert budget["max_output_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS

    @pytest.mark.asyncio
    @pytest.mark.parametrize("via_list_models", [False, True])
    async def test_plan_mode_account_switch_clears_pins_for_glob_and_latest(
        self, monkeypatch, via_list_models
    ):
        acct_a_tokens = {
            "auth_mode": plan_auth.MODE,
            "subject": "user-account-a",
            "client_id": "client-shared",
            "access_token": "plan-token-a",
            "expires_at": "2999-01-01T00:00:00+00:00",
        }
        acct_b_tokens = {
            "auth_mode": plan_auth.MODE,
            "subject": "user-account-b",
            "client_id": "client-shared",
            "access_token": "plan-token-b",
            "expires_at": "2999-01-01T00:00:00+00:00",
        }
        active_tokens = [acct_a_tokens]

        async def ensure_plan_tokens(_path: str) -> dict:
            return dict(active_tokens[0])

        monkeypatch.setattr(plan_auth, "ensure_tokens", ensure_plan_tokens)

        sent_models: list[tuple[str, str]] = []

        def handle(request: httpx.Request) -> httpx.Response:
            auth = request.headers.get("authorization", "")
            is_b = "plan-token-b" in auth
            if request.method == "GET":
                slug = "gpt-6.4-astra" if is_b else "gpt-6.3-astra"
                return httpx.Response(200, json={"models": [_entry(slug)]})
            body = json.loads(request.content)
            sent_models.append(("B" if is_b else "A", body["model"]))
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle)
        p = _make_provider(
            plan_auth.MODE,
            default_model="gpt-*-astra",
            with_tokens=False,
            stub_auth=False,
        )

        # Pin BOTH the default glob ("gpt-*-astra") and per-request "latest" on Account A.
        await p.complete(ChatRequest(messages=[Message(role="user", content="a-glob")]))
        await p.complete(
            ChatRequest(messages=[Message(role="user", content="a-latest")], model="latest")
        )
        assert p._resolved_default_model == "gpt-6.3-astra"
        assert p._resolved_model_patterns == {
            "gpt-*-astra": "gpt-6.3-astra",
            "latest": "gpt-6.3-astra",
        }

        # Switch credential file from Account A to Account B.
        active_tokens[0] = acct_b_tokens

        if via_list_models:
            # First list_models() adopts Account B with clear_inference_caches=False;
            # Account A's pins must still be cleared immediately.
            listed = await p.list_models()
            assert [m.id for m in listed] == ["gpt-6.4-astra"]
            assert p._resolved_default_model is None
            assert p._resolved_model_patterns == {}

        # Account B resolves its own gpt-6.4-astra for BOTH glob and "latest".
        await p.complete(ChatRequest(messages=[Message(role="user", content="b-glob")]))
        await p.complete(
            ChatRequest(messages=[Message(role="user", content="b-latest")], model="latest")
        )

        assert sent_models == [
            ("A", "gpt-6.3-astra"),
            ("A", "gpt-6.3-astra"),
            ("B", "gpt-6.4-astra"),
            ("B", "gpt-6.4-astra"),
        ]
        assert p._resolved_default_model == "gpt-6.4-astra"
        assert p._resolved_model_patterns == {
            "gpt-*-astra": "gpt-6.4-astra",
            "latest": "gpt-6.4-astra",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [CODEX_MODE, plan_auth.MODE])
    async def test_first_list_models_after_account_switch_publishes_tracks_and_efforts(
        self, monkeypatch, mode
    ):
        def make_acct_tokens(tag: str) -> dict:
            if mode == plan_auth.MODE:
                return {
                    "auth_mode": plan_auth.MODE,
                    "subject": f"sub-{tag}",
                    "client_id": "client-1",
                    "access_token": f"token-{tag}",
                    "expires_at": "2999-01-01T00:00:00+00:00",
                }
            return {
                "auth_mode": CODEX_MODE,
                "account_id": f"acct-{tag}",
                "access_token": f"token-{tag}",
                "refresh_token": f"refresh-{tag}",
                "expires_at": "2999-01-01T00:00:00+00:00",
            }

        active_tokens = [make_acct_tokens("a")]
        if mode == plan_auth.MODE:
            monkeypatch.setattr(
                plan_auth,
                "ensure_tokens",
                AsyncMock(side_effect=lambda _path: dict(active_tokens[0])),
            )
        else:
            monkeypatch.setattr(
                provider_module,
                "load_tokens",
                Mock(side_effect=lambda **_kw: dict(active_tokens[0])),
            )

        def handle(request: httpx.Request) -> httpx.Response:
            auth = request.headers.get("authorization", "")
            if "token-b" in auth:
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            _entry(
                                "gpt-6.4-astra",
                                supported_reasoning_levels=[
                                    {"effort": "medium"},
                                    {"effort": "high"},
                                ],
                            )
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "models": [
                        _entry(
                            "gpt-6.3-astra",
                            supported_reasoning_levels=[{"effort": "low"}],
                        )
                    ]
                },
            )

        _install_transport(monkeypatch, handle)
        p = _make_provider(
            mode,
            default_model="gpt-*-astra",
            with_tokens=False,
            stub_auth=False,
        )

        # Populate Account A discovery first.
        first_a = await p.list_models()
        assert [m.id for m in first_a] == ["gpt-6.3-astra"]
        info_a = p.get_model_list_info()
        tracks_a = {t["id"]: t for t in info_a["family_tracks"]}
        assert tracks_a["gpt-*-astra"]["resolved_model"] == "gpt-6.3-astra"
        assert tracks_a["gpt-*-astra"]["source"] == "live"
        assert info_a["request_reasoning_efforts"]["gpt-6.3-astra"] == ["low"]

        # Switch credential file to Account B and call list_models() ONCE.
        active_tokens[0] = make_acct_tokens("b")
        first_b = await p.list_models()
        assert [m.id for m in first_b] == ["gpt-6.4-astra"]

        # Very first list_models() after the switch must publish Account B's
        # family_tracks and request_reasoning_efforts immediately.
        info_b = p.get_model_list_info()
        tracks_b = {t["id"]: t for t in info_b["family_tracks"]}
        assert tracks_b["gpt-*-astra"]["resolved_model"] == "gpt-6.4-astra"
        assert tracks_b["gpt-*-astra"]["source"] == "live"
        assert tracks_b["latest"]["resolved_model"] == "gpt-6.4-astra"
        assert tracks_b["latest"]["source"] == "live"
        assert info_b["request_reasoning_efforts"] == {
            "gpt-6.4-astra": ["medium", "high"],
            "latest": ["medium", "high"],
            "gpt-*-astra": ["medium", "high"],
        }

    @pytest.mark.asyncio
    async def test_stale_concurrent_account_a_list_models_still_discarded_after_account_b_switch(
        self, monkeypatch
    ):
        acct_a = {
            "auth_mode": CODEX_MODE,
            "account_id": "acct-a",
            "access_token": "token-a",
            "refresh_token": "refresh-a",
            "expires_at": "2999-01-01T00:00:00+00:00",
        }
        acct_b = {
            "auth_mode": CODEX_MODE,
            "account_id": "acct-b",
            "access_token": "token-b",
            "refresh_token": "refresh-b",
            "expires_at": "2999-01-01T00:00:00+00:00",
        }
        active = [acct_a]
        monkeypatch.setattr(
            provider_module,
            "load_tokens",
            Mock(side_effect=lambda **_kw: dict(active[0])),
        )

        acct_a_started = asyncio.Event()
        release_acct_a = asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            auth = request.headers.get("authorization", "")
            if "token-a" in auth:
                acct_a_started.set()
                await release_acct_a.wait()
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            _entry(
                                "gpt-6.3-astra",
                                supported_reasoning_levels=[{"effort": "low"}],
                            )
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "models": [
                        _entry(
                            "gpt-6.4-astra",
                            supported_reasoning_levels=[{"effort": "high"}],
                        )
                    ]
                },
            )

        _install_transport(monkeypatch, handle)
        p = _make_provider(
            CODEX_MODE,
            default_model="gpt-*-astra",
            with_tokens=False,
            stub_auth=False,
        )

        # Account A starts list_models() and blocks in-flight.
        task_a = asyncio.create_task(p.list_models())
        await acct_a_started.wait()

        # Credential file switches to Account B and Account B completes list_models().
        active[0] = acct_b
        rows_b = await p.list_models()
        assert [m.id for m in rows_b] == ["gpt-6.4-astra"]

        # Stale Account A fetch finishes AFTER Account B published.
        release_acct_a.set()
        await task_a

        # Account B's published metadata must remain intact, never clobbered by Account A.
        info = p.get_model_list_info()
        tracks = {t["id"]: t for t in info["family_tracks"]}
        assert tracks["gpt-*-astra"]["resolved_model"] == "gpt-6.4-astra"
        assert info["request_reasoning_efforts"] == {
            "gpt-6.4-astra": ["high"],
            "latest": ["high"],
            "gpt-*-astra": ["high"],
        }

    @pytest.mark.asyncio
    async def test_custom_models_client_version_matches_between_direct_and_post_list_models(
        self, monkeypatch
    ):
        observed_versions: list[str | None] = []
        sent_models: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                ver = request.url.params.get("client_version")
                observed_versions.append(ver)
                slug = "gpt-6.4-astra" if ver == "9.9.9" else "gpt-6.2-astra"
                return httpx.Response(200, json={"models": [_entry(slug)]})
            body = json.loads(request.content)
            sent_models.append(body["model"])
            return httpx.Response(200, text=_sse_completed(body["model"]))

        _install_transport(monkeypatch, handle)

        # 1. Direct resolution via complete() (hits _get_catalog_outcome -> fetch_models).
        p_direct = _make_provider(
            CODEX_MODE,
            default_model="gpt-*-astra",
            extra_config={"models_client_version": "9.9.9"},
        )
        await p_direct.complete(ChatRequest(messages=[Message(role="user", content="direct-glob")]))
        await p_direct.complete(
            ChatRequest(messages=[Message(role="user", content="direct-latest")], model="latest")
        )

        # 2. Post-list_models() resolution (hits list_models -> fetch_models).
        p_listed = _make_provider(
            CODEX_MODE,
            default_model="gpt-*-astra",
            extra_config={"models_client_version": "9.9.9"},
        )
        listed = await p_listed.list_models()
        await p_listed.complete(ChatRequest(messages=[Message(role="user", content="listed-glob")]))
        await p_listed.complete(
            ChatRequest(messages=[Message(role="user", content="listed-latest")], model="latest")
        )

        assert observed_versions == ["9.9.9", "9.9.9"]
        assert [m.id for m in listed] == ["gpt-6.4-astra"]
        assert sent_models == [
            "gpt-6.4-astra",
            "gpt-6.4-astra",
            "gpt-6.4-astra",
            "gpt-6.4-astra",
        ]
        assert p_direct._resolved_default_model == p_listed._resolved_default_model == "gpt-6.4-astra"
        assert p_direct._resolved_model_patterns == p_listed._resolved_model_patterns == {
            "gpt-*-astra": "gpt-6.4-astra",
            "latest": "gpt-6.4-astra",
        }
