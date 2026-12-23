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
from amplifier_module_provider_openai_chatgpt.models import FALLBACK_MODELS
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
