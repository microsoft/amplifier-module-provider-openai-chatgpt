"""Strict discovery through the real fetch/mapping code, with no external I/O."""

import asyncio
import copy
import inspect
import json
import time
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
from amplifier_core import ModelInfo, llm_errors
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_openai_chatgpt import models, plan_auth
from amplifier_module_provider_openai_chatgpt import provider as provider_module
from amplifier_module_provider_openai_chatgpt.provider import CODEX_MODE, ChatGPTProvider


_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture(autouse=True)
def forbid_external_io(monkeypatch):
    """A missing stub must fail rather than touch credentials or the network."""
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


def _entry(slug, **extra):
    return {
        "slug": slug,
        "display_name": f"Display {slug}",
        "visibility": "list",
        "supported_in_api": True,
        "context_window": 64_000,
        "max_output_tokens": 8_000,
        **extra,
    }


def _make_provider(mode, *, inject_tokens=True):
    provider = ChatGPTProvider(
        {
            "auth_mode": mode,
            "token_file_path": "/unused/discovery-credentials.json",
            "default_model": "configured-but-not-in-inventory",
            "model": "another-selection-only",
            "reasoning_effort": "high",
            "priority": 7,
            "models_client_version": "fixture-version",
        },
        tokens={
            "auth_mode": mode,
            "access_token": "fixture-access-token",
            "account_id": "fixture-account",
            "expires_at": "2999-01-01T00:00:00+00:00",
        } if inject_tokens else None,
    )
    provider._ensure_valid_tokens = AsyncMock()
    # Plausible legacy data exists even when strict discovery must fail.
    provider._models_cache = (
        time.monotonic(),
        models.to_model_infos(models.FALLBACK_MODELS),
    )
    provider._resolved_default_model = models.FALLBACK_MODELS[0]["slug"]
    return provider


@pytest.fixture(params=[CODEX_MODE, plan_auth.MODE])
def provider(request):
    return _make_provider(request.param)


def _install_transport(monkeypatch, handler):
    constructions = []

    def client(**kwargs):
        constructions.append(kwargs)
        return _ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return constructions


def _ids(result):
    assert isinstance(result, list)
    return [model.id for model in result]


def test_canonical_contract_has_no_required_arguments():
    assert not hasattr(ChatGPTProvider, "discover_models")
    assert inspect.iscoroutinefunction(ChatGPTProvider.list_models)
    parameters = inspect.signature(ChatGPTProvider.list_models).parameters
    assert list(parameters) == ["self", "filters"]
    assert parameters["filters"].kind == inspect.Parameter.KEYWORD_ONLY
    assert parameters["filters"].default is None


@pytest.mark.asyncio
async def test_exact_ids_empty_and_repeated_calls_are_fresh(provider, monkeypatch):
    entries = [
        _entry("account-zeta", additional_speed_tiers=["fast"], priority=99),
        _entry("literal-fast", additional_speed_tiers=["fast"], priority=1),
        _entry("hidden", visibility="hide"),
    ]
    original = copy.deepcopy(entries)
    payloads = [
        {"models": entries},
        {"models": []},
        {"models": [_entry("new-account-model")]},
    ]
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=payloads[len(requests) - 1])

    constructions = _install_transport(monkeypatch, handle)
    cached = provider._models_cache
    resolved = provider._resolved_default_model
    first = await provider.list_models(filters={})
    assert _ids(first) == ["account-zeta", "literal-fast"]
    assert first[0].display_name == "Display account-zeta"
    assert first[0].context_window == 64_000
    assert first[0].max_output_tokens == 8_000
    assert _ids(await provider.list_models(filters={})) == []
    assert _ids(await provider.list_models(filters={})) == ["new-account-model"]
    assert len(requests) == len(constructions) == 3
    assert provider._ensure_valid_tokens.await_count == 3
    assert provider._models_cache is cached
    assert provider._resolved_default_model == resolved
    assert entries == original

    for request in requests:
        assert request.method == "GET"
        assert request.content == b""
        assert request.headers["authorization"] == "Bearer fixture-access-token"
        assert request.headers["accept"] == "application/json"
        if provider.auth_mode == CODEX_MODE:
            assert str(request.url.copy_with(query=None)) == models.MODELS_ENDPOINT
            assert dict(request.url.params) == {"client_version": "fixture-version"}
            assert request.headers["chatgpt-account-id"] == "fixture-account"
            assert request.headers["openai-beta"] == "responses=v1"
            assert request.headers["openai-originator"] == "codex"
        else:
            assert str(request.url) == plan_auth.RESOURCE + "/models"
            assert "chatgpt-account-id" not in request.headers
            assert "openai-beta" not in request.headers
            assert "openai-originator" not in request.headers
    for kwargs in constructions:
        assert kwargs["timeout"] == 30.0
        if provider.auth_mode == plan_auth.MODE:
            assert kwargs["follow_redirects"] is False


@pytest.mark.asyncio
async def test_discovery_never_reads_or_writes_legacy_caches(provider, monkeypatch):
    class GuardedProvider(ChatGPTProvider):
        def __getattribute__(self, name):
            if name in {"_models_cache", "_resolved_default_model", "_models_lock"}:
                raise AssertionError(f"Strict discovery read {name}")
            return super().__getattribute__(name)

        def __setattr__(self, name, value):
            if name in {"_models_cache", "_resolved_default_model", "_models_lock"}:
                raise AssertionError(f"Strict discovery wrote {name}")
            super().__setattr__(name, value)

    # Guard only after initialization; normal inference initialization is unchanged.
    provider.__class__ = GuardedProvider
    provider._get_catalog = AsyncMock(side_effect=AssertionError("legacy catalog"))
    provider._resolve_default_model = AsyncMock(side_effect=AssertionError("selection"))
    _install_transport(
        monkeypatch, lambda request: httpx.Response(200, json={"models": []})
    )
    assert _ids(await provider.list_models(filters={})) == []


@pytest.mark.asyncio
async def test_selection_fields_do_not_change_inventory_or_request(provider, monkeypatch):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"models": [_entry("live-account-model")]})

    _install_transport(monkeypatch, handle)
    before = await provider.list_models(filters={})
    provider.config.update(
        model="different-selection",
        default_model="latest",
        reasoning_effort="low",
        priority=-20,
    )
    provider.default_model = "latest"
    provider.reasoning_effort = "low"
    provider.priority = -20
    after = await provider.list_models(filters={})
    assert before == after
    assert requests[0].url == requests[1].url
    assert requests[0].headers == requests[1].headers


@pytest.mark.asyncio
async def test_auth_refresh_scope_is_used_on_each_call(provider, monkeypatch):
    provider = _make_provider(provider.auth_mode, inject_tokens=False)
    del provider._ensure_valid_tokens  # Exercise the actual helper and validator.
    tokens = [
        _valid_codex_tokens("first"),
        _valid_codex_tokens("second"),
    ]
    if provider.auth_mode == CODEX_MODE:
        storage = Mock(side_effect=tokens)
        monkeypatch.setattr(provider_module, "load_tokens", storage)
    else:
        storage = AsyncMock(side_effect=tokens)
        monkeypatch.setattr(plan_auth, "ensure_tokens", storage)
    cached = provider._models_cache
    resolved = provider._resolved_default_model
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"models": []})

    _install_transport(monkeypatch, handle)
    await provider.list_models(filters={})
    await provider.list_models(filters={})
    assert len(requests) == 2
    assert [r.headers["authorization"] for r in requests] == [
        "Bearer first-token",
        "Bearer second-token",
    ]
    if provider.auth_mode == CODEX_MODE:
        assert [r.headers["chatgpt-account-id"] for r in requests] == [
            "first-account",
            "second-account",
        ]
        assert storage.call_args_list == [
            call(path="/unused/discovery-credentials.json"),
            call(path="/unused/discovery-credentials.json"),
        ]
    else:
        assert storage.await_args_list == [
            call("/unused/discovery-credentials.json"),
            call("/unused/discovery-credentials.json"),
        ]
    assert provider._models_cache is cached
    assert provider._resolved_default_model == resolved
    provider_module.refresh_tokens.assert_not_awaited()


def _valid_codex_tokens(account):
    return {
        "access_token": f"{account}-token",
        "account_id": f"{account}-account",
        "refresh_token": f"{account}-refresh",
        "expires_at": "2999-01-01T00:00:00+00:00",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [None, {}, {"access_token": "invalid"}])
async def test_removed_or_invalid_file_cannot_reuse_previous_account(
    monkeypatch, replacement
):
    provider = _make_provider(CODEX_MODE, inject_tokens=False)
    del provider._ensure_valid_tokens
    storage = Mock(side_effect=[_valid_codex_tokens("first"), replacement])
    monkeypatch.setattr(provider_module, "load_tokens", storage)
    cached = provider._models_cache
    resolved = provider._resolved_default_model
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"models": []})

    _install_transport(monkeypatch, handle)
    assert _ids(await provider.list_models(filters={})) == []
    with pytest.raises(llm_errors.AuthenticationError, match="configured credential file"):
        await provider.list_models(filters={})
    assert len(requests) == 1
    assert storage.call_count == 2
    provider_module.refresh_tokens.assert_not_awaited()
    assert provider._models_cache is cached
    assert provider._resolved_default_model == resolved


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh_succeeds", [False, True])
async def test_fresh_discovery_refreshes_only_current_file_account(
    monkeypatch, refresh_succeeds
):
    provider = _make_provider(CODEX_MODE, inject_tokens=False)
    del provider._ensure_valid_tokens
    expired_second = dict(
        _valid_codex_tokens("second"), expires_at="2000-01-01T00:00:00+00:00"
    )
    storage = Mock(side_effect=[_valid_codex_tokens("first"), expired_second])
    monkeypatch.setattr(provider_module, "load_tokens", storage)
    refresh = AsyncMock(
        return_value=_valid_codex_tokens("second"),
        side_effect=None if refresh_succeeds else llm_errors.AuthenticationError(
            "Synthetic revoked refresh", provider="openai-chatgpt", retryable=False
        ),
    )
    monkeypatch.setattr(provider_module, "refresh_tokens_strict", refresh)
    cached = provider._models_cache
    resolved = provider._resolved_default_model
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"models": []})

    _install_transport(monkeypatch, handle)
    await provider.list_models(filters={})
    if refresh_succeeds:
        await provider.list_models(filters={})
        assert len(requests) == 2
        assert requests[1].headers["authorization"] == "Bearer second-token"
        assert requests[1].headers["chatgpt-account-id"] == "second-account"
    else:
        with pytest.raises(llm_errors.AuthenticationError):
            await provider.list_models(filters={})
        assert len(requests) == 1
    refresh.assert_awaited_once_with(
        expired_second, path="/unused/discovery-credentials.json", persist=True
    )
    assert storage.call_count == 2
    assert provider._models_cache is cached
    assert provider._resolved_default_model == resolved


@pytest.mark.asyncio
@pytest.mark.parametrize("disk_tokens", [None, _valid_codex_tokens("different")])
async def test_explicit_codex_token_injection_keeps_precedence(monkeypatch, disk_tokens):
    provider = _make_provider(CODEX_MODE)
    del provider._ensure_valid_tokens
    storage = Mock(return_value=disk_tokens)
    monkeypatch.setattr(provider_module, "load_tokens", storage)
    cached = provider._models_cache
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"models": []})

    _install_transport(monkeypatch, handle)
    await provider.list_models(filters={})
    await provider.list_models(filters={})
    assert len(requests) == 2
    for request in requests:
        assert request.headers["authorization"] == "Bearer fixture-access-token"
        assert request.headers["chatgpt-account-id"] == "fixture-account"
    storage.assert_not_called()
    assert provider._models_cache is cached
    provider_module.refresh_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_discovery_does_not_switch_auth_mode_for_replaced_file(monkeypatch):
    provider = _make_provider(CODEX_MODE, inject_tokens=False)
    del provider._ensure_valid_tokens
    monkeypatch.setattr(
        provider_module,
        "load_tokens",
        Mock(return_value={"auth_mode": plan_auth.MODE, **_valid_codex_tokens("plan")}),
    )
    cached = provider._models_cache
    with pytest.raises(llm_errors.AuthenticationError, match="auth_mode=chatgpt_plan"):
        await provider.list_models(filters={})
    assert provider.auth_mode == CODEX_MODE
    assert provider._models_cache is cached
    httpx.AsyncClient.assert_not_called()
    plan_auth.ensure_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_token_helper_keeps_memory_precedence(monkeypatch):
    provider = _make_provider(CODEX_MODE, inject_tokens=False)
    del provider._ensure_valid_tokens
    first = _valid_codex_tokens("first")
    storage = Mock(return_value=first)
    monkeypatch.setattr(provider_module, "load_tokens", storage)
    await provider._ensure_valid_tokens()
    assert provider._tokens is first
    storage.return_value = _valid_codex_tokens("second")
    await provider._ensure_valid_tokens()
    assert provider._tokens is first
    assert storage.call_count == 3  # Initial mode + load, then legacy mode check.
    provider_module.refresh_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_configured_auth_path_is_preserved(provider, monkeypatch):
    # Exercise the real auth selector, but stub its storage/refresh boundary.
    del provider._ensure_valid_tokens
    if provider.auth_mode == plan_auth.MODE:
        ensure = AsyncMock(return_value=provider._tokens)
        monkeypatch.setattr(plan_auth, "ensure_tokens", ensure)
    else:
        load = Mock(return_value=provider._tokens)
        monkeypatch.setattr(provider_module, "load_tokens", load)
        monkeypatch.setattr(provider_module, "is_token_valid", lambda tokens: True)
    _install_transport(
        monkeypatch, lambda request: httpx.Response(200, json={"models": []})
    )
    assert _ids(await provider.list_models(filters={})) == []
    if provider.auth_mode == plan_auth.MODE:
        ensure.assert_awaited_once_with("/unused/discovery-credentials.json")
    else:
        load.assert_not_called()  # Explicit credentials do not consult the file.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,expected",
    [
        (401, llm_errors.AuthenticationError),
        (403, llm_errors.AccessDeniedError),
        (404, llm_errors.NotFoundError),
        (429, llm_errors.RateLimitError),
        (503, llm_errors.ProviderUnavailableError),
    ],
)
async def test_http_failure_is_typed_not_empty_or_fallback(
    provider, monkeypatch, status, expected
):
    _install_transport(
        monkeypatch,
        lambda request: httpx.Response(
            status, json={"detail": "unavailable"}, headers={"retry-after": "5"}
        ),
    )
    cached = provider._models_cache
    with pytest.raises(expected) as error:
        await provider.list_models(filters={})
    assert error.value.status_code == status
    assert error.value.provider == provider.name
    assert provider._models_cache is cached


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,expected",
    [
        (httpx.ConnectError, llm_errors.ProviderUnavailableError),
        (httpx.RemoteProtocolError, llm_errors.ProviderUnavailableError),
        (httpx.ReadTimeout, llm_errors.LLMTimeoutError),
    ],
)
async def test_transport_failure_is_typed_without_fallback(
    provider, monkeypatch, failure, expected
):
    def handle(request):
        raise failure("fixture transport failure", request=request)

    _install_transport(monkeypatch, handle)
    cached = provider._models_cache
    with pytest.raises(expected) as error:
        await provider.list_models(filters={})
    assert error.value.retryable is True
    assert provider._models_cache is cached


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"models": None},
        {"models": {}},
        {"models": [None]},
        {"models": [{"visibility": "list", "supported_in_api": True}]},
        {"models": [_entry("")]},
        {"models": [_entry("  ")]},
        {"models": [_entry(123)]},
        {"models": [_entry("valid"), None]},
        {"models": [_entry("invalid-metadata", context_window={})]},
        {"models": [_entry("invalid-visibility", visibility=[])]},
        {"models": [_entry("gpt-6-partial")], "has_more": True},
        {"models": [], "has_more": "false"},
        {"models": [], "has_more": None},
        {"models": [_entry("gpt-6-partial")], "next_cursor": "another-page"},
        {"models": [_entry("gpt-6-partial")], "next_page": "another-page"},
    ],
)
async def test_malformed_catalog_is_not_success(provider, monkeypatch, payload):
    # Explicit content handles the JSON null case (httpx's json=None means no body).
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, text=json.dumps(payload))

    _install_transport(monkeypatch, handle)
    cached = provider._models_cache
    with pytest.raises(llm_errors.LLMError) as error:
        await provider.list_models(filters={})
    assert error.value.retryable is False
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__  # Malformed content can contain secrets.
    assert len(calls) == 1
    assert provider._models_cache is cached


@pytest.mark.asyncio
@pytest.mark.parametrize("support", [None, "true", 1])
async def test_codex_malformed_support_flag_is_not_empty(monkeypatch, support):
    provider = _make_provider(CODEX_MODE)
    entry = _entry("malformed-support", supported_in_api=support)
    if support is None:
        del entry["supported_in_api"]
    _install_transport(
        monkeypatch, lambda request: httpx.Response(200, json={"models": [entry]})
    )
    with pytest.raises(llm_errors.LLMError) as error:
        await provider.list_models(filters={})
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


@pytest.mark.asyncio
async def test_filtered_empty_catalog_remains_empty(provider, monkeypatch):
    entries = [_entry("hidden", visibility="hide")]
    if provider.auth_mode == CODEX_MODE:
        entries.append(_entry("unavailable-via-api", supported_in_api=False))
    else:
        entries.append({"slug": "not-listed"})
    _install_transport(
        monkeypatch, lambda request: httpx.Response(200, json={"models": entries})
    )
    assert _ids(await provider.list_models(filters={})) == []


@pytest.mark.asyncio
async def test_failure_does_not_prevent_fresh_discovery(provider, monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, json={"detail": "unavailable"})
        return httpx.Response(200, json={"models": [_entry("recovered-model")]})

    _install_transport(monkeypatch, handle)
    cached = provider._models_cache
    with pytest.raises(llm_errors.ProviderUnavailableError):
        await provider.list_models(filters={})
    assert _ids(await provider.list_models(filters={})) == ["recovered-model"]
    assert len(calls) == 2
    assert provider._models_cache is cached


@pytest.mark.asyncio
async def test_invalid_json_is_typed(provider, monkeypatch):
    _install_transport(
        monkeypatch, lambda request: httpx.Response(200, text="not-json")
    )
    with pytest.raises(llm_errors.LLMError):
        await provider.list_models(filters={})


@pytest.mark.asyncio
async def test_auth_failure_propagates_unchanged_before_http(provider):
    failure = llm_errors.AuthenticationError("Login required", provider=provider.name)
    provider._ensure_valid_tokens = AsyncMock(side_effect=failure)
    with pytest.raises(llm_errors.AuthenticationError) as error:
        await provider.list_models(filters={})
    assert error.value is failure
    httpx.AsyncClient.assert_not_called()


@pytest.mark.asyncio
async def test_cancellation_is_not_relabelled(provider, monkeypatch):
    def handle(request):
        raise asyncio.CancelledError()

    _install_transport(monkeypatch, handle)
    with pytest.raises(asyncio.CancelledError):
        await provider.list_models(filters={})


@pytest.mark.asyncio
async def test_inference_catalog_cache_and_aliases_are_unchanged(provider, monkeypatch):
    cached = provider._models_cache
    assert await provider._get_catalog() is cached[1]
    httpx.AsyncClient.assert_not_called()
    provider._models_cache = None
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(
            200, json={"models": [_entry("live", additional_speed_tiers=["fast"])]}
        )

    _install_transport(monkeypatch, handle)
    listed = await provider._get_catalog()
    assert [m.id for m in listed] == (
        ["live", "live-fast"] if provider.auth_mode == CODEX_MODE else ["live"]
    )
    assert await provider._get_catalog() is listed
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
async def test_inference_empty_and_failure_contract_is_unchanged(provider, monkeypatch, empty):
    provider._models_cache = None
    _install_transport(
        monkeypatch,
        lambda request: httpx.Response(
            200 if empty else 503,
            json={"models": []} if empty else {"detail": "unavailable"},
        ),
    )
    if provider.auth_mode == CODEX_MODE:
        assert await provider._get_catalog() == models.to_model_infos(models.FALLBACK_MODELS)
    else:
        with pytest.raises(ValueError if empty else llm_errors.ProviderUnavailableError):
            await provider._get_catalog()
    assert provider._models_cache is None


@pytest.mark.asyncio
async def test_legacy_codex_fetch_still_raises_value_error(monkeypatch):
    _install_transport(
        monkeypatch, lambda request: httpx.Response(401, text="Unauthorized request")
    )
    with pytest.raises(ValueError, match="401"):
        await models.fetch_models(access_token="fixture-token", account_id="fixture")


@pytest.mark.asyncio
async def test_default_gpt6_exact_account_ids_and_unknown_limits(provider, monkeypatch):
    returned = [
        "gpt-6-astra", "gpt-6.1-sol", "gpt-6-preview", "GpT-6-new-tier",
        "gpt-6-astra-2026-10-01", "gpt-6-literal-fast", "gpt-5.4", "unknown-future",
    ]
    entries = [_entry(slug, additional_speed_tiers=["fast"]) for slug in returned]
    del entries[3]["context_window"]
    del entries[3]["max_output_tokens"]
    _install_transport(
        monkeypatch, lambda _: httpx.Response(200, json={"models": entries})
    )
    rows = await provider.list_models()
    assert all(isinstance(row, ModelInfo) for row in rows)
    assert _ids(rows) == returned[:6]
    assert rows[3].context_window == rows[3].max_output_tokens == 0
    assert rows[3].capabilities == [] and rows[3].defaults == {}
    assert _ids(await provider.list_models(filters=None)) == returned[:6]
    assert _ids(await provider.list_models(filters={})) == returned
    # Nothing fabricated from additional_speed_tiers, even for a literal -fast ID.
    assert "gpt-6-astra-fast" not in _ids(rows)
    assert "gpt-6-literal-fast-fast" not in _ids(rows)


@pytest.mark.asyncio
async def test_default_list_models_keeps_all_gpt6_versions(provider, monkeypatch):
    returned = [
        "gpt-6-astra", "gpt-6-astra-fast", "gpt-6-sol", "gpt-6-sol-fast",
        "gpt-6.1-sol", "gpt-6.1-sol-fast", "gpt-6.1-terra", "gpt-6-luna",
        "gpt-6-preview", "gpt-6-astra-2026-10-01", "gpt-6.2-astra",
        "gpt-6.2-sol", "gpt-6.2-sol-fast", "gpt-6.2-sol-preview",
        "gpt-6-astra-fast-preview", "gpt-5.4",
    ]
    entries = [_entry(slug, additional_speed_tiers=["fast"]) for slug in returned]
    entries[10].update(context_window=123_456, max_output_tokens=7_654)
    entries[11].pop("context_window")
    entries[11].pop("max_output_tokens")
    original = copy.deepcopy(entries)
    _install_transport(monkeypatch, lambda _: httpx.Response(
        200, json={"models": entries}
    ))
    rows = await provider.list_models()
    assert _ids(rows) == returned[:-1]
    assert _ids(await provider.list_models(filters=None)) == returned[:-1]
    assert _ids(await provider.list_models(filters={})) == returned
    assert _ids(await provider.list_models(filters={"include": ["gpt-6*"]})) == returned[:-1]
    assert _ids(await provider.list_models(filters={"include": ["gpt-6-astra"]})) == [returned[0]]
    assert _ids(await provider.list_models(filters={"include": []})) == []
    by_id = {row.id: row for row in rows}
    assert by_id["gpt-6.2-astra"].context_window == 123_456
    assert by_id["gpt-6.2-astra"].max_output_tokens == 7_654
    assert by_id["gpt-6.2-sol"].context_window == 0
    assert by_id["gpt-6.2-sol"].max_output_tokens == 0
    assert by_id["gpt-6.2-sol"].defaults == {}
    assert by_id["gpt-6.2-sol"].capabilities == ["vision"]
    assert entries == original
    assert provider.get_model_list_info()["source"] == "provider-api"
    for selector, expected in [({}, returned), ({"include": ["gpt-6*"]}, returned[:-1])]:
        configured = ChatGPTProvider(
            {"auth_mode": provider.auth_mode, "model_filters": selector},
            tokens=provider._tokens,
        )
        configured._ensure_valid_tokens = AsyncMock()
        assert _ids(await configured.list_models()) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("successor", ["gpt-6.2-astra", "gpt-6.2-sol"])
async def test_only_eligible_successor_base_supersedes_latest_on_each_fresh_call(
    provider, monkeypatch, successor,
):
    old = "gpt-6-astra" if successor.endswith("astra") else "gpt-6.1-sol"
    old_entries = [_entry(old), _entry(old + "-fast")]
    payloads = [
        {"models": [*old_entries, _entry(successor, additional_speed_tiers=["fast"])]},
        {"models": [*old_entries, _entry(successor + "-fast")]},
        {"models": [*old_entries, _entry(successor, visibility="hide")]},
        {"models": old_entries},
        {"models": []},
    ]
    _install_transport(monkeypatch, lambda _: httpx.Response(
        200, json=payloads.pop(0)
    ) if payloads else httpx.Response(503, text="unavailable"))

    def latest_track_id():
        tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
        return tracks.get("latest")

    assert _ids(await provider.list_models()) == [old, old + "-fast", successor]
    assert latest_track_id() == successor
    assert _ids(await provider.list_models()) == [old, old + "-fast", successor + "-fast"]
    assert latest_track_id() == old
    assert _ids(await provider.list_models()) == [old, old + "-fast"]
    assert latest_track_id() == old
    assert _ids(await provider.list_models()) == [old, old + "-fast"]
    assert latest_track_id() == old
    assert await provider.list_models() == []
    with pytest.raises(llm_errors.ProviderUnavailableError):
        await provider.list_models()


@pytest.mark.asyncio
@pytest.mark.parametrize("old,successor", [
    ("gpt-6-sol", "gpt-6.2-sol"),
    ("gpt-6-astra", "gpt-6.3-astra"),
    ("gpt-6.2-astra", "gpt-6.3-astra"),
])
async def test_codex_non_api_successor_does_not_supersede(monkeypatch, old, successor):
    provider = _make_provider(CODEX_MODE)
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": [
        _entry(old), _entry(successor, supported_in_api=False),
    ]}))
    assert _ids(await provider.list_models()) == [old]
    tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["latest"] == old
    provider.default_model = "latest"
    provider._models_cache = provider._resolved_default_model = None
    assert await provider._resolve_default_model() == old


@pytest.mark.asyncio
@pytest.mark.parametrize("successor", [None, "gpt-6.2-sol-fast", "gpt-6.2-sol"])
async def test_latest_skips_known_old_bases_only_when_successor_base_available(
    provider, monkeypatch, successor,
):
    provider.default_model = "latest"
    provider._models_cache = provider._resolved_default_model = None
    entries = [_entry("gpt-6-sol"), _entry("gpt-6.1-sol")]
    if successor:
        entries.append(_entry(successor, additional_speed_tiers=["fast"]))
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": entries}))
    expected = "gpt-6.2-sol" if successor == "gpt-6.2-sol" else "gpt-6-sol"
    assert await provider._resolve_default_model() == expected
    assert provider.default_model == "latest"
    # The cached inventory itself is not rewritten by recommendation policy.
    assert provider._models_cache[1][0].id == "gpt-6-sol"
    if successor == "gpt-6.2-sol":
        ids = _ids(provider._models_cache[1])
        assert ("gpt-6.2-sol-fast" in ids) == (provider.auth_mode == CODEX_MODE)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [
    "gpt-6.2-astra", "gpt-6.2-sol-fast", "gpt-6.3-astra", "gpt-6.3-astra-fast",
])
@pytest.mark.parametrize("terminal_error", [False, True])
async def test_current_completion_keeps_transport_identity_and_terminal_errors(
    provider, monkeypatch, model, terminal_error,
):
    provider.default_model = model
    provider.reasoning_effort = "low"
    provider._retry_config = provider_module.RetryConfig(max_retries=0)
    calls = []
    wire_id = model.removesuffix("-fast") if provider.auth_mode == CODEX_MODE else model

    def handle(request):
        calls.append(request)
        assert request.method == "POST"
        expected_url = (
            provider_module.CHATGPT_CODEX_ENDPOINT
            if provider.auth_mode == CODEX_MODE else plan_auth.RESOURCE + "/responses"
        )
        assert str(request.url) == expected_url
        assert request.headers["authorization"] == "Bearer fixture-access-token"
        if provider.auth_mode == CODEX_MODE:
            assert request.headers["chatgpt-account-id"] == "fixture-account"
        else:
            assert "chatgpt-account-id" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == wire_id
        assert body["reasoning"]["effort"] == "low"
        assert body["stream"] is True and body["store"] is False
        assert body.get("service_tier") == (
            "priority" if model.endswith("-fast") and provider.auth_mode == CODEX_MODE else None
        )
        events = [
            {"type": "response.output_text.delta", "delta": "partial"},
            {"type": "response.output_item.done", "item": {
                "type": "message", "content": [{"type": "output_text", "text": "partial"}],
            }},
            {"type": "response.failed", "response": {"error": {
                "code": "server_error", "message": "late failure",
            }}} if terminal_error else {
                "type": "response.completed", "response": {
                    "id": "fixture-response", "model": wire_id, "output": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            },
        ]
        return httpx.Response(
            200, text="".join("data: " + json.dumps(event) + "\n\n" for event in events),
        )

    _install_transport(monkeypatch, handle)
    request = ChatRequest(messages=[Message(role="user", content="test")])
    if terminal_error:
        with pytest.raises(llm_errors.LLMError):
            await provider.complete(request)
    else:
        assert (await provider.complete(request)).content[0].text == "partial"
    assert len(calls) == 1  # No endpoint/model fallback or automatic second attempt.


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [
    "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.2-astra-fast", "gpt-6.2-sol-fast",
    "gpt-6.3-astra", "gpt-6.3-astra-fast",
])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "minimal", "xhigh", "max"])
@pytest.mark.parametrize("source", ["request", "config", "extra"])
async def test_subscription_effort_passes_through_complete_to_wire(
    provider, monkeypatch, model, effort, source,
):
    """Public API effort registries are not a subscription-channel allowlist."""
    config = {
        "auth_mode": provider.auth_mode,
        "default_model": model,
        "max_retries": 0,
        "reasoning_effort": effort if source == "config" else "medium",
    }
    if source == "extra":
        config["extra_request_params"] = {"reasoning": {"effort": effort}}
    p = ChatGPTProvider(config, tokens=provider._tokens)
    p._ensure_valid_tokens = AsyncMock()
    original = copy.deepcopy(config)
    calls = []
    wire_id = model.removesuffix("-fast") if p.auth_mode == CODEX_MODE else model

    def handle(request):
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == (
            provider_module.CHATGPT_CODEX_ENDPOINT
            if p.auth_mode == CODEX_MODE else plan_auth.RESOURCE + "/responses"
        )
        assert request.headers["authorization"] == "Bearer fixture-access-token"
        if p.auth_mode == CODEX_MODE:
            assert request.headers["chatgpt-account-id"] == "fixture-account"
        else:
            assert "chatgpt-account-id" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == wire_id
        assert body["reasoning"]["effort"] == effort
        assert body["stream"] is True and body["store"] is False
        assert body.get("service_tier") == (
            "priority" if model.endswith("-fast") and p.auth_mode == CODEX_MODE else None
        )
        return httpx.Response(200, text="data: " + json.dumps({
            "type": "response.completed",
            "response": {"id": "effort-fixture", "model": wire_id, "output": [],
                         "usage": {"input_tokens": 1, "output_tokens": 0}},
        }) + "\n\n")

    _install_transport(monkeypatch, handle)
    response = await p.complete(ChatRequest(
        messages=[Message(role="user", content="test")],
        reasoning_effort=effort if source == "request" else None,
    ))
    assert response.usage.input_tokens == 1
    assert len(calls) == 1  # No alternate endpoint, model, or inference attempt.
    assert config == original
    assert p.default_model == model
    p._ensure_valid_tokens.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", [
    "gpt-6-astra", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.1-sol-fast",
    "gpt-6.2-astra", "gpt-6.2-astra-fast",
])
async def test_superseded_explicit_pin_still_reaches_same_wire_id(
    provider, monkeypatch, pin,
):
    provider.default_model = pin
    calls = []
    wire_id = pin.removesuffix("-fast") if provider.auth_mode == CODEX_MODE else pin

    def handle(request):
        calls.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"models": [
                _entry(pin), _entry("gpt-6.2-astra"), _entry("gpt-6.2-sol"),
                _entry("gpt-6.3-astra"),
            ]})
        body = json.loads(request.content)
        assert body["model"] == wire_id
        assert body["reasoning"]["effort"] == "high"
        assert body["store"] is False and body["stream"] is True
        assert body.get("service_tier") == (
            "priority" if pin.endswith("-fast") and provider.auth_mode == CODEX_MODE else None
        )
        return httpx.Response(200, text="data: " + json.dumps({
            "type": "response.completed",
            "response": {"id": "fixture", "model": wire_id, "output": [],
                         "usage": {"input_tokens": 1, "output_tokens": 0}},
        }) + "\n\n")

    _install_transport(monkeypatch, handle)
    assert pin in _ids(await provider.list_models())
    tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["latest"] == "gpt-6.2-sol"
    await provider.complete(ChatRequest(messages=[Message(role="user", content="test")]))
    assert provider.default_model == pin
    assert [request.method for request in calls] == ["GET", "POST"]


@pytest.mark.asyncio
async def test_63_account_metadata_survives_conversion_without_api_assumptions(
    provider, monkeypatch,
):
    # Shape and effective context from the official Codex catalog at
    # ef01c8ab6782d9c9b4aa51786d08aee3d3104e74, not an entitlement fixture.
    efforts = ["low", "medium", "high", "xhigh", "max"]
    astra = _entry(
        "gpt-6.3-astra",
        context_window=272_000, max_context_window=872_000,
        input_modalities=["text", "image", "audio"],
        supported_reasoning_levels=[
            {"effort": effort, "description": effort}
            for effort in [*efforts, "ultra", "persistent"]
        ],
        default_reasoning_level="low",
        additional_speed_tiers=["fast"],
    )
    astra.pop("max_output_tokens")  # Official subscription catalog omits this.
    original = copy.deepcopy(astra)
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": [astra]}))
    assert provider.get_model_list_info()["request_reasoning_efforts"] == {}
    rows = await provider.list_models()
    assert _ids(rows) == ["gpt-6.3-astra"]  # No synthetic -fast, pro or ultrafast.
    row = rows[0]
    assert row.context_window == 272_000
    assert row.max_output_tokens == 0
    assert row.capabilities == ["vision", "reasoning"]
    assert row.defaults == {"reasoning_effort": "low"}
    expected_choices = {
        "gpt-6.3-astra": efforts,
        "latest": efforts,
        "gpt-*-astra": efforts,
    }
    choices = provider.get_model_list_info()["request_reasoning_efforts"]
    assert choices == expected_choices
    choices["gpt-6.3-astra"].clear()
    choices["latest"].clear()
    choices["gpt-*-astra"].clear()
    row.defaults["reasoning_effort"] = "high"
    assert provider.get_model_list_info()["request_reasoning_efforts"] == expected_choices
    assert astra == original
    # No public API limit, price or availability added to the legacy fallback.
    assert not any("6.3" in entry["slug"] for entry in models.FALLBACK_MODELS)
    assert provider.default_model == "configured-but-not-in-inventory"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [
    "gpt-6.2-astra", "gpt-6.2-astra-fast", "gpt-6.2-sol", "gpt-6.2-sol-fast",
    "gpt-6.3-astra", "gpt-6.3-astra-fast",
])
@pytest.mark.parametrize("objects", [False, True])
@pytest.mark.parametrize("levels,expected", [
    (["none", "low", "minimal"], ["low", "minimal"]),
    (["none"], []),
])
async def test_discovery_never_advertises_validator_rejected_none(
    provider, monkeypatch, model, objects, levels, expected,
):
    entry = _entry(
        model, supported_reasoning_levels=[
            {"effort": effort} if objects else effort for effort in levels
        ],
        default_reasoning_level="none", input_modalities=["text"],
    )
    original = copy.deepcopy(entry)
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": [entry]}))
    rows = await provider.list_models()
    assert _ids(rows) == [model]
    assert rows[0].defaults == {}  # Do not invent a replacement default.
    assert rows[0].capabilities == (["reasoning"] if expected else [])
    expected_choices: dict[str, list[str]] = {}
    if expected:
        expected_choices = {model: expected, "latest": expected}
        if model.endswith("-astra"):
            expected_choices["gpt-*-astra"] = expected
        elif model.endswith("-sol"):
            expected_choices["gpt-*-sol"] = expected
    choices = provider.get_model_list_info()["request_reasoning_efforts"]
    assert choices == expected_choices
    # Each advertised choice really passes local payload validation.
    for effort in choices.get(model, []):
        payload = provider._build_payload(ChatRequest(
            messages=[], model=model, reasoning_effort=effort,
        ))
        assert payload["reasoning"]["effort"] == effort
    with pytest.raises(llm_errors.InvalidRequestError, match="reasoning.effort=none"):
        provider._build_payload(ChatRequest(messages=[], model=model, reasoning_effort="none"))
    config_provider = ChatGPTProvider({
        "auth_mode": provider.auth_mode, "default_model": model, "reasoning_effort": "none",
    })
    assert "reasoning" not in config_provider._build_payload(ChatRequest(messages=[]))
    assert entry == original
    if expected:
        choices[model].append("none")
        assert provider.get_model_list_info()["request_reasoning_efforts"] == expected_choices


@pytest.mark.asyncio
async def test_reasoning_metadata_is_bound_to_observation_account_and_freshness(
    provider, monkeypatch,
):
    entry = _entry("account-specific-slug", supported_reasoning_levels=["high"],
                   default_reasoning_level="high", input_modalities=["text"])
    catalog = {"models": [entry]}
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json=catalog))
    rows = await provider.list_models(filters={})
    assert rows[0].capabilities == ["reasoning"]
    assert rows[0].defaults == {"reasoning_effort": "high"}
    expected = {"account-specific-slug": ["high"], "latest": ["high"]}
    assert provider.get_model_list_info()["request_reasoning_efforts"] == expected
    provider._tokens["account_id"] = "another-account"
    assert provider.get_model_list_info()["request_reasoning_efforts"] == {}
    provider._tokens["account_id"] = "fixture-account"
    provider._models_cache_ttl = 0
    assert provider.get_model_list_info()["request_reasoning_efforts"] == {}
    provider._models_cache_ttl = 3600
    assert provider.get_model_list_info()["request_reasoning_efforts"] == expected
    catalog["models"] = []
    assert await provider.list_models(filters={}) == []
    assert provider.get_model_list_info()["request_reasoning_efforts"] == {}
    catalog["models"] = [entry]
    await provider.list_models(filters={})
    assert provider.get_model_list_info()["request_reasoning_efforts"] == expected
    catalog["models"] = "malformed"
    with pytest.raises(llm_errors.LLMError):
        await provider.list_models(filters={})
    assert provider.get_model_list_info()["request_reasoning_efforts"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("eligible", [False, True])
async def test_63_supersession_requires_literal_eligible_base(provider, monkeypatch, eligible):
    old = ["gpt-6-astra", "gpt-6-astra-fast", "gpt-6.2-astra", "gpt-6.2-astra-fast"]
    unaffected = ["gpt-6.2-sol", "gpt-6-luna", "gpt-6.2-astra-preview",
                  "gpt-6.2-astra-2026-11-01"]
    entries = [_entry(slug) for slug in [*old, *unaffected, "gpt-6.3-astra-fast"]]
    if eligible:
        entries.append(_entry("gpt-6.3-astra"))
    else:
        entries.append(_entry("gpt-6.3-astra", visibility="hide"))
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": entries}))
    expected = [*old, *unaffected, "gpt-6.3-astra-fast"]
    if eligible:
        expected.append("gpt-6.3-astra")
    assert _ids(await provider.list_models()) == expected
    tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["latest"] == ("gpt-6.2-sol" if eligible else "gpt-6.2-astra")
    assert _ids(await provider.list_models(filters={})) == expected
    assert _ids(await provider.list_models(filters={"include": old})) == old
    provider.default_model = "latest"
    provider._models_cache = provider._resolved_default_model = None
    # Non-Astra models retain endpoint order; there is no numerical ranking.
    assert await provider._resolve_default_model() == (
        "gpt-6.2-sol" if eligible else "gpt-6.2-astra"
    )


@pytest.mark.asyncio
async def test_63_base_can_supersede_astra_without_62_in_catalog(provider, monkeypatch):
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": [
        _entry("gpt-6-astra"), _entry("gpt-6.3-astra"),
    ]}))
    assert _ids(await provider.list_models()) == ["gpt-6-astra", "gpt-6.3-astra"]
    tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["latest"] == "gpt-6.3-astra"
    provider.default_model = "latest"
    provider._models_cache = provider._resolved_default_model = None
    assert await provider._resolve_default_model() == "gpt-6.3-astra"


@pytest.mark.asyncio
async def test_default_list_models_exposes_all_gpt6_versions_while_preserving_latest_and_family_tracks(
    provider, monkeypatch,
):
    gpt6_versions = [
        "gpt-6-astra",
        "gpt-6.2-astra",
        "gpt-6.3-astra",
        "gpt-6-sol",
        "gpt-6.1-sol",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
    ]
    returned = [*gpt6_versions, "gpt-5.4"]
    _install_transport(
        monkeypatch,
        lambda _: httpx.Response(
            200, json={"models": [_entry(slug) for slug in returned]}
        ),
    )

    listed = await provider.list_models()
    assert _ids(listed) == gpt6_versions

    info = provider.get_model_list_info()
    assert info["default_filters"] == {
        "include": ["gpt-6*"],
        "exclude": [],
        "hide_dated": False,
    }
    tracks = {track["id"]: track["resolved_model"] for track in info["family_tracks"]}
    assert tracks == {
        "latest": "gpt-6.3-astra",
        "gpt-*-astra": "gpt-6.3-astra",
        "gpt-*-sol": "gpt-6.2-sol",
        "gpt-*-luna": "gpt-6-luna",
    }

    provider.default_model = "latest"
    provider._models_cache = provider._resolved_default_model = None
    assert await provider._resolve_default_model() == "gpt-6.3-astra"
    assert await provider._resolve_model_pattern("gpt-*-astra") == "gpt-6.3-astra"
    assert await provider._resolve_model_pattern("gpt-*-sol") == "gpt-6.2-sol"
    assert await provider._resolve_model_pattern("gpt-*-luna") == "gpt-6-luna"


# Common conformance vectors from OpenAI PR141, commit 38b7b26.
@pytest.mark.asyncio
@pytest.mark.parametrize("selector,expected", [
    ({"include": ["gpt-5*", "o3-*"], "exclude": ["*-deep-research"]},
     {"gpt-5.6", "o3-mini"}),
    ({"include": []}, set()),
    ({"exclude": ["gpt-*"]}, {"o3-mini", "o3-deep-research"}),
    ({"include": ["GPT-6*"]}, {"gpt-6-solx"}),
    ({"include": ["gpt-6-????"]}, {"gpt-6-solx"}),
    ({"include": ["gpt-6-[st]*"], "exclude": ["GPT-6*"]}, set()),
])
async def test_custom_filters_replace_defaults(provider, monkeypatch, selector, expected):
    entries = [_entry(slug) for slug in [
        "gpt-5.6", "gpt-6-solx", "o3-mini", "o3-deep-research",
    ]]
    _install_transport(
        monkeypatch, lambda _: httpx.Response(200, json={"models": entries})
    )
    assert set(_ids(await provider.list_models(filters=selector))) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("selector,expected", [
    ({"hide_dated": True},
     {"gpt-6-sol", "gpt-6-only-2026-10-01", "gpt-6-preview"}),
    ({"hide_dated": True, "exclude": ["gpt-6-sol"]},
     {"gpt-6-sol-2026-10-01", "gpt-6-only-2026-10-01", "gpt-6-preview"}),
    ({"include": ["*-2026-10-01"], "hide_dated": True},
     {"gpt-6-sol-2026-10-01", "gpt-6-only-2026-10-01"}),
])
async def test_dated_alias_conformance(provider, monkeypatch, selector, expected):
    entries = [_entry(slug) for slug in [
        "gpt-6-sol", "gpt-6-sol-2026-10-01", "gpt-6-only-2026-10-01", "gpt-6-preview",
    ]]
    _install_transport(
        monkeypatch, lambda _: httpx.Response(200, json={"models": entries})
    )
    assert set(_ids(await provider.list_models(filters=selector))) == expected


@pytest.mark.asyncio
async def test_config_and_metadata_are_immutable_snapshots(monkeypatch, provider):
    config = {"include": ["gpt-5*"], "exclude": [], "hide_dated": True}
    p = ChatGPTProvider(
        {"auth_mode": provider.auth_mode, "model_filters": config},
        tokens=provider._tokens,
    )
    p._ensure_valid_tokens = AsyncMock()
    info = p.get_model_list_info()
    assert set(info) == {
        "version", "source", "filters_keyword", "filters_schema",
        "default_filters", "unfiltered", "override", "request_reasoning_efforts",
        "family_tracks",
    }
    assert info["version"] == 1 and info["source"] == "provider-api"
    assert info["filters_keyword"] == "filters" and info["override"] == "replace"
    assert info["unfiltered"] == {}
    assert provider.get_model_list_info()["default_filters"] == {
        "include": ["gpt-6*"], "exclude": [], "hide_dated": False,
    }
    httpx.AsyncClient.assert_not_called()
    config["include"].append("*")
    p.config["model_filters"]["exclude"].append("*")
    info["default_filters"]["include"].clear()
    info["filters_schema"]["properties"].clear()
    info["family_tracks"].clear()
    returned = ["gpt-5.4", "gpt-5.4-2026-10-01", "gpt-6-sol", "future"]
    _install_transport(monkeypatch, lambda _: httpx.Response(
        200, json={"models": [_entry(slug) for slug in returned]}
    ))
    assert _ids(await p.list_models()) == ["gpt-5.4"]
    assert _ids(await p.list_models(filters={})) == returned
    assert _ids(await p.list_models(filters={"include": []})) == []
    assert p.get_model_list_info()["default_filters"]["include"] == ["gpt-5*"]
    assert p.get_model_list_info()["filters_schema"]["properties"]


@pytest.mark.asyncio
@pytest.mark.parametrize("filters", [
    False, "all", [], {"include": "*"}, {"include": [None]}, {"include": [""]},
    {"include": [" "]}, {"exclude": [1]}, {"hide_dated": "false"},
    {"hide_dated": None}, {"typo": True},
])
async def test_invalid_filters_fail_before_auth_or_io(provider, filters):
    with pytest.raises((TypeError, ValueError)):
        ChatGPTProvider({"model_filters": filters})
    with pytest.raises((TypeError, ValueError)):
        await provider.list_models(filters=filters)
    provider._ensure_valid_tokens.assert_not_awaited()
    httpx.AsyncClient.assert_not_called()


def test_explicit_null_config_is_invalid():
    with pytest.raises(TypeError):
        ChatGPTProvider({"model_filters": None})


@pytest.mark.asyncio
async def test_override_snapshots_before_await_and_does_not_mutate_defaults(
    provider, monkeypatch,
):
    entered, release = asyncio.Event(), asyncio.Event()

    async def handle(_):
        entered.set()
        await release.wait()
        return httpx.Response(200, json={"models": [
            _entry("gpt-5.4"), _entry("GpT-6-Preview"),
        ]})

    _install_transport(monkeypatch, handle)
    custom = {"include": ["gpt-5*"]}
    task = asyncio.create_task(provider.list_models(filters=custom))
    await entered.wait()
    custom["include"][:] = ["*"]
    second = asyncio.create_task(provider.list_models())
    release.set()
    assert _ids(await task) == ["gpt-5.4"]
    assert _ids(await second) == ["GpT-6-Preview"]
    assert _ids(await provider.list_models(filters={
        "include": ["gPt-6*"], "exclude": ["*PREVIEW"],
    })) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["context_window", "max_output_tokens"])
@pytest.mark.parametrize("value", [True, -1, "128000", {}, []])
async def test_malformed_limits_never_become_fabricated_metadata(
    provider, monkeypatch, key, value,
):
    _install_transport(monkeypatch, lambda _: httpx.Response(
        200, json={"models": [_entry("gpt-6-sol", **{key: value})]}
    ))
    with pytest.raises(llm_errors.LLMError) as caught:
        await provider.list_models()
    assert caught.value.retryable is False


@pytest.mark.asyncio
async def test_explicit_older_inference_survives_listing_policy(provider, monkeypatch):
    requests = []

    def handle(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"models": [
                _entry("gpt-5.4"), _entry("gpt-6-sol"),
            ]})
        payload = json.loads(request.content)
        assert payload["model"] == "gpt-5.4"
        assert payload["reasoning"]["effort"] == "high"
        assert "service_tier" not in payload
        return httpx.Response(200, text="data: " + json.dumps({
            "type": "response.completed",
            "response": {"id": "fixture-response", "model": "gpt-5.4",
                         "output": [], "usage": {"input_tokens": 1, "output_tokens": 0}},
        }) + "\n\n")

    _install_transport(monkeypatch, handle)
    assert _ids(await provider.list_models()) == ["gpt-6-sol"]
    assert _ids(await provider.list_models(filters={"include": ["gpt-5*"]})) == ["gpt-5.4"]
    await provider.complete(ChatRequest(
        model="gpt-5.4", messages=[Message(role="user", content="fixture")],
    ))
    assert [request.method for request in requests] == ["GET", "GET", "POST"]


@pytest.mark.asyncio
async def test_list_models_advertises_fast_and_cheap_only_for_lightweight_tiers(
    provider, monkeypatch,
):
    entries = [
        _entry("gpt-6.2-sol"),
        _entry("gpt-6.2-sol-fast"),
        _entry("gpt-6.1-sol"),
        _entry("gpt-6-luna"),
        _entry("gpt-5.6-luna"),
        _entry("gpt-5.4-mini"),
        _entry("gpt-5.4-nano"),
    ]
    _install_transport(monkeypatch, lambda _: httpx.Response(200, json={"models": entries}))
    by_id = {row.id: row for row in await provider.list_models(filters={})}

    for fast_id in ("gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-5.4-nano"):
        assert "fast" in by_id[fast_id].capabilities
        assert "cheap" in by_id[fast_id].capabilities
    for flagship_id in ("gpt-6.2-sol", "gpt-6.2-sol-fast", "gpt-6.1-sol"):
        assert "fast" not in by_id[flagship_id].capabilities
        assert "cheap" not in by_id[flagship_id].capabilities