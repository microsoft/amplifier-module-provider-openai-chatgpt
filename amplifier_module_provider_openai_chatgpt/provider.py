"""ChatGPT subscription provider for Amplifier.

Implements the Amplifier Provider Protocol using raw httpx + manual SSE
against the public Responses API with explicit ChatGPT plan authentication,
or the legacy ChatGPT backend with Codex-compatible OAuth credentials.
"""

from __future__ import annotations

import asyncio
import copy
import difflib
import inspect
import json
import logging
import math
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from amplifier_core import ConfigField, ModelInfo, ProviderInfo
from amplifier_core import llm_errors as kernel_errors
from amplifier_core.message_models import (
    ChatRequest,
    ChatResponse,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
)
from amplifier_core.utils import redact_secrets
from amplifier_core.utils.retry import RetryConfig, retry_with_backoff

from . import plan_auth
from ._images import (
    CODEX_IMAGE_MODELS,
    PLAN_IMAGE_MODELS,
    ImageEchoStream,
    diagnostic_copy,
    has_tool_images,
    image_part,
    image_values,
    safe_image_text,
    safe_error_body,
    reject_override_images,
    tool_output,
    unsupported_image,
    validate_image_budget,
)
from ._model_listing import (
    ModelFilters,
    is_model_pattern,
    resolve_model_pattern,
    selector_schema,
    superseded_recommendations,
)
from ._plan_request import prepare_plan_payload
from ._sse import ParsedResponse, SSEError, parse_sse_events
from ._transport import configure_request
from .models import (
    DEFAULT_CACHE_TTL_SECONDS,
    FALLBACK_MODELS,
    LATEST_MODEL_SENTINEL,
    MODELS_CLIENT_VERSION,
    REASONING_NONE_UNSUPPORTED_MODELS,
    fetch_models,
    is_variant_model_id,
    reasoning_efforts,
    to_model_infos,
)
from .oauth import (
    CHATGPT_CODEX_BASE_URL,
    is_token_valid,
    load_tokens,
    refresh_tokens,
    refresh_tokens_strict,
)
from .oauth import login as oauth_login

logger = logging.getLogger(__name__)

# Config keys this provider actively reads. `priority` IS live here (read by
# the orchestrator's provider-selection logic via the attribute-then-config
# branch) -- never remove it from the allowlist. `extra_request_params` is
# app-cli-reserved and must stay allow-listed too.
_KNOWN_CONFIG_KEYS = frozenset(
    {
        "token_file_path",
        "auth_mode",
        "host_file_path",
        "app_name",
        "login_on_mount",
        "raw",
        "default_model",
        "timeout",
        "priority",
        "models_cache_ttl",
        "models_client_version",
        "model_filters",
        "use_streaming",
        "instance_id",
        "extra_request_params",
        "reasoning_effort",
        "max_retries",
        "min_retry_delay",
        "max_retry_delay",
        "retry_jitter",
    }
)

CODEX_MODE = "chatgpt_codex"

# Public family-tracking selectors advertised in get_model_list_info() so hosts
# and UIs can offer "Latest ChatGPT" / "Latest <Family>" options without
# hardcoding ChatGPT family names.
_FAMILY_TRACK_SPECS: tuple[tuple[str, str, str], ...] = (
    (LATEST_MODEL_SENTINEL, "latest", "Latest ChatGPT"),
    ("gpt-*-astra", "astra", "Latest Astra"),
    ("gpt-*-sol", "sol", "Latest Sol"),
    ("gpt-*-luna", "luna", "Latest Luna"),
)


def _retry_after(value: Any) -> float | None:
    """Return a finite server wait in seconds, including HTTP-date headers."""
    if value is None or isinstance(value, bool):
        return None
    try:
        delay = float(value)
    except (TypeError, ValueError):
        if not isinstance(value, str):
            return None
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            delay = max(0.0, date.timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return None
    return delay if math.isfinite(delay) and delay >= 0 else None


def _coded_error(
    code: str, message: str, provider: str, status: int | None = None
) -> kernel_errors.LLMError | None:
    """Specific service codes take precedence over generic HTTP status."""
    cls = None
    if code in {"insufficient_quota", "quota_exceeded", "billing_hard_limit_reached",
                "usage_limit_reached", "usage_limit_exceeded"}:
        cls = kernel_errors.QuotaExceededError
    elif code in {"invalid_api_key", "authentication_error", "unauthorized"}:
        cls = kernel_errors.AuthenticationError
    elif code in {"context_length_exceeded", "max_tokens_exceeded"}:
        cls = kernel_errors.ContextLengthError
    elif code in {"content_filter", "content_policy_violation", "safety_violation"}:
        cls = kernel_errors.ContentFilterError
    elif code in {"invalid_request", "invalid_request_error", "unsupported_parameter"}:
        cls = kernel_errors.InvalidRequestError
    elif code in {"server_error", "internal_server_error", "overloaded",
                  "overloaded_error", "service_unavailable"}:
        cls = kernel_errors.ProviderUnavailableError
    elif code in {"rate_limit", "rate_limit_error", "rate_limit_exceeded"}:
        cls = kernel_errors.RateLimitError
    if cls is None:
        return None
    return cls(message, provider=provider, status_code=status)


def _body_code(body: bytes) -> str:
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return ""
    error = data.get("error") if isinstance(data, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) else ""


def normalize_auth_mode(value: Any = None) -> str:
    """Canonical connection choice; the previous name remains an input alias."""
    if value is None or value == "legacy_codex":
        return CODEX_MODE
    if not isinstance(value, str) or value not in {CODEX_MODE, plan_auth.MODE}:
        raise ValueError("auth_mode must be chatgpt_codex or chatgpt_plan")
    return value


def validate_auth_paths(config: dict[str, Any]) -> None:
    """A blank explicit path must never select a default account implicitly."""
    for key in ("token_file_path", "host_file_path"):
        value = config.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a non-empty path or omitted")


def _warn_unknown_config_keys(config: dict[str, Any]) -> None:
    """Warn (never fail) about config keys this provider doesn't recognize,
    with a difflib did-you-mean suggestion for likely typos."""
    for key in config:
        if key in _KNOWN_CONFIG_KEYS:
            continue
        suggestions = difflib.get_close_matches(key, _KNOWN_CONFIG_KEYS, n=1)
        hint = f" Did you mean '{suggestions[0]}'?" if suggestions else ""
        logger.warning("[PROVIDER] Unknown config key '%s' is ignored.%s", key, hint)


def _coerce_bool(value: Any, *, key: str, default: bool) -> bool:
    """Coerce a config value to bool, tolerating string forms from wizards.

    Config wizards commonly persist booleans as the strings "true"/"false".
    ``bool("false")`` evaluates to ``True`` in Python -- this parses the
    string content instead of relying on Python truthiness.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes"):
            return True
        if normalized in ("false", "0", "no"):
            return False
        logger.warning(
            "[PROVIDER] Config key '%s' has unrecognized boolean value %r; "
            "defaulting to %s.",
            key,
            value,
            default,
        )
        return default
    logger.warning(
        "[PROVIDER] Config key '%s' has unexpected type %s for a boolean "
        "value (%r); coercing with bool().",
        key,
        type(value).__name__,
        value,
    )
    return bool(value)


def _coerce_float(value: Any, *, key: str, default: float) -> float:
    """Coerce a config value to float, warning and defaulting on failure."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Config key '%s' has invalid float value %r; defaulting to %s.",
            key,
            value,
            default,
        )
        return default


def _coerce_int(value: Any, *, key: str, default: int) -> int:
    """Coerce a config value to int, warning and defaulting on failure."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Config key '%s' has invalid integer value %r; "
            "defaulting to %s.",
            key,
            value,
            default,
        )
        return default


# Full endpoint for the ChatGPT Responses API
CHATGPT_CODEX_ENDPOINT = CHATGPT_CODEX_BASE_URL + "/responses"


# ---------------------------------------------------------------------------
# GPT-5.5-pro effort validator
# ---------------------------------------------------------------------------

_GPT_5_5_PRO_ALLOWED_EFFORTS = frozenset({"medium", "high", "xhigh"})

# Vocabulary of the canonical `reasoning_effort` config key -- the Responses
# API set ("minimal".."xhigh") plus "none" (the provisioning-UI default,
# meaning "leave it to the model") and "max" (added with gpt-5.6). Kept in
# step with provider-openai's `_KNOWN_REASONING_EFFORTS`: the two backends
# serve the same models, so they must accept the same spellings.
_KNOWN_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def _resolve_config_reasoning_effort(value: Any, model_id: str) -> str | None:
    """Validate/normalize the canonical `reasoning_effort` config key at mount.

    This is the config -> request bridge provider-openai has had all along
    (its __init__.py:1046-1049) and this provider lacked. Without it a
    `reasoning_effort:` in mount config -- the way the routing-matrix hook
    delivers per-role effort -- was read by nothing and silently did nothing.

    Returns the normalized effort string, or None when the key should not
    inject a reasoning block:
      - value is None / "" (key absent or blank)
      - value is "none" -- the provisioned default, meaning "use the model's
        own default". Deliberately does NOT emit reasoning={"effort": "none"}:
        absence must not start injecting a value.

    Raises:
        ValueError: when the value is not a recognized effort, or when the
            default model's accepted set is known and excludes it
            (gpt-5.5-pro accepts only {medium, high, xhigh}). Failing at
            mount is loud and immediate; failing as an HTTP 400 mid-session
            is neither.
    """
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "none":
        return None
    if normalized not in _KNOWN_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid config 'reasoning_effort'={value!r} for "
            f"provider-openai-chatgpt. Valid values: "
            f"{', '.join(sorted(_KNOWN_REASONING_EFFORTS))}. "
            f"Fix the provider config (settings.yaml / bundle config block)."
        )
    if model_id.startswith("gpt-5.5-pro") and (
        normalized not in _GPT_5_5_PRO_ALLOWED_EFFORTS
    ):
        raise ValueError(
            f"Config 'reasoning_effort'={value!r} is not accepted by model "
            f"{model_id!r}: gpt-5.5-pro requires one of "
            f"{sorted(_GPT_5_5_PRO_ALLOWED_EFFORTS)}."
        )
    return normalized


def _validate_gpt_5_5_pro_effort(model_id: str, reasoning_param: Any) -> None:
    """Pre-flight: reject effort below 'medium' for gpt-5.5-pro models."""
    if not model_id.startswith("gpt-5.5-pro"):
        return
    if reasoning_param is None:
        return
    # Handle both string ("low") and dict ({"effort": "low"}) forms
    if isinstance(reasoning_param, dict):
        effort = reasoning_param.get("effort")
    else:
        effort = reasoning_param
    if effort is None or effort in _GPT_5_5_PRO_ALLOWED_EFFORTS:
        return
    raise kernel_errors.InvalidRequestError(
        f"gpt-5.5-pro requires reasoning effort of 'medium' or above, "
        f"got '{effort}'. Allowed values: {['medium', 'high', 'xhigh']}",
        provider="openai-chatgpt",
    )


# ---------------------------------------------------------------------------
# Known reasoning-model final request restrictions
# ---------------------------------------------------------------------------


def _validate_reasoning_model_payload(payload: dict[str, Any]) -> None:
    """Check known restrictions after the extra-parameter escape hatch.

    This is not an effort allowlist: account metadata/backend remain the source
    for supported levels. Config's legacy "none" omission sentinel is already
    resolved; a literal wire effort of "none" must fail, not be coerced.
    """
    if payload.get("model") not in REASONING_NONE_UNSUPPORTED_MODELS:
        return

    def unsupported(param: str) -> None:
        error = kernel_errors.InvalidRequestError(
            f"{payload['model']} does not support {param}. Remove this parameter; "
            "the provider will not coerce it or change models.",
            provider="openai-chatgpt",
            retryable=False,
        )
        error.error_code = "unsupported_model_parameter"
        error.error_param = param
        raise error

    reasoning = payload.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else reasoning
    if effort == "none":
        unsupported("reasoning.effort=none")
    # Preserve the established subscription pass-through for other efforts.
    # Do not copy 6.2's sampling policy to a new subscription model without
    # evidence about that route.
    if payload["model"] in {"gpt-6.3-astra", "gpt-6.3-astra-fast"}:
        return
    for param in ("temperature", "top_p", "top_logprobs", "logprobs"):
        if param in payload:
            unsupported(param)
    include = payload.get("include", [])
    if isinstance(include, (list, tuple, str)) and "message.output_text.logprobs" in include:
        unsupported("include.message.output_text.logprobs")


def _tool_strict(tool: Any) -> bool:
    """The tool's own explicit strict choice; anything else is non-strict."""
    return getattr(tool, "strict", False) is True


# ---------------------------------------------------------------------------
# Provider class
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CatalogOutcome:
    """Catalog lookup result distinguishing live-empty catalogs from outages."""

    models: list[ModelInfo]
    source: str
    error: Exception | None = None


class ChatGPTProvider:
    """Amplifier provider for ChatGPT subscription API (OAuth-authenticated)."""

    name = "openai-chatgpt"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        coordinator: Any = None,
        tokens: dict[str, Any] | None = None,
    ) -> None:
        self._config = config or {}
        # PUBLIC alias of the same dict, by ecosystem convention. Every other
        # provider module (anthropic, openai, gemini, github-copilot, ollama,
        # chat-completions, vllm) exposes its mount config as `self.config`,
        # and routing-layer code reads it by that name -- hooks-routing's
        # role_pin compares a session's declared provider pin against
        # `getattr(provider, "config")`, loop-streaming reads
        # `provider.config["priority"]` as a fallback. This provider was the
        # one outlier: with only `_config`, role_pin saw `None`, declared every
        # pinned config key "drifted", and on every delegate spawn that landed
        # here warned that reasoning_effort had been "snapshotted differently
        # at mount" -- a claim it never checked, and false (the wire carried the
        # pinned effort). Measured 2026-09-07. Same object, not a copy: a write
        # through either name is visible through the other.
        self.config: dict[str, Any] = self._config
        self._coordinator = coordinator
        self._tokens = tokens
        # Explicit Codex token injection retains its in-memory precedence.
        # Tokens acquired from the configured file are not an account pin.
        self._tokens_injected = tokens is not None
        self.auth_mode = normalize_auth_mode(self._config.get("auth_mode"))
        validate_auth_paths(self._config)
        if tokens and (tokens.get("auth_mode") == plan_auth.MODE) != (
            self.auth_mode == plan_auth.MODE
        ):
            raise ValueError(
                "ChatGPT credentials do not match the selected authentication mode"
            )
        _warn_unknown_config_keys(self._config)
        self._use_default_recommendations = "model_filters" not in self._config
        self._model_filters = ModelFilters.parse(
            self._config.get("model_filters", {"include": ["gpt-6*"]})
        )

        self.priority: int = _coerce_int(
            self._config.get("priority"), key="priority", default=100
        )
        self.raw: bool = _coerce_bool(self._config.get("raw"), key="raw", default=False)
        # "latest" is the sentinel default: config absent OR explicitly
        # "latest" means dynamic resolution (see _resolve_default_model()).
        # An explicit non-sentinel value (e.g. "gpt-5.4") bypasses resolution
        # entirely and is used verbatim -- this attribute always holds the
        # CONFIGURED value, not the resolved one (see
        # self._resolved_default_model for the resolution cache).
        self.default_model: str = self._config.get(
            "default_model", LATEST_MODEL_SENTINEL
        )
        # Healthy generation may be quiet for minutes. Never reinstate an
        # implicit read/elapsed deadline: use cancellation or an actual transport
        # error to stop work. Authentication and connection acquisition retain
        # their separate bounds; an explicit numeric timeout still opts in.
        self.timeout: float | None = (
            _coerce_float(self._config["timeout"], key="timeout", default=300.0)
            if self._config.get("timeout") is not None
            else None
        )
        retries = _coerce_int(self._config.get("max_retries"), key="max_retries", default=5)
        minimum = _coerce_float(self._config.get("min_retry_delay"), key="min_retry_delay", default=1.0)
        maximum = _coerce_float(self._config.get("max_retry_delay"), key="max_retry_delay", default=60.0)
        if retries < 0 or retries > 2**32 - 1:
            raise ValueError("max_retries must be a non-negative 32-bit integer")
        if not all(math.isfinite(v) and v >= 0 for v in (minimum, maximum)) or minimum > maximum:
            raise ValueError("retry delays must be finite, non-negative, and min <= max")
        self._retry_config = RetryConfig(
            max_retries=retries, initial_delay=minimum, max_delay=maximum,
            jitter=_coerce_bool(self._config.get("retry_jitter"), key="retry_jitter", default=True),
        )
        self._token_file_path: str | None = self._config.get("token_file_path")
        if self.auth_mode == plan_auth.MODE and self._token_file_path is None:
            self._token_file_path = plan_auth.DEFAULT_TOKEN_FILE

        # Canonical effort knob from mount config -- validated here so a bad
        # value fails at mount, not as an HTTP 400 mid-session. `None` means
        # "don't inject": the request-time branch in _build_payload then
        # falls through to whatever the model does by default.
        self.reasoning_effort: str | None = _resolve_config_reasoning_effort(
            self._config.get("reasoning_effort"), self.default_model
        )

        # Streaming flag: emit token-level streaming events when True
        self.use_streaming: bool = _coerce_bool(
            self._config.get("use_streaming"), key="use_streaming", default=True
        )

        # Settings-only override for the FRAGILE version-gating constant in
        # models.py (MODELS_CLIENT_VERSION). See models.py for why this is
        # fragile -- exposing it as config lets an operator work around a
        # backend version-gating change without waiting on a code release.
        self.models_client_version: str = self._config.get(
            "models_client_version", MODELS_CLIENT_VERSION
        )

        # Arbitrary Responses-API payload fields merged in last (after every
        # other field is computed). WARNING: this ChatGPT backend enforces a
        # strict payload schema and is known to reject unrecognized
        # top-level fields -- common Chat-Completions-style params such as
        # `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`,
        # and `logprobs` are NOT accepted by this Responses-API-style
        # endpoint. Verify any new key against the live backend before
        # relying on it.
        _extra_raw = self._config.get("extra_request_params")
        if _extra_raw is not None and not isinstance(_extra_raw, dict):
            logger.warning(
                "[PROVIDER] Config key 'extra_request_params' must be a "
                "dict; got %s. Ignoring.",
                type(_extra_raw).__name__,
            )
            _extra_raw = None
        self.extra_request_params: dict[str, Any] = _extra_raw or {}

        # Model catalog cache: (monotonic_timestamp, models) or None when empty.
        self._models_cache_ttl: float = _coerce_float(
            self._config.get("models_cache_ttl"),
            key="models_cache_ttl",
            default=DEFAULT_CACHE_TTL_SECONDS,
        )
        self._media_catalog: tuple[float, tuple, dict[str, bool]] | None = None
        self._reasoning_catalog: tuple[float, tuple, dict[str, tuple[str, ...]]] | None = None
        self._discovered_models: tuple[float, tuple, tuple[ModelInfo, ...]] | None = None
        self._models_cache: tuple[float, list[ModelInfo]] | None = None
        self._models_cache_account: tuple[float, tuple] | None = None
        self._models_lock = asyncio.Lock()

        # Monotonic generations invalidate stale in-flight discovery/catalog/pin
        # writes when login() or an account switch occurs concurrently.
        self._auth_generation: int = 0
        self._discovery_generation: int = 0
        self._inference_account: tuple | None = (
            self._media_account() if self._tokens is not None else None
        )

        # "latest" and glob-pattern resolution caches: held for the provider
        # instance's lifetime so resolved tracks stay session-pinned (see
        # _resolve_default_model(), _resolve_latest_model(), and
        # _resolve_model_pattern()).
        self._resolved_default_model: str | None = None
        self._default_model_lock = asyncio.Lock()
        self._resolved_model_patterns: dict[str, str] = {}
        self._resolved_pins_scope: tuple[int, tuple] | None = None
        self._pattern_resolution_lock = self._default_model_lock

        # No persistent client — httpx.AsyncClient is created per-request in complete().
        # This is intentional: token refresh may change headers between calls.

    # ------------------------------------------------------------------
    # Provider Protocol
    # ------------------------------------------------------------------

    def _usable_models_cache(
        self, *, require_fresh: bool = False
    ) -> tuple[float, list[ModelInfo]] | None:
        if self._models_cache is None:
            return None
        cached_at, models = self._models_cache
        if (
            self._models_cache_account is not None
            and self._models_cache_account[0] == cached_at
            and self._models_cache_account[1] != self._media_account()
        ):
            return None
        if require_fresh and time.monotonic() - cached_at >= self._models_cache_ttl:
            return None
        return cached_at, models

    def _known_catalog_models(self) -> tuple[Sequence[ModelInfo], bool]:
        """Return synchronous in-memory catalog models and whether they are live."""
        live_discovered = self._live_discovered_models()
        cached = self._usable_models_cache()
        if live_discovered is not None:
            if (
                cached is not None
                and self._discovered_models is not None
                and cached[0] > self._discovered_models[0]
            ):
                return cached[1], True
            return live_discovered, True
        if cached is not None:
            return cached[1], True
        if self.auth_mode == plan_auth.MODE:
            return (), False
        return to_model_infos(FALLBACK_MODELS), False

    def _pinned_latest(self) -> str | None:
        """Return the pinned target for ``"latest"`` without leaking a concrete default."""
        if self.default_model == LATEST_MODEL_SENTINEL:
            return self._resolved_default_model
        return self._resolved_model_patterns.get(LATEST_MODEL_SENTINEL)

    def _lookup_concrete_limits(
        self, model_id: str, models: Sequence[ModelInfo]
    ) -> tuple[int, int] | None:
        lookup = model_id
        if self.auth_mode != plan_auth.MODE and lookup.endswith("-fast"):
            lookup = lookup.removesuffix("-fast")
        for model in models:
            if model.id != lookup:
                continue
            context_window = model.context_window
            max_output_tokens = model.max_output_tokens
            if (
                isinstance(context_window, int)
                and not isinstance(context_window, bool)
                and context_window > 0
                and isinstance(max_output_tokens, int)
                and not isinstance(max_output_tokens, bool)
                and max_output_tokens > 0
            ):
                return context_window, max_output_tokens
            return None
        return None

    def _select_model_spec(
        self, request: ChatRequest, options: Mapping[str, Any]
    ) -> tuple[str, bool]:
        """Return ``(winning_model_spec, used_default_model)`` in precedence order.

        Precedence: ``extra_request_params["model"]`` > ``request.model`` >
        ``kwargs["model"]`` / ``request_options["model"]`` > ``self.default_model``.
        """
        extra_model = self.extra_request_params.get("model")
        if isinstance(extra_model, str) and extra_model:
            return extra_model, False
        if isinstance(request.model, str) and request.model:
            return request.model, False
        opt_model = options.get("model")
        if isinstance(opt_model, str) and opt_model:
            return opt_model, False
        return self.default_model, True

    def _known_model_limits(self) -> tuple[int, int] | None:
        """Return valid planning limits for the selected known model.

        This accessor is intentionally synchronous and consults only the
        in-memory live discovery / catalog cache or the built-in fallback
        catalog. It never authenticates or fetches a catalog merely to answer
        ``get_info()``. Unresolved ``"latest"`` and unresolved globs (not yet
        pinned and not live-discovered) omit guessed static limits. A model
        with either limit absent, non-positive, or boolean remains unknown
        rather than being represented by a provider-wide default.
        """
        model_id = self._resolved_default_model or self.default_model
        return self._model_limits_for(model_id, allow_unpinned_static_pattern=False)

    @staticmethod
    def _strip_media_for_budget(dumped_request: Any) -> Any:
        """Strip raw base64 media payloads strictly inside message content blocks."""
        if not isinstance(dumped_request, dict):
            return dumped_request
        messages = dumped_request.get("messages")
        if not isinstance(messages, list):
            return dumped_request
        new_messages = []
        changed = False
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                new_messages.append(msg)
                continue
            new_parts = []
            msg_changed = False
            for part in msg["content"]:
                if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                    new_parts.append(part)
                    continue
                btype = part["type"]
                if btype == "image" and isinstance(part.get("source"), dict):
                    src = part["source"]
                    if isinstance(src.get("data"), str) and len(src["data"]) > 64:
                        new_parts.append({**part, "source": {**src, "data": "<image_data>"}})
                        msg_changed = True
                    else:
                        new_parts.append(part)
                elif btype in {"image_url", "input_image"} and "image_url" in part:
                    new_parts.append({**part, "image_url": "<image_url>"})
                    msg_changed = True
                else:
                    new_parts.append(part)
            if msg_changed:
                changed = True
                new_messages.append({**msg, "content": new_parts})
            else:
                new_messages.append(msg)
        return {**dumped_request, "messages": new_messages} if changed else dumped_request

    def _model_limits_for(
        self,
        model_id: str | None,
        *,
        allow_unpinned_static_pattern: bool = True,
    ) -> tuple[int, int] | None:
        if not model_id:
            return self._known_model_limits()
        models, is_live = self._known_catalog_models()
        lookup = model_id
        if lookup == LATEST_MODEL_SENTINEL:
            pinned = self._pinned_latest()
            if pinned is None:
                return None
            lookup = pinned
        elif is_model_pattern(lookup):
            pinned = self._resolved_model_patterns.get(lookup)
            if pinned is None and lookup == self.default_model:
                pinned = self._resolved_default_model
            if pinned is not None:
                lookup = pinned
            elif is_live or allow_unpinned_static_pattern:
                resolved = resolve_model_pattern(lookup, [m.id for m in models])
                if resolved is None:
                    return None
                lookup = resolved
            else:
                return None
        # Never fall back to the default model's limits for an explicit unknown model.
        return self._lookup_concrete_limits(lookup, models)

    def request_budget(
        self,
        request: ChatRequest,
        *,
        context_estimate: int,
        request_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """Return synchronous preflight input budget when model limits are known.

        Never triggers OAuth login or catalog network fetches.
        """
        import math

        if isinstance(context_estimate, bool) or not isinstance(context_estimate, int) or context_estimate < 0:
            raise ValueError("context_estimate must be a nonnegative integer")
        options: dict[str, Any] = dict(request_options or {})
        for k, v in kwargs.items():
            if v is not None or k not in options:
                options[k] = v
        model_spec, used_default = self._select_model_spec(request, options)
        model_id: str | None = (
            self._resolved_default_model
            if used_default and self._resolved_default_model is not None
            else (model_spec if isinstance(model_spec, str) else None)
        )
        limits = self._model_limits_for(model_id, allow_unpinned_static_pattern=True)
        if limits is None:
            return None
        context_window, default_output = limits
        req_out = request.max_output_tokens or options.get("max_output_tokens") or options.get("max_tokens")
        output_reserve = (
            int(req_out)
            if isinstance(req_out, int) and not isinstance(req_out, bool) and req_out > 0
            else default_output
        )
        # ChatGPT Codex backend does not accept max_output_tokens on the wire and its
        # advertised context_window (e.g. 272,000) is already the effective input window
        # (net of the 128K output budget on 400K-total models). Subtract only a bounded
        # safety buffer instead of double-subtracting 128K.
        safety_margin = min(4096, max(1, context_window // 16))
        allowance = max(1, context_window - safety_margin)
        sanitized = self._strip_media_for_budget(request.model_dump(mode="json", exclude_none=True))
        serialized = len(json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        estimated = max(context_estimate, math.ceil(serialized / 3.0))
        if estimated <= allowance:
            target = context_estimate
        elif context_estimate <= 0:
            target = 0
        else:
            target = min(
                context_estimate - 1,
                max(1, math.floor(context_estimate * allowance / estimated) - 1),
            )
        return {
            "estimated_input_tokens": max(0, int(estimated)),
            "input_limit_tokens": int(allowance),
            "max_output_tokens": int(output_reserve),
            "context_token_budget": max(0, int(target)),
            "context_window_tokens": int(context_window),
        }

    def get_info(self) -> ProviderInfo:
        """Return provider metadata.

        The selected mode advertises its OAuth flow through ``capabilities``.
        Applications can invoke :meth:`auth_status` / :meth:`login` rather than
        asking for a static API key.

        ``credential_env_vars`` is deliberately empty: this provider
        authenticates via OAuth device-code login, not an environment
        variable API key.

        ``config_fields`` exposes the connection mode through the kernel's
        generic choice contract. Login remains a separate explicit flow.

        ``defaults["model"]`` and reported planning limits never trigger a
        network call (this method must stay synchronous and side-effect-free
        -- configuration UIs call it eagerly). ``context_window`` and
        ``max_output_tokens`` are included together only when both positive,
        non-boolean values are known for the selected model from the
        in-memory catalog cache or built-in catalog. They are advisory
        planning metadata for context-compaction consumers, not an enforced
        output reservation, backend acceptance guarantee, or request payload
        parameter. Unknown and unresolved models omit both rather than
        inheriting a provider-wide 1M claim.

        When ``default_model`` is the ``"latest"`` sentinel and resolution
        hasn't happened yet on this instance (no `complete()` call has
        needed it), it presents the sentinel plus
        the fallback that would apply if resolution can't reach the live
        catalog -- e.g. ``"latest (resolves lazily; falls back to
        gpt-5.6-sol)"`` -- rather than silently showing a placeholder as if
        it were a real, pinned model id. Once resolved, the concrete
        resolved model id is shown instead.
        """
        if self._resolved_default_model is not None:
            model_display = self._resolved_default_model
        elif is_model_pattern(self.default_model) and self.default_model in self._resolved_model_patterns:
            model_display = self._resolved_model_patterns[self.default_model]
        elif (
            self.default_model == LATEST_MODEL_SENTINEL
            and self.auth_mode == plan_auth.MODE
        ):
            model_display = "latest (from the selected ChatGPT account)"
        elif self.default_model == LATEST_MODEL_SENTINEL:
            model_display = (
                f"{LATEST_MODEL_SENTINEL} (resolves lazily; "
                f"falls back to {FALLBACK_MODELS[0]['slug']})"
            )
        else:
            model_display = self.default_model

        defaults: dict[str, Any] = {"model": model_display, "auth_mode": self.auth_mode}
        model_limits = self._known_model_limits()
        if model_limits is not None:
            context_window, max_output_tokens = model_limits
            defaults["context_window"] = context_window
            defaults["max_output_tokens"] = max_output_tokens

        capabilities = ["streaming", "tools", "reasoning"]
        if self.auth_mode == plan_auth.MODE:
            capabilities.extend(["auth:oauth_pkce", "output_limit:service_default_only"])
        else:
            capabilities.append("auth:oauth_device_code")

        return ProviderInfo(
            id="openai-chatgpt",
            display_name="ChatGPT plan"
            if self.auth_mode == plan_auth.MODE
            else "ChatGPT Codex",
            capabilities=capabilities,
            credential_env_vars=[],
            defaults=defaults,
            config_fields=[
                ConfigField(
                    id="auth_mode",
                    display_name="ChatGPT connection",
                    field_type="choice",
                    prompt=(
                        "Choose chatgpt_codex for Codex device sign-in, or "
                        "chatgpt_plan for ChatGPT plan browser sign-in"
                    ),
                    choices=[CODEX_MODE, plan_auth.MODE],
                    default=CODEX_MODE,
                    required=False,
                ),
                ConfigField(
                    id="token_file_path",
                    display_name="Credential file",
                    field_type="text",
                    prompt="Credential file (leave blank for the selected mode's separate default)",
                    required=False,
                ),
                ConfigField(
                    id="host_file_path",
                    display_name="Host identity file",
                    field_type="text",
                    prompt="Host identity file (leave blank for host.json beside the plan credential file)",
                    required=False,
                    show_when={"auth_mode": plan_auth.MODE},
                ),
                ConfigField(
                    id="app_name",
                    display_name="Application name",
                    field_type="text",
                    prompt="Actual application name to show during ChatGPT plan sign-in",
                    default=plan_auth.DEFAULT_APP_NAME,
                    required=False,
                    show_when={"auth_mode": plan_auth.MODE},
                ),
            ],
        )

    def _live_discovered_models(self) -> tuple[ModelInfo, ...] | None:
        """Return fresh live ModelInfos from list_models() for the current account."""
        if self._discovered_models is None:
            return None
        at, account, models = self._discovered_models
        if account != self._media_account() or time.monotonic() - at >= self._models_cache_ttl:
            return None
        return models

    def _select_latest_model(self, model_ids: Sequence[str]) -> str | None:
        """Select the flagship-first 'latest' model from a sequence of model IDs."""
        ids = list(model_ids)
        if not ids:
            return None
        superseded = superseded_recommendations(ids)
        eligible = [model_id for model_id in ids if model_id not in superseded]
        if not eligible:
            return None
        if self.auth_mode == plan_auth.MODE:
            return eligible[0]
        return next(
            (model_id for model_id in eligible if not is_variant_model_id(model_id)),
            eligible[0],
        )

    def _family_tracks(self) -> list[dict[str, str]]:
        """Describe family-tracking selectors locally, without auth or I/O."""
        live_models = self._live_discovered_models()
        if live_models is not None:
            candidates: Sequence[str] = tuple(model.id for model in live_models)
            source = "live"
        elif self.auth_mode == plan_auth.MODE:
            # Never fabricate synthetic fallback models for ChatGPT plan mode
            # before live discovery has succeeded.
            return []
        else:
            candidates = tuple(entry["slug"] for entry in FALLBACK_MODELS)
            source = "static"

        tracks: list[dict[str, str]] = []
        for pattern, family, display_name in _FAMILY_TRACK_SPECS:
            if pattern == LATEST_MODEL_SENTINEL:
                resolved = self._select_latest_model(candidates)
            else:
                resolved = resolve_model_pattern(pattern, candidates)
            if isinstance(resolved, str) and resolved:
                tracks.append(
                    {
                        "id": pattern,
                        "family": family,
                        "display_name": display_name,
                        "resolved_model": resolved,
                        "source": source,
                    }
                )
        return tracks

    def get_model_list_info(self) -> dict[str, Any]:
        """Describe the selector extension locally, without authentication or I/O."""
        tracks = self._family_tracks()
        return {
            "version": 1,
            "source": "provider-api",
            "filters_keyword": "filters",
            "filters_schema": selector_schema(),
            "default_filters": self._model_filters.as_dict(),
            "unfiltered": {},
            "override": "replace",
            "request_reasoning_efforts": self._observed_reasoning_efforts(tracks),
            "family_tracks": tracks,
        }

    async def list_models(
        self, *, filters: Mapping[str, object] | None = None
    ) -> list[ModelInfo]:
        """Fetch current account models without fallback, synthetic IDs, or caching.

        None uses the immutable configured defaults (gpt-6* when unconfigured,
        with known older recommendations superseded only by available bases).
        An explicit mapping replaces those defaults; {} disables all selectors.
        Both authentication modes have real catalogs. Empty successful catalogs
        stay empty; failures raise the existing kernel error types. Selection
        settings (model, default_model, reasoning_effort, priority) do not select,
        filter, or reorder inventory. Catalog/default-model caches are untouched.
        File-backed Codex credentials are re-read on every call; explicit token
        injection keeps its existing precedence. Plan authentication already
        resolves the configured file on every call.
        """
        policy = self._model_filters if filters is None else ModelFilters.parse(filters)
        # A failed/empty fresh discovery must not leave old effort choices or
        # live family tracks masquerading as current account metadata.
        self._discovery_generation += 1
        self._reasoning_catalog = None
        self._discovered_models = None
        try:
            await self._ensure_valid_tokens(fresh_from_file=True)
            # Capture a fresh discovery generation AFTER token adoption so an
            # account switch inside _ensure_valid_tokens(fresh_from_file=True)
            # invalidates any earlier concurrent fetch without causing this
            # Account B discovery call to fail its own publication guard.
            self._discovery_generation += 1
            discovery_gen = self._discovery_generation
            auth_gen = self._auth_generation
            account = self._media_account()
            tokens = self._tokens
            if self.auth_mode == plan_auth.MODE:
                from .models import fetch_plan_models

                entries = await fetch_plan_models(
                    access_token=tokens["access_token"], strict=True
                )
            else:
                entries = await fetch_models(
                    access_token=tokens["access_token"],
                    account_id=tokens["account_id"],
                    client_version=self.models_client_version,
                    strict=True,
                )
            models = to_model_infos(
                entries, include_speed_variants=False, strict=True, image_models=self._image_models,
            )
            discovered_models = to_model_infos(
                entries,
                include_speed_variants=self.auth_mode != plan_auth.MODE,
                strict=False,
                image_models=self._image_models,
            )
            if (
                self._discovery_generation == discovery_gen
                and self._auth_generation == auth_gen
                and self._media_account() == account
            ):
                observed_at = time.monotonic()
                self._remember_media_catalog(models, observed_at=observed_at, account=account)
                self._discovered_models = (
                    observed_at,
                    account,
                    tuple(discovered_models),
                )
                self._reasoning_catalog = (
                    observed_at,
                    account,
                    {
                        entry["slug"]: tuple(efforts)
                        for entry in entries
                        if (efforts := reasoning_efforts(entry))
                    },
                )
        except kernel_errors.LLMError:
            raise
        except httpx.TimeoutException:
            raise kernel_errors.LLMTimeoutError(
                "ChatGPT model discovery timed out",
                provider=self.name,
                retryable=True,
            ) from None
        except httpx.TransportError:
            raise kernel_errors.ProviderUnavailableError(
                "ChatGPT model discovery connection failed",
                provider=self.name,
                retryable=True,
            ) from None
        except Exception:
            raise kernel_errors.LLMError(
                "ChatGPT model discovery failed: invalid catalog or credentials",
                provider=self.name,
                retryable=False,
            ) from None
        selected = set(policy.select([model.id for model in models]))
        if filters is None and self._use_default_recommendations:
            selected -= superseded_recommendations([model.id for model in models])
        # Keep endpoint order (used by existing callers), byte-exact IDs and
        # metadata. Selectors never change inference configuration or caches.
        return [model for model in models if model.id in selected]

    async def _get_catalog_outcome(
        self,
        *,
        allow_unauthenticated_fallback: bool = False,
        use_live_discovery: bool = False,
    ) -> _CatalogOutcome:
        """Fetch or read the catalog, preserving live-empty vs outage distinctions."""
        if use_live_discovery:
            live_models = self._live_discovered_models()
            if live_models is not None:
                if not live_models:
                    return _CatalogOutcome(models=[], source="live_empty")
                return _CatalogOutcome(models=list(live_models), source="live_discovery")

        cached = self._usable_models_cache(require_fresh=True)
        if cached is not None:
            return _CatalogOutcome(models=cached[1], source="live_cache")

        async with self._models_lock:
            if use_live_discovery:
                live_models = self._live_discovered_models()
                if live_models is not None:
                    if not live_models:
                        return _CatalogOutcome(models=[], source="live_empty")
                    return _CatalogOutcome(models=list(live_models), source="live_discovery")

            cached = self._usable_models_cache(require_fresh=True)
            if cached is not None:
                return _CatalogOutcome(models=cached[1], source="live_cache")

            try:
                await self._ensure_valid_tokens()
                generation = self._auth_generation
                account = self._media_account()
                tokens = self._tokens
                if self.auth_mode == plan_auth.MODE:
                    from .models import fetch_plan_models

                    entries = await fetch_plan_models(
                        access_token=tokens["access_token"]
                    )
                else:
                    entries = await fetch_models(
                        access_token=tokens["access_token"],
                        account_id=tokens["account_id"],
                        client_version=self.models_client_version,
                    )
                if not entries:
                    return _CatalogOutcome(models=[], source="live_empty")
                models = to_model_infos(entries, image_models=self._image_models)
                if self._auth_generation == generation and self._media_account() == account:
                    observed_at = time.monotonic()
                    self._remember_media_catalog(
                        models, observed_at=observed_at, account=account
                    )
                    self._models_cache = (observed_at, models)
                    self._models_cache_account = (observed_at, account)
                return _CatalogOutcome(models=models, source="live_fetch")
            except kernel_errors.AuthenticationError:
                if allow_unauthenticated_fallback and self.auth_mode != plan_auth.MODE:
                    return _CatalogOutcome(
                        models=to_model_infos(FALLBACK_MODELS),
                        source="unauthenticated_fallback",
                    )
                raise
            except Exception as exc:
                if self.auth_mode == plan_auth.MODE:
                    if isinstance(exc, httpx.TimeoutException):
                        raise kernel_errors.LLMTimeoutError(
                            "ChatGPT model catalog fetch timed out",
                            provider=self.name,
                            retryable=True,
                        ) from None
                    if isinstance(exc, httpx.TransportError):
                        raise kernel_errors.ProviderUnavailableError(
                            "ChatGPT model catalog connection failed",
                            provider=self.name,
                            retryable=True,
                        ) from None
                    # Account-specific availability must never be invented from
                    # the legacy fallback catalog, including on network failure.
                    raise
                logger.warning(
                    "Failed to fetch live model catalog, using fallback: %s", exc
                )
                logger.debug("Live model catalog fetch failure detail", exc_info=True)
                # Do not cache the fallback — next call should retry.
                return _CatalogOutcome(
                    models=to_model_infos(FALLBACK_MODELS),
                    source="outage_fallback",
                    error=exc,
                )

    async def _get_catalog(self) -> list[ModelInfo]:
        """Fetch and cache the live model catalog.

        Fast path (no lock): if a non-expired cache entry exists, return it.
        Slow path (under lock, with double-check): call
        :func:`~.models.fetch_models`, convert via
        :func:`~.models.to_model_infos`, and store in cache.

        On *any* exception (network error, auth failure, parse error, …)
        the fallback catalog is returned and the cache is **not** updated,
        so the next call will retry the live fetch.

        Returns:
            List of :class:`~amplifier_core.ModelInfo` objects.
        """
        outcome = await self._get_catalog_outcome(
            allow_unauthenticated_fallback=False,
            use_live_discovery=False,
        )
        if outcome.source == "live_empty":
            if self.auth_mode == plan_auth.MODE:
                raise ValueError("Live model catalog returned 0 usable entries")
            logger.warning(
                "Failed to fetch live model catalog, using fallback: %s",
                "Live model catalog returned 0 usable entries",
            )
            return to_model_infos(FALLBACK_MODELS)
        return outcome.models

    async def _resolve_latest_model(self) -> str:
        """Resolve ``"latest"`` lazily via live discovery/catalog and pin per session."""
        pinned = self._pinned_latest()
        if pinned is not None:
            return pinned

        async with self._pattern_resolution_lock:
            pinned = self._pinned_latest()
            if pinned is not None:
                return pinned

            generation = self._auth_generation
            outcome = await self._get_catalog_outcome(
                allow_unauthenticated_fallback=True,
                use_live_discovery=True,
            )
            if outcome.source == "live_empty":
                raise kernel_errors.InvalidRequestError(
                    "Model 'latest' matched no available models.",
                    provider=self.name,
                    model=LATEST_MODEL_SENTINEL,
                    status_code=400,
                    retryable=False,
                )

            resolved = self._select_latest_model([m.id for m in outcome.models])
            if not resolved:
                if outcome.source in {"outage_fallback", "unauthenticated_fallback"}:
                    resolved = FALLBACK_MODELS[0]["slug"]
                else:
                    raise kernel_errors.InvalidRequestError(
                        "Model 'latest' matched no available models.",
                        provider=self.name,
                        model=LATEST_MODEL_SENTINEL,
                        status_code=400,
                        retryable=False,
                    )

            reason = {
                "live_discovery": "live discovery",
                "live_cache": "live catalog",
                "live_fetch": "live catalog",
                "unauthenticated_fallback": "unauthenticated -- using static fallback",
                "outage_fallback": "catalog unavailable -- using temporary static fallback",
            }[outcome.source]

            if outcome.source != "outage_fallback" and self._auth_generation == generation:
                self._resolved_model_patterns[LATEST_MODEL_SENTINEL] = resolved
                if self.default_model == LATEST_MODEL_SENTINEL:
                    self._resolved_default_model = resolved
                self._resolved_pins_scope = (generation, self._media_account())
            logger.info(
                "[PROVIDER] %s '%s' resolved to '%s' (%s)",
                "default_model" if self.default_model == LATEST_MODEL_SENTINEL else "model",
                LATEST_MODEL_SENTINEL,
                resolved,
                reason,
            )
            return resolved

    async def _resolve_default_model(self) -> str:
        """Resolve ``self.default_model`` to a concrete model id.

        ``self.default_model`` holds the CONFIGURED value verbatim (see
        ``__init__``). When it is the ``"latest"`` sentinel or a glob pattern,
        this method performs dynamic resolution via the shared resolvers;
        otherwise the configured value is returned as-is (no network, no
        caching needed -- an explicit config value is never ambiguous).
        """
        if is_model_pattern(self.default_model):
            return await self._resolve_model_pattern(self.default_model)
        if self.default_model != LATEST_MODEL_SENTINEL:
            return self.default_model
        return await self._resolve_latest_model()

    async def _resolve_model_pattern(self, pattern: str) -> str:
        """Resolve a glob model pattern lazily, pin per instance, and fail closed."""
        cached = self._resolved_model_patterns.get(pattern)
        if cached is not None:
            return cached

        async with self._pattern_resolution_lock:
            cached = self._resolved_model_patterns.get(pattern)
            if cached is not None:
                return cached

            generation = self._auth_generation
            outcome = await self._get_catalog_outcome(
                allow_unauthenticated_fallback=True,
                use_live_discovery=True,
            )
            if outcome.source == "live_empty":
                raise kernel_errors.InvalidRequestError(
                    f"Model pattern {pattern!r} matched no available models.",
                    provider=self.name,
                    model=pattern,
                    status_code=400,
                    retryable=False,
                )

            candidates = [m.id for m in outcome.models]
            resolved = resolve_model_pattern(pattern, candidates)
            if not resolved:
                if outcome.source == "outage_fallback":
                    raise kernel_errors.ProviderUnavailableError(
                        f"Unable to resolve model pattern {pattern!r} while live model catalog is unavailable.",
                        provider=self.name,
                        model=pattern,
                        retryable=True,
                    )
                raise kernel_errors.InvalidRequestError(
                    f"Model pattern {pattern!r} matched no available models.",
                    provider=self.name,
                    model=pattern,
                    status_code=400,
                    retryable=False,
                )

            reason = {
                "live_discovery": "live discovery",
                "live_cache": "live catalog",
                "live_fetch": "live catalog",
                "unauthenticated_fallback": "unauthenticated -- using static fallback",
                "outage_fallback": "catalog unavailable -- using temporary static fallback",
            }[outcome.source]

            if outcome.source != "outage_fallback" and self._auth_generation == generation:
                self._resolved_model_patterns[pattern] = resolved
                if pattern == self.default_model:
                    self._resolved_default_model = resolved
                self._resolved_pins_scope = (generation, self._media_account())
            logger.info(
                "[PROVIDER] model pattern '%s' resolved to '%s' (%s)",
                pattern,
                resolved,
                reason,
            )
            return resolved

    async def _resolve_model_spec(self, model_spec: str) -> str:
        """Resolve ``"latest"``, a glob pattern, or pass a concrete ID untouched."""
        if model_spec == LATEST_MODEL_SENTINEL:
            return await self._resolve_latest_model()
        if is_model_pattern(model_spec):
            return await self._resolve_model_pattern(model_spec)
        return model_spec

    # ------------------------------------------------------------------
    # Auth surface (capability marker: "auth:oauth-device-code")
    # ------------------------------------------------------------------
    #
    # These two members are the onboarding contract app-cli's wizard/login
    # step duck-types onto: auth_status() to know whether login is needed,
    # login() to actually run it. Mounting stays offline; authenticated operations
    # use _ensure_valid_tokens() before contacting the model service.

    def auth_status(self) -> str:
        """Return this provider's current OAuth authentication state.

        Checks in-memory tokens first (fast path), then re-reads tokens from
        disk (another process -- e.g. `amplifier provider login` -- may have
        completed a login since this instance was constructed).

        Returns:
            ``"authenticated"``: a valid, unexpired token is available.
            ``"expired"``: tokens exist (in memory or on disk) but do not
                pass :func:`~.oauth.is_token_valid` (missing/expired).
            ``"unauthenticated"``: no tokens were found anywhere.
        """
        if self.auth_mode == plan_auth.MODE:
            status = plan_auth.auth_status(self._token_file_path)
            return (
                "authenticated"
                if status["authenticated"] and status["plan_enabled"]
                else "unauthenticated"
            )
        if is_token_valid(self._tokens):
            return "authenticated"

        disk_tokens = load_tokens(path=self._token_file_path)
        if disk_tokens and disk_tokens.get("auth_mode") == plan_auth.MODE:
            return "unauthenticated"
        if is_token_valid(disk_tokens):
            return "authenticated"

        if self._tokens or disk_tokens:
            return "expired"

        return "unauthenticated"

    async def login(self, print_fn: Callable[[str], None] | None = None) -> bool:
        """Run explicit login for the selected mode and adopt resulting tokens.

        Thin instance wrapper over :func:`~.oauth.login`. This is the
        out-of-band entrypoint app-cli's `amplifier provider login` command
        (and its onboarding wizard) call directly -- unlike `mount()`, this
        can run at any time, not just at session start.

        Args:
            print_fn: Optional callable to receive the device-code
                verification URL and user code, instead of stderr (e.g. an
                app-cli output channel). Defaults to None, which prints to
                stderr -- the same behavior `mount()` has always used.

        Returns:
            True when the connection is ready for inference. Plan identity-only
            consent is saved but returns False until plan permission is granted.

        Raises:
            RuntimeError: If the device-code flow fails (see
                :func:`~.oauth.login`).
        """
        if self.auth_mode == plan_auth.MODE:
            status = plan_auth.auth_status(self._token_file_path)
            tokens = await plan_auth.login(
                token_file_path=self._token_file_path,
                host_file_path=self._config.get("host_file_path"),
                app_name=self._config.get("app_name", plan_auth.DEFAULT_APP_NAME),
                request_plan_permission=bool(
                    status["subject"]
                    and status["client_id"]
                    and not status["plan_permission_granted"]
                ),
                print_fn=print_fn,
            )
        else:
            existing = load_tokens(path=self._token_file_path)
            if existing and existing.get("auth_mode") == plan_auth.MODE:
                raise kernel_errors.AuthenticationError(
                    "This file contains ChatGPT plan credentials. Choose a separate credential file for chatgpt_codex.",
                    provider=self.name,
                    retryable=False,
                )
            tokens = await oauth_login(
                token_file_path=self._token_file_path, print_fn=print_fn
            )
        self._tokens = tokens
        self._tokens_injected = False
        self._auth_generation += 1
        self._discovery_generation += 1
        self._inference_account = self._media_account() if self._tokens is not None else None
        self._models_cache = None
        self._models_cache_account = None
        self._discovered_models = None
        self._reasoning_catalog = None
        self._media_catalog = None
        self._resolved_default_model = None
        self._resolved_model_patterns.clear()
        self._resolved_pins_scope = None
        # Identity-only consent is a saved login, but not an inference-ready
        # provider. Generic hosts must not announce it as a usable connection.
        return (
            self.auth_status() == "authenticated"
            if self.auth_mode == plan_auth.MODE
            else True
        )

    def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]:
        """Parse tool calls from a ChatResponse.

        Args:
            response: Typed chat response containing tool_calls.

        Returns:
            List of ToolCall objects from the response, or [] if none present.
        """
        if not response.tool_calls:
            return []
        return list(response.tool_calls)

    # ------------------------------------------------------------------
    # Payload construction
    # ------------------------------------------------------------------

    @staticmethod
    def _message_tool_calls(message: Any) -> list[ToolCall]:
        """Normalize typed and cold-history dictionary calls without mutation."""
        def invalid() -> None:
            error = kernel_errors.InvalidRequestError(
                "Assistant tool_calls must contain calls with nonempty id/name and object arguments.",
                provider="openai-chatgpt", retryable=False,
            )
            error.error_code = "invalid_tool_call"
            error.error_param = "messages.tool_calls"
            raise error from None

        blocks = message.content if isinstance(message.content, list) else []
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=b.input)
            for b in blocks if isinstance(b, ToolCallBlock)
        ]
        extra = getattr(message, "tool_calls", None)
        if extra is not None:
            if not isinstance(extra, list):
                invalid()
            for value in extra:
                if not isinstance(value, (dict, ToolCall)):
                    invalid()
                if isinstance(value, dict):
                    # Real loops serialize the name as "tool". Project only
                    # Core fields so the alias is not an equality-changing extra.
                    # An explicit malformed name is authoritative, not fallback.
                    value = {
                        "id": value.get("id"),
                        "name": value["name"] if "name" in value else value.get("tool"),
                        "arguments": value.get("arguments"),
                    }
                try:
                    call = ToolCall.model_validate(value, strict=True)
                except (ValueError, TypeError):
                    invalid()
                calls.append(call)
        unique: dict[str, ToolCall] = {}
        for call in calls:
            if (not isinstance(call.id, str) or not call.id
                    or not isinstance(call.name, str) or not call.name
                    or not isinstance(call.arguments, dict)):
                invalid()
            if call.id in unique and call != unique[call.id]:
                invalid()
            unique[call.id] = call
        return list(unique.values())

    @staticmethod
    def _consume_tool_results(message: Any, outstanding: set[str]) -> bool:
        """Consume all result carriers; return whether this raw tool row is paired."""
        blocks = message.content if isinstance(message.content, list) else []
        results = [b for b in blocks if isinstance(b, ToolResultBlock)]
        raw_paired = not results and bool(
            message.tool_call_id and message.tool_call_id in outstanding
        )
        if results:
            for block in results:
                outstanding.discard(block.tool_call_id)
        else:
            outstanding.discard(message.tool_call_id)
        return raw_paired

    @property
    def _image_models(self) -> frozenset[str]:
        return PLAN_IMAGE_MODELS if self.auth_mode == plan_auth.MODE else CODEX_IMAGE_MODELS

    def _media_account(self) -> tuple:
        tokens = self._tokens or {}
        return (self.auth_mode, *(tokens.get(k) for k in ("account_id", "subject", "client_id")))

    def _observed_reasoning_efforts(
        self, tracks: Sequence[Mapping[str, Any]] | None = None
    ) -> dict[str, list[str]]:
        """Detached choices from fresh discovery, never static availability."""
        if self._reasoning_catalog is None:
            return {}
        at, account, choices = self._reasoning_catalog
        if account != self._media_account() or time.monotonic() - at >= self._models_cache_ttl:
            return {}
        if not choices:
            return {}
        result = {model: list(efforts) for model, efforts in choices.items()}
        active_tracks = self._family_tracks() if tracks is None else tracks
        for track in active_tracks:
            track_id = track.get("id")
            resolved = track.get("resolved_model")
            if (
                isinstance(track_id, str)
                and isinstance(resolved, str)
                and resolved in choices
                and track_id not in result
            ):
                result[track_id] = list(choices[resolved])
        if is_model_pattern(self.default_model) and self.default_model not in result:
            live_models = self._live_discovered_models()
            resolved_default = (
                self._resolved_model_patterns.get(self.default_model)
                or (
                    resolve_model_pattern(
                        self.default_model, [model.id for model in live_models]
                    )
                    if live_models is not None
                    else None
                )
            )
            if resolved_default in choices:
                result[self.default_model] = list(choices[resolved_default])
            elif (
                isinstance(resolved_default, str)
                and self.auth_mode != plan_auth.MODE
                and resolved_default.endswith("-fast")
                and (base := resolved_default.removesuffix("-fast")) in choices
            ):
                result[self.default_model] = list(choices[base])
        return result

    def _remember_media_catalog(
        self,
        models: list[ModelInfo],
        *,
        observed_at: float | None = None,
        account: tuple | None = None,
    ) -> None:
        self._media_catalog = (
            time.monotonic() if observed_at is None else observed_at,
            self._media_account() if account is None else account,
            {row.id: "vision" in row.capabilities for row in models},
        )

    def _accepts_images(self, model: str) -> bool:
        if self.auth_mode == CODEX_MODE:
            model = model.removesuffix("-fast")
        if self._media_catalog is not None:
            at, account, models = self._media_catalog
            if account == self._media_account() and time.monotonic() - at < self._models_cache_ttl:
                if model in models:
                    return models[model]
        return model in self._image_models

    def get_media_request_support_for_request(
        self, *, request: ChatRequest, model: str,
        request_options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return eligible request positions without discovery or an LLM call."""
        facts: dict[str, Any] = {
            "v": 2, "positions": [], "mime_types": ["image/png", "image/jpeg"],
        }
        selected = request.model or model
        options = request_options or {}
        if (not isinstance(selected, str) or not self._accepts_images(selected)
                or options.get("model", selected) != selected
                or any(key in self.extra_request_params for key in ("input", "model", "extra_body"))):
            return facts
        calls: set[str] = set()
        for index, message in enumerate(request.messages):
            blocks = message.content if isinstance(message.content, list) else []
            if message.role == "assistant":
                calls.update(c.id for c in self._message_tool_calls(message))
            elif message.role == "user":
                if isinstance(message.content, str) or all(
                    isinstance(b, (TextBlock, ThinkingBlock, ImageBlock)) for b in blocks
                ):
                    facts["positions"].append({"message_index": index, "role": "user"})
            elif message.role == "tool":
                paired = self._consume_tool_results(message, calls)
                if paired and (isinstance(message.content, str) or all(
                    isinstance(b, (TextBlock, ImageBlock)) for b in blocks
                )):
                    facts["positions"].append({"message_index": index, "role": "tool"})
        return facts

    def _convert_content(
        self, content: str | list[Any], role: str = "user"
    ) -> list[dict[str, Any]]:
        """Convert Amplifier message content to Responses API content format.

        - str → [{type: input_text|output_text, text}]
        - TextBlock → {type: input_text|output_text, text}
        - ThinkingBlock → {type: input_text|output_text, text: block.thinking}
        - ImageBlock → native input_image (validated base64 PNG/JPEG only)
        - Other block types (ToolCallBlock, ToolResultBlock) are skipped here
          and handled directly in _build_payload.

        Uses ``output_text`` when role is ``"assistant"``; ``input_text`` otherwise.
        """
        text_type = "output_text" if role == "assistant" else "input_text"

        if isinstance(content, str):
            return [{"type": text_type, "text": content}]

        result: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, TextBlock):
                result.append({"type": text_type, "text": block.text})
            elif isinstance(block, ThinkingBlock):
                result.append({"type": text_type, "text": block.thinking})
            elif isinstance(block, ImageBlock):
                if block.model_extra:
                    unsupported_image(
                        "image detail/extra fields are not translated by this adapter."
                    )
                result.append(image_part(block.source, role))
            # ToolCallBlock and ToolResultBlock are handled in _build_payload
        return result

    def _build_payload(
        self,
        request: ChatRequest,
        *,
        default_model: str | None = None,
        resolved_model: str | None = None,
    ) -> dict[str, Any]:
        """Build Responses API payload from an Amplifier ChatRequest.

        Key rules enforced:
        - Uses ``input`` array (not ``messages``)
        - First system/developer message → top-level ``instructions``
        - ``stream: True`` and ``store: False`` are mandatory
        - Rejected params (max_output_tokens, temperature, truncation,
          parallel_tool_calls, include) are never included
        - ``-fast`` model suffix → strip suffix + ``service_tier: 'priority'``
        - extra_request_params["model"] > request.model > default_model
        - `default_model` param overrides self.default_model when given
          (used by complete() to pass the already-resolved "latest" model
          instead of the literal sentinel string)
        - `resolved_model` passes the winning model already resolved by
          complete() without mutating request or extra_request_params
        - Tools → {type, name, description, parameters} + tool_choice: 'auto';
          Codex mode adds an explicit strict (false unless the tool sets true)
        - ToolResultBlock → {type: function_call_output, call_id, output}
        - ToolCallBlock → {type: function_call, call_id, name, arguments}
        - Reasoning effort → {reasoning: {effort, summary: 'detailed'}}
        """
        # Determine winning model once before normalization and validation.
        extra_model = self.extra_request_params.get("model")
        if resolved_model is not None:
            model: str = resolved_model
        elif isinstance(extra_model, str) and extra_model:
            model = extra_model
        else:
            model = request.model or default_model or self.default_model

        # Handle -fast suffix → priority service tier
        service_tier: str | None = None
        if self.auth_mode != plan_auth.MODE and isinstance(model, str) and model.endswith("-fast"):
            model = model.removesuffix("-fast")
            service_tier = "priority"

        # Effort precedence: an explicit per-request value wins, then the
        # mount-config value (the routing-matrix hook's per-role knob), then
        # nothing -- mirroring provider-openai's own order.
        effort: str | None = request.reasoning_effort or self.reasoning_effort

        # Pre-flight: validate effort level for gpt-5.5-pro models
        _validate_gpt_5_5_pro_effort(
            model,
            self.extra_request_params.get("reasoning")
            if "reasoning" in self.extra_request_params
            else effort,
        )

        # Build input array and extract instructions from system/developer message
        instructions: str | None = None
        input_items: list[dict[str, Any]] = []
        outstanding_calls: set[str] = set()

        for message in request.messages:
            if isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ImageBlock) and message.role not in {"user", "tool"}:
                        unsupported_image(
                            "put images in user content or structured ToolResultBlock.output; "
                            "assistant/system/developer images are not supported."
                        )
                    if (isinstance(block, ToolResultBlock) and message.role != "tool"
                            and has_tool_images(block.output)):
                        unsupported_image(
                            "image-bearing ToolResultBlock requires the tool message role."
                        )
            # First system/developer message becomes top-level instructions
            if message.role in ("system", "developer") and instructions is None:
                if isinstance(message.content, str):
                    instructions = message.content
                else:
                    texts = [
                        block.text
                        for block in message.content
                        if isinstance(block, TextBlock)
                    ]
                    instructions = " ".join(texts) if texts else ""
                continue  # Do not add to input array

            if message.role == "assistant":
                normalized_calls = self._message_tool_calls(message)
                outstanding_calls.update(c.id for c in normalized_calls)
                if isinstance(message.content, list):
                    # Split mixed content: text blocks go in role message,
                    # tool call blocks become standalone function_call items
                    text_parts: list[dict[str, Any]] = []
                    for block in message.content:
                        if isinstance(block, ToolCallBlock):
                            input_items.append(
                                {
                                    "type": "function_call",
                                    "call_id": block.id,
                                    "name": block.name,
                                    "arguments": json.dumps(block.input),
                                }
                            )
                        elif isinstance(block, TextBlock):
                            text_parts.append(
                                {"type": "output_text", "text": block.text}
                            )
                        elif isinstance(block, ThinkingBlock):
                            text_parts.append(
                                {"type": "output_text", "text": block.thinking}
                            )
                    if text_parts:
                        input_items.append({"role": "assistant", "content": text_parts})
                else:
                    input_items.append(
                        {
                            "role": "assistant",
                            "content": self._convert_content(
                                message.content, role="assistant"
                            ),
                        }
                    )
                # Core also permits tool calls on Message.tool_calls. Preserve
                # that actual host shape without duplicating ToolCallBlocks.
                embedded = {
                    b.id for b in message.content if isinstance(b, ToolCallBlock)
                } if isinstance(message.content, list) else set()
                for call in normalized_calls:
                    if call.id not in embedded:
                        input_items.append({
                            "type": "function_call", "call_id": call.id,
                            "name": call.name, "arguments": json.dumps(call.arguments),
                        })

            elif message.role == "tool":
                # Tool result messages → standalone function_call_output items
                if isinstance(message.content, list):
                    if all(isinstance(b, TextBlock) for b in message.content):
                        if not message.tool_call_id:
                            raise kernel_errors.InvalidRequestError(
                                "Typed tool text content requires the actual tool_call_id.",
                                provider=self.name, retryable=False,
                            )
                        input_items.append({
                            "type": "function_call_output", "call_id": message.tool_call_id,
                            "output": "\n".join(b.text for b in message.content),
                        })
                        self._consume_tool_results(message, outstanding_calls)
                        continue
                    if any(isinstance(b, ImageBlock) for b in message.content):
                        if any(isinstance(b, ToolResultBlock) for b in message.content):
                            unsupported_image(
                                "do not mix direct tool image content and ToolResultBlock carriers."
                            )
                        call_id = message.tool_call_id
                        if not call_id or call_id not in outstanding_calls:
                            unsupported_image(
                                "tool images require an actual tool_call_id and outstanding assistant call."
                            )
                        parts = []
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                parts.append({"type": "input_text", "text": block.text})
                            elif isinstance(block, ImageBlock):
                                if block.model_extra:
                                    unsupported_image("tool image detail/extra fields are not translated.")
                                parts.append(image_part(block.source, role="tool"))
                            else:
                                unsupported_image("direct tool image content accepts only text/image blocks.")
                        input_items.append({
                            "type": "function_call_output", "call_id": call_id, "output": parts,
                        })
                        self._consume_tool_results(message, outstanding_calls)
                        continue
                    for block in message.content:
                        if isinstance(block, ToolResultBlock):
                            if has_tool_images(block.output) and block.tool_call_id not in outstanding_calls:
                                unsupported_image(
                                    "tool image results require an outstanding assistant call with the same ID."
                                )
                            output = tool_output(block.output)
                            input_items.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": block.tool_call_id,
                                    "output": output,
                                }
                            )
                            outstanding_calls.discard(block.tool_call_id)
                else:
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": getattr(message, "tool_call_id", "unknown"),
                            "output": str(message.content),
                        }
                    )
                self._consume_tool_results(message, outstanding_calls)

            else:
                # user, developer (additional after first), function
                input_items.append(
                    {
                        "role": message.role,
                        "content": self._convert_content(message.content),
                    }
                )

        # Assemble base payload (no rejected params)
        payload: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "stream": True,
            "store": False,
        }

        # ChatGPT backend requires instructions even when no system message is present.
        payload["instructions"] = instructions or ""

        if service_tier is not None:
            payload["service_tier"] = service_tier

        # Tools → Responses API format
        if request.tools:
            # Responses reads an omitted `strict` as strict mode. GPT-6.2 then
            # compiles every function schema and refuses a keyword it has not
            # implemented. Measured 2026-11-21 on the Codex route: 400
            # invalid_json_schema, 'Unimplemented keys: ["uniqueItems"]', for
            # gpt-6.2-sol and gpt-6.2-astra; gpt-6-astra, gpt-6-sol and
            # gpt-6.1-sol accept the same request. The same request with an
            # explicit false passes on all five. So state the mode instead of
            # changing the caller's schema, as provider-openai does. ToolSpec
            # permits extras: a tool that sets strict=True keeps strict mode.
            # Plan mode keeps its exact shape: that route is not measured
            # with this field.
            codex = self.auth_mode != plan_auth.MODE
            payload["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                    **({"strict": _tool_strict(tool)} if codex else {}),
                }
                for tool in request.tools
            ]
            payload["tool_choice"] = "auto"
        if self.auth_mode == plan_auth.MODE and request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice

        # Reasoning effort (resolved above: request > mount config > none)
        if effort:
            payload["reasoning"] = {
                "effort": effort,
                "summary": "detailed",
            }

        # Arbitrary payload fields merged in LAST -- an escape hatch for any
        # Responses-API field this provider doesn't expose a dedicated
        # field for. See __init__'s extra_request_params docstring for the
        # known-rejected-params warning: this backend enforces a strict
        # payload schema.
        if self.extra_request_params:
            reject_override_images(self.extra_request_params.get("input"))
            if "input" in self.extra_request_params and image_values(payload):
                unsupported_image(
                    "extra_request_params.input would replace image-bearing message history; "
                    "remove the override rather than silently losing attachments."
                )
            if self.auth_mode == plan_auth.MODE and request.tools and "tools" in self.extra_request_params:
                raise kernel_errors.InvalidRequestError(
                    "ChatGPT plan tools were supplied twice. Use request.tools or extra_request_params.tools; neither list will be silently replaced.",
                    provider=self.name,
                    retryable=False,
                )
            payload.update(self.extra_request_params)
            if isinstance(extra_model, str) and extra_model:
                payload["model"] = model

        wire_model = payload.get("model")
        if isinstance(wire_model, str) and is_model_pattern(wire_model):
            raise kernel_errors.InvalidRequestError(
                f"Model pattern {wire_model!r} matched no available models.",
                provider=self.name,
                model=wire_model,
                status_code=400,
                retryable=False,
            )

        _validate_reasoning_model_payload(payload)
        if self.auth_mode == plan_auth.MODE:
            payload = prepare_plan_payload(payload, request)
        validate_image_budget(payload, plan=self.auth_mode == plan_auth.MODE)
        return payload

    # ------------------------------------------------------------------
    # Auth helpers
    # ------------------------------------------------------------------

    def _media_send_guard(self, request: ChatRequest, kwargs: dict[str, Any]):
        """Bind the host's existing private witness; never prepare or hydrate here."""
        namespace = "experimental.media.v1"

        def capability():
            getter = getattr(self._coordinator, "get_capability", None)
            value = getter(namespace) if callable(getter) else None
            return value if getattr(value, "version", None) == 1 else None

        def refused():
            raise kernel_errors.InvalidRequestError(
                "Prepared media request, options or selected connection changed; "
                "prepare and fit a fresh request before sending. No request sent.",
                provider=self.name, retryable=False,
            ) from None

        cap = capability()
        refs = any(
            isinstance(message.metadata, dict) and namespace in message.metadata
            for message in request.messages
        )
        # Ordinary inline user and tool images have no stored-media reference.
        # A host may mount the capability alongside those calls for other turns.
        if not refs:
            return None
        if cap is None or not callable(getattr(cap, "validate", None)):
            refused()
        if any(key in self.extra_request_params for key in (
            "input", "model", "extra_body", "stream", "store",
        )):
            refused()

        def options():
            value = kwargs.get("request_options")
            if value is not None and not isinstance(value, Mapping):
                refused()
            return {**(value or {}), **{k: v for k, v in kwargs.items() if k != "request_options"}}

        original_options = copy.deepcopy(options())
        selected = original_options.get("model") or request.model or self.default_model
        if (not isinstance(selected, str) or selected == LATEST_MODEL_SENTINEL
                or is_model_pattern(selected)
                or request.model and request.model != selected):
            refused()
        if original_options.get("reasoning_effort") not in (
            None, request.reasoning_effort or self.reasoning_effort,
        ):
            refused()

        def binding():
            # Account identity only, not token bytes or token-rotation policy.
            # A cold file-backed instance has not loaded its selected record
            # yet. Pin that record's account before the auth await instead of
            # pinning None and rejecting the normal same-account bootstrap.
            tokens = self._tokens
            if tokens is None and not self._tokens_injected:
                # Match the selected mode's auth loader, including Plan's ~
                # expansion; Codex retains its existing path interpretation.
                path = (str(plan_auth._path(self._token_file_path))
                        if self.auth_mode == plan_auth.MODE else self._token_file_path)
                tokens = load_tokens(path=path)
            tokens = tokens if isinstance(tokens, dict) else {}
            account = tuple(tokens.get(k) for k in ("account_id", "subject", "client_id"))
            return (
                id(self._coordinator), self.auth_mode, self._token_file_path,
                self.default_model, self.reasoning_effort,
                copy.deepcopy(self.extra_request_params), account,
            )

        original_binding = binding()

        def guard():
            if (capability() is not cap or options() != original_options
                    or binding() != original_binding):
                refused()
            try:
                result = cap.validate(
                    request, purpose="provider-send",
                    request_options=copy.deepcopy(original_options),
                )
                if inspect.isawaitable(result):
                    if inspect.iscoroutine(result):
                        result.close()
                    refused()
                if not isinstance(result, dict) or result.get("valid") is not True:
                    refused()
            except Exception:
                refused()
            if (capability() is not cap or options() != original_options
                    or binding() != original_binding):
                refused()

        guard()
        return guard

    def _build_headers(self) -> dict[str, str]:
        """Return the HTTP headers required for the ChatGPT Codex API.

        Reads ``access_token`` and ``account_id`` from ``self._tokens``.

        Returns:
            Dict with six required headers.

        Raises:
            kernel_errors.AuthenticationError: If ``access_token`` is absent
                or ``_tokens`` is None.
            kernel_errors.AuthenticationError: If ``account_id`` is absent.
        """
        if not self._tokens or not self._tokens.get("access_token"):
            raise kernel_errors.AuthenticationError(
                "No valid OAuth tokens available",
                provider=self.name,
                status_code=401,
                retryable=False,
            )

        if self.auth_mode == plan_auth.MODE:
            return {
                "Authorization": f"Bearer {self._tokens['access_token']}",
                "Content-Type": "application/json",
                "accept": "text/event-stream",
            }
        account_id = self._tokens.get("account_id")
        if not account_id:
            raise kernel_errors.AuthenticationError(
                "No account_id in tokens — cannot build request headers",
                provider=self.name,
                status_code=401,
                retryable=False,
            )

        return {
            "Authorization": f"Bearer {self._tokens['access_token']}",
            "ChatGPT-Account-Id": account_id,
            "OpenAI-Beta": "responses=v1",
            "OpenAI-Originator": "codex",
            "Content-Type": "application/json",
            "accept": "text/event-stream",
        }

    async def close(self) -> None:
        """No-op — httpx clients are created per-request in complete()."""

    @staticmethod
    def _is_cloudflare_challenge(headers: httpx.Headers, body: bytes) -> bool:
        """Detect a Cloudflare browser-challenge HTML page in a 403 response.

        Args:
            headers: Response headers from the HTTP response.
            body: Raw response body bytes.

        Returns:
            True if the response looks like a Cloudflare challenge page.
        """
        # Primary signal: HTML content-type header.
        ct = headers.get("content-type", "").lower()
        if "text/html" in ct:
            return True

        # Fallback: scan body for known Cloudflare challenge markers.
        body_lower = body.decode(errors="replace").lower()
        cf_markers = (
            "just a moment",
            "cf-browser-verification",
            "checking if the site connection is secure",
        )
        return any(marker in body_lower for marker in cf_markers)

    @staticmethod
    def _raise_for_status(
        status: int,
        headers: httpx.Headers,
        body: bytes,
        provider_name: str,
    ) -> None:
        """Map a non-200, non-401 HTTP response to the correct kernel error.

        401 handling is intentionally excluded: it lives in the retry loop in
        ``complete()`` because it needs to control retry flow.

        Always raises; never returns normally.

        Args:
            status: HTTP status code.
            headers: Response headers.
            body: Raw response body bytes.
            provider_name: Provider name string for error context.

        Raises:
            kernel_errors.RateLimitError: 429.
            kernel_errors.ContextLengthError: 400 with the known
                ``context_length_exceeded`` code, or legacy context-length
                keywords when no error code is supplied.
            kernel_errors.ContentFilterError: 400 with content-filter keywords.
            kernel_errors.InvalidRequestError: 400 without special keywords.
            kernel_errors.ProviderUnavailableError: 403 Cloudflare challenge or 5xx.
            kernel_errors.AccessDeniedError: 403 non-Cloudflare.
            kernel_errors.NotFoundError: 404.
            kernel_errors.LLMError: Any other unexpected status code.
        """
        body_text = body.decode(errors="replace")
        code = _body_code(body)
        coded = _coded_error(code, body_text, provider_name, status)
        if coded is not None and (not coded.retryable or status == 429 or status >= 500):
            coded.retry_after = _retry_after(headers.get("retry-after"))
            raise coded
        if code and (status == 429 or status >= 500):
            raise kernel_errors.LLMError(
                body_text, provider=provider_name, status_code=status, retryable=False
            )

        if status == 429:
            retry_after = _retry_after(headers.get("retry-after"))
            raise kernel_errors.RateLimitError(
                f"ChatGPT API rate limit exceeded ({status}): {body_text}",
                provider=provider_name,
                status_code=status,
                retryable=True,
                retry_after=retry_after,
            )
        elif status == 400:
            error_code: str | None = None
            try:
                error_payload = json.loads(body)
            except (TypeError, json.JSONDecodeError, UnicodeDecodeError):
                error_payload = None
            if isinstance(error_payload, dict):
                error = error_payload.get("error")
                if isinstance(error, dict) and isinstance(error.get("code"), str):
                    error_code = error["code"]

            body_lower = body_text.lower()
            if error_code == "context_length_exceeded" or (
                error_code is None
                and any(
                    kw in body_lower
                    for kw in (
                        "context length",
                        "too many tokens",
                        "maximum context",
                    )
                )
            ):
                raise kernel_errors.ContextLengthError(
                    f"ChatGPT API context length exceeded ({status}): {body_text}",
                    provider=provider_name,
                    status_code=status,
                    retryable=False,
                )
            elif any(
                kw in body_lower
                for kw in (
                    "content filter",
                    "safety",
                    "blocked",
                )
            ):
                raise kernel_errors.ContentFilterError(
                    f"ChatGPT API content filtered ({status}): {body_text}",
                    provider=provider_name,
                    status_code=status,
                    retryable=False,
                )
            else:
                raise kernel_errors.InvalidRequestError(
                    f"ChatGPT API invalid request ({status}): {body_text}",
                    provider=provider_name,
                    status_code=status,
                    retryable=False,
                )
        elif status == 403:
            if ChatGPTProvider._is_cloudflare_challenge(headers, body):
                raise kernel_errors.ProviderUnavailableError(
                    f"ChatGPT API blocked by Cloudflare challenge ({status})",
                    provider=provider_name,
                    status_code=status,
                    retryable=True,
                )
            else:
                raise kernel_errors.AccessDeniedError(
                    f"ChatGPT API access denied ({status}): {body_text}",
                    provider=provider_name,
                    status_code=status,
                    retryable=False,
                )
        elif status == 404:
            raise kernel_errors.NotFoundError(
                f"ChatGPT API endpoint not found ({status}): {body_text}",
                provider=provider_name,
                status_code=status,
                retryable=False,
            )
        elif status >= 500:
            raise kernel_errors.ProviderUnavailableError(
                f"ChatGPT API server error ({status}): {body_text}",
                provider=provider_name,
                status_code=status,
                retryable=True,
                retry_after=_retry_after(headers.get("retry-after")),
            )
        else:
            raise kernel_errors.LLMError(
                f"ChatGPT API error ({status}): {body_text}",
                provider=provider_name,
                status_code=status,
                retryable=False,
            )

    def _adopt_tokens(
        self, tokens: dict[str, Any] | None, *, clear_inference_caches: bool
    ) -> None:
        previous_account = self._media_account() if self._tokens is not None else None
        self._tokens = tokens
        current_account = self._media_account() if self._tokens is not None else None
        account_changed = (
            previous_account is not None and current_account != previous_account
        )
        if account_changed:
            self._auth_generation += 1
            self._discovery_generation += 1
            self._resolved_model_patterns.clear()
        if self._resolved_pins_scope is not None and (
            account_changed or self._resolved_pins_scope[1] != current_account
        ):
            self._resolved_default_model = None
            self._resolved_model_patterns.clear()
            self._resolved_pins_scope = None
        if clear_inference_caches:
            inference_changed = (
                self._inference_account is not None
                and current_account != self._inference_account
            )
            if account_changed or inference_changed:
                self._models_cache = None
                self._models_cache_account = None
                self._resolved_default_model = None
                self._resolved_model_patterns.clear()
                self._resolved_pins_scope = None
                if (
                    self._discovered_models is not None
                    and self._discovered_models[1] != current_account
                ):
                    self._discovered_models = None
                if (
                    self._reasoning_catalog is not None
                    and self._reasoning_catalog[1] != current_account
                ):
                    self._reasoning_catalog = None
                if (
                    self._media_catalog is not None
                    and self._media_catalog[1] != current_account
                ):
                    self._media_catalog = None
            if current_account is not None:
                self._inference_account = current_account

    async def _ensure_valid_tokens(self, *, fresh_from_file: bool = False) -> None:
        """Guarantee ``self._tokens`` holds a valid, unexpired access token.

        Strict discovery requests ``fresh_from_file``: file-backed Codex
        instances use only the current file record (or its refresh), never
        previously loaded in-memory credentials. Missing/invalid files fail
        closed. Explicitly injected Codex tokens and Plan resolution retain
        their existing behavior. No authentication mode is changed.

        Legacy resolution order (the default):
        1. In-memory tokens pass ``is_token_valid()`` → done.
        2. Tokens loaded from disk pass ``is_token_valid()`` → update in-memory, done.
        3. Refresh using in-memory ``refresh_token`` → update in-memory, done.
        4. Refresh using disk ``refresh_token`` → update in-memory, done.
        5. None of the above succeeded → raise ``AuthenticationError``.

        Raises:
            kernel_errors.AuthenticationError: If no valid tokens can be
                obtained by any means.
        """
        if self.auth_mode == plan_auth.MODE:
            try:
                loaded = await plan_auth.ensure_tokens(self._token_file_path)
            except plan_auth.PlanAuthError as exc:
                if exc.code == "temporarily_unavailable":
                    raise kernel_errors.ProviderUnavailableError(
                        str(exc), provider=self.name, retryable=True
                    ) from exc
                raise kernel_errors.AuthenticationError(
                    str(exc), provider=self.name, retryable=False
                ) from exc
            self._adopt_tokens(loaded, clear_inference_caches=not fresh_from_file)
            return
        # Explicit strict credentials are an account pin, independent of any
        # unrelated file. Keep the legacy disk-mode gate for ordinary callers.
        disk_mode = (
            None
            if fresh_from_file and self._tokens_injected
            else load_tokens(path=self._token_file_path)
        )
        if disk_mode and disk_mode.get("auth_mode") == plan_auth.MODE:
            raise kernel_errors.AuthenticationError(
                "ChatGPT plan credentials require auth_mode=chatgpt_plan.",
                provider=self.name,
                retryable=False,
            )
        if fresh_from_file:
            # One authoritative file snapshot per discovery. In particular,
            # never refresh the previous account when this record is absent.
            snapshot = self._tokens if self._tokens_injected else disk_mode
            if is_token_valid(snapshot):
                self._adopt_tokens(snapshot, clear_inference_caches=False)
                return
            if snapshot and snapshot.get("refresh_token"):
                refreshed = await refresh_tokens_strict(
                    snapshot,
                    path=self._token_file_path,
                    persist=not self._tokens_injected,
                )
                self._adopt_tokens(refreshed, clear_inference_caches=False)
                return
            raise kernel_errors.AuthenticationError(
                "No valid OAuth tokens in the configured credential file — "
                "reconnect this account in your app.",
                provider=self.name,
                retryable=False,
            )
        # 1. In-memory tokens still valid.
        if is_token_valid(self._tokens):
            self._adopt_tokens(self._tokens, clear_inference_caches=True)
            return

        # 2. Fresh load from disk.
        disk_tokens = load_tokens(path=self._token_file_path)
        if is_token_valid(disk_tokens):
            self._adopt_tokens(disk_tokens, clear_inference_caches=True)
            return

        # 3. Refresh using in-memory refresh_token.
        if self._tokens and self._tokens.get("refresh_token"):
            refreshed = await refresh_tokens(
                self._tokens["refresh_token"], path=self._token_file_path
            )
            if refreshed:
                self._adopt_tokens(refreshed, clear_inference_caches=True)
                return

        # 4. Refresh using disk refresh_token (different from in-memory).
        if disk_tokens and disk_tokens.get("refresh_token"):
            refreshed = await refresh_tokens(
                disk_tokens["refresh_token"], path=self._token_file_path
            )
            if refreshed:
                self._adopt_tokens(refreshed, clear_inference_caches=True)
                return

        raise kernel_errors.AuthenticationError(
            "No valid OAuth tokens — run `amplifier provider login "
            "openai-chatgpt` or reconnect this account in your app.",
            provider=self.name,
            retryable=False,
        )

    async def complete(self, request: ChatRequest, **kwargs: Any) -> ChatResponse:
        """Send a completion request to the ChatGPT Responses API.

        Flow:
        1. Ensure valid OAuth tokens.
        2. Build request payload.
        3. Emit ``llm:request`` event (once — NOT re-emitted on retry).
        4. POST to CHATGPT_CODEX_ENDPOINT with httpx streaming, collect SSE lines.
           On 401, attempt one token refresh and retry before propagating the error.
        5. Check HTTP status — map to kernel_errors subtypes.
        6. Parse SSE events.
        7. Emit ``llm:response`` event with usage and timing.
        8. Return ChatResponse via ``_to_chat_response()``.

        Retry known transient failures before output, using Core's shared loop.
        Emit one terminal response, never intermediate failed-attempt responses.
        Cancellation propagates without retry. Preparation keeps its existing
        behavior, before request telemetry and the transient retry campaign.
        """
        media_guard = self._media_send_guard(request, kwargs)
        # 1. Ensure valid OAuth tokens.
        await self._ensure_valid_tokens()

        # 1b. Determine the winning model specifier ONCE in precedence order
        # (extra_request_params["model"] > request.model > kwargs["model"] /
        # request_options["model"] > self.default_model) and resolve it before
        # Codex -fast normalization, effort validation, and hook emission.
        raw_req_options = kwargs.get("request_options")
        options: dict[str, Any] = (
            dict(raw_req_options) if isinstance(raw_req_options, Mapping) else {}
        )
        for k, v in kwargs.items():
            if k != "request_options" and (v is not None or k not in options):
                options[k] = v

        winning_model_spec, used_default_model = self._select_model_spec(request, options)
        if used_default_model:
            resolved_model = await self._resolve_default_model()
        else:
            if (
                media_guard
                and self.default_model != LATEST_MODEL_SENTINEL
                and not is_model_pattern(self.default_model)
            ):
                await self._resolve_default_model()
            resolved_model = await self._resolve_model_spec(winning_model_spec)
        if media_guard:
            media_guard()

        # 2. Build request payload.
        payload = copy.deepcopy(
            self._build_payload(
                request,
                resolved_model=resolved_model,
            )
        )
        if media_guard:
            media_guard()

        # Use the normalized wire model so wire payload, service_tier, and
        # llm:request / llm:response telemetry always agree.
        model: str = (
            payload["model"]
            if isinstance(payload.get("model"), str)
            else resolved_model
        )

        known_images = image_values(payload)
        if known_images and not self._accepts_images(payload["model"]):
            unsupported_image("the selected model has no verified image input support.")

        # 3. Emit llm:request event (NOT re-emitted on retry).
        _has_hooks = self._coordinator and hasattr(self._coordinator, "hooks")
        if _has_hooks:
            req_event: dict[str, Any] = {
                "provider": self.name,
                "model": model,
                "message_count": len(request.messages),
            }
            if self.raw:
                req_event["raw"] = redact_secrets(diagnostic_copy(payload, known_images))
            await self._coordinator.hooks.emit("llm:request", req_event)

        start_time = time.monotonic()
        state = {"exposed": False, "auth_refreshed": False, "media_guard": media_guard,
                 "known_images": known_images}
        request_id = str(uuid.uuid4())
        retry_config = self._retry_config

        async def attempt():
            try:
                return await self._complete_attempt(request, payload, model, request_id, state)
            except kernel_errors.LLMError as error:
                if known_images:
                    # HTTPX transport exceptions can retain the entire outgoing
                    # request even when their message and formatted traceback are clean.
                    error.__cause__ = error.__context__ = None
                    error.__suppress_context__ = True
                # Retryability here means safe replay of this invocation, not
                # merely a transient service cause. Do not invite outer replay
                # after output or an excessive server hint.
                hint = error.retry_after
                if error.retryable and (
                    state["exposed"] or (hint is not None and hint > retry_config.max_delay)
                ):
                    error.retryable = False
                raise

        async def on_retry(attempt_number, delay, error):
            # Core jitters after applying Retry-After. Top up only the shortfall;
            # Core still owns the loop and its normal sleep, not a second loop.
            extra = max(0.0, (error.retry_after or 0.0) - delay)
            if _has_hooks:
                try:
                    await self._coordinator.hooks.emit("provider:retry", {
                        "provider": self.name, "model": model, "request_id": request_id,
                        "attempt": attempt_number, "max_retries": retry_config.max_retries,
                        "delay": delay + extra, "error_type": type(error).__name__,
                    })
                except Exception as diagnostic_error:  # noqa: BLE001 - observer isolation
                    logger.debug("Retry diagnostic failed (%s)", type(diagnostic_error).__name__)
            if extra:
                await asyncio.sleep(extra)

        try:
            result, parsed = await retry_with_backoff(attempt, retry_config, on_retry=on_retry)
        except kernel_errors.LLMError as error:
            if _has_hooks:
                await self._coordinator.hooks.emit("llm:response", {
                    "provider": self.name, "model": model, "status": "error",
                    "error": str(error), "duration_ms": (time.monotonic() - start_time) * 1000,
                })
            raise
        if _has_hooks:
            resp_event: dict[str, Any] = {
                "provider": self.name, "model": model, "status": "ok",
                "usage": {"input_tokens": parsed.input_tokens, "output_tokens": parsed.output_tokens},
                "duration_ms": (time.monotonic() - start_time) * 1000,
            }
            if parsed.cache_read_tokens is not None:
                resp_event["usage"]["cache_read_tokens"] = parsed.cache_read_tokens
            if self.raw:
                resp_event["raw"] = redact_secrets(diagnostic_copy(
                    {"events": parsed.raw_events}, known_images
                ))
            await self._coordinator.hooks.emit("llm:response", resp_event)
        return result

    async def _complete_attempt(
        self, request: ChatRequest, payload: dict[str, Any], model: str,
        request_id: str, state: dict[str, Any],
    ) -> tuple[ChatResponse, ParsedResponse]:
        """One transport attempt; no terminal error hooks before retry exhaustion."""
        headers = self._build_headers()
        known_images = state["known_images"]
        _has_hooks = self._coordinator and hasattr(self._coordinator, "hooks")

        # Per-request streaming override (does NOT mutate config-level setting).
        # Callers pass metadata={"stream": False} to suppress llm:stream_* events.
        _use_streaming: bool = self.use_streaming
        _meta = getattr(request, "metadata", None)
        if isinstance(_meta, dict) and _meta.get("stream") is False:
            _use_streaming = False

        # Emit stream events only when coordinator is present AND streaming is on.
        emit_stream_events: bool = bool(_has_hooks and _use_streaming)

        # Streaming state — stable across the 401-retry loop.
        # request_id is generated once; seq/block_types reset per attempt (fresh stream).
        seq: dict[int, int] = {}
        block_types: dict[int, str] = {}
        any_emitted: bool = False  # Set BEFORE any block hook can expose output.
        stream_aborted_emitted: bool = False

        # Local guard variable — concurrency-safe (no instance-level mutation).
        service_request_id: str | None = None
        image_echoes: dict[tuple[int, str], ImageEchoStream] = {}

        async def display_delta(idx: int, block_type: str, text: str, *, final: bool = False):
            redactor = image_echoes.setdefault((idx, block_type), ImageEchoStream(known_images))
            text = redactor.feed(text, final=final)
            if text:
                state["exposed"] = True
                await self._coordinator.hooks.emit("llm:stream_block_delta", {
                    "request_id": request_id, "block_index": idx,
                    "block_type": block_type, "sequence": seq.get(idx, 0), "text": text,
                })
                seq[idx] = seq.get(idx, 0) + 1

        async def flush_display():
            if emit_stream_events:
                for echo_idx, echo_type in list(image_echoes):
                    await display_delta(echo_idx, echo_type, "", final=True)

        try:
            # 4. Two-attempt loop: first attempt + one optional retry on 401.
            lines: list[str] = []
            for _attempt in range(2):
                lines = []
                # Reset per-attempt stream state (fresh SSE stream from server).
                seq = {}
                block_types = {}
                try:
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(self.timeout, connect=5.0, pool=5.0),
                        event_hooks={"request": [configure_request]},
                    ) as client:
                        # No await between the host's private witness check and
                        # this physical send, including 401/backoff continuations.
                        if state.get("media_guard"):
                            state["media_guard"]()
                        async with client.stream(
                            "POST",
                            plan_auth.RESOURCE + "/responses"
                            if self.auth_mode == plan_auth.MODE
                            else CHATGPT_CODEX_ENDPOINT,
                            json=payload,
                            headers=headers,
                        ) as resp:
                            service_request_id = resp.headers.get("x-request-id")
                            # 5. Check HTTP status — map to kernel error types.
                            if resp.status_code != 200:
                                error_body = await resp.aread()
                                error_body = safe_error_body(error_body, known_images)
                                status = resp.status_code

                                if self.auth_mode == plan_auth.MODE:
                                    _raise_plan_error(
                                        status,
                                        resp.headers,
                                        error_body,
                                        self.name,
                                        access_token=self._tokens.get("access_token")
                                        if self._tokens
                                        else None,
                                    )
                                if status == 401 and not state["auth_refreshed"]:
                                    # Mid-session expiry: refresh once, rebuild
                                    # headers, and retry.  The llm:request hook
                                    # is NOT re-emitted.
                                    state["auth_refreshed"] = True
                                    await self._ensure_valid_tokens()
                                    headers = self._build_headers()
                                    continue  # re-enter the for loop
                                elif status == 401:
                                    body_text = error_body.decode(errors="replace")
                                    raise kernel_errors.AuthenticationError(
                                        f"ChatGPT API authentication failed ({status}): {body_text}",
                                        provider=self.name,
                                        status_code=status,
                                        retryable=False,
                                    )
                                else:
                                    # All other non-2xx codes — delegate to the
                                    # status-dispatch method (429, 400, 403, 404,
                                    # 5xx, other).
                                    self._raise_for_status(
                                        status, resp.headers, error_body, self.name
                                    )

                            # Dual-pass SSE loop: emit contract events inline (pass 1)
                            # and collect all lines for parse_sse_events below (pass 2).
                            # Each data: line is JSON-parsed twice — acceptable overhead.
                            async for line in resp.aiter_lines():
                                if self.auth_mode == plan_auth.MODE and self._tokens:
                                    # A proxy/service error may echo the bearer
                                    # credential in otherwise unstructured text.
                                    for token_key in (
                                        "access_token",
                                        "refresh_token",
                                        "id_token",
                                    ):
                                        token_value = self._tokens.get(token_key)
                                        if isinstance(token_value, str) and token_value:
                                            line = line.replace(
                                                token_value, "[REDACTED]"
                                            )
                                lines.append(line)

                                if not emit_stream_events:
                                    continue

                                if not line.startswith("data: "):
                                    continue

                                data_str = line[6:]
                                if data_str == "[DONE]":
                                    break

                                try:
                                    event = json.loads(data_str)
                                except json.JSONDecodeError:
                                    continue

                                if not isinstance(event, dict):
                                    continue
                                raw_event_type = event.get("type", "")
                                et = (
                                    raw_event_type
                                    if isinstance(raw_event_type, str)
                                    else ""
                                )

                                if et == "response.output_item.added":
                                    idx: int = event.get("output_index", 0)
                                    item = event.get("item", {})
                                    item_type = item.get("type", "")
                                    block_type = {
                                        "message": "text",
                                        "reasoning": "thinking",
                                        "function_call": "tool_use",
                                    }.get(item_type, "text")
                                    block_types[idx] = block_type
                                    seq[idx] = 0
                                    bs_payload: dict[str, Any] = {
                                        "request_id": request_id,
                                        "block_index": idx,
                                        "block_type": block_type,
                                    }
                                    if block_type == "tool_use":
                                        tc_name = item.get("name")
                                        if tc_name:
                                            bs_payload["name"] = tc_name
                                    state["exposed"] = any_emitted = True
                                    await self._coordinator.hooks.emit(
                                        "llm:stream_block_start", bs_payload
                                    )

                                elif et == "response.output_text.delta":
                                    delta_text = event.get("delta", "")
                                    if delta_text:
                                        idx = event.get("output_index", 0)
                                        state["exposed"] = any_emitted = True
                                        await display_delta(idx, "text", delta_text)
                                        any_emitted = True

                                elif et in (
                                    "response.reasoning_summary_text.delta",
                                    "response.reasoning_text.delta",
                                ):
                                    delta_text = event.get("delta", "")
                                    if delta_text:
                                        idx = event.get("output_index", 0)
                                        state["exposed"] = any_emitted = True
                                        await display_delta(idx, "thinking", delta_text)
                                        any_emitted = True

                                elif et == "response.output_item.done":
                                    idx = event.get("output_index", 0)
                                    for echo_idx, echo_type in list(image_echoes):
                                        if echo_idx == idx:
                                            await display_delta(idx, echo_type, "", final=True)
                                    if idx in block_types:
                                        state["exposed"] = any_emitted = True
                                        await self._coordinator.hooks.emit(
                                            "llm:stream_block_end",
                                            {
                                                "request_id": request_id,
                                                "block_index": idx,
                                                "block_type": block_types[idx],
                                            },
                                        )

                                elif et in (
                                    "error",
                                    "response.failed",
                                    "response.incomplete",
                                ):
                                    await flush_display()
                                    # Emit stream_aborted now if we already sent deltas.
                                    # parse_sse_events will raise SSEError after the loop.
                                    if any_emitted and not stream_aborted_emitted:
                                        if et == "error":
                                            error_obj = event.get("error")
                                        else:
                                            response = event.get("response")
                                            error_obj = (
                                                response.get("error")
                                                if isinstance(response, dict)
                                                else None
                                            )
                                        if isinstance(error_obj, str):
                                            err_msg = error_obj
                                        elif isinstance(error_obj, dict):
                                            raw_message = error_obj.get("message")
                                            err_msg = (
                                                raw_message
                                                if isinstance(raw_message, str)
                                                else f"ChatGPT SSE {et} event"
                                            )
                                        else:
                                            err_msg = f"ChatGPT SSE {et} event"
                                        await self._coordinator.hooks.emit(
                                            "llm:stream_aborted",
                                            {
                                                "request_id": request_id,
                                                "error": {
                                                    "type": "error",
                                                    "msg": safe_image_text(err_msg, known_images),
                                                },
                                            },
                                        )
                                        stream_aborted_emitted = True
                                    break

                                # response.function_call_arguments.delta: silently consumed

                    break  # request succeeded — exit the retry loop

                except kernel_errors.AuthenticationError:
                    # Belt-and-suspenders: catch any AuthenticationError that
                    # escaped the status-code block (e.g. _build_headers()
                    # raising during the mid-loop 401 recovery path). By the
                    # time we reach this handler we simply propagate; the
                    # envelope owns the one-refresh budget.
                    raise

            # 6. Parse SSE events.
            await flush_display()
            parsed = parse_sse_events(
                lines,
                collect_raw=self.raw,
                require_completed=self.auth_mode == plan_auth.MODE,
            )

            return self._to_chat_response(parsed, model), parsed

        except kernel_errors.LLMError:
            await flush_display()
            # The logical request owns its one terminal response diagnostic.
            raise

        except SSEError as exc:
            await flush_display()
            # Map SSE-layer errors to kernel types before escaping complete().
            # If a partial stream was emitted before the SSE error, signal abort.
            if any_emitted and _has_hooks and not stream_aborted_emitted:
                await self._coordinator.hooks.emit(
                    "llm:stream_aborted",
                    {
                        "request_id": request_id,
                        "error": {
                            "type": type(exc).__name__,
                            "msg": safe_image_text(str(exc), known_images),
                        },
                    },
                )
            code = exc.code or ""
            message = safe_image_text(str(exc), known_images)
            msg = message.lower()

            if self.auth_mode == plan_auth.MODE and (
                code.startswith(("subscription_sharing_", "chatpass_v2_"))
            ):
                mapped_exc = _plan_error(code, message, provider=self.name)
            elif (coded := _coded_error(code, message, self.name)) is not None:
                mapped_exc = coded
            elif code == "context_length_exceeded" or (
                not code
                and any(kw in msg for kw in ("context length", "too many tokens"))
            ):
                mapped_exc = kernel_errors.ContextLengthError(
                    message, provider=self.name, retryable=False
                )
            elif any(kw in msg for kw in ("content filter", "safety", "blocked")):
                mapped_exc = kernel_errors.ContentFilterError(
                    message, provider=self.name, retryable=False
                )
            else:
                mapped_exc = kernel_errors.LLMError(
                    message, provider=self.name, retryable=False
                )

            if self.auth_mode == plan_auth.MODE:
                mapped_exc.error_code = exc.code
                mapped_exc.error_param = getattr(exc, "param", None)
                mapped_exc.request_id = service_request_id
                mapped_exc.response_body = redact_secrets(diagnostic_copy(
                    getattr(exc, "details", {}), known_images
                ))
            details = getattr(exc, "details", {})
            response = details.get("response", {}) if isinstance(details, dict) else {}
            error_data = details.get("error", details if exc.event_type == "error" else None) if isinstance(details, dict) else None
            if error_data is None and isinstance(response, dict):
                error_data = response.get("error")
            if isinstance(error_data, dict):
                mapped_exc.retry_after = _retry_after(error_data.get("retry_after"))
            raise mapped_exc from (None if known_images else exc)

        except httpx.TimeoutException as exc:
            await flush_display()
            # Timeout → LLMTimeoutError (retryable).
            # If a partial stream was emitted before the timeout, signal abort.
            if any_emitted and _has_hooks and not stream_aborted_emitted:
                await self._coordinator.hooks.emit(
                    "llm:stream_aborted",
                    {
                        "request_id": request_id,
                        "error": {
                            "type": type(exc).__name__,
                            "msg": safe_image_text(str(exc), known_images),
                        },
                    },
                )
            mapped_timeout = kernel_errors.LLMTimeoutError(
                f"ChatGPT API request timed out: {safe_image_text(str(exc), known_images)}",
                provider=self.name,
                retryable=True,
            )
            raise mapped_timeout from (None if known_images else exc)

        except httpx.TransportError as exc:
            await flush_display()
            # Transport / connection errors → ProviderUnavailableError (retryable).
            # Covers ConnectError, RemoteProtocolError, and other transport
            # failures. Note: TimeoutException is a separate hierarchy caught above.
            # If a partial stream was emitted before the transport error, signal abort.
            if any_emitted and _has_hooks and not stream_aborted_emitted:
                await self._coordinator.hooks.emit(
                    "llm:stream_aborted",
                    {
                        "request_id": request_id,
                        "error": {
                            "type": type(exc).__name__,
                            "msg": safe_image_text(str(exc), known_images),
                        },
                    },
                )
            mapped_unavail = kernel_errors.ProviderUnavailableError(
                f"ChatGPT API connection error: {safe_image_text(str(exc), known_images)}",
                provider=self.name,
                retryable=True,
            )
            raise mapped_unavail from (None if known_images else exc)

        except Exception as exc:
            await flush_display()
            # Catch-all: wrap in LLMError so callers always receive a typed error.
            # If a partial stream was emitted, signal abort before translating error.
            if any_emitted and _has_hooks and not stream_aborted_emitted:
                await self._coordinator.hooks.emit(
                    "llm:stream_aborted",
                    {
                        "request_id": request_id,
                        "error": {
                            "type": type(exc).__name__,
                            "msg": safe_image_text(str(exc), known_images),
                        },
                    },
                )
            raise kernel_errors.LLMError(
                safe_image_text(str(exc), known_images), provider=self.name, retryable=False
            ) from (None if known_images else exc)

    def _to_chat_response(self, parsed: ParsedResponse, model: str) -> ChatResponse:
        """Convert a ``ParsedResponse`` into an Amplifier ``ChatResponse``.

        Text content → ``TextBlock``.
        Tool calls → ``ToolCallBlock`` (in ``content``) + ``ToolCall`` (in
        ``tool_calls``).  JSON arguments are parsed; malformed JSON falls back
        to ``{"_raw": <original_string>}``.
        ``finish_reason`` is ``"tool_calls"`` when tool calls are present,
        otherwise ``"stop"``.
        """
        content_blocks: list[Any] = []
        tool_call_list: list[ToolCall] = []

        # Text content → TextBlock
        if parsed.content:
            content_blocks.append(TextBlock(text=parsed.content))

        # Tool calls → ToolCallBlock + ToolCall
        for tc in parsed.tool_calls:
            func = tc.get("function", {})
            name: str = func.get("name", "")
            call_id: str = tc.get("id", "")
            raw_args: str = func.get("arguments", "")

            # Parse JSON arguments; fall back to {"_raw": ...} on failure.
            try:
                arguments: dict[str, Any] = json.loads(raw_args) if raw_args else {}
            except (json.JSONDecodeError, ValueError):
                arguments = {"_raw": raw_args}

            content_blocks.append(ToolCallBlock(id=call_id, name=name, input=arguments))
            tool_call_list.append(ToolCall(id=call_id, name=name, arguments=arguments))

        finish_reason = "tool_calls" if tool_call_list else "stop"

        usage = Usage(
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            total_tokens=parsed.input_tokens + parsed.output_tokens,
            cache_read_tokens=parsed.cache_read_tokens,
        )

        return ChatResponse(
            content=content_blocks,
            tool_calls=tool_call_list if tool_call_list else None,
            usage=usage,
            finish_reason=finish_reason,
            metadata={"provider_response_completed": parsed.completed},
        )


def _plan_error(
    code: str, message: str, *, provider: str, status: int | None = None
) -> kernel_errors.LLMError:
    """Keep plan billing failures distinct; never change accounts or billing."""
    if code == "subscription_sharing_usage_limit_exceeded":
        return kernel_errors.RateLimitError(
            message
            + " Review this app's ChatGPT plan limits at https://chatgpt.com/settings/usage.",
            provider=provider,
            status_code=status or 429,
            retryable=False,
        )
    if code == "subscription_sharing_invalid_user":
        return kernel_errors.AuthenticationError(
            message, provider=provider, status_code=status or 401, retryable=False
        )
    if code == "subscription_sharing_unsupported_capability":
        return kernel_errors.InvalidRequestError(
            message, provider=provider, status_code=status or 400, retryable=False
        )
    if (
        status == 403
        or code.startswith("chatpass_v2_")
        or code
        in {
            "subscription_sharing_user_not_eligible",
            "subscription_sharing_route_not_supported",
        }
    ):
        return kernel_errors.AccessDeniedError(
            message, provider=provider, status_code=status or 403, retryable=False
        )
    coded = _coded_error(code, message, provider, status)
    if coded is not None and (not coded.retryable or status is None or status == 429 or status >= 500):
        return coded
    if code in {"subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"} or (
        status is not None and status >= 500 and not code
    ):
        return kernel_errors.ProviderUnavailableError(
            message, provider=provider, status_code=status or 503, retryable=True
        )
    if status == 401:
        return kernel_errors.AuthenticationError(message, provider=provider, status_code=status)
    if status == 400:
        return kernel_errors.InvalidRequestError(message, provider=provider, status_code=status)
    if status == 404:
        return kernel_errors.NotFoundError(message, provider=provider, status_code=status)
    if status == 429 and not code:
        return kernel_errors.RateLimitError(message, provider=provider, status_code=status)
    return kernel_errors.LLMError(
        message, provider=provider, status_code=status, retryable=False
    )


def _raise_plan_error(
    status: int,
    headers: httpx.Headers,
    body: bytes,
    provider: str,
    *,
    access_token: str | None = None,
) -> None:
    if access_token:
        body = body.replace(access_token.encode(), b"[REDACTED]")
    try:
        details = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        details = {"detail": body.decode(errors="replace")[:2000]}
    safe = redact_secrets(details)
    error = details.get("error") if isinstance(details, dict) else None
    code = error.get("code", "") if isinstance(error, dict) else ""
    code = code if isinstance(code, str) else ""
    request_id = headers.get("x-request-id", "")
    message = f"ChatGPT plan request failed (HTTP {status}): {json.dumps(safe, ensure_ascii=False)[:3000]}"
    if request_id:
        message += f" Request ID: {request_id[:200]}"
    exc = _plan_error(code, message, provider=provider, status=status)
    exc.retry_after = _retry_after(headers.get("retry-after"))
    # Preserve the structured response shape and exact service code/parameter for
    # host diagnostics, including direct admission responses with only 'detail'.
    exc.error_code = code or None
    exc.error_param = error.get("param") if isinstance(error, dict) else None
    exc.request_id = request_id or None
    exc.response_body = safe
    raise exc
