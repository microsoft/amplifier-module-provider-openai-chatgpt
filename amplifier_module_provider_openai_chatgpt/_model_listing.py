"""Provider-local selectors, following OpenAI's canonical listing contract."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fnmatch import fnmatchcase


_GLOB_META = ("*", "?", "[")
_DATE_SUFFIX_RE = re.compile(r"-(\d{4})-(\d{2})-(\d{2})$")
_VERSION_RE = re.compile(r"(?:^|-)(\d+)(?:\.(\d+))?(?=-|$)")
_O_SERIES_VERSION_RE = re.compile(r"(?:^|-)o(\d+)(?:\.(\d+))?(?=-|$)")
_PRERELEASE_TAGS = ("preview", "alpha", "beta")


def is_model_pattern(model_id: str) -> bool:
    """Return True when ``model_id`` contains glob wildcard characters."""
    return isinstance(model_id, str) and any(ch in model_id for ch in _GLOB_META)


def _split_date_suffix(model_id: str) -> tuple[str, str]:
    """Separate a valid trailing ``-YYYY-MM-DD`` calendar date suffix."""
    match = _DATE_SUFFIX_RE.search(model_id)
    if match is None:
        return model_id, ""
    year, month, day = (int(part) for part in match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return model_id, ""
    return model_id[: match.start()], f"{year:04d}{month:02d}{day:02d}"


def _extract_version(base_id: str) -> tuple[int, int]:
    """Extract numeric ``(major, minor)`` version from a dateless lowercase ID."""
    match = _VERSION_RE.search(base_id) or _O_SERIES_VERSION_RE.search(base_id)
    if match is None:
        return (0, 0)
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    return (major, minor)


def _is_prerelease(base_id: str) -> bool:
    """Return True if any hyphen-separated token indicates preview/alpha/beta."""
    for token in base_id.split("-"):
        for tag in _PRERELEASE_TAGS:
            if token == tag or (token.startswith(tag) and token[len(tag) :].isdigit()):
                return True
    return False


def _pattern_match_rank(model_id: str) -> tuple:
    """Deterministic ranking key for glob pattern matches.

    Prefers:
      1. Stable releases over preview/alpha/beta
      2. Highest numeric ``(major, minor)`` version
      3. Undated canonical IDs over dated ``-YYYY-MM-DD`` snapshots (and newer
         dates over older dates when only dated snapshots exist)
      4. Shorter canonical IDs, then lexicographical tie-breaker
    """
    lowered = model_id.casefold()
    base, snapshot = _split_date_suffix(lowered)
    return (
        not _is_prerelease(base),
        _extract_version(base),
        snapshot == "",
        snapshot,
        -len(model_id),
        model_id,
    )


def resolve_model_pattern(
    pattern: str, available_models: Sequence[str]
) -> str | None:
    """Select the highest-ranked concrete model ID matching glob ``pattern``."""
    if not isinstance(pattern, str) or not pattern.strip():
        return None
    pattern_folded = pattern.casefold()
    matches = [
        candidate
        for candidate in available_models
        if isinstance(candidate, str)
        and candidate
        and not is_model_pattern(candidate)
        and fnmatchcase(candidate.casefold(), pattern_folded)
    ]
    if not matches:
        return None
    return max(matches, key=_pattern_match_rank)


# Policy for dynamic "latest" selection, not aliases or entitlement: only a
# literal eligible successor base in this account's catalog supersedes these
# known older IDs when resolving "latest". Keep this explicit; previews,
# dated pins and other families are independent.
_KNOWN_SUCCESSORS = {
    "gpt-6-astra": ("gpt-6.2-astra", "gpt-6.3-astra"),
    "gpt-6.2-astra": ("gpt-6.3-astra",),
    "gpt-6-sol": ("gpt-6.2-sol",),
    "gpt-6.1-sol": ("gpt-6.2-sol",),
}


def superseded_recommendations(ids: list[str]) -> set[str]:
    """IDs skipped by dynamic ``"latest"`` selection, never explicit pins or listing.

    The established Codex -fast shorthand follows its base's supersession.
    A successor -fast ID alone is not evidence that its base is available.
    No new IDs, suffix normalization, version ranking or metadata are created.
    """
    available = set(ids)
    return {
        variant
        for old, successors in _KNOWN_SUCCESSORS.items()
        if any(successor in available for successor in successors)
        for variant in (old, f"{old}-fast")
        if variant in available
    }


@dataclass(frozen=True)
class ModelFilters:
    """An immutable snapshot, never a reference to caller-owned lists."""

    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    hide_dated: bool = False

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> "ModelFilters":
        if not isinstance(value, Mapping):
            raise TypeError("model filters must be a mapping")
        if set(value) - {"include", "exclude", "hide_dated"}:
            raise ValueError("unknown model filter key")

        def patterns(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
            raw = value.get(key, default)
            if not isinstance(raw, (list, tuple)) or any(
                not isinstance(pattern, str) or not pattern.strip()
                for pattern in raw
            ):
                raise ValueError(f"model filters {key} must be a list of nonblank strings")
            return tuple(raw)

        hide_dated = value.get("hide_dated", False)
        if not isinstance(hide_dated, bool):
            raise TypeError("model filters hide_dated must be a boolean")
        return cls(patterns("include", ("*",)), patterns("exclude", ()), hide_dated)

    def select(self, ids: list[str]) -> list[str]:
        selected = {
            model_id
            for model_id in ids
            if any(fnmatchcase(model_id.casefold(), pattern.casefold()) for pattern in self.include)
            and not any(fnmatchcase(model_id.casefold(), pattern.casefold()) for pattern in self.exclude)
        }
        if self.hide_dated:
            selected = {
                model_id
                for model_id in selected
                if not (
                    (match := re.search(r"-\d{4}-\d{2}-\d{2}$", model_id))
                    and model_id[: match.start()] in selected
                )
            }
        return sorted(selected)

    def as_dict(self) -> dict:
        return {
            "include": list(self.include),
            "exclude": list(self.exclude),
            "hide_dated": self.hide_dated,
        }


def selector_schema() -> dict:
    """Return a fresh schema, so capability inspection cannot change policy."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "include": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "default": ["*"],
                "description": "Case-insensitive, OS-independent fnmatch patterns; [] includes none.",
            },
            "exclude": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "default": [],
                "description": "Case-insensitive, OS-independent fnmatch patterns; exclusion wins.",
            },
            "hide_dated": {
                "type": "boolean",
                "default": False,
                "description": "Hide YYYY-MM-DD suffixes only when the selected undated alias exists.",
            },
        },
    }