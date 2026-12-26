"""bf16.ai model provider plugin for Hermes Agent.

bf16.ai serves uncensored open-weight models (refusal behavior removed from the
weights rather than papered over with a system prompt) over an OpenAI-compatible
API at https://api.bf16.ai/v1, with 1M context windows, vision, structured tool
calling, and prepaid USD billing.

Live model specs, defaults, and aliases are dynamically hydrated from the public
``GET https://api.bf16.ai/v1/cli-manifest.json`` endpoint (3-second timeout,
in-memory cache, silent fallback to the bundled ``_MODEL_SPECS`` snapshot when
offline or unreachable).
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any

__version__ = "0.2.4"

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.bf16.ai/v1"
DEFAULT_MANIFEST_URL = "https://api.bf16.ai/v1/cli-manifest.json"
DEFAULT_AUX_MODEL = "deepseek/deepseek-v4.1-flash-uncensored"
MANIFEST_TIMEOUT_SECONDS = 3.0
MANIFEST_CACHE_TTL_SECONDS = 300.0

_DEFAULT_ALIASES: dict[str, str] = {
    "auto": "bf16/auto",
    "flash": "deepseek/deepseek-v4.1-flash-uncensored",
    "1214": "deepseek/deepseek-v4.1-flash-uncensored",
    "deepseek": "deepseek/deepseek-v4.1-flash-uncensored",
    "fast": "deepseek/deepseek-v4.1-flash-uncensored-fast",
    "1214-fast": "deepseek/deepseek-v4.1-flash-uncensored-fast",
    "1017": "deepseek/deepseek-v4.1-flash-uncensored",
    "exl3": "deepseek/deepseek-v4.1-flash-uncensored",
    "kimi": "moonshotai/kimi-k3.1-pro-uncensored",
    "qwen": "qwen/qwen4-35b-a3b-uncensored",
    "qwen4": "qwen/qwen4-35b-a3b-uncensored",
    "glm": "zai-org/glm-5.3-uncensored",
    "glm-flash": "zai-org/glm-5.3-flash-uncensored",
}

# Offline fallback snapshot of GET https://api.bf16.ai/v1/cli-manifest.json.
_MODEL_SPECS: dict[str, dict[str, object]] = {
    "deepseek/deepseek-v4.1-flash-uncensored": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "deepseek/deepseek-v4.1-flash-uncensored-fast": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "qwen/qwen4-35b-a3b-uncensored": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "zai-org/glm-5.3-flash-uncensored": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "zai-org/glm-5.3-uncensored": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": False,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "zai-org/glm-5.4-uncensored": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "moonshotai/kimi-k3.1-pro-uncensored": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "bf16/auto": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "bf16/auto:fast": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "bf16/auto:coding": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
    "bf16/auto:reasoning": {
        "context_window": 1_048_576,
        "max_output_tokens": 131_072,
        "supports_vision": True,
        "supports_tools": True,
        "supports_reasoning": True,
    },
}

_MANIFEST_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def clear_manifest_cache() -> None:
    """Clear the in-memory CLI manifest cache."""
    _MANIFEST_CACHE.clear()


def _resolve_manifest_url(manifest_url: str | None = None) -> str:
    if manifest_url:
        return manifest_url
    env_manifest_url = os.environ.get("BF16_MANIFEST_URL", "").strip()
    if env_manifest_url:
        return env_manifest_url
    env_base_url = os.environ.get("BF16_BASE_URL", "").strip().rstrip("/")
    if env_base_url:
        return f"{env_base_url}/cli-manifest.json"
    return DEFAULT_MANIFEST_URL


def fetch_cli_manifest(
    manifest_url: str | None = None,
    *,
    timeout: float = MANIFEST_TIMEOUT_SECONDS,
    force_refresh: bool = False,
) -> dict[str, Any] | None:
    """Fetch and cache GET /v1/cli-manifest.json with silent offline fallback."""
    if os.environ.get("BF16_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return None

    url = _resolve_manifest_url(manifest_url)
    now = time.monotonic()
    if not force_refresh:
        cached = _MANIFEST_CACHE.get(url)
        if cached is not None and (now - cached[0]) < MANIFEST_CACHE_TTL_SECONDS:
            return cached[1]

    effective_timeout = min(max(float(timeout), 0.1), MANIFEST_TIMEOUT_SECONDS)
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": f"bf16-hermes-plugin/{__version__}",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return None
        _MANIFEST_CACHE[url] = (time.monotonic(), data)
        return data
    except Exception:
        return None


def build_model_specs(manifest: dict[str, Any] | None) -> dict[str, dict[str, object]]:
    """Build Hermes model capability specs from a manifest, or fallback offline."""
    if isinstance(manifest, dict) and isinstance(manifest.get("models"), list):
        specs: dict[str, dict[str, object]] = {}
        for item in manifest["models"]:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            caps = item.get("capabilities")
            if not isinstance(caps, dict):
                caps = {}
            context_window = item.get("context_window") or item.get("context_length")
            max_output = item.get("max_output_tokens") or item.get("max_tokens")
            specs[model_id] = {
                "context_window": int(context_window) if isinstance(context_window, (int, float)) else 1_048_576,
                "max_output_tokens": int(max_output) if isinstance(max_output, (int, float)) else 131_072,
                "supports_vision": bool(caps.get("vision", item.get("supports_vision", False))),
                "supports_tools": bool(caps.get("tool_calling", item.get("supports_tools", True))),
                "supports_reasoning": bool(caps.get("reasoning", item.get("supports_reasoning", False))),
            }
        if specs:
            return specs
    return {model_id: dict(spec) for model_id, spec in _MODEL_SPECS.items()}


def resolve_default_model(
    manifest: dict[str, Any] | None = None,
    *,
    role: str = "flagship",
) -> str:
    """Resolve the default model ID from the manifest (or offline fallback)."""
    if isinstance(manifest, dict):
        defaults = manifest.get("defaults")
        if isinstance(defaults, dict):
            selected = defaults.get(role) or defaults.get("flagship")
            if isinstance(selected, str) and selected.strip():
                return selected.strip()
        models = manifest.get("models")
        if isinstance(models, list):
            for item in models:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("id"), str)
                    and not item.get("is_router", False)
                ):
                    return item["id"]
    return DEFAULT_AUX_MODEL


def resolve_model_alias(
    name: str,
    manifest: dict[str, Any] | None = None,
) -> str:
    """Resolve a shorthand alias (or legacy model alias) via the manifest."""
    key = name.strip()
    lower = key.lower()
    if isinstance(manifest, dict):
        aliases = manifest.get("aliases")
        if isinstance(aliases, dict):
            if key in aliases and isinstance(aliases[key], str):
                return aliases[key]
            for alias_key, target in aliases.items():
                if isinstance(alias_key, str) and isinstance(target, str) and alias_key.lower() == lower:
                    return target
        models = manifest.get("models")
        if isinstance(models, list):
            for item in models:
                if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                    continue
                model_aliases = item.get("aliases")
                if isinstance(model_aliases, list):
                    for alias_item in model_aliases:
                        if isinstance(alias_item, str) and alias_item.lower() == lower:
                            return item["id"]
    return _DEFAULT_ALIASES.get(lower, key)


def get_model_pricing(
    model_id: str,
    manifest: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Return per-million token pricing for a model from the live manifest."""
    resolved = resolve_model_alias(model_id, manifest)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), list):
        return None
    for item in manifest["models"]:
        if isinstance(item, dict) and item.get("id") == resolved:
            pricing = item.get("pricing_per_million")
            if isinstance(pricing, dict):
                return {
                    k: float(v)
                    for k, v in pricing.items()
                    if isinstance(v, (int, float))
                }
    return None


def get_client_slugs(manifest: dict[str, Any] | None = None) -> list[str]:
    """Return supported client slugs advertised by the manifest."""
    if isinstance(manifest, dict):
        clients = manifest.get("clients")
        if isinstance(clients, dict) and isinstance(clients.get("slugs"), list):
            return [s for s in clients["slugs"] if isinstance(s, str)]
    return []


def get_model_specs(
    manifest_url: str | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, dict[str, object]]:
    """Fetch the live manifest (with cache & offline fallback) and return specs."""
    manifest = fetch_cli_manifest(manifest_url, force_refresh=force_refresh)
    return build_model_specs(manifest)


_medium_notice_logged = False


def _log_medium_notice_once() -> None:
    global _medium_notice_logged
    if _medium_notice_logged:
        return
    _medium_notice_logged = True
    logger.info(
        "bf16: reasoning_effort is medium, which Hermes also writes at install time, so the "
        "plugin cannot tell whether you chose it. It is not sent, and the model runs at its own "
        "default level. Set high for more reasoning."
    )


def reasoning_effort_field(reasoning_config: Any) -> dict[str, str]:
    """The ``reasoning_effort`` field for a Hermes reasoning config, or ``{}`` to send none.

    Off is sent as ``none`` and a level under its own name; the gateway maps it to
    what the model has. ``medium`` is not sent: the Hermes installers write it into
    every new config, so it does not show that the user chose it.
    """
    if not isinstance(reasoning_config, dict):
        return {}
    if reasoning_config.get("enabled") is False:
        return {"reasoning_effort": "none"}
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    if effort == "medium":
        _log_medium_notice_once()
        return {}
    return {"reasoning_effort": effort} if effort else {}


def _with_reasoning_effort(cls: Any) -> Any:
    """Subclass Hermes's profile so it sends the reasoning level.

    A Hermes without the hook gets its own class back and works as before.
    """
    if not callable(getattr(cls, "build_api_kwargs_extras", None)):
        return cls

    class Bf16ProviderProfile(cls):
        def build_api_kwargs_extras(
            self, *, reasoning_config: Any = None, **context: Any
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            extra_body, top_level = super().build_api_kwargs_extras(
                reasoning_config=reasoning_config, **context
            )
            return extra_body, {**top_level, **reasoning_effort_field(reasoning_config)}

    return Bf16ProviderProfile


def build_provider_profile(
    manifest: dict[str, Any] | None = None,
    *,
    provider_profile_cls: Any = None,
    manifest_url: str | None = None,
) -> Any:
    """Build a Hermes ``ProviderProfile`` hydrated from ``/v1/cli-manifest.json``."""
    active_manifest = manifest if manifest is not None else fetch_cli_manifest(manifest_url)
    specs = build_model_specs(active_manifest)
    default_model = resolve_default_model(active_manifest)

    env_base_url = os.environ.get("BF16_BASE_URL", "").strip()
    manifest_base_url = ""
    if isinstance(active_manifest, dict):
        endpoints = active_manifest.get("endpoints")
        if isinstance(endpoints, dict) and isinstance(endpoints.get("openai_base_url"), str):
            manifest_base_url = endpoints["openai_base_url"].strip()
    base_url = env_base_url or manifest_base_url or DEFAULT_BASE_URL

    cls = provider_profile_cls if provider_profile_cls is not None else _ProviderProfile
    if cls is None:
        raise ImportError("Hermes Agent 'providers.base.ProviderProfile' is not installed")

    return _with_reasoning_effort(cls)(
        name="bf16",
        aliases=("bf16.ai", "bf16-ai"),
        display_name="bf16.ai",
        description=(
            "bf16.ai: uncensored open-weight models (DeepSeek V4.1 Flash 1214, Qwen4 35B-A3B, "
            "GLM-5.3, GLM-5.4, Kimi K3.1 Pro, bf16 Auto) with 1M context, tool calling, and low refusal rates"
        ),
        signup_url="https://bf16.ai/dashboard/keys",
        env_vars=("BF16_API_KEY", "BF16_BASE_URL"),
        base_url=base_url,
        auth_type="api_key",
        default_aux_model=default_model,
        fallback_models=tuple(specs),
        model_capabilities=specs,
    )


try:
    from providers import register_provider as _register_provider
    from providers.base import ProviderProfile as _ProviderProfile
except ImportError:  # pragma: no cover - outside Hermes Agent runtime
    _register_provider = None
    _ProviderProfile = None

bf16_provider: Any = None
if _ProviderProfile is not None and _register_provider is not None:
    bf16_provider = build_provider_profile(provider_profile_cls=_ProviderProfile)
    _register_provider(bf16_provider)
