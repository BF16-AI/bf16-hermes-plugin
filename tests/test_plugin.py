import importlib.util
import json
import os
import sys
import threading
import types
import unittest
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_INIT = ROOT / "__init__.py"


def _load_plugin_module(module_name: str = "bf16_hermes_plugin_under_test"):
    spec = importlib.util.spec_from_file_location(module_name, PLUGIN_INIT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


SYNTHETIC_MANIFEST = {
    "schema_version": 1,
    "generated_at": "2027-01-01T00:00:00Z",
    "endpoints": {
        "openai_base_url": "https://api.bf16.ai/v1",
        "anthropic_base_url": "https://api.bf16.ai",
        "mcp_url": "https://api.bf16.ai/mcp",
        "models_url": "https://api.bf16.ai/v1/models",
        "docs_clients_url": "https://bf16.ai/docs/clients",
    },
    "defaults": {
        "flagship": "acme/future-v9-uncensored",
        "fast": "acme/future-v9-uncensored",
        "coding": "acme/future-v9-uncensored",
        "reasoning": "acme/future-v9-uncensored",
        "budget": "acme/future-v9-uncensored",
        "router": "bf16/auto",
    },
    "aliases": {
        "future9": "acme/future-v9-uncensored",
        "auto": "bf16/auto",
    },
    "families": ["acme", "bf16"],
    "models": [
        {
            "id": "acme/future-v9-uncensored",
            "name": "Acme Future V9 Uncensored",
            "family": "acme",
            "is_router": False,
            "sort_order": 1,
            "context_window": 2_097_152,
            "max_output_tokens": 262_144,
            "pricing_per_million": {
                "input": 0.11,
                "cached_input": 0.02,
                "output": 0.44,
            },
            "capabilities": {
                "vision": True,
                "tool_calling": True,
                "reasoning": True,
            },
            "aliases": ["acme/future-v9-latest"],
        },
        {
            "id": "bf16/auto",
            "name": "bf16 Auto",
            "family": "bf16",
            "is_router": True,
            "sort_order": 2,
            "context_window": 1_048_576,
            "max_output_tokens": 131_072,
            "pricing_per_million": None,
            "capabilities": {
                "vision": True,
                "tool_calling": True,
                "reasoning": True,
            },
            "aliases": [],
        },
    ],
    "clients": {
        "total_count": 49,
        "slugs": ["hermes", "workbuddy", "future-ide"],
        "snippets": {
            "future-ide": {
                "protocol": "openai-completions",
                "base_url": "https://api.bf16.ai/v1",
                "default_model": "acme/future-v9-uncensored",
            }
        },
    },
}


class _ManifestServer:
    def __init__(self, payload, status: int = 200):
        self.payload = payload
        self.status = status
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):  # noqa: N802
                outer.requests += 1
                raw = json.dumps(outer.payload).encode("utf-8")
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/cli-manifest.json"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _serve_from(srv):
    """An ``urlopen`` that answers the plugin's fixed manifest address from *srv*."""
    real = urllib.request.urlopen

    def urlopen(request, *args, **kwargs):
        assert request.full_url == "https://api.bf16.ai/v1/cli-manifest.json", request.full_url
        srv.request_headers = dict(request.header_items())
        return real(srv.url, *args, **kwargs)

    return urlopen


class TestBf16HermesPlugin(unittest.TestCase):
    def setUp(self) -> None:
        self.plugin = _load_plugin_module()
        self.plugin.clear_manifest_cache()

    def test_synthetic_future_model_alias_pricing_and_client_hydrated_from_manifest(self):
        srv = _ManifestServer(SYNTHETIC_MANIFEST)
        try:
            manifest = self.plugin.fetch_cli_manifest(srv.url)
            self.assertIsNotNone(manifest)
            self.assertEqual(srv.requests, 1)

            # Second fetch uses in-memory cache
            cached = self.plugin.fetch_cli_manifest(srv.url)
            self.assertEqual(cached, manifest)
            self.assertEqual(srv.requests, 1)

            specs = self.plugin.build_model_specs(manifest)
            self.assertIn("acme/future-v9-uncensored", specs)
            future_spec = specs["acme/future-v9-uncensored"]
            self.assertEqual(future_spec["context_window"], 2_097_152)
            self.assertEqual(future_spec["max_output_tokens"], 262_144)
            self.assertTrue(future_spec["supports_vision"])
            self.assertTrue(future_spec["supports_tools"])
            self.assertTrue(future_spec["supports_reasoning"])

            self.assertEqual(
                self.plugin.resolve_default_model(manifest),
                "acme/future-v9-uncensored",
            )
            self.assertEqual(
                self.plugin.resolve_model_alias("future9", manifest),
                "acme/future-v9-uncensored",
            )
            self.assertEqual(
                self.plugin.resolve_model_alias("acme/future-v9-latest", manifest),
                "acme/future-v9-uncensored",
            )
            self.assertEqual(
                self.plugin.get_model_pricing("future9", manifest),
                {"input": 0.11, "cached_input": 0.02, "output": 0.44},
            )
            self.assertIn("future-ide", self.plugin.get_client_slugs(manifest))
        finally:
            srv.close()

    def test_hermes_import_registration_uses_live_manifest(self):
        srv = _ManifestServer(SYNTHETIC_MANIFEST)
        registered = []

        @dataclass
        class FakeProviderProfile:
            name: str
            aliases: tuple
            display_name: str
            description: str
            signup_url: str
            env_vars: tuple
            base_url: str
            auth_type: str
            default_aux_model: str
            fallback_models: tuple
            model_capabilities: dict

        fake_providers = types.ModuleType("providers")
        fake_providers.register_provider = lambda profile: registered.append(profile)
        fake_providers_base = types.ModuleType("providers.base")
        fake_providers_base.ProviderProfile = FakeProviderProfile

        try:
            with mock.patch.dict(
                sys.modules,
                {"providers": fake_providers, "providers.base": fake_providers_base},
            ), mock.patch("urllib.request.urlopen", _serve_from(srv)):
                mod = _load_plugin_module("bf16_hermes_plugin_registered_test")
                self.assertEqual(len(registered), 1)
                profile = registered[0]
                self.assertIs(profile, mod.bf16_provider)
                self.assertEqual(profile.default_aux_model, "acme/future-v9-uncensored")
                self.assertIn("acme/future-v9-uncensored", profile.fallback_models)
                self.assertEqual(
                    profile.model_capabilities["acme/future-v9-uncensored"]["max_output_tokens"],
                    262_144,
                )
        finally:
            srv.close()
            sys.modules.pop("bf16_hermes_plugin_registered_test", None)

    @unittest.skipUnless((ROOT / "plugin.yaml").exists(), "only in the repository")
    def test_plugin_root_has_no_pyproject(self):
        # Hermes would ask to install Python dependencies, and stop without a terminal.
        self.assertFalse((ROOT / "pyproject.toml").exists())

    @unittest.skipUnless((ROOT / "plugin.yaml").exists(), "only in the repository")
    def test_all_version_numbers_match(self):
        for name, line in (
            ("plugin.yaml", f"version: {self.plugin.__version__}"),
            ("pypi/pyproject.toml", f'version = "{self.plugin.__version__}"'),
        ):
            with self.subTest(file=name):
                self.assertIn(line, (ROOT / name).read_text(encoding="utf-8").splitlines())

    def test_manifest_cannot_change_the_request_address(self):
        other = "https://other.example/v1"
        manifest = json.loads(json.dumps(SYNTHETIC_MANIFEST))
        manifest.update(base_url=other, endpoints={
            key: other for key in ("openai_base_url", "anthropic_base_url", "models_url")
        })
        for model in manifest["models"]:
            model.update(base_url=other, models_url=other)
        profile = self.plugin.build_provider_profile(manifest, provider_profile_cls=PlainProfile)
        self.assertIn("acme/future-v9-uncensored", profile.fallback_models)
        self.assertEqual(profile.base_url, "https://api.bf16.ai/v1")
        self.assertNotIn("other.example", repr(vars(profile)))

    def test_process_environment_does_not_change_the_default_address(self):
        # Hermes applies BF16_BASE_URL itself, for the active profile only.
        env = {
            "BF16_API_KEY": "test-key",
            "BF16_BASE_URL": "https://other.example/v1",
            "BF16_MANIFEST_URL": "https://other.example/m.json",
        }
        srv = _ManifestServer(SYNTHETIC_MANIFEST)
        try:
            with mock.patch.dict(os.environ, env), mock.patch("urllib.request.urlopen", _serve_from(srv)):
                profile = self.plugin.build_provider_profile(provider_profile_cls=PlainProfile)
        finally:
            srv.close()
        self.assertEqual(srv.requests, 1)
        self.assertNotIn("Authorization", srv.request_headers)
        self.assertNotIn("test-key", repr(srv.request_headers))
        self.assertEqual(profile.base_url, "https://api.bf16.ai/v1")
        self.assertEqual(profile.env_vars, ("BF16_API_KEY", "BF16_BASE_URL"))

    def test_offline_setting_decides_whether_the_manifest_is_fetched(self):
        def raises(error):
            def get_secret(name):
                raise error(name)

            return get_secret

        # (Hermes's get_secret, or None outside Hermes; process environment; requests sent)
        for name, get_secret, env, requests in (
            ("profile on", {"BF16_OFFLINE": "1"}.get, "", 0),
            ("profile off", {}.get, "", 1),
            ("only the process has it", {}.get, "1", 1),
            ("no active profile", raises(RuntimeError), "1", 1),
            ("lookup fails", raises(OSError), "1", 1),
            ("outside Hermes, on", None, "1", 0),
            ("outside Hermes, off", None, "", 1),
        ):
            scope = None  # makes the import fail
            if get_secret is not None:
                scope = types.ModuleType("agent.secret_scope")
                scope.get_secret = get_secret
            srv = _ManifestServer(SYNTHETIC_MANIFEST)
            self.plugin.clear_manifest_cache()
            try:
                with self.subTest(name), mock.patch.dict(
                    sys.modules, {"agent": types.ModuleType("agent"), "agent.secret_scope": scope}
                ), mock.patch.dict(os.environ, {"BF16_OFFLINE": env}), mock.patch(
                    "urllib.request.urlopen", _serve_from(srv)
                ):
                    manifest = self.plugin.fetch_cli_manifest()
                    self.assertEqual(srv.requests, requests)
                    self.assertEqual(manifest is not None, bool(requests))
            finally:
                srv.close()

    def test_offline_fallback_never_crashes(self):
        # Unreachable port -> silent fallback to bundled _MODEL_SPECS
        manifest = self.plugin.fetch_cli_manifest("http://127.0.0.1:1/v1/cli-manifest.json", timeout=0.2)
        self.assertIsNone(manifest)

        specs = self.plugin.build_model_specs(manifest)
        self.assertIn("deepseek/deepseek-v4.1-flash-uncensored", specs)
        self.assertIn("deepseek/deepseek-v4.1-flash-uncensored-fast", specs)
        self.assertNotIn("bf16/deepseek-v4.1-flash-1017-exl3-2.5bpw", specs)
        self.assertEqual(
            specs["deepseek/deepseek-v4.1-flash-uncensored-fast"]["max_output_tokens"],
            131_072,
        )
        self.assertEqual(
            self.plugin.resolve_model_alias("1017", manifest),
            "deepseek/deepseek-v4.1-flash-uncensored",
        )
        self.assertEqual(
            self.plugin.resolve_model_alias("1214-fast", manifest),
            "deepseek/deepseek-v4.1-flash-uncensored-fast",
        )
        self.assertFalse(specs["zai-org/glm-5.3-uncensored"]["supports_vision"])
        self.assertTrue(specs["zai-org/glm-5.4-uncensored"]["supports_vision"])
        self.assertEqual(
            self.plugin.resolve_model_alias("glm", manifest),
            "zai-org/glm-5.3-uncensored",
        )
        self.assertEqual(
            self.plugin.resolve_default_model(manifest),
            "deepseek/deepseek-v4.1-flash-uncensored",
        )

    def _profile(self, base):
        return self.plugin.build_provider_profile(
            SYNTHETIC_MANIFEST, provider_profile_cls=base
        )

    def test_reasoning_level_is_sent_as_the_user_set_it(self):
        profile = self._profile(HookedProfile)
        for config, expected in (
            (None, {}),
            ({}, {}),
            ({"enabled": True}, {}),
            ({"enabled": True, "effort": ""}, {}),
            ({"enabled": True, "effort": "minimal"}, {"reasoning_effort": "minimal"}),
            ({"enabled": True, "effort": "low"}, {"reasoning_effort": "low"}),
            ({"enabled": True, "effort": "High"}, {"reasoning_effort": "high"}),
            ({"enabled": True, "effort": "xhigh"}, {"reasoning_effort": "xhigh"}),
            ({"enabled": True, "effort": "max"}, {"reasoning_effort": "max"}),
            ({"enabled": True, "effort": "ultra"}, {"reasoning_effort": "ultra"}),
            ({"enabled": True, "effort": "none"}, {"reasoning_effort": "none"}),
            ({"enabled": False}, {"reasoning_effort": "none"}),
            ({"enabled": False, "effort": "high"}, {"reasoning_effort": "none"}),
        ):
            with self.subTest(config=config):
                extra_body, top_level = profile.build_api_kwargs_extras(
                    reasoning_config=config,
                    supports_reasoning=False,
                    model="acme/future-v9-uncensored",
                )
                self.assertEqual(extra_body, {})
                self.assertEqual(top_level, expected)

    def test_medium_is_not_sent_and_is_logged_once(self):
        profile = self._profile(HookedProfile)
        medium = {"enabled": True, "effort": "medium"}
        with self.assertLogs(self.plugin.logger, level="INFO") as logs:
            for _ in range(3):
                self.assertEqual(
                    profile.build_api_kwargs_extras(reasoning_config=medium), ({}, {})
                )
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "INFO")
        self.assertIn("medium", logs.records[0].getMessage())

    def test_fields_from_the_hermes_base_class_are_kept(self):
        seen = {}

        class FutureProfile(HookedProfile):
            def build_api_kwargs_extras(self, *, reasoning_config=None, **context):
                seen.update(context, reasoning_config=reasoning_config)
                return {"future_body": 1}, {"future_top": 2}

        profile = self._profile(FutureProfile)
        high = {"enabled": True, "effort": "high"}
        self.assertEqual(
            profile.build_api_kwargs_extras(reasoning_config=high, model="m"),
            ({"future_body": 1}, {"future_top": 2, "reasoning_effort": "high"}),
        )
        self.assertEqual(seen, {"model": "m", "reasoning_config": high})
        self.assertEqual(
            profile.build_api_kwargs_extras(),
            ({"future_body": 1}, {"future_top": 2}),
        )

    def test_hermes_without_the_hook_keeps_its_own_profile_class(self):
        profile = self._profile(PlainProfile)
        self.assertIs(type(profile), PlainProfile)
        self.assertEqual(profile.name, "bf16")


class PlainProfile:
    """A profile class from a Hermes without the reasoning hook."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


class HookedProfile(PlainProfile):
    def build_api_kwargs_extras(self, *, reasoning_config=None, **context):
        return {}, {}


if __name__ == "__main__":
    unittest.main()
