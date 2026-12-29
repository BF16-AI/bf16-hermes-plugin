# bf16.ai Model Provider for Hermes Agent

Official Hermes Agent model-provider plugin for [bf16.ai](https://bf16.ai).

## Why bf16.ai for autonomous agents

bf16.ai serves **uncensored open-weight models** (refusal behavior edited out of the weights, not papered over with system prompts) over a standard OpenAI-compatible API (`https://api.bf16.ai/v1`).

For long-running autonomous Hermes workflows — security code audits, log triage, shell/browser automation, and multi-step tool loops — eliminating false-positive safety refusals keeps tool chains completing end-to-end while your local Hermes permissions and sandboxes govern execution.

### Highlighted models

- `deepseek/deepseek-v4.1-flash-uncensored` (default, 1214) — 1M context, 131K max out, vision, reasoning, parallel tool calling (`$0.0765/$0.342` uncached — below Official Peak & Off-Peak*; cache `$0.030` priced separately, see [pricing disclosure](https://bf16.ai/pricing#pricing-footnote))
- `deepseek/deepseek-v4.1-flash-uncensored-fast` (1214 Fast) — 1M context, 131K max out, ~200+ tok/s (~3× faster decode on 1214 weights), vision, parallel tool calling (`$0.108/$0.405`)
- `qwen/qwen4-35b-a3b-uncensored` — 1M context, vision, ultra-low-cost subagent model (`$0.058/$0.34`)
- `zai-org/glm-5.3-uncensored` — 1M context flagship coding & analysis
- `zai-org/glm-5.3-flash-uncensored` — 1M context with image input, priced below GLM-5.3 (`$0.30/$1.12`)
- `zai-org/glm-5.4-uncensored` — 1M context, vision, tool calling; slower output than GLM-5.3 (`$2.00/$4.40`)
- `moonshotai/kimi-k3.1-pro-uncensored` — 1M context 2.8T multimodal flagship
- `bf16/auto`, `bf16/auto:fast`, `bf16/auto:coding`, `bf16/auto:reasoning` — smart routers

## Installation & Usage

```bash
hermes plugins install bf16-provider --enable
export BF16_API_KEY="sk-bf16-v1-..."
hermes --provider bf16 -m deepseek/deepseek-v4.1-flash-uncensored
```

Installing by name needs Hermes Agent 0.23.1 or later. On an older version, run `hermes update` first.

Get an API key at [bf16.ai/dashboard/keys](https://bf16.ai/dashboard/keys).

### Reasoning level

Set the level in Hermes as usual: `/reasoning high` in a session, `--reasoning high` for one run, or `agent.reasoning_effort` in `~/.hermes/config.yaml`. The plugin sends it as `reasoning_effort`, and bf16.ai maps it to the nearest level the model has.

| Hermes setting | What the model runs at |
|---|---|
| not set | the model's own default level |
| `minimal`, `low` | `low` |
| `medium` | the model's own default level (see below) |
| `high`, `xhigh` | `high`, `xhigh`; `xhigh` is `max` on Kimi K3.1 Pro and GLM-5.4 |
| `max`, `ultra`, `persistent` | `max`; Hermes 1.x turns `ultra` and `persistent` into `max` itself |
| `none` | off on DeepSeek V4.1 Flash and Qwen4; `low` on the GLM models and Kimi K3.1 Pro, which cannot turn reasoning off |
| a custom level name | not sent, so the model's own default level |

- **`medium` is not sent.** The Hermes installers write `reasoning_effort: "medium"` into every new config, so the plugin cannot tell whether you chose it. The model then runs at its own default level; set `high` for more reasoning. The same goes for a `medium` set for an auxiliary task (`auxiliary.<task>.reasoning_effort`).
- **Voice conversations:** Hermes turns reasoning off for voice by default, and the plugin passes that on. DeepSeek V4.1 Flash and Qwen4 then really do not reason: replies come faster, and answers to hard questions may be shallower. To change it, set `auxiliary.voice_chat.reasoning_effort` in Hermes to a level, or to `""` to use your normal one.

## Disclosure

- **Network:** Prompts and tool schemas are sent to `https://api.bf16.ai/v1` with your API key, and responses come back from there. Hermes gets the model list (`/models`) from the same address, also with your key. Only your own settings can change that address. To use another one, set `BF16_BASE_URL` in the `.env` of that Hermes profile.
- **Several profiles in one Hermes process:** Use Hermes 0.23.6 or later. Older versions can use the launch profile's `BF16_BASE_URL` (or the default address if it has none) for other profiles' model lists and for side tasks set to use bf16, even when those profiles set their own.
- **Model details:** When it loads, the plugin fetches context sizes, capabilities, and default model names from the public `GET https://api.bf16.ai/v1/cli-manifest.json` (3s timeout, cached in memory, bundled copy as fallback). No API key is sent, and nothing in the reply can change where requests go. To skip this request, set `BF16_OFFLINE=1` in the `.env` of each profile. On Hermes before 0.22.6, the profile that starts Hermes needs it in the environment Hermes starts from instead.
- **Credentials:** `BF16_API_KEY` is read by Hermes through its standard provider credential path; this plugin never reads, writes, or logs credentials.
- **Privacy & billing:** Prepaid per token (eligible new accounts get `$0.20` in trial credit once their email is verified). Zero prompt storage ([bf16.ai/legal/privacy](https://bf16.ai/legal/privacy)).
- No tools, hooks, middleware, shell commands, background processes, or telemetry.

## Versions

`plugin.yaml` and the PyPI package carry the same version number from 1.3.0 on. Before that, the PyPI package had its own numbers (0.1.0 to 0.2.5).
