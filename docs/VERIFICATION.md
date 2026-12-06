# Verification log

Evidence for the 0.1.0 install on 2026-12-06 (macOS, kaggle 2.2.5, mcp 2.3.0, Python 3.12). Every
live run was **CPU only**: weekly GPU and TPU quota was 0.0 h used before and after.

## Offline

- `pytest tests`: 80 passed. Covers the guard (submission/delete denial, public refusal, timeout
  injection, CLI refusals); quota math (including the SDK `to_dict()` days regression); config (an
  `[accounts]` table is rejected); bundling (secret files skipped, credential content blocked, size
  cap); the generated bootstrap executed locally; job lifecycle against a fake backend (low quota
  pushes nothing, double run refused, push failure recorded); the MCP server in memory against a
  fake upstream (tool filtering, denied calls never forwarded, GPU quota gate, outage fallback,
  requester attribution).
- `ruff` clean. `scripts/privacy_check.py --history` and `gitleaks` show 0 findings.

## Live (configured account)

| check | result |
|---|---|
| Keychain token, introspection | active, owner matches `[account] username` |
| `kgx quota` | GPU 45.0 h, TPU 20.0 h total. The SDK's `to_dict()` would have shown 21.0 h. |
| Official MCP with a bearer token | `Unauthenticated` with cookies; works with cookies stripped |
| Proxy tool list | 76 official, 46 exposed + 7 kgx; 4 blocked (3 submission tools, `authorize`) |
| `submit_to_competition` through the proxy | refused; nothing forwarded |
| `save_notebook` with `isPrivate: false` | refused |
| `kgx run` directory job, CPU | COMPLETE. Arguments passed, sibling-module import works, relative and `$KGX_OUTPUT_DIR` outputs pulled. Kernel reported private, no GPU, no internet. |
| `kgx dataset push` + job reading it | private dataset created and ready; mounted at `/kaggle/input/<slug>` |
| GPU job with reserve > remaining | refused before staging (exit 75) |
| `--hours 30` | refused (exit 64, above `max_job_hours`) |
| `kgx kaggle competitions submit`, `c submit`, `auth print-access-token` | refused (exit 77) |
| `kgx kaggle kernels delete` from an agent; `kgx auth import` from an agent | refused (exit 77) |

## Agents (each drove kgx_status → kgx_run → kgx_job → kgx_pull itself, headless)

| agent | registration | result |
|---|---|---|
| Claude Code (`claude -p`, MCP tools allow-listed) | 5 config directories, user scope, `✔ Connected` | COMPLETE, 3 files pulled |
| Codex (`codex exec`) | `[mcp_servers.kaggle]`, `default_tools_approval_mode = "approve"` | COMPLETE, 3 files pulled; audit shows `mcp:codex-mcp-client` |
| Antigravity (`agy -p`) | `~/.gemini/config/mcp_config.json` (shared with the second-account wrapper) | COMPLETE, 3 files pulled |

Before the approval mode was set, Codex returned "MCP tool call requires approval, but approval
policy is never". That is why `kgx agents install` sets it.

## Secrets (2026-12-06)

| check | result |
|---|---|
| `kgx secret set HF_TOKEN -` | verified with Hugging Face (`whoami-v2`), stored in the Keychain |
| `kgx-secrets` dataset | created, ready, `is_private = True` |
| CPU job with internet, no `--secret` flag | HF_TOKEN exported automatically. `huggingface_hub.whoami()` succeeded and the T5 tokenizer downloaded. |
| Leak scan (token string in pulled outputs, job log, staged push files, state/, runs/) | 0 occurrences |
| Offline | secrets tests (agent refusal, names-only on disk, sync and temp cleanup, delete-old on rotation, defaults, bootstrap export executed locally, notebook and script injection, dataset off-limits to proxy, CLI and `--dataset`) |
