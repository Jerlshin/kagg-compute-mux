# Verification log

Evidence for the 0.1.0 install on 2026-12-06 (macOS, kaggle 2.2.5, mcp 2.3.0, Python 3.12). Every
live run was **CPU only**: weekly GPU and TPU quota was 0.0 h used before and after.

## Offline

- `pytest tests`: 92 passed. Covers the guard (submission/delete denial, public refusal, timeout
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

## Batch queue waits and interactive sessions (2026-12-06)

Problem reported: GPU jobs waited 5-7 hours before running.

| check | result |
|---|---|
| Two LessonGraphs GPU batch runs (T4, L4X1) | `QUEUED` for 6.6 h and 4.5 h when examined; quota was not the cause (44 h left) |
| Third GPU batch push | refused by Kaggle: "Maximum batch GPU session count of 2 reached." Queued runs hold the slots |
| CPU batch run | running 7 s after the push |
| TPU v5e-8 batch run, 3 at once | all started within seconds, but on a **4-core CPU**: `jax.devices()` = `[cpu:0]`, no `/dev/accel*`, TPU quota stayed at 0.0 h |
| Interactive TPU v5e-8 / v6e-8 sessions | up in 17-21 s, also a 4-core CPU |
| Batch `NvidiaL4X1` run (earlier LessonGraphs job) | ran on 2x Tesla T4 |
| `CreateKernelSession`, `NvidiaTeslaT4` | 2x Tesla T4 up in 37 s; kernel datasets mounted under `/kaggle/input/datasets/<owner>/<slug>`; internet as requested |
| Interactive sessions by shape (one kernel, created and cancelled in turn) | `NvidiaTeslaT4`: 2x Tesla T4 in 50 s. `NvidiaL4X1`: 2x Tesla T4. `NvidiaL4`: **no GPU**, 4-core CPU. |
| Second interactive GPU session | refused: "Maximum interactive GPU session count of 1 reached." (independent of the batch limit) |
| `CancelKernelSession` by session id | works; the operation then reports "The session has been closed/closing." |
| `kgx run DIR --mode session` (CPU, internet, dataset, script args) | RUNNING 29.5 s after the call. Args, sibling imports, HF_TOKEN export, dataset mount, `$KGX_OUTPUT_DIR` and copied-back files all worked. The supervisor downloaded 3 files 64 s after start and closed the session. `kgx logs` read the live log; `kgx pull --dest` copied the outputs |
| Idle policy, A: CPU session, a detached loop, no traffic | closed by Kaggle 35-40 min after start (get_operation: "The session has been closed/closing.") |
| Idle policy, B: kgx session job, a busy cell, REST polls every 30 s (first design) | closed at about 40 min, so REST polling and a busy cell do not count as activity. The first 45-min test (GPU busy cell + CPU) also lost both sessions |
| Idle policy, C: CPU session, a trivial cell executed every 4 min | alive for the whole 76 min run while A and B were closed. kgx's supervisor now does this |
| kgx session job under the heartbeat supervisor (55-min CPU job) | still RUNNING at minute 43, past the 35-40 min closure point |
| A LessonGraphs GPU job (session) that crashed with CUDA OOM after 25 min | ERROR with the traceback tail in `failure`; 16 output files downloaded; session closed |
| A LessonGraphs GPU job, `-a t4`, session mode (real project) | 2x Tesla T4, RUNNING 21 s after `kgx run` |
| `kgx doctor` | reports the GPU mode, active session jobs, and the remembered substitutions |
| Offline | 117 tests, including the session lifecycle against fakes: busy refusal, Kaggle 429, hardware refusal, known substitution, supervisor finish/failure/closed, cancel, pull, ledger migration, bootstrap hardware check executed locally |
