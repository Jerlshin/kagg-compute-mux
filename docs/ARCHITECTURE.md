# Architecture

```
 agent (Claude Code / Codex / Antigravity)
   │ stdio JSON-RPC (one server process per agent session)
   ▼
 kgx mcp ── on_list_tools: kgx_* tools + official tools filtered by guard (include/exclude/deny)
   │        on_call_tool:
   │          kgx_*          → jobs.py / ledger.py (in a worker thread)
   │          official tool  → guard (deny / public / timeout) → quota check (GPU/TPU) → Upstream
   ├── jobs.py ── kapi.py ── kaggle library (REST, api.kaggle.com) ─┐
   └── Upstream ── streamable HTTP, Bearer token, cookies stripped ─┴─ Kaggle, one account
                       (www.kaggle.com/mcp)
 creds.py: Keychain → introspection (active? owner == [account] username?) → token, cached per process
 ledger.py: state/kgx.sqlite (WAL; jobs) + state/audit.jsonl (every call, with the MCP client name)
```

## Modules (`src/kgx/`)

| module | responsibility |
|---|---|
| `paths.py` | Layout under the install root; pins `$HOME` to the real home (Keychain lookups), keeps the caller's in `KGX_CALLER_HOME`. |
| `config.py` | `config.toml` merged over defaults; exactly one `[account]`. |
| `creds.py` | Keychain read/write (`keyring` macOS backend), token import from file/stdin, introspection, fail-closed owner check. |
| `kapi.py` | The only REST client: the official `kaggle` library with stdout redirected to stderr (it prints an auth banner on import, which would corrupt the MCP stream). Quota durations come from `timedelta.total_seconds()`; the SDK's `to_dict()` drops whole days. |
| `jobs.py` | Accelerator aliases, timeouts, quota check, directory bundling (git file list, exclusions, secret scan, size cap), the generated bootstrap, push, status, wait, logs, pull, private dataset create/version. |
| `session.py` | Interactive sessions: create/cancel through the Kaggle SDK, the session's Jupyter server (REST contents API + one websocket per cell), the hardware probe, and the per-job supervisor (file lock, exit marker, download, close). Remembers hardware substitutions (`state/hardware.json`). |
| `guard.py` | Submission/delete tool denial, include/exclude, public-notebook refusal, GPU timeout injection, kaggle CLI argv checks, agent detection. |
| `ledger.py` | Jobs table and audit log; requester = MCP client name or agent marker. |
| `mcpserver.py` | The stdio server and the `Upstream` proxy. |
| `agents.py` | Registration in Claude Code (several config dirs), Codex (plus approval mode) and Antigravity, and skill links. |
| `cli.py` | `kgx` commands, including `doctor` and the guarded `kgx kaggle …` passthrough. |

## A job

1. Plan: resolve the accelerator. Compute the timeout (accelerators default to 2 h, capped at 9 h). Refuse if a run of the same
   kernel is still active. For GPU/TPU, read the live quota and refuse if `remaining - timeout < reserve`.
2. Stage under `runs/<job>/push/`:
   - `.py`/`.ipynb`: copied as is.
   - directory: a deterministic tar.gz (git-tracked plus untracked-not-ignored files; caches and
     venvs excluded; secret-looking names skipped; credential-looking content blocks), embedded in
     a generated `kgx-<name>.py` bootstrap. On Kaggle it unpacks to `/tmp/kgx-src`, pip-installs
     `requirements.txt`, runs the entry with `runpy` and arguments, then copies newly created files
     to `/kaggle/working`.
   - `kernel-metadata.json`: id `<user>/kgx-<name>`, `is_private: true`, GPU/TPU flags,
     `machine_shape`, internet, data sources.
3. Choose the mode (`--mode`, default auto: `[jobs] gpu_mode` for GPU scripts, batch otherwise).
4. **Batch:** push with `kernels_push(folder, timeout, accelerator)` and record the version. Status, logs
   and output address `<ref>/<version>`, so later runs never mix with earlier ones. The bootstrap
   prints the hardware and, with `strict_hardware`, stops before user code if it is not what was
   requested.
5. **Session:**
   1. Quick-save the kernel (`kernels_push(..., no_run=True)`), which records its data sources and
      internet setting without queueing a run.
   2. `CreateKernelSession` on it with the machine shape; poll the returned operation until it holds
      the Jupyter address. That address carries a token: it is re-fetched when needed, never stored.
   3. Probe the hardware in a cell (`nvidia-smi`, `/dev/accel*`); a mismatch stops the session.
   4. Upload the same bootstrap a batch run would execute to `/kaggle/working/_kgx/job.py`, plus
      a launcher. A cell starts the launcher in its own process session (a kernel restart does not
      kill the job) and returns at once, leaving the kernel free for heartbeats.
   5. The launcher writes `_kgx/log.txt` and, at exit, `_kgx/exit.json`.
   6. `kgx _supervise JOB` runs detached on this machine, one per job (flock), under `caffeinate -i`.
      It polls every 30 s and executes a one-line heartbeat cell every 240 s: Kaggle closes sessions
      whose code is not executed, and REST traffic or a long-running cell does not count.
      On the exit marker (or the job's timeout) it downloads `/kaggle/working` except `_kgx/`
      (log saved as `<kernel>.log`) and cancels the session. Then it records COMPLETE/ERROR,
      timestamps and the output folder. A session Kaggle closed is recorded as ERROR. Any `kgx status`
      restarts a supervisor that is not running.

Kaggle's limits that shape this (measured 2026-12-06): batch GPU, 2 per account, queued runs
included (the push is refused with "Maximum batch GPU session count of 2 reached"). Interactive GPU,
1 per account ("Maximum interactive GPU session count of 1 reached"). Batch CPU runs start in
seconds. The batch API returns no session id, so only session jobs can be cancelled.

## Official MCP notes (observed 2026-12-06)

- `https://www.kaggle.com/mcp`, streamable HTTP, protocol 2025-11-25, 76 tools (more than the docs
  list, for example `get_accelerator_quota`).
- Bearer `KGAT_…` tokens work **only without cookies**. The server sets an anonymous `ka_sessionid`
  on the first response and then treats cookie-bearing requests as `Unauthenticated`. The proxy
  removes the `Cookie` header on every request and opens a fresh connection per call.
- Tool arguments are wrapped in a `request` object using camelCase plus `has*`/`*Nullable` presence
  fields.

## Concurrency

Each agent session starts its own `kgx mcp` process. They share the SQLite ledger (WAL, 30 s busy
timeout) and the append-only audit log. Job ids are `YYYYmmdd-HHMMSS-<name>-<4 hex>`.
