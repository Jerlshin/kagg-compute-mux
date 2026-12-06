---
name: kaggle-compute
description: Run code on Kaggle (free weekly GPU quota on 2x T4, or CPU) from this machine through the guarded `kgx` layer and its `kaggle` MCP server - push a script, notebook or repo directory, poll status, read logs, pull outputs and weights back, upload private datasets, check GPU/TPU quota. Use whenever a task mentions Kaggle, Kaggle notebooks/kernels/datasets/models/competitions data, or needs a free cloud GPU/TPU and the user points at Kaggle. Single Kaggle account; competition submissions are disabled for agents.
---

# Kaggle compute (kgx)

This machine reaches Kaggle through **one** Kaggle account, via `kgx` (CLI) and the `kaggle` MCP
server (`kgx mcp`). Both use a token held in the macOS Keychain; you never handle credentials.

## Autonomy

kgx is built for unattended agents. You do **not** need the user's permission to check quota, run
jobs on CPU or on the allowed GPU/TPU shapes, poll, read logs, pull outputs, upload private
datasets, or delete kernels and datasets kgx created (`<user>/kgx-*`). Plan the work, run it, check
results, iterate, and report what you ran and the GPU/TPU hours used. The limits below are enforced by
kgx itself: when it refuses, adapt (smaller job, shorter timeout, CPU, wait for the weekly refresh)
instead of asking the user to approve something kgx refuses.

## Rules (hard)

1. **One account, never switch.** Kaggle's Terms forbid one person operating several accounts.
   Never read `~/.kaggle/*`, never use other tokens, never call the plain `kaggle` CLI or shell
   functions such as `kaggle-<name>`. If quota runs out, **stop and tell the user**; kgx will
   not re-route, and neither may you.
2. **No competition submissions.** Submitting is done by the user in the Kaggle web UI. You may
   download competition data and read leaderboards.
3. **Private only.** Notebooks and datasets stay private; do not ask for public visibility.
4. **Free accelerators only.** The account has pay-to-scale enabled. kgx allows only the free shapes in
   `[quota] allowed_shapes`; never try to get A100/H100/other shapes. In practice this account gets
   **2x T4 for every GPU request and a CPU for TPU requests** (see Hardware below): ask for `t4`.
5. **Spend quota deliberately.** Prefer `cpu` for smoke tests. Give accelerator jobs a realistic
   `hours` timeout; kgx refuses jobs the remaining weekly quota cannot cover.

## How GPU jobs start (read this before planning)

Kaggle has two ways to run a job, with very different start times (measured 2026-12-06):

| mode | what it is | GPU start | limit per account |
|---|---|---|---|
| `session` (default for GPU) | interactive session, driven by kgx | about 30-60 s | **1** GPU session at a time |
| `batch` | a queued kernel version | **hours** (5-7 h observed) | 2 GPU runs, queued ones included |

- `kgx_run` with a GPU accelerator uses a session. If the one GPU session is taken, kgx_run fails at
  once with exit 75 / "in use": wait for that job (`kgx_job`), stop it (`kgx_cancel`), or queue in
  batch with `mode: "batch"` only if hours of waiting are acceptable.
- CPU jobs use batch, which starts in seconds. Several can run at once.
- Plan GPU work as a **series** of jobs, each using the one session; run CPU work beside it.
- A session job needs kgx's supervisor on this Mac: every 4 min it runs a tiny cell in the session,
  because Kaggle closes sessions where no code runs (after 35-40 min in tests). It holds a
  `caffeinate` assertion so the Mac does not idle-sleep. A closed lid on battery still sleeps, and the
  session (and its unsaved outputs) can then be lost: save checkpoints to `$KGX_OUTPUT_DIR` and keep
  sessions for jobs this machine can watch. `kgx_job` restarts a supervisor that is not running. The
  supervisor stops the session as soon as the job ends, so quota stops burning.
- `kgx_cancel` stops a session job (`fetch: true` downloads its outputs first). Kaggle's API cannot
  stop batch runs: they end at their timeout, or the user stops them in the Kaggle web UI.

## Hardware: Kaggle substitutes silently

Kaggle runs a request on other hardware when the account is not eligible, without an error. Measured on
this account (2026-12-06): `t4` -> 2x T4 (correct); `l4x1` -> 2x T4; `l4` -> a 4-core CPU (session) or
2x T4 (batch); `tpu`/`v6e8` -> a 4-core CPU, in both modes. **2x T4 is the only accelerator.** kgx checks the hardware before your
code starts and stops the job (exit 75, message names what Kaggle provided) instead of running on the
wrong machine. It then refuses that shape for 24 h without spending a session. `kgx_job` shows the
`hardware` a session job actually got; batch job logs start with `kgx: hardware: ...`.

## Workflow

MCP tools (preferred inside an agent) / CLI equivalents:

| step | MCP tool | CLI |
|---|---|---|
| quota + recent jobs | `kgx_status` | `kgx quota`, `kgx jobs` |
| run code | `kgx_run` (`source` = absolute path) | `kgx run SRC [-a t4] [--hours 2] [--entry train.py] [--mode batch] -- args` |
| stop a session job | `kgx_cancel` (`fetch` to download first) | `kgx cancel JOB [--fetch]` |
| status / wait | `kgx_job` (`wait_seconds` <= 50) | `kgx status JOB [--wait SECONDS]` |
| logs | `kgx_logs` | `kgx logs JOB [--tail N]` |
| outputs, weights | `kgx_pull` (`dest` absolute) | `kgx pull JOB [--dest DIR]` |
| data upload | `kgx_dataset_push` | `kgx dataset push DIR --name "title"` |
| health | - | `kgx doctor` |

- `source` may be a `.py` file, an `.ipynb` notebook (batch only; convert it to `.py` for a session),
  or a **directory**: it is bundled (git-tracked
  and untracked-but-not-ignored files; secrets, caches, venvs excluded; credential-looking content
  blocks the upload; 4 MB compressed cap) and runs with the directory as working directory.
  `requirements.txt` is pip-installed (internet is enabled automatically for that).
- Write outputs to `$KGX_OUTPUT_DIR` (= `/kaggle/working`). New files created under the working
  directory are also copied there at the end. Read data from `/kaggle/input/<dataset-slug>/`.
- Secrets: names listed in `kgx_status` (`secrets_available`, e.g. `HF_TOKEN`) are exported as
  environment variables inside jobs. `HF_TOKEN` is attached automatically to jobs with internet on,
  so `transformers`/`huggingface_hub`/`datasets` pick it up (gated models, Hub pushes). Pass
  `secrets: []` to attach none. Never print, log or save secret values in job code, and never put
  tokens in code. You cannot read, set or download secrets; the user manages them with `kgx secret`.
- Large data or weights: upload with `kgx_dataset_push`, then pass `datasets: ["<owner>/<slug>"]`.
- Accelerators: `cpu` (default) and `t4` (2x T4, 15 GB each). `l4`, `l4x1`, `tpu`, `v6e8` exist in
  Kaggle's list but are not provided to this account (see Hardware).
- Each `name` maps to one private kernel `kgx-<name>`; every run is a new version. A second run of a
  name that is still running is refused: wait, or use another name.
- The `hours` timeout bounds every accelerator job; session jobs are stopped by kgx when it passes
  (their outputs so far are downloaded).
- Long runs: poll with `kgx_job` every few minutes rather than in a tight loop.

The official Kaggle MCP tools (notebooks, datasets, models, competition data; read-mostly) are
available through the same server for anything kgx does not wrap. Submission tools are not exposed.

## Errors

- exit/tool error `quota is insufficient` (75): report remaining hours and refresh time to the user.
- `interactive GPU session is in use` / `Maximum interactive GPU session count` (75): one GPU job at a
  time. Wait for the running one, or cancel it if it is yours and no longer needed.
- `Maximum batch GPU session count` (75): two batch GPU runs are already queued or running.
- `Kaggle provides <hardware> for <shape> requests` (75): that shape is not available to this
  account; use `t4` or `cpu`.
- `credentials:` (77): the user must run `kgx auth import <file>` in their own terminal.
- `kgx policy:`: the action is disabled by design; explain, do not work around it.
