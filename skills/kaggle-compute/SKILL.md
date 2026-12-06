---
name: kaggle-compute
description: Run code on Kaggle (free weekly GPU T4/L4 and TPU v5e quota, or CPU) from this machine through the guarded `kgx` layer and its `kaggle` MCP server - push a script, notebook or repo directory, poll status, read logs, pull outputs and weights back, upload private datasets, check GPU/TPU quota. Use whenever a task mentions Kaggle, Kaggle notebooks/kernels/datasets/models/competitions data, or needs a free cloud GPU/TPU and the user points at Kaggle. Single Kaggle account; competition submissions are disabled for agents.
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
   `[quota] allowed_shapes` (T4, L4, TPU v5e-8/v6e-8); never try to get A100/H100/other shapes.
5. **Spend quota deliberately.** Prefer `cpu` for smoke tests. Give accelerator jobs a realistic
   `hours` timeout; kgx refuses jobs the remaining weekly quota cannot cover.

## Workflow

MCP tools (preferred inside an agent) / CLI equivalents:

| step | MCP tool | CLI |
|---|---|---|
| quota + recent jobs | `kgx_status` | `kgx quota`, `kgx jobs` |
| run code | `kgx_run` (`source` = absolute path) | `kgx run SRC [-a t4] [--hours 2] [--entry train.py] -- args` |
| status / wait | `kgx_job` (`wait_seconds` <= 50) | `kgx status JOB [--wait SECONDS]` |
| logs | `kgx_logs` | `kgx logs JOB [--tail N]` |
| outputs, weights | `kgx_pull` (`dest` absolute) | `kgx pull JOB [--dest DIR]` |
| data upload | `kgx_dataset_push` | `kgx dataset push DIR --name "title"` |
| health | - | `kgx doctor` |

- `source` may be a `.py` file, an `.ipynb` notebook, or a **directory**: it is bundled (git-tracked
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
- Accelerators: `cpu` (default), `t4` (2x T4, the usual GPU), `l4`, `l4x1`, `tpu` (v5e-8), `v6e8`.
- Each `name` maps to one private kernel `kgx-<name>`; every run is a new version. A second run of a
  name that is still running is refused: wait, or use another name.
- Jobs cannot be cancelled through the API; the timeout bounds them. Tell the user if a run must be
  stopped early (Kaggle web UI).
- Long runs: poll with `kgx_job` every few minutes rather than in a tight loop.

The official Kaggle MCP tools (notebooks, datasets, models, competition data; read-mostly) are
available through the same server for anything kgx does not wrap. Submission tools are not exposed.

## Errors

- exit/tool error `quota is insufficient` (75): report remaining hours and refresh time to the user.
- `credentials:` (77): the user must run `kgx auth import <file>` in their own terminal.
- `kgx policy:`: the action is disabled by design; explain, do not work around it.
