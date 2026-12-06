# kagg-compute-mux (`kgx`)

A guarded Kaggle compute layer for local coding agents. **Claude Code, Codex CLI and Antigravity
CLI** share one stdio MCP server (`kgx mcp`) and one CLI (`kgx`) to push code and data to Kaggle,
run it on CPU/GPU/TPU, watch it, and pull outputs and weights back, all on a **single** Kaggle
account whose token lives in the macOS Keychain.

```
 Claude Code ─┐                       ┌─ kgx_* job tools ── kaggle library (REST) ──┐
 Codex CLI ───┼── stdio ── kgx mcp ───┤                                              ├── Kaggle (one account)
 Antigravity ─┘                       └─ guarded proxy ─── official Kaggle MCP ─────┘
                       │                    (https://www.kaggle.com/mcp)
              Keychain token · quota checks · no submissions · private only · ledger + audit log
```

## Why one account

Kaggle's Terms of Use say: *"You also may not have, control, or operate under more than one active
Kaggle account or Kaggle User ID."* Pooling several accounts' weekly GPU/TPU quota, or failing over
between them when one runs out, is exactly what that rule forbids, and it puts the primary account
at risk. kgx therefore has **no account list and no switching logic**: when quota is insufficient
it refuses the job and says when the quota refreshes. See [docs/POLICY.md](docs/POLICY.md).

## What it does

| | |
|---|---|
| **Run** | `kgx run SRC` where SRC is a `.py`, an `.ipynb`, or a directory (bundled with secret scanning, runs with `requirements.txt`). Accelerators: `cpu`, `t4` (2×T4), `l4`, `l4x1`, `tpu` (v5e-8), `v6e8`, or any Kaggle machine shape. |
| **Starts fast** | GPU jobs run in an **interactive Kaggle session** that kgx drives (2×T4 up in about 30-60 s) instead of Kaggle's batch queue (5-7 h waits measured). One GPU session per account; a second GPU job is refused at once (exit 75) rather than queued for hours. `--mode batch` queues on purpose. A detached supervisor downloads outputs and stops the session when the job ends; `kgx cancel` stops it early. |
| **Right hardware** | Kaggle silently substitutes hardware the account is not eligible for (observed: L4X1 → 2×T4, L4 → CPU, TPU → CPU). kgx checks the hardware before the job's code starts, stops mismatched jobs, and refuses that shape for 24 h. |
| **Quota-aware** | Accelerator jobs always get a timeout (`--hours`, capped). They are refused when the remaining weekly GPU/TPU quota minus a reserve cannot cover that timeout. Kaggle accounts can have pay-to-scale enabled, so going past free quota may cost money. |
| **Follow** | `kgx status/logs/pull/cancel`, `--wait`/`--pull`; status shows mode, hardware, time queued and time run. One private kernel per job name, one version per run; SQLite ledger shared by all agents. |
| **Data** | `kgx dataset push DIR --name …` creates or versions a **private** dataset; reference it with `--dataset owner/slug`. |
| **Secrets** | `kgx secret set HF_TOKEN -` stores a value in the Keychain and syncs it to a private `kgx-secrets` dataset. Jobs get it as an env var (auto for jobs with internet; `--secret`/`--no-secrets`). Values never appear in code, outputs or logs written by kgx. |
| **MCP** | 8 `kgx_*` tools plus a curated set of official Kaggle MCP tools (notebooks, datasets, models, competition data), proxied with the Keychain token. |
| **Guards** | Runs unattended: no approval prompts, every limit is enforced in code. Competition submission tools/commands are never available to agents; only free accelerator shapes (`[quota] allowed_shapes`); notebooks cannot be made public; credentials cannot be printed or changed through kgx; agents may delete only `kgx-*` kernels/datasets. |

## Install

Requirements: macOS, [uv](https://docs.astral.sh/uv/), and the agents you use (`claude`, `codex`, `agy`).

```sh
git clone <this repo> ~/.kagg-compute-mux && cd ~/.kagg-compute-mux
./install.sh                         # venv, locked deps, config.toml, git hooks, ~/.local/bin/kgx, agents
$EDITOR config.toml                  # [account] label + username, [agents] claude_config_dirs
kgx auth import - < /path/to/token   # in your own terminal; token from kaggle.com/settings > API
kgx doctor
```

`kgx agents install|status|uninstall` registers the server with each agent through the agent's own
CLI (`claude mcp add -s user`, `codex mcp add`, `agy mcp add`). It backs up each config file first,
links the `kaggle-compute` skill into the skill directories, and never overwrites anything it did
not create. For Codex it also sets `default_tools_approval_mode = "approve"` on this server only,
because Codex denies un-approved MCP calls when `approval_policy = "never"`. kgx enforces its own
policy server-side.

## Use

```sh
kgx quota
kgx run examples/smoke --name smoke                       # CPU: uses no GPU/TPU quota
kgx run ~/code/proj --entry train.py -a t4 --hours 3 --dataset you/your-data --pull -- --epochs 10
kgx jobs; kgx status JOB --wait 600; kgx logs JOB; kgx pull JOB --dest ./outputs
kgx cancel JOB --fetch                                     # stop a session job, keep what it wrote
kgx run job.py -a t4 --hours 2 --mode batch                # queue in Kaggle's batch queue instead
kgx dataset push ./data --name "my training data"
kgx secret set HF_TOKEN - < token.txt; kgx secret list               # human terminal only
kgx kaggle kernels list --mine                             # guarded passthrough to the official CLI
```

Inside a job: outputs go to `$KGX_OUTPUT_DIR` (`/kaggle/working`). Files the entry point creates in
its working directory are copied there at the end. Inputs are under `/kaggle/input/<slug>/`.

## Layout

```
bin/kgx              launcher (private venv, isolated interpreter)
src/kgx/             cli, config, creds (Keychain), kapi (Kaggle REST), jobs, session (interactive
                     sessions + supervisor), guard, ledger, mcpserver (stdio server + official-MCP
                     proxy), agents (registration)
skills/kaggle-compute/SKILL.md    agent skill (linked into Claude Code / Codex / Antigravity)
scripts/privacy_check.py           blocks tokens, keys, e-mails, home paths, private terms
hooks/pre-commit                   privacy check + gitleaks on every commit
tests/               offline suite (fake Kaggle + fake official MCP)
docs/                ARCHITECTURE, POLICY, VERIFICATION
config.toml, state/, runs/, local/, venv/   machine-local, git-ignored
```

## Develop

```sh
uv pip install --python venv/bin/python "pytest>=8"     # install.sh's `uv pip sync` removes it again
venv/bin/python -m pytest -q tests
uvx ruff@0.9.10 check --select E9,F,B,UP --target-version py312 src tests scripts examples
python3 scripts/privacy_check.py --history
```

CI (`.github/workflows/ci.yml`) runs the tests, lint, privacy check and a full-history gitleaks
scan. It needs no secrets and never contacts Kaggle.
