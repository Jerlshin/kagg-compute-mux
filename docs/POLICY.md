# Policy and design decisions

## One Kaggle account, no switching

Kaggle Terms of Use (kaggle.com/terms, read 2026-12-06):

> You also may not have, control, or operate under more than one active Kaggle account or Kaggle
> User ID. If we determine that you have, control, or are operating under more than one Kaggle
> account or Kaggle User ID, we may take action without notice, including banning your user
> account, revoking access to your Kaggle User ID, and disqualifying you from any ongoing
> Competition(s).

The original brief asked for a pool of several accounts with automatic failover when quota ran
out. That is the behaviour the clause prohibits, and it is also the easiest pattern to detect. kgx
was therefore built for exactly one account:

- `config.toml` has a single `[account]` table; an `[accounts]` table is rejected.
- The token is verified on every load: it must be active and owned by `[account] username`.
- When quota is insufficient, jobs fail with exit code 75 and a message that kgx never switches
  accounts. The agent skill tells agents to stop and report, and never to use other tokens, other
  `~/.kaggle` files, the plain `kaggle` CLI or per-account shell functions.
- Changing the account is a deliberate human act: edit `config.toml`, then `kgx auth import`.

This mirrors the rule already used by the local `rcx` Colab layer: no automatic account switching
on quota or availability errors.

## Competition safety

Agents can read competitions, download competition data and leaderboards, and use competition data
as kernel inputs. They cannot submit:

- Official MCP tools `submit_to_competition`, `create_code_competition_submission` and
  `start_competition_submission_upload` are never listed or forwarded. Neither is any future tool
  whose name looks like a submission write (`submit`, `create|start|upload|update|delete_*submission`)
  or a delete (`delete_*`).
- `kgx kaggle competitions submit|launch|create` (and the `c` alias) are refused.

Submissions are made by the user in the Kaggle web UI.

## Quota and money

- Accelerator jobs always carry a timeout (`--hours`, default `[quota] default_job_hours`, capped
  by `max_job_hours`), passed to Kaggle as the session timeout.
- Before every accelerator job (kgx_run, and GPU/TPU `save_notebook`/`create_notebook_session`
  through the proxy), the live quota is read. The job is refused when
  `remaining - timeout < reserve`.
- The quota API reports `is_pay_to_scale_enabled`. If it is on, Kaggle may bill usage beyond the
  free quota, so refusing up front matters.
- Batch runs cannot be cancelled through the public API (no session id is returned for them), so
  their timeout is the hard bound; the user stops them early in the Kaggle web UI. Session jobs
  (the default for GPU) are stopped by kgx: at the end of the job, at its timeout, or by
  `kgx cancel`. A session is quota-billed while open, so the supervisor closes it as soon as the
  outputs are downloaded.
- Hardware: Kaggle substitutes hardware without an error when an account is not eligible (TPU →
  CPU on this account). With `[jobs] strict_hardware = true` (default) kgx stops such a job before
  its code runs and refuses the shape for 24 h (state/hardware.json), so results are never recorded
  under hardware they did not run on.

## Visibility

Kernels and datasets created by kgx are private. Proxied `save_notebook` calls that request public
visibility are refused unless `[upstream] allow_public = true`.

## Credentials

- The token lives only in the login Keychain (service `kagg-compute-mux/kaggle`). It is imported
  from a file or stdin (never argv), only from a human terminal, and only after introspection
  confirms the owner.
- No agent configuration contains a token: every agent runs `kgx mcp`, which reads the Keychain.
- kgx points the Kaggle library at its own config directory (`state/kaggle-config`), so it never
  reads or writes `~/.kaggle`. It strips inherited `KAGGLE_*` variables from the passthrough CLI.
- `kaggle auth …` and `kaggle config set|unset` are refused through kgx, so the token cannot be
  printed through it.
- Uploaded code is scanned: secret-looking file names are skipped, and credential-looking content
  blocks the upload.

## Agent approval

Codex denies MCP calls that need approval when `approval_policy = "never"` (this machine's
setting). `kgx agents install` sets `default_tools_approval_mode = "approve"` for the `kaggle` server
only (configurable: `[agents] codex_tools_approval`). This is acceptable because the server itself
enforces the rules above. Every tool call is appended to `state/audit.jsonl` with the calling
client's name.

## Job secrets (e.g. HF_TOKEN)

Kaggle's public API cannot set notebook Secrets, so kgx delivers them through one private dataset,
`<username>/kgx-secrets`, holding `secrets.json`:

- Values live in the Keychain (service `kagg-compute-mux/secret`). Only names and a hash of the
  synced set are kept on disk. `kgx secret set|rm` is refused from agents.
- Every sync replaces the dataset and deletes old versions (so a rotated token does not linger).
- A job attaches the dataset only when secrets are requested: by default `[secrets] auto_attach`
  (HF_TOKEN) for jobs with internet on. The bootstrap, or a first notebook cell, exports just those
  names. The secrets file lives under `/kaggle/input` and is never copied to outputs.
- Agents cannot reach the dataset any other way. Proxied official tools and `kgx kaggle` commands
  that reference `kgx-secrets` are refused, and it cannot be attached as a plain dataset or
  overwritten with `kgx dataset push`.
- Residual risk: job code can still print the value. Treat any token given to jobs as exposed to
  that code, and prefer a read-only or fine-grained token when Hub writes are not needed.

## Autonomous agents

kgx asks no one for permission: every rule here is enforced in code, so agents run unattended within
them. Changed for that on 2026-12-06:

- **Free shapes only.** Pay-to-scale is enabled on the account and the quota API does not say which
  shapes are billed, so `kgx run` and proxied notebook requests refuse any machine shape outside
  `[quota] allowed_shapes` (T4, L4, L4X1, TPU v5e-8, v6e-8), exit 77. Only a human edit of
  `config.toml` widens the list.
- **Self-cleanup.** Agents may delete kernels and datasets whose slug starts with `kgx-` (made by kgx),
  through `kgx kaggle kernels|datasets delete`. Other deletes, `kgx-secrets`, models, secrets and
  credentials remain human-only, and proxied `delete_*` tools stay hidden.
