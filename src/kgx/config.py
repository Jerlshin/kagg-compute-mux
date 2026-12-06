"""Local configuration (config.toml, git-ignored). Missing keys fall back to DEFAULTS.

There is exactly one [account] table. kgx has no list of accounts and no switching logic: Kaggle's
Terms of Use do not allow one person to have or operate more than one active account.
"""

from __future__ import annotations

import copy
import re
import tomllib
from functools import lru_cache
from typing import Any

from kgx import paths

DEFAULTS: dict[str, Any] = {
    "account": {
        "label": "",          # Keychain item: service "kagg-compute-mux/kaggle", account <label>
        "username": "",       # must equal the token's owner; checked on every credential load
    },
    "quota": {
        "reserve_gpu_hours": 1.0,   # never start a GPU job that could leave less than this
        "reserve_tpu_hours": 1.0,
        "default_job_hours": 2.0,   # timeout given to accelerator jobs that do not set one
        "max_job_hours": 9.0,       # hard cap on any job's timeout
        # Machine shapes agents may request. The account has pay-to-scale enabled, so shapes Kaggle
        # bills (A100, H100, RTX Pro 6000, ...) are refused unless added here deliberately.
        "allowed_shapes": ["NvidiaTeslaT4", "NvidiaL4", "NvidiaL4X1", "TpuV5E8", "TpuV6E8"],
    },
    "jobs": {
        "max_bundle_mb": 4.0,       # code bundles larger than this must travel as a dataset
        "poll_seconds": 30,
        "slug_prefix": "kgx-",
        # How GPU jobs run when the caller does not choose (mode "auto"):
        #   session  an interactive Kaggle session: up in about a minute; one per account at a time.
        #            When it is taken, the run is refused (exit 75) instead of waiting in the batch queue.
        #   batch    a pushed kernel version: Kaggle's batch queue (GPU waits of 5-7 h were measured).
        # CPU and TPU jobs always use batch unless the caller asks for a session.
        "gpu_mode": "session",
        "session_ready_timeout_s": 600,  # give up (and stop the session) if it is not up by then
        "session_poll_seconds": 30,      # how often the supervisor checks a session job
        # How often the supervisor runs a tiny cell in the session. Kaggle closes sessions whose code is
        # not executed (after 35-40 min in tests; its docs say 20); REST polling does not count.
        "session_heartbeat_seconds": 240,
        # Stop a job when Kaggle provides other hardware than requested (it substitutes silently:
        # L4 -> T4, TPU -> CPU were observed). Batch jobs check at start; sessions before launch.
        "strict_hardware": True,
    },
    "upstream": {
        "url": "https://www.kaggle.com/mcp",
        "timeout_seconds": 60,
        # Official tools exposed to agents (glob patterns). Competition-submission tools and
        # `authorize` are refused by the guard whatever these say.
        "include": [
            "get_accelerator_quota", "get_user_profile",
            "*notebook*", "*dataset*", "*model*", "*competition*",
        ],
        "exclude": [],
        "allow_public": False,      # refuse requests that would make a notebook public
    },
    "secrets": {
        # Secrets exported automatically to jobs that have internet enabled (if stored).
        "auto_attach": ["HF_TOKEN"],
    },
    "agents": {
        "server_name": "kaggle",
        # Claude Code config directories to register the MCP server in. "default" is the plain
        # `claude` (no CLAUDE_CONFIG_DIR).
        "claude_config_dirs": ["default"],
        "codex": True,
        # Codex `default_tools_approval_mode` for this server. With `approval_policy = "never"`
        # Codex denies every MCP call that is not pre-approved; kgx enforces its own policy.
        "codex_tools_approval": "approve",   # approve | prompt | auto | writes
        "antigravity": True,
        "skill_dirs": ["~/.claude/skills", "~/.agents/skills", "~/.gemini/config/skills"],
    },
}

LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,39}$")


class ConfigError(SystemExit):
    def __init__(self, message: str):
        super().__init__(f"kgx: config: {message}")
        self.code = 78  # EX_CONFIG


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    data: dict[str, Any] = {}
    if paths.CONFIG.exists():
        with open(paths.CONFIG, "rb") as fh:
            data = tomllib.load(fh)
    if "accounts" in data:
        raise ConfigError("an [accounts] table is not supported: kgx works with exactly one [account]")
    return _merge(DEFAULTS, data)


def account() -> dict[str, str]:
    acc = load()["account"]
    label, username = str(acc.get("label", "")), str(acc.get("username", ""))
    if not LABEL_RE.match(label):
        raise ConfigError(f"[account] label must match {LABEL_RE.pattern} (set it in {paths.CONFIG})")
    if not USERNAME_RE.match(username) or username == "your-kaggle-username":
        raise ConfigError(f"[account] username is not set (edit {paths.CONFIG})")
    return {"label": label, "username": username}
