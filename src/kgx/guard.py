"""Policy checks shared by the MCP proxy and the CLI passthrough.

Hard rules (not configurable):
- No competition submissions from agents: tools/commands that create, start or upload a submission
  are refused. Reading competitions, data, leaderboards and your own submissions is fine.
- No OAuth `authorize` tool: the proxy authenticates with the Keychain token.
- No account administration (kaggle auth/config writes) through kgx.
Configurable: which official tools are exposed, and whether notebooks may be made public.
"""

from __future__ import annotations

import fnmatch
import os
import re
from typing import Any

# Official MCP tools that are never exposed, whatever [upstream] include says.
DENY_TOOLS = {
    "submit_to_competition",
    "create_code_competition_submission",
    "start_competition_submission_upload",
    "authorize",
}
# Future-proofing: any new tool whose name looks like a submission write or a delete is refused too.
DENY_TOOL_RE = re.compile(r"(^|_)submit(_|$)|^(create|start|upload|update|delete)_.*submission|^delete_")

AGENT_ENV_MARKERS = (
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "AI_AGENT", "CODEX_THREAD_ID", "CODEX_TOOL_CALL_ID",
    "CODEX_SANDBOX", "CODEX_NON_INTERACTIVE", "ANTIGRAVITY_CONVERSATION_ID", "ANTIGRAVITY_LS_ADDRESS",
    "JETSKI_TRAJECTORY", "GEMINI_CLI", "CURSOR_AGENT", "OPENCODE",
)


class Refused(Exception):
    """A request the policy refuses. The message is shown to the agent verbatim."""


def agent_context() -> str | None:
    for k in AGENT_ENV_MARKERS:
        if os.environ.get(k):
            return k
    return None


def tool_denied(name: str) -> bool:
    return name in DENY_TOOLS or bool(DENY_TOOL_RE.search(name))


def tool_exposed(name: str, include: list[str], exclude: list[str]) -> bool:
    if tool_denied(name):
        return False
    if any(fnmatch.fnmatchcase(name, p) for p in exclude):
        return False
    return any(fnmatch.fnmatchcase(name, p) for p in include)


# ------------------------------------------------------------------ notebook arguments ----

_GPU_KEYS = ("enableGpu", "enableGpuNullable")
_TPU_KEYS = ("enableTpu", "enableTpuNullable")
_SHAPE_KEYS = ("machineShape", "machineShapeNullable")


def requested_accelerator(req: dict[str, Any]) -> str | None:
    """'gpu', 'tpu' or None for an official save_notebook / create_notebook_session request."""
    shape = next((str(req[k]) for k in _SHAPE_KEYS if req.get(k)), "")
    if shape.lower().startswith("tpu") or any(req.get(k) is True for k in _TPU_KEYS):
        return "tpu"
    if shape.lower() not in ("", "none", "cpu") or any(req.get(k) is True for k in _GPU_KEYS):
        return "gpu"
    return None


def check_shape(shape: str | None, allowed: list[str]) -> None:
    """Refuse machine shapes outside the allowlist (billed or unverified accelerators)."""
    if not shape or shape.lower() in ("none", "cpu"):
        return
    if shape.lower() not in {a.lower() for a in allowed}:
        raise Refused(f"machine shape {shape} is not in [quota] allowed_shapes ({', '.join(allowed)}). "
                      "Pay-to-scale is enabled on this account, so other shapes may be billed; only the "
                      "user can allow them, by editing config.toml")


def check_notebook_request(tool: str, args: dict[str, Any], *, allow_public: bool,
                           default_timeout_s: int, max_timeout_s: int,
                           allowed_shapes: list[str] | None = None) -> dict[str, Any]:
    """Validate (and minimally amend) an official notebook-run request. Returns the new arguments."""
    args = dict(args)
    req = dict(args.get("request") or {})
    if allowed_shapes is not None:
        check_shape(next((str(req[k]) for k in _SHAPE_KEYS if req.get(k)), None), allowed_shapes)
    if not allow_public and tool == "save_notebook":
        if req.get("isPrivate") is False or req.get("isPrivateNullable") is False:
            raise Refused("making a notebook public is disabled by kgx policy ([upstream] allow_public = false)")
    if tool == "save_notebook" and requested_accelerator(req):
        t = req.get("sessionTimeoutSeconds") or req.get("sessionTimeoutSecondsNullable")
        if not t:
            req["sessionTimeoutSeconds"] = default_timeout_s
            req["hasSessionTimeoutSeconds"] = True
            req["sessionTimeoutSecondsNullable"] = default_timeout_s
        elif int(t) > max_timeout_s:
            raise Refused(f"sessionTimeoutSeconds {int(t)} exceeds the kgx cap of {max_timeout_s}s "
                          "([quota] max_job_hours)")
    args["request"] = req
    return args


# ------------------------------------------------------------------ kaggle CLI passthrough ----

_CLI_ALIASES = {"c": "competitions", "d": "datasets", "k": "kernels", "m": "models", "b": "benchmarks", "f": "forums"}


def check_cli_argv(argv: list[str]) -> None:
    """Refuse kaggle CLI invocations that kgx does not allow. argv excludes the program name."""
    words = [a for a in argv if not a.startswith("-")]
    if not words:
        return
    group = _CLI_ALIASES.get(words[0], words[0])
    sub = words[1] if len(words) > 1 else ""
    if group == "competitions" and sub in ("submit", "launch", "create"):
        raise Refused(f"`kaggle competitions {sub}` is disabled in kgx: competition submissions and "
                      "launches are made by you, in the Kaggle web UI")
    if group in ("auth", "config") and sub not in ("view", ""):
        raise Refused(f"`kaggle {group} {sub}` is disabled in kgx: credentials are managed with `kgx auth`")
    if group == "config" and sub == "":
        raise Refused("`kaggle config` needs a subcommand; only `view` is allowed through kgx")
    if any(SECRETS_SLUG in a.lower() for a in argv):
        raise Refused("the kgx secrets dataset cannot be accessed through kgx kaggle")
    if sub == "delete" and agent_context():
        target = words[2] if len(words) > 2 else ""
        slug = target.split("/", 1)[1] if "/" in target else ""
        if group not in ("kernels", "datasets") or not slug.startswith(KGX_PREFIX):
            raise Refused(f"agents may delete only kernels and datasets kgx created ('<user>/{KGX_PREFIX}*'); "
                          f"`kaggle {group} delete {target}` must be run by you in a terminal")


# ------------------------------------------------------------------ secrets dataset ----

SECRETS_SLUG = "kgx-secrets"
KGX_PREFIX = "kgx-"


def references_secrets(obj: Any) -> bool:
    """True if any string inside obj names the kgx secrets dataset."""
    if isinstance(obj, str):
        return SECRETS_SLUG in obj.lower()
    if isinstance(obj, dict):
        return any(references_secrets(k) or references_secrets(v) for k, v in obj.items())
    if isinstance(obj, list | tuple):
        return any(references_secrets(v) for v in obj)
    return False


def check_secrets_access(tool: str, args: dict[str, Any]) -> None:
    if references_secrets(args):
        raise Refused(f"'{tool}' may not touch the kgx secrets dataset; secrets reach jobs only as "
                      "environment variables (kgx_run)")
