"""`kgx mcp`: one stdio MCP server for every local agent (Claude Code, Codex, Antigravity).

It does two things:
1. Proxies a curated subset of the official Kaggle MCP server (https://www.kaggle.com/mcp) using the
   Keychain token, so no agent configuration ever contains a credential. Each upstream call uses a
   fresh connection and strips cookies: the official server sets an anonymous `ka_sessionid` cookie
   and then treats cookie-bearing requests as unauthenticated, ignoring the bearer token.
   Competition-submission tools and `authorize` are never exposed; notebook runs are checked against
   the remaining accelerator quota and get a timeout.
2. Adds the kgx job tools (kgx_*): run local code on Kaggle, poll, read logs, pull outputs.

There is one Kaggle account. Nothing here selects, lists or switches accounts.
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from typing import Any
from collections.abc import AsyncIterator, Callable

import anyio
from mcp.server.lowlevel import Server
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool, ToolAnnotations

from kgx import __version__, config, creds, guard, jobs, kapi, ledger, vault

INSTRUCTIONS = """\
Kaggle compute for this machine, on ONE Kaggle account (Kaggle's Terms allow one account per person).
- Run code: kgx_run (local .py/.ipynb or a directory with an entry script) -> kgx_job (status,
  optionally wait) -> kgx_logs -> kgx_pull (download outputs). kgx_status shows quota and jobs.
- GPU jobs run in an interactive Kaggle session by default: 2x T4 in about a minute, ONE at a time
  per account. If it is taken, kgx_run fails with "in use": wait, kgx_cancel a job, or pass
  mode "batch" to queue (Kaggle's batch GPU queue has held jobs for hours). Stop a session job
  early with kgx_cancel.
- Kaggle silently substitutes hardware the account is not eligible for (L4 -> T4, TPU -> CPU on
  this account); kgx stops such jobs before they start instead of running on the wrong machine.
- Accelerator jobs always have a timeout and are refused when weekly quota cannot cover it. If that
  happens, tell the user. Never try another Kaggle account, token or the plain `kaggle` CLI.
- Competition submissions are disabled for agents; the user submits in the Kaggle web UI.
- Notebooks and datasets created here are private.
"""

ACCEL_ENUM = sorted(jobs.ACCELERATORS)
STR_LIST = {"type": "array", "items": {"type": "string"}}


READ_ONLY = {"kgx_status", "kgx_job", "kgx_logs", "kgx_jobs"}
MODE_ENUM = list(jobs.MODES)


def _tool(name: str, description: str, props: dict[str, Any], required: list[str] | None = None) -> Tool:
    ro = name in READ_ONLY
    return Tool(name=name, description=description,
                input_schema={"type": "object", "properties": props, "required": required or [],
                              "additionalProperties": False},
                annotations=ToolAnnotations(read_only_hint=ro, destructive_hint=False,
                                            idempotent_hint=ro, open_world_hint=True))


LOCAL_TOOLS = [
    _tool("kgx_status", "Kaggle account in use, weekly GPU/TPU quota (hours used/remaining, refresh "
          "time) and recent kgx jobs. Read-only.", {}),
    _tool("kgx_run", "Run local code on Kaggle as a private kernel version. `source` is an absolute "
          "path to a .py script, an .ipynb notebook, or a directory (bundled; needs an entry script; "
          "requirements.txt is pip-installed). Outputs written to $KGX_OUTPUT_DIR (/kaggle/working) "
          "or the working directory are retrievable with kgx_pull. Accelerator jobs are refused if "
          "quota is insufficient; they always get a timeout (`hours`).", {
              "source": {"type": "string", "description": "Absolute path to a .py/.ipynb file or a directory."},
              "name": {"type": "string", "description": "Job name; the kernel is kgx-<name>. Defaults to the source name."},
              "entry": {"type": "string", "description": "Entry script inside a directory source (default main.py/train.py/run.py)."},
              "args": {**STR_LIST, "description": "Command-line arguments for the entry script (directory jobs)."},
              "accelerator": {"type": "string", "description": f"One of {ACCEL_ENUM} or a Kaggle machine shape. Default cpu."},
              "hours": {"type": "number", "description": "Timeout in hours (accelerator jobs default to [quota] default_job_hours)."},
              "internet": {"type": "boolean", "description": "Enable internet (default: on only when requirements.txt exists)."},
              "datasets": {**STR_LIST, "description": "Dataset sources owner/slug."},
              "models": {**STR_LIST, "description": "Model sources owner/model/framework/variation/version."},
              "kernels": {**STR_LIST, "description": "Kernel (notebook) sources owner/slug."},
              "competitions": {**STR_LIST, "description": "Competition data sources (read-only data; never a submission)."},
              "secrets": {**STR_LIST, "description": "kgx secret names to export as environment variables "
                          "(see kgx_status). Default: HF_TOKEN when internet is on. [] for none."},
              "mode": {"type": "string", "enum": MODE_ENUM, "description": "auto (default): GPU scripts run "
                       "in an interactive session (up in ~1 min, one at a time), others in batch. session: "
                       "force a session. batch: Kaggle's batch queue (GPU waits can be hours)."},
          }, ["source"]),
    _tool("kgx_job", "Status of a kgx job (QUEUED, RUNNING, COMPLETE, ERROR, ...). Optionally waits up "
          "to `wait_seconds` (max 50) for it to finish.", {
              "job": {"type": "string", "description": "Job id (or unique prefix) from kgx_run / kgx_jobs."},
              "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 50},
          }, ["job"]),
    _tool("kgx_cancel", "Stop a running session job and release its Kaggle session (quota stops). "
          "`fetch` downloads its outputs first. Kaggle's API cannot stop batch runs.", {
              "job": {"type": "string"}, "fetch": {"type": "boolean"},
          }, ["job"]),
    _tool("kgx_logs", "Tail of a kgx job's execution log.", {
        "job": {"type": "string"}, "tail_lines": {"type": "integer", "minimum": 1, "maximum": 2000},
    }, ["job"]),
    _tool("kgx_pull", "Download a finished job's outputs. Default destination: the kgx runs folder; "
          "`dest` must be an absolute path if given.", {
              "job": {"type": "string"}, "dest": {"type": "string"},
          }, ["job"]),
    _tool("kgx_jobs", "List recent kgx jobs from the local ledger.", {
        "limit": {"type": "integer", "minimum": 1, "maximum": 200}, "active_only": {"type": "boolean"},
    }),
    _tool("kgx_dataset_push", "Upload a local directory as a PRIVATE Kaggle dataset (creates it, or adds "
          "a new version if it exists). Use it for data and weights too large for a code bundle.", {
              "folder": {"type": "string", "description": "Absolute path to the directory."},
              "name": {"type": "string", "description": "Dataset title, 6-50 characters (slug derived from it)."},
              "notes": {"type": "string"},
          }, ["folder", "name"]),
]
LOCAL_NAMES = {t.name for t in LOCAL_TOOLS}


def _abs(p: str | None, what: str) -> str | None:
    if p is None:
        return None
    if not p.startswith("/"):
        raise jobs.JobError(f"{what} must be an absolute path (the server's working directory is not yours)",
                            code=64)
    return p


def _status_overview() -> dict[str, Any]:
    be = kapi.backend()
    return {"account": {"username": be.username(), "switching": "never (one account by policy)"},
            "quota": be.quota().as_dict(), "jobs": ledger.list_jobs(limit=10),
            "interactive_gpu_session": [j["id"] for j in jobs.active_session_jobs("gpu")] or "free",
            "secrets_available": vault.names(),
            "secrets_auto_attach_when_internet": config.load()["secrets"]["auto_attach"]}


def call_local(name: str, a: dict[str, Any]) -> Any:
    if name == "kgx_status":
        return _status_overview()
    if name == "kgx_run":
        spec = jobs.RunSpec(source=_abs(a["source"], "source"), name=a.get("name"), entry=a.get("entry"),
                            args=list(a.get("args") or []), accelerator=a.get("accelerator"),
                            hours=a.get("hours"), internet=a.get("internet"),
                            datasets=list(a.get("datasets") or []), models=list(a.get("models") or []),
                            kernels=list(a.get("kernels") or []),
                            competitions=list(a.get("competitions") or []),
                            secrets=None if a.get("secrets") is None else list(a["secrets"]),
                            mode=a.get("mode"))
        return jobs.run(spec)
    if name == "kgx_cancel":
        return jobs.cancel(a["job"], fetch=bool(a.get("fetch")))
    if name == "kgx_job":
        w = min(int(a.get("wait_seconds") or 0), 50)
        return jobs.wait(a["job"], w, poll=10) if w else jobs.status(a["job"])
    if name == "kgx_logs":
        return {"job": a["job"], "log_tail": jobs.logs(a["job"], int(a.get("tail_lines") or 200))}
    if name == "kgx_pull":
        return jobs.pull(a["job"], _abs(a.get("dest"), "dest"))
    if name == "kgx_jobs":
        return ledger.list_jobs(limit=int(a.get("limit") or 20), active_only=bool(a.get("active_only")))
    if name == "kgx_dataset_push":
        return jobs.push_dataset(_abs(a["folder"], "folder"), a["name"], a.get("notes") or "updated by kgx")
    raise KeyError(name)


# ------------------------------------------------------------------ upstream ----

class Upstream:
    """The official Kaggle MCP server, reached with the Keychain token and no cookies."""

    def __init__(self, url: str, token_fn: Callable[[], str], timeout: float = 60.0):
        self.url, self.token_fn, self.timeout = url, token_fn, timeout
        self._tools: list[Tool] | None = None
        self._tools_at = 0.0

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

        token = await anyio.to_thread.run_sync(self.token_fn)

        async def no_cookies(request: Any) -> None:
            request.headers.pop("cookie", None)

        client = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"},
                                        timeout=httpx2.Timeout(self.timeout, read=self.timeout * 5))
        client.event_hooks = {"request": [no_cookies], "response": []}
        async with client:
            async with streamable_http_client(self.url, http_client=client) as streams:
                async with ClientSession(streams[0], streams[1]) as s:
                    await s.initialize()
                    yield s

    async def list_tools(self) -> list[Tool]:
        if self._tools is None or time.monotonic() - self._tools_at > 600:
            async with self.session() as s:
                self._tools = list((await s.list_tools()).tools)
            self._tools_at = time.monotonic()
        return self._tools

    async def call_tool(self, name: str, args: dict[str, Any]) -> CallToolResult:
        async with self.session() as s:
            return await s.call_tool(name, args)


def _text(obj: Any, is_error: bool = False) -> CallToolResult:
    text = obj if isinstance(obj, str) else json.dumps(obj, indent=2, default=str)
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


def build_server(upstream: Upstream | None = None) -> Server:
    cfg = config.load()
    up_cfg, q_cfg = cfg["upstream"], cfg["quota"]
    if upstream is None:
        upstream = Upstream(up_cfg["url"], creds.token, float(up_cfg["timeout_seconds"]))

    async def exposed_upstream() -> list[Tool]:
        try:
            tools = await upstream.list_tools()
        except Exception as e:  # official server down: keep the local tools usable
            print(f"kgx mcp: official Kaggle MCP unavailable: {e!r}", file=sys.stderr)
            return []
        return [t for t in tools if t.name not in LOCAL_NAMES
                and guard.tool_exposed(t.name, up_cfg["include"], up_cfg["exclude"])]

    async def on_list_tools(ctx: Any, params: Any) -> ListToolsResult:
        return ListToolsResult(tools=[*LOCAL_TOOLS, *await exposed_upstream()])

    async def on_call_tool(ctx: Any, params: Any) -> CallToolResult:
        name, args = params.name, dict(params.arguments or {})
        client = getattr(getattr(getattr(getattr(ctx, "session", None), "client_params", None),
                                 "client_info", None), "name", None)
        ledger.REQUESTER.set(f"mcp:{client}" if client else "mcp")

        def local() -> Any:
            ledger.REQUESTER.set(f"mcp:{client}" if client else "mcp")  # worker threads start clean
            return call_local(name, args)

        try:
            if name in LOCAL_NAMES:
                result = await anyio.to_thread.run_sync(local)
                ledger.audit("tool", tool=name, ok=True)
                return _text(result)
            if guard.tool_denied(name):
                ledger.audit("tool.refused", tool=name, reason="denied by policy")
                return _text(f"kgx policy: '{name}' is disabled for agents (competition submissions and "
                             "account authorisation are done by the user in the Kaggle web UI).", True)
            if not guard.tool_exposed(name, up_cfg["include"], up_cfg["exclude"]):
                return _text(f"kgx: '{name}' is not exposed by this server ([upstream] include/exclude).", True)
            guard.check_secrets_access(name, args)
            if name in ("save_notebook", "create_notebook_session"):
                args = guard.check_notebook_request(
                    name, args, allow_public=bool(up_cfg["allow_public"]),
                    default_timeout_s=int(float(q_cfg["default_job_hours"]) * 3600),
                    max_timeout_s=int(float(q_cfg["max_job_hours"]) * 3600),
                    allowed_shapes=list(q_cfg["allowed_shapes"]))
                kind = guard.requested_accelerator(args.get("request") or {})
                if kind:
                    quota = await anyio.to_thread.run_sync(lambda: kapi.backend().quota())
                    t = (args["request"].get("sessionTimeoutSeconds")
                         or int(float(q_cfg["default_job_hours"]) * 3600))
                    jobs.check_quota(kind, int(t) / 3600, quota)
            result = await upstream.call_tool(name, args)
            ledger.audit("tool.upstream", tool=name, ok=not result.is_error)
            return result
        except guard.Refused as e:
            ledger.audit("tool.refused", tool=name, reason=str(e))
            return _text(f"kgx policy: {e}", True)
        except (Exception, SystemExit) as e:  # JobError/QuotaInsufficient/CredentialError are SystemExit
            ledger.audit("tool.error", tool=name, error=str(e)[:300])
            return _text(str(e) or repr(e), True)

    return Server("kaggle", version=__version__, instructions=INSTRUCTIONS,
                  on_list_tools=on_list_tools, on_call_tool=on_call_tool)


async def serve() -> None:
    from mcp.server.stdio import stdio_server

    server = build_server()
    async with stdio_server() as (read, write):
        sys.stdout = sys.stderr  # stray prints must never reach the JSON-RPC stream
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    anyio.run(serve)
    return 0
