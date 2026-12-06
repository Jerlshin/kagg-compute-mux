"""kgx command line."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

from kgx import __version__, agents, config, creds, guard, jobs, kapi, ledger, paths, vault


def _print(obj: Any, as_json: bool = True) -> None:
    print(json.dumps(obj, indent=2, default=str) if as_json else obj)


# ------------------------------------------------------------------ auth ----

def cmd_auth(a: argparse.Namespace) -> int:
    acc = config.account()
    if a.action == "import":
        if guard.agent_context():
            raise creds.CredentialError("importing a token is for you, in your own terminal (not an agent)")
        tok = creds.read_token_source(a.source)
        if not creds.TOKEN_RE.match(tok):
            raise creds.CredentialError("that does not look like a Kaggle API token (expected KGAT_...)")
        info = creds.introspect(tok)
        if not info["active"]:
            raise creds.CredentialError("Kaggle reports this token as inactive")
        if info["username"].lower() != acc["username"].lower():
            raise creds.CredentialError("this token belongs to a different Kaggle user than [account] username")
        creds.store(acc["label"], tok)
        ledger.audit("auth.import", label=acc["label"])
        print(f"kgx: token for '{acc['label']}' stored in the Keychain "
              f"(service {creds.SERVICE}). You may now delete the source file.")
        return 0
    info = creds.introspect(creds.raw_token())
    _print({"label": acc["label"], "keychain_service": creds.SERVICE, "active": info["active"],
            "owner_matches_config": info["username"].lower() == acc["username"].lower(),
            "scope": info["scope"]})
    return 0


# ------------------------------------------------------------------ jobs ----

def cmd_quota(a: argparse.Namespace) -> int:
    _print({"account": kapi.backend().username(), **kapi.backend().quota().as_dict()})
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    spec = jobs.RunSpec(source=a.source, name=a.name, entry=a.entry, args=a.args, accelerator=a.accelerator,
                        hours=a.hours, internet=a.internet, datasets=a.dataset, models=a.model,
                        kernels=a.kernel, competitions=a.competition_data,
                        secrets=[] if a.no_secrets else (a.secret or None), mode=a.mode)
    res = jobs.run(spec)
    _print(res)
    if a.wait or a.pull:
        print(f"kgx: waiting for {res['job']} ...", file=sys.stderr)
        st = jobs.wait(res["job"], max_seconds=a.max_wait * 60)
        _print(st)
        if a.pull and st["status"] in kapi.TERMINAL:
            _print(jobs.pull(res["job"]))
        return 0 if st["status"] == "COMPLETE" else 1
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    st = jobs.wait(a.job, a.wait) if a.wait else jobs.status(a.job)
    _print(st)
    return 0


def cmd_cancel(a: argparse.Namespace) -> int:
    _print(jobs.cancel(a.job, fetch=a.fetch))
    return 0


def cmd_supervise(a: argparse.Namespace) -> int:
    from kgx import session

    return session.supervise(a.job)


def cmd_logs(a: argparse.Namespace) -> int:
    print(jobs.logs(a.job, a.tail))
    return 0


def cmd_pull(a: argparse.Namespace) -> int:
    _print(jobs.pull(a.job, a.dest))
    return 0


def cmd_jobs(a: argparse.Namespace) -> int:
    rows = ledger.list_jobs(limit=a.limit, active_only=a.active)
    if a.json:
        _print(rows)
        return 0
    for r in rows:
        print(f"{r['id']:<40} {r.get('status') or '-':<20} {r.get('accelerator') or '-':<15} "
              f"v{r.get('version') or '-':<4} {r.get('created')}")
    return 0


def cmd_secret(a: argparse.Namespace) -> int:
    if a.action == "list":
        _print({"names": vault.names(), "auto_attach_when_internet": config.load()["secrets"]["auto_attach"]})
    elif a.action == "set":
        if not a.name:
            raise vault.SecretError("usage: kgx secret set NAME [FILE|-]", code=64)
        _print(vault.set_secret(a.name, creds.read_token_source(a.source)))
        _print(vault.sync())
    elif a.action == "rm":
        vault.remove_secret(a.name)
        _print(vault.sync(force=True) if vault.names() else {"names": []})
    elif a.action == "sync":
        _print(vault.sync(force=a.force))
    return 0


def cmd_dataset(a: argparse.Namespace) -> int:
    _print(jobs.push_dataset(a.folder, a.name, a.notes))
    return 0


# ------------------------------------------------------------------ passthrough ----

def kaggle_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    paths.ensure_private_dirs()
    env.update(KAGGLE_API_TOKEN=creds.token(), KAGGLE_CONFIG_DIR=str(paths.KAGGLE_CONFIG_DIR),
               HOME=str(paths.REAL_HOME))
    return env


def cmd_kaggle(a: argparse.Namespace) -> int:
    argv = [x for x in a.argv if x != "--"]
    try:
        guard.check_cli_argv(argv)
    except guard.Refused as e:
        print(f"kgx policy: {e}", file=sys.stderr)
        ledger.audit("cli.refused", argv=argv[:3])
        return 77
    ledger.audit("cli", argv=argv[:3])
    exe = paths.ROOT / "venv" / "bin" / "kaggle"
    return subprocess.call([str(exe), *argv], env=kaggle_env())


# ------------------------------------------------------------------ doctor ----

def cmd_doctor(a: argparse.Namespace) -> int:
    problems = 0
    ambient = bool(os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"))  # before kgx sets it

    def check(label: str, fn) -> Any:
        nonlocal problems
        try:
            val = fn()
            print(f"ok    {label}" + (f": {val}" if val not in (None, True) else ""))
            return val
        except (Exception, SystemExit) as e:
            problems += 1
            print(f"FAIL  {label}: {e}")
            return None

    check("config", lambda: f"{paths.CONFIG} (account label '{config.account()['label']}')")
    check("token in Keychain, active, owned by [account] username",
          lambda: creds.token() and "verified")
    check("weekly quota", lambda: json.dumps(kapi.backend().quota().as_dict()))

    def upstream() -> str:
        import anyio

        from kgx import mcpserver
        up = mcpserver.Upstream(config.load()["upstream"]["url"], creds.token)

        async def probe() -> str:
            tools = await up.list_tools()
            r = await up.call_tool("get_accelerator_quota", {"request": {}})
            if r.is_error:
                raise RuntimeError("authenticated call failed: " + " ".join(getattr(c, "text", "") for c in r.content)[:200])
            u = config.load()["upstream"]
            shown = [t for t in tools if guard.tool_exposed(t.name, u["include"], u["exclude"])]
            blocked = sorted(t.name for t in tools if guard.tool_denied(t.name))
            return f"{len(tools)} official tools, {len(shown)} exposed, blocked: {', '.join(blocked)}"
        return anyio.run(probe)

    check("official Kaggle MCP (authenticated)", upstream)
    check("secrets", lambda: ", ".join(vault.names()) or "none stored")

    def sessions() -> str:
        import websocket  # noqa: F401  (interactive sessions run cells over a websocket)

        from kgx import session
        active = jobs.active_session_jobs()
        dead = [j["id"] for j in active if not session.supervisor_running(j["id"])]
        for j in active:
            session.ensure_supervisor(j)
        known = {s: session.known_substitution(s) for s in jobs.ACCELERATORS.values() if s}
        subs = ", ".join(f"{s} -> {o['provided']}" for s, o in known.items() if o)
        return (f"GPU mode {config.load()['jobs']['gpu_mode']}; {len(active)} session job(s) active"
                + (f", supervisor restarted for {', '.join(dead)}" if dead else "")
                + (f"; Kaggle substitutes {subs}" if subs else ""))

    check("interactive sessions", sessions)
    for line in agents.status():
        ok = line.startswith("ok")
        problems += 0 if ok else 1
        print(("ok    " if ok else "WARN  ") + line[8:].strip())
    stray = [p for p in (paths.REAL_HOME / ".kaggle" / "kaggle.json", paths.REAL_HOME / ".kaggle" / "access_token")
             if p.exists()]
    if stray:
        print("WARN  default Kaggle credential files exist (the plain kaggle CLI would use them): "
              + ", ".join(str(p) for p in stray))
    if ambient:
        print("WARN  KAGGLE_API_TOKEN/KAGGLE_KEY is set in this shell's environment")
    print(f"\n{problems} problem(s)")
    return 1 if problems else 0


# ------------------------------------------------------------------ parser ----

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kgx", description="Guarded single-account Kaggle compute for local agents.")
    p.add_argument("--version", action="version", version=f"kgx {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("auth", help="manage the Keychain token")
    s.add_argument("action", choices=["import", "status"])
    s.add_argument("source", nargs="?", default="-", help="token file, or - for stdin (import only)")
    s.set_defaults(fn=cmd_auth)

    s = sub.add_parser("quota", help="weekly GPU/TPU quota")
    s.set_defaults(fn=cmd_quota)

    s = sub.add_parser("run", help="run a .py/.ipynb/directory on Kaggle")
    s.add_argument("source")
    s.add_argument("--name")
    s.add_argument("--entry", help="entry script for directory sources")
    s.add_argument("--accelerator", "-a", help=f"{', '.join(sorted(jobs.ACCELERATORS))} or a machine shape")
    s.add_argument("--hours", type=float, help="timeout in hours (required budget for accelerator jobs)")
    s.add_argument("--internet", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("--dataset", action="append", default=[], metavar="OWNER/SLUG")
    s.add_argument("--model", action="append", default=[], metavar="OWNER/MODEL/FW/VAR/VER")
    s.add_argument("--kernel", action="append", default=[], metavar="OWNER/SLUG")
    s.add_argument("--competition-data", action="append", default=[], metavar="COMPETITION")
    s.add_argument("--secret", action="append", metavar="NAME",
                   help="export a kgx secret as an env var (default: [secrets] auto_attach when internet is on)")
    s.add_argument("--no-secrets", action="store_true", help="attach no secrets")
    s.add_argument("--mode", choices=list(jobs.MODES), default=None,
                   help="session: interactive Kaggle session (GPU up in about a minute, one at a time); "
                        "batch: Kaggle's batch queue (GPU waits can be hours); auto (default): session for "
                        "GPU scripts, batch otherwise")
    s.add_argument("--wait", action="store_true", help="poll until the run finishes")
    s.add_argument("--pull", action="store_true", help="wait, then download outputs")
    s.add_argument("--max-wait", type=float, default=720, help="minutes to wait at most (default 720)")
    s.set_defaults(fn=cmd_run, args=[])  # script arguments follow a literal `--` (split off in main)

    s = sub.add_parser("status", help="job status")
    s.add_argument("job")
    s.add_argument("--wait", type=float, default=0, help="seconds to wait for completion")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("cancel", help="stop a session job (Kaggle's API cannot stop batch runs)")
    s.add_argument("job")
    s.add_argument("--fetch", action="store_true", help="download its outputs first")
    s.set_defaults(fn=cmd_cancel)

    s = sub.add_parser("_supervise", help=argparse.SUPPRESS)  # started by kgx for each session job
    s.add_argument("job")
    s.set_defaults(fn=cmd_supervise)

    s = sub.add_parser("logs", help="job log tail")
    s.add_argument("job")
    s.add_argument("--tail", type=int, default=200)
    s.set_defaults(fn=cmd_logs)

    s = sub.add_parser("pull", help="download a finished job's outputs")
    s.add_argument("job")
    s.add_argument("--dest")
    s.set_defaults(fn=cmd_pull)

    s = sub.add_parser("jobs", help="list jobs")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--active", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_jobs)

    s = sub.add_parser("dataset", help="upload a directory as a private dataset")
    s.add_argument("action", choices=["push"])
    s.add_argument("folder")
    s.add_argument("--name", required=True)
    s.add_argument("--notes", default="updated by kgx")
    s.set_defaults(fn=cmd_dataset)

    s = sub.add_parser("secret", help="named secrets (e.g. HF_TOKEN) exported to jobs")
    s.add_argument("action", choices=["list", "set", "rm", "sync"])
    s.add_argument("name", nargs="?")
    s.add_argument("source", nargs="?", default="-", help="value file, or - for stdin (set only)")
    s.add_argument("--force", action="store_true", help="sync: re-upload even if unchanged")
    s.set_defaults(fn=cmd_secret)

    s = sub.add_parser("kaggle", help="guarded passthrough to the official kaggle CLI")
    s.add_argument("argv", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_kaggle)

    s = sub.add_parser("mcp", help="run the stdio MCP server (agents start this)")
    s.set_defaults(fn=lambda a: __import__("kgx.mcpserver", fromlist=["main"]).main())

    s = sub.add_parser("agents", help="register kgx with Claude Code, Codex and Antigravity")
    s.add_argument("action", choices=["install", "status", "uninstall"])
    s.set_defaults(fn=lambda a: print("\n".join(getattr(agents, a.action)())) or 0)

    s = sub.add_parser("doctor", help="check configuration, credentials, quota, MCP and agents")
    s.set_defaults(fn=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    script_args: list[str] = []
    if argv[:1] == ["run"] and "--" in argv:  # `kgx run SRC [options] -- script args...`
        i = argv.index("--")
        argv, script_args = argv[:i], argv[i + 1:]
    a = parser().parse_args(argv)
    if a.cmd == "run":
        a.args = script_args
    try:
        return int(a.fn(a) or 0)
    except SystemExit as e:  # kgx errors carry their message in args[0] and an exit code in .code
        if e.args and isinstance(e.args[0], str):
            print(e.args[0], file=sys.stderr)
        return e.code if isinstance(e.code, int) else 1
