"""Register `kgx mcp` and the kaggle-compute skill with every local coding agent.

Each agent gets the same stdio server: `<install>/bin/kgx mcp`. Registration goes through the
agent's own CLI (`claude mcp add`, `codex mcp add`, `agy mcp add`), never by hand-editing their
configs; a timestamped backup of each config file is taken first. An existing server with the same
name that points somewhere else is left untouched and reported.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import tomllib
from pathlib import Path

from kgx import config, paths

SKILL = "kaggle-compute"


def kgx_bin() -> str:
    return str(paths.ROOT / "bin" / "kgx")


def _backup(f: Path) -> None:
    if f.is_file() and f.stat().st_size:
        dst = paths.STATE / "backups" / f"{f.name}.{time.strftime('%Y%m%d-%H%M%S')}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        os.chmod(dst, 0o600)


def _run(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run an agent CLI. In `env`, an empty value REMOVES the variable from the inherited environment
    (an inherited CLAUDE_CONFIG_DIR would otherwise redirect a 'default' registration)."""
    full = dict(os.environ)
    for k, v in (env or {}).items():
        if v == "":
            full.pop(k, None)
        else:
            full[k] = v
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=full,
                           stdin=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return 127, str(e)
    return r.returncode, (r.stdout + r.stderr).strip()


# ------------------------------------------------------------------ Claude Code ----

def _claude_targets() -> list[tuple[str, Path, dict[str, str]]]:
    """(label, .claude.json path, env) per configured Claude Code config directory."""
    out = []
    for d in config.load()["agents"]["claude_config_dirs"]:
        if d == "default":
            env = {"CLAUDE_CONFIG_DIR": ""}
            out.append(("claude:default", paths.REAL_HOME / ".claude.json", env))
        else:
            p = paths.expand(d)
            out.append((f"claude:{p.name}", p / ".claude.json", {"CLAUDE_CONFIG_DIR": str(p)}))
    return out


def _claude_entry(cfg: Path, name: str) -> dict | None:
    try:
        return (json.loads(cfg.read_text()).get("mcpServers") or {}).get(name)
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ Codex / Antigravity ----

def _codex_cfg() -> Path:
    return paths.REAL_HOME / ".codex" / "config.toml"


def _codex_entry(name: str) -> dict | None:
    try:
        return (tomllib.loads(_codex_cfg().read_text()).get("mcp_servers") or {}).get(name)
    except (OSError, tomllib.TOMLDecodeError):
        return None


def _codex_set_approval(name: str, mode: str) -> str:
    """Ensure `default_tools_approval_mode` in [mcp_servers.<name>] (minimal text edit, validated)."""
    f = _codex_cfg()
    entry = _codex_entry(name) or {}
    if entry.get("default_tools_approval_mode") == mode:
        return "ok"
    text = f.read_text()
    lines = text.splitlines(keepends=True)
    header = f"[mcp_servers.{name}]"
    try:
        i = next(n for n, line in enumerate(lines) if line.strip() == header)
    except StopIteration:
        return "table not found"
    end = next((n for n in range(i + 1, len(lines)) if lines[n].lstrip().startswith("[")), len(lines))
    body = [n for n in range(i + 1, end) if lines[n].split("=")[0].strip() == "default_tools_approval_mode"]
    new_line = f'default_tools_approval_mode = "{mode}"\n'
    if body:
        lines[body[0]] = new_line
    else:
        lines.insert(i + 1, new_line)
    new_text = "".join(lines)
    tomllib.loads(new_text)  # never write an unparsable config
    _backup(f)
    f.write_text(new_text)
    return "set"


def _agy_cfg() -> Path:
    return paths.REAL_HOME / ".gemini" / "config" / "mcp_config.json"


def _agy_entry(name: str) -> dict | None:
    try:
        text = _agy_cfg().read_text().strip()
        return (json.loads(text).get("mcpServers") or {}).get(name) if text else None
    except (OSError, ValueError):
        return None


def _matches(entry: dict | None) -> bool:
    return bool(entry) and entry.get("command") == kgx_bin() and list(entry.get("args") or []) == ["mcp"]


# ------------------------------------------------------------------ skills ----

def _skill_targets() -> list[Path]:
    return [paths.expand(d) for d in config.load()["agents"]["skill_dirs"]]


def install() -> list[str]:
    a = config.load()["agents"]
    name, cmd = a["server_name"], [kgx_bin(), "mcp"]
    lines = []
    for label, cfg, env in _claude_targets():
        entry = _claude_entry(cfg, name)
        if _matches(entry):
            lines.append(f"ok    {label}: {name}")
        elif entry:
            lines.append(f"SKIP  {label}: an MCP server '{name}' already exists with another command")
        elif not cfg.parent.exists():
            lines.append(f"skip  {label}: {cfg.parent} does not exist")
        else:
            _backup(cfg)
            rc, out = _run(["claude", "mcp", "add", "-s", "user", name, "--", *cmd], env)
            lines.append(f"{'new ' if rc == 0 else 'FAIL'}  {label}: {name}" + ("" if rc == 0 else f" ({out[-200:]})"))
    if a["codex"]:
        entry = _codex_entry(name)
        if _matches(entry):
            lines.append(f"ok    codex: {name}")
        elif entry:
            lines.append(f"SKIP  codex: [mcp_servers.{name}] already exists with another command")
        else:
            _backup(_codex_cfg())
            rc, out = _run(["codex", "mcp", "add", name, "--", *cmd])
            lines.append(f"{'new ' if rc == 0 else 'FAIL'}  codex: {name}" + ("" if rc == 0 else f" ({out[-200:]})"))
        if _matches(_codex_entry(name)):
            mode = a["codex_tools_approval"]
            lines.append(f"{_codex_set_approval(name, mode):<5} codex: default_tools_approval_mode = {mode}")
    if a["antigravity"]:
        entry = _agy_entry(name)
        if _matches(entry):
            lines.append(f"ok    antigravity: {name}")
        elif entry:
            lines.append(f"SKIP  antigravity: server '{name}' already exists with another command")
        else:
            _backup(_agy_cfg())
            rc, out = _run(["agy", "mcp", "add", name, *cmd])
            lines.append(f"{'new ' if rc == 0 else 'FAIL'}  antigravity: {name}" + ("" if rc == 0 else f" ({out[-200:]})"))
    src = paths.SKILLS / SKILL
    for tdir in _skill_targets():
        link = tdir / SKILL
        if not tdir.parent.exists():
            lines.append(f"skip  skill: {tdir.parent} does not exist")
        elif link.is_symlink() and link.resolve() == src.resolve():
            lines.append(f"ok    skill: {link}")
        elif link.exists() or link.is_symlink():
            lines.append(f"SKIP  skill: {link} exists and is not ours")
        else:
            tdir.mkdir(parents=True, exist_ok=True)
            link.symlink_to(src)
            lines.append(f"new   skill: {link}")
    return lines


def status() -> list[str]:
    name = config.load()["agents"]["server_name"]
    lines = []
    for label, cfg, _ in _claude_targets():
        lines.append(f"{'ok     ' if _matches(_claude_entry(cfg, name)) else 'MISSING'} {label}")
    a = config.load()["agents"]
    if a["codex"]:
        lines.append(f"{'ok     ' if _matches(_codex_entry(name)) else 'MISSING'} codex")
    if a["antigravity"]:
        lines.append(f"{'ok     ' if _matches(_agy_entry(name)) else 'MISSING'} antigravity")
    for tdir in _skill_targets():
        link = tdir / SKILL
        ok = link.is_symlink() and link.resolve() == (paths.SKILLS / SKILL).resolve()
        lines.append(f"{'ok     ' if ok else 'MISSING'} skill {link}")
    return lines


def uninstall() -> list[str]:
    name = config.load()["agents"]["server_name"]
    lines = []
    for label, cfg, env in _claude_targets():
        if _matches(_claude_entry(cfg, name)):
            _backup(cfg)
            rc, _ = _run(["claude", "mcp", "remove", "-s", "user", name], env)
            lines.append(f"{'removed' if rc == 0 else 'FAIL'} {label}")
    if _matches(_codex_entry(name)):
        _backup(_codex_cfg())
        rc, _ = _run(["codex", "mcp", "remove", name])
        lines.append(f"{'removed' if rc == 0 else 'FAIL'} codex")
    if _matches(_agy_entry(name)):
        _backup(_agy_cfg())
        rc, _ = _run(["agy", "mcp", "remove", name])
        lines.append(f"{'removed' if rc == 0 else 'FAIL'} antigravity")
    for tdir in _skill_targets():
        link = tdir / SKILL
        if link.is_symlink() and link.resolve() == (paths.SKILLS / SKILL).resolve():
            link.unlink()
            lines.append(f"removed skill {link}")
    return lines
