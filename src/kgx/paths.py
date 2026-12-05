"""Install layout. Everything is derived from the install root and the *real* home directory, so
agents that run with a different $HOME (for example a second-account wrapper) share one install."""

from __future__ import annotations

import os
import pwd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)

CONFIG = Path(os.environ.get("KGX_CONFIG", ROOT / "config.toml"))
STATE = Path(os.environ.get("KGX_STATE", ROOT / "state"))
RUNS = Path(os.environ.get("KGX_RUNS", ROOT / "runs"))
SKILLS = ROOT / "skills"
LEDGER = STATE / "kgx.sqlite"
AUDIT = STATE / "audit.jsonl"
# The Kaggle library writes a small token cache into its config dir. Point it at our private state
# directory so it never reads or writes ~/.kaggle (which holds other, unrelated credentials).
KAGGLE_CONFIG_DIR = STATE / "kaggle-config"


def pin_real_home() -> None:
    """Run with the real home directory (Keychain lookups depend on it); remember the caller's."""
    caller = os.environ.get("HOME", "")
    if caller and caller != str(REAL_HOME):
        os.environ.setdefault("KGX_CALLER_HOME", caller)
    os.environ["HOME"] = str(REAL_HOME)


def ensure_private_dirs() -> None:
    for d in (STATE, RUNS, KAGGLE_CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)


def expand(p: str) -> Path:
    """Expand a leading ~ against the real home (never the caller's)."""
    if p == "~" or p.startswith("~/"):
        return REAL_HOME / p[2:] if p != "~" else REAL_HOME
    return Path(p)
