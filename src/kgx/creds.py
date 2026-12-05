"""The one Kaggle API token, kept in the macOS login Keychain.

- The token is read from the Keychain item (service SERVICE, account = [account] label) and handed
  only to the Kaggle library inside this process or to the kaggle CLI run by kgx. It is never
  written to agent configs, job files, logs or the repository.
- Tokens are imported from a file or stdin, never from command-line arguments (those are visible
  to other processes).
- Before first use in a process the token is introspected; if it is inactive, or belongs to a
  different user than [account] username, kgx stops (fail closed).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from kgx import config

SERVICE = "kagg-compute-mux/kaggle"
TOKEN_RE = re.compile(r"^KGAT_[A-Za-z0-9]{16,}$")

_verified: dict[str, str] = {}


class CredentialError(SystemExit):
    def __init__(self, message: str):
        super().__init__(f"kgx: credentials: {message}")
        self.code = 77


def _keyring():
    from keyring.backends import macOS  # imported lazily: tests and Linux CI never touch it

    return macOS.Keyring()


def store(label: str, token: str) -> None:
    token = token.strip()
    if not TOKEN_RE.match(token):
        raise CredentialError("that does not look like a Kaggle API token (expected KGAT_...)")
    _keyring().set_password(SERVICE, label, token)


def read_token_source(source: str) -> str:
    """`-` reads stdin; anything else is a file path."""
    if source == "-":
        return sys.stdin.readline().strip()
    p = Path(source).expanduser()
    if not p.is_file():
        raise CredentialError(f"{p} is not a file")
    return p.read_text().strip()


def raw_token() -> str:
    label = config.account()["label"]
    tok = _keyring().get_password(SERVICE, label)
    if not tok:
        raise CredentialError(
            f"no token in the Keychain for '{label}'. Import one in your own terminal: "
            f"kgx auth import <file>  (or: kgx auth import - < file)")
    return tok


def introspect(token: str) -> dict:
    """Ask Kaggle who owns the token. Returns {'active', 'username', 'scope'}."""
    from kagglesdk import KaggleClient
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest

    with KaggleClient(api_token=token) as client:
        req = IntrospectTokenRequest()
        req.token = token
        r = client.security.oauth_client.introspect_token(req)
    return {"active": bool(r.active), "username": r.username or "", "scope": r.scope or ""}


def token() -> str:
    """The verified token for the configured account (cached per process)."""
    acc = config.account()
    tok = raw_token()
    if _verified.get(tok) == acc["username"]:
        return tok
    info = introspect(tok)
    if not info["active"]:
        raise CredentialError("the stored token is not active (revoked or expired): import a new one")
    if info["username"].lower() != acc["username"].lower():
        raise CredentialError(
            "the stored token belongs to a different Kaggle user than [account] username; refusing to use it")
    _verified[tok] = acc["username"]
    return tok
