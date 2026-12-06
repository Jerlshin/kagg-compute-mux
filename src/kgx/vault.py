"""Named secrets (e.g. HF_TOKEN) made available to Kaggle jobs as environment variables.

- Values live in the macOS login Keychain (service SERVICE, account = secret name). Only the names
  are kept on disk (state/secrets.json), together with a hash of the last synced set.
- Kaggle's public API cannot set notebook Secrets, so kgx delivers them through one PRIVATE dataset,
  `<username>/kgx-secrets`, holding secrets.json. Each sync replaces it and deletes older versions.
- Jobs that use secrets attach that dataset. The generated bootstrap exports only the requested
  names before user code starts. Nothing is written to outputs or logs, and kgx never prints values.
- Agents can list names, but cannot set, remove or read values. kgx refuses any proxied tool or
  CLI call that references the secrets dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

from kgx import config, guard, kapi, ledger, paths

SERVICE = "kagg-compute-mux/secret"
DATASET_SLUG = "kgx-secrets"
DATASET_TITLE = "kgx secrets"
NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")


class SecretError(SystemExit):
    def __init__(self, message: str, code: int = 77):
        super().__init__(f"kgx: secrets: {message}")
        self.code = code


def _keyring():
    from keyring.backends import macOS

    return macOS.Keyring()


def _index_path() -> Path:
    return paths.STATE / "secrets.json"


def _index() -> dict:
    try:
        return json.loads(_index_path().read_text())
    except (OSError, ValueError):
        return {"names": [], "synced_hash": None, "synced_at": None}


def _save_index(ix: dict) -> None:
    paths.ensure_private_dirs()
    _index_path().write_text(json.dumps(ix, indent=2))
    os.chmod(_index_path(), 0o600)


def names() -> list[str]:
    return sorted(_index()["names"])


def dataset_ref(username: str) -> str:
    return f"{username}/{DATASET_SLUG}"


def verify_hf_token(token: str) -> dict:
    req = urllib.request.Request("https://huggingface.co/api/whoami-v2",
                                 headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
    except Exception as e:
        raise SecretError(f"Hugging Face rejected the token ({e})") from None
    acc = d.get("auth", {}).get("accessToken", {})
    return {"token_name": acc.get("displayName"), "role": acc.get("role")}


def set_secret(name: str, value: str, verify: bool = True) -> dict:
    if guard.agent_context():
        raise SecretError("setting a secret is for you, in your own terminal (not an agent)")
    if not NAME_RE.match(name):
        raise SecretError(f"secret names must match {NAME_RE.pattern}", code=64)
    value = value.strip()
    if not value:
        raise SecretError("empty value", code=64)
    info = verify_hf_token(value) if verify and name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") else {}
    _keyring().set_password(SERVICE, name, value)
    ix = _index()
    ix["names"] = sorted(set(ix["names"]) | {name})
    _save_index(ix)
    ledger.audit("secret.set", name=name)
    return {"name": name, "stored": "keychain", **info}


def remove_secret(name: str) -> None:
    if guard.agent_context():
        raise SecretError("removing a secret is for you, in your own terminal (not an agent)")
    try:
        _keyring().delete_password(SERVICE, name)
    except Exception:
        pass
    ix = _index()
    ix["names"] = [n for n in ix["names"] if n != name]
    _save_index(ix)
    ledger.audit("secret.remove", name=name)


def _values() -> dict[str, str]:
    kr = _keyring()
    out = {}
    for n in names():
        v = kr.get_password(SERVICE, n)
        if v:
            out[n] = v
    return out


def _digest(values: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def sync(force: bool = False, wait_s: float = 300) -> dict:
    """Upload the current secret set to the private secrets dataset if it changed."""
    values = _values()
    if not values:
        raise SecretError("no secrets stored (kgx secret set NAME)", code=66)
    ix = _index()
    digest = _digest(values)
    be = kapi.backend()
    ref = dataset_ref(be.username())
    if not force and ix.get("synced_hash") == digest:
        return {"dataset": ref, "action": "unchanged", "names": sorted(values)}
    paths.ensure_private_dirs()
    tmp = Path(tempfile.mkdtemp(prefix="kgx-secrets-", dir=paths.STATE))
    try:
        os.chmod(tmp, 0o700)
        (tmp / "secrets.json").write_text(json.dumps(values))
        os.chmod(tmp / "secrets.json", 0o600)
        (tmp / "dataset-metadata.json").write_text(json.dumps(
            {"title": DATASET_TITLE, "id": ref, "licenses": [{"name": "CC0-1.0"}]}))
        if be.dataset_exists(ref):
            res, action = be.dataset_version(str(tmp), "kgx secrets update", delete_old=True), "version"
        else:
            res, action = be.dataset_create(str(tmp)), "create"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if res.get("error"):
        raise SecretError(f"secrets dataset {action} failed: {res['error']}", code=1)
    deadline = time.monotonic() + wait_s
    status = ""
    while time.monotonic() < deadline:
        try:
            status = be.dataset_status(ref).lower()
        except Exception:
            status = ""
        if "ready" in status:
            break
        time.sleep(5)
    ix.update(synced_hash=digest, synced_at=ledger.now())
    _save_index(ix)
    ledger.audit("secret.sync", dataset=ref, action=action, names=sorted(values), ready="ready" in status)
    return {"dataset": ref, "action": action, "names": sorted(values), "ready": "ready" in status}


def for_job(requested: list[str] | None, internet: bool) -> list[str]:
    """Names to expose to a job. None = config default (when internet is on); [] = none."""
    have = set(names())
    if requested is None:
        if not internet:
            return []
        auto = config.load()["secrets"]["auto_attach"]
        return sorted(n for n in auto if n in have)
    missing = [n for n in requested if n not in have]
    if missing:
        raise SecretError(f"unknown secret(s): {', '.join(missing)} (kgx secret list)", code=64)
    return sorted(set(requested))


def ensure_ready() -> str:
    """Sync if needed and return the dataset ref to attach."""
    return sync()["dataset"]
