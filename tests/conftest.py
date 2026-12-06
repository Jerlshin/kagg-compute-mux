"""Test isolation: every test runs against a temporary config/state/runs tree and a fake Kaggle.

No test touches the network, the Keychain, ~/.kaggle or any agent configuration.
"""

from __future__ import annotations

import os
import tempfile
from datetime import timedelta
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="kgx-tests-"))
os.environ["KGX_CONFIG"] = str(_TMP / "config.toml")
os.environ["KGX_STATE"] = str(_TMP / "state")
os.environ["KGX_RUNS"] = str(_TMP / "runs")
for k in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "AI_AGENT", "CODEX_THREAD_ID", "CODEX_SANDBOX"):
    os.environ.pop(k, None)

import pytest  # noqa: E402

from kgx import config, creds, kapi, ledger, paths  # noqa: E402

CONFIG = """
[account]
label = "test"
username = "tester"
"""


class FakeBackend:
    def __init__(self, gpu_left: float = 30.0, tpu_left: float = 20.0):
        self.gpu_left, self.tpu_left = gpu_left, tpu_left
        self.pushes: list[dict] = []
        self.statuses: dict[str, str] = {}
        self.version = 0
        self.push_error = ""
        self.datasets: set[str] = set()
        self.created: list[dict] = []
        self.versions: list[dict] = []

    def username(self) -> str:
        return "tester"

    def quota(self) -> kapi.Quota:
        return kapi.Quota(gpu=kapi.Pool(30.0 - self.gpu_left, 0.0, 30.0),
                          tpu=kapi.Pool(20.0 - self.tpu_left, 0.0, 20.0),
                          refresh="2030-01-01T00:00:00", pay_to_scale=True)

    def push(self, folder, timeout_s, accelerator):
        import json
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        code = (Path(folder) / meta["code_file"]).read_text()
        self.pushes.append({"folder": folder, "timeout_s": timeout_s, "accelerator": accelerator,
                            "meta": meta, "code": code})
        if self.push_error:
            return {"ref": "", "url": "", "version": None, "error": self.push_error, "invalid": {}}
        self.version += 1
        return {"ref": meta["id"], "url": f"https://example.com/{meta['id']}", "version": self.version,
                "error": "", "invalid": {}}

    def status(self, ref):
        return {"status": self.statuses.get(ref, "RUNNING"), "failure": ""}

    def logs(self, ref):
        return '[{"stream_name":"stdout","time":1,"data":"line one\\n"},{"stream_name":"stdout","time":2,"data":"line two\\n"}]'

    def output(self, ref, dest):
        p = Path(dest) / "result.txt"
        p.write_text("ok")
        return [str(p)]

    def dataset_exists(self, ref):
        return ref in self.datasets

    def dataset_create(self, folder):
        self.created.append({"folder": folder, "files": sorted(p.name for p in Path(folder).iterdir()),
                             "secrets": (Path(folder) / "secrets.json").read_text()
                             if (Path(folder) / "secrets.json").exists() else None})
        self.datasets.add("tester/" + __import__("json").loads(
            (Path(folder) / "dataset-metadata.json").read_text())["id"].split("/")[1])
        return {"ref": "x", "url": "u", "status": "Ok", "error": ""}

    def dataset_version(self, folder, notes, delete_old=False):
        self.versions.append({"folder": folder, "delete_old": delete_old,
                              "files": sorted(p.name for p in Path(folder).iterdir())})
        return {"ref": "x", "url": "u", "status": "Ok", "error": ""}

    def dataset_status(self, ref):
        return "ready"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text(CONFIG)
    monkeypatch.setattr(paths, "CONFIG", cfg)
    monkeypatch.setattr(paths, "STATE", tmp_path / "state")
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "state" / "kgx.sqlite")
    monkeypatch.setattr(paths, "AUDIT", tmp_path / "state" / "audit.jsonl")
    monkeypatch.setattr(paths, "KAGGLE_CONFIG_DIR", tmp_path / "state" / "kaggle-config")
    monkeypatch.setattr(creds, "token", lambda: "KGAT_" + "0" * 24)
    from kgx import vault
    store: dict = {}

    class FakeKeyring:
        def get_password(self, s, n):
            return store.get((s, n))

        def set_password(self, s, n, v):
            store[(s, n)] = v

        def delete_password(self, s, n):
            store.pop((s, n), None)
    monkeypatch.setattr(vault, "_keyring", lambda: FakeKeyring())
    config.load.cache_clear()
    fake = FakeBackend()
    kapi.set_backend(fake)
    yield fake
    kapi.set_backend(None)
    config.load.cache_clear()


@pytest.fixture
def backend(isolated) -> FakeBackend:
    return isolated


def write_config(extra: str) -> None:
    paths.CONFIG.write_text(CONFIG + extra)
    config.load.cache_clear()


__all__ = ["FakeBackend", "write_config", "timedelta", "ledger"]
