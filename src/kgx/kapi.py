"""The only module that talks to the Kaggle REST API (through the official `kaggle` library).

The library prints to stdout (for example an authentication banner on import). kgx's MCP server
speaks JSON-RPC on stdout, so every call here runs with stdout redirected to stderr.
"""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Protocol

from kgx import config, creds, paths

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"}


@dataclass
class Pool:
    used_h: float
    reserved_h: float
    total_h: float

    @property
    def remaining_h(self) -> float:
        return max(0.0, self.total_h - self.used_h - self.reserved_h)


@dataclass
class Quota:
    gpu: Pool
    tpu: Pool
    refresh: str
    pay_to_scale: bool

    def as_dict(self) -> dict[str, Any]:
        r = lambda x: round(x, 2)  # noqa: E731
        return {
            "refresh_time_utc": self.refresh,
            "gpu": {"used_h": r(self.gpu.used_h), "reserved_h": r(self.gpu.reserved_h),
                    "total_h": r(self.gpu.total_h), "remaining_h": r(self.gpu.remaining_h)},
            "tpu": {"used_h": r(self.tpu.used_h), "reserved_h": r(self.tpu.reserved_h),
                    "total_h": r(self.tpu.total_h), "remaining_h": r(self.tpu.remaining_h)},
            "pay_to_scale_enabled": self.pay_to_scale,
        }


def hours(v: Any) -> float:
    """Duration -> hours. Accepts timedelta (what the SDK returns), seconds, or '123s' strings.

    Do not use the SDK's to_dict() for these: it serialises timedelta without the days part
    (45 h became '75600s' in testing)."""
    if v is None:
        return 0.0
    if isinstance(v, timedelta):
        return v.total_seconds() / 3600
    if isinstance(v, int | float):
        return float(v) / 3600
    s = str(v).strip()
    if s.endswith("s"):
        s = s[:-1]
    return float(s or 0) / 3600


class Backend(Protocol):
    def username(self) -> str: ...
    def quota(self) -> Quota: ...
    def push(self, folder: str, timeout_s: int | None, accelerator: str | None,
             run: bool = True) -> dict[str, Any]: ...
    def status(self, ref: str) -> dict[str, str]: ...
    def logs(self, ref: str) -> str: ...
    def output(self, ref: str, dest: str) -> list[str]: ...
    def dataset_exists(self, ref: str) -> bool: ...
    def dataset_create(self, folder: str) -> dict[str, Any]: ...
    def dataset_version(self, folder: str, notes: str, delete_old: bool = False) -> dict[str, Any]: ...
    def dataset_status(self, ref: str) -> str: ...


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(sys.stderr):
        yield


class KaggleBackend:
    """Real backend: the official `kaggle` library, authenticated with the Keychain token."""

    def __init__(self) -> None:
        self._api = None

    @property
    def api(self):
        if self._api is None:
            paths.ensure_private_dirs()
            os.environ["KAGGLE_CONFIG_DIR"] = str(paths.KAGGLE_CONFIG_DIR)
            for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
                os.environ.pop(k, None)
            os.environ["KAGGLE_API_TOKEN"] = creds.token()
            with _quiet():
                from kaggle.api.kaggle_api_extended import KaggleApi

                api = KaggleApi()
                api.authenticate()
            self._api = api
        return self._api

    def username(self) -> str:
        return config.account()["username"]

    def quota(self) -> Quota:
        with _quiet():
            q = self.api.quota_view()
        g, t = q.gpu_quota, q.tpu_quota
        refresh = q.quota_refresh_time
        return Quota(
            gpu=Pool(hours(g.time_used), hours(g.time_reserved), hours(g.total_time_allowed)),
            tpu=Pool(hours(t.time_used), hours(t.time_reserved), hours(t.total_time_allowed)),
            refresh=refresh.isoformat() if hasattr(refresh, "isoformat") else str(refresh),
            pay_to_scale=bool(getattr(g, "is_pay_to_scale_enabled", False)),
        )

    def push(self, folder: str, timeout_s: int | None, accelerator: str | None,
             run: bool = True) -> dict[str, Any]:
        """Save a kernel version; with run=False it is only saved (a quick save), for a session to start on."""
        with _quiet():
            r = self.api.kernels_push(folder, timeout=str(timeout_s) if timeout_s else None, acc=accelerator,
                                      no_run=not run)
        invalid = {k: list(getattr(r, k) or []) for k in (
            "invalid_dataset_sources", "invalid_competition_sources", "invalid_kernel_sources",
            "invalid_model_sources", "invalid_tags")}
        return {"ref": r.ref, "url": r.url, "version": r.version_number, "error": r.error or "",
                "invalid": {k: v for k, v in invalid.items() if v}}

    def status(self, ref: str) -> dict[str, str]:
        with _quiet():
            r = self.api.kernels_status(ref)
        st = getattr(r.status, "name", str(r.status))
        return {"status": st, "failure": r.failure_message or ""}

    def logs(self, ref: str) -> str:
        with _quiet():
            return self.api.kernels_logs(ref) or ""

    def output(self, ref: str, dest: str) -> list[str]:
        files: list[str] = []
        token = None
        with _quiet():
            while True:
                got, token = self.api.kernels_output(ref, dest, force=True, quiet=True, page_token=token,
                                                     page_size=200)
                files.extend(got or [])
                if not token:
                    break
        return files

    def dataset_exists(self, ref: str) -> bool:
        try:
            self.dataset_status(ref)
            return True
        except Exception:
            return False

    def dataset_create(self, folder: str) -> dict[str, Any]:
        with _quiet():
            r = self.api.dataset_create_new(folder, public=False, quiet=True, dir_mode="zip")
        return {"ref": r.ref, "url": r.url, "status": r.status, "error": r.error or ""}

    def dataset_version(self, folder: str, notes: str, delete_old: bool = False) -> dict[str, Any]:
        with _quiet():
            r = self.api.dataset_create_version(folder, notes, quiet=True, dir_mode="zip",
                                                delete_old_versions=delete_old)
        return {"ref": r.ref, "url": r.url, "status": r.status, "error": r.error or ""}

    def dataset_status(self, ref: str) -> str:
        with _quiet():
            return str(self.api.dataset_status(ref))


_backend: Backend | None = None


def backend() -> Backend:
    global _backend
    if _backend is None:
        _backend = KaggleBackend()
    return _backend


def set_backend(b: Backend | None) -> None:
    """Tests swap in a fake."""
    global _backend
    _backend = b
