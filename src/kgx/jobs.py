"""Job lifecycle on the configured Kaggle account: plan -> quota check -> push -> poll -> pull.

A job is one run (one version) of a private kernel `<username>/kgx-<name>`. Re-running a name adds
a version to the same kernel instead of creating clutter. Accelerator jobs always carry a timeout,
and are refused (never re-routed) when the remaining weekly quota cannot cover that timeout.
"""

from __future__ import annotations

import base64
import calendar
import io
import json
import os
import re
import shutil
import subprocess
import secrets
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kgx import config, guard, kapi, ledger, paths, session, vault

ACCELERATORS: dict[str, str | None] = {
    "cpu": None, "none": None,
    "gpu": "NvidiaTeslaT4", "t4": "NvidiaTeslaT4", "t4x2": "NvidiaTeslaT4",
    "l4": "NvidiaL4", "l4x1": "NvidiaL4X1",
    "a100": "NvidiaTeslaA100", "h100": "NvidiaH100", "rtxpro6000": "NvidiaRtxPro6000",
    "tpu": "TpuV5E8", "v5e8": "TpuV5E8", "v6e8": "TpuV6E8",
}
RAW_SHAPE_RE = re.compile(r"^(Nvidia|Tpu)[A-Za-z0-9]+$")
NAME_RE = re.compile(r"[^a-z0-9]+")

EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "venv", "env", "node_modules", ".ipynb_checkpoints",
                ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode", "wandb", "mlruns"}
SECRET_NAME_RE = re.compile(
    r"(^\.env(\..*)?$|\.pem$|\.key$|\.p12$|^id_(rsa|ed25519|ecdsa)|token|secret|credential|"
    r"^kaggle\.json$|^access_token|\.netrc$|\.pypirc$)", re.I)
SECRET_CONTENT_RE = re.compile(
    r"(KGAT_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    r"sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{32,}|AIza[0-9A-Za-z_-]{35}|hf_[A-Za-z0-9]{30,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|ya29\.[A-Za-z0-9_-]{20,})")


class JobError(SystemExit):
    def __init__(self, message: str, code: int = 1):
        super().__init__(f"kgx: {message}")
        self.code = code


class QuotaInsufficient(JobError):
    def __init__(self, message: str):
        super().__init__(message, code=75)  # EX_TEMPFAIL


# ------------------------------------------------------------------ planning ----

def resolve_accelerator(acc: str | None) -> str | None:
    if acc is None:
        return None
    key = acc.strip()
    if key.lower() in ACCELERATORS:
        return ACCELERATORS[key.lower()]
    if RAW_SHAPE_RE.match(key):
        return key
    raise JobError(f"unknown accelerator '{acc}'. Use one of: {', '.join(sorted(ACCELERATORS))} "
                   "or a Kaggle machine shape such as NvidiaTeslaT4", code=64)


def accel_kind(shape: str | None) -> str | None:
    if not shape:
        return None
    return "tpu" if shape.startswith("Tpu") else "gpu"


def slug_for(name: str) -> str:
    prefix = config.load()["jobs"]["slug_prefix"]
    core = NAME_RE.sub("-", name.lower()).strip("-")[:45] or "job"
    return f"{prefix}{core}"


def check_quota(kind: str | None, timeout_h: float, quota: kapi.Quota) -> None:
    if kind is None:
        return
    q = config.load()["quota"]
    pool, reserve = (quota.gpu, q["reserve_gpu_hours"]) if kind == "gpu" else (quota.tpu, q["reserve_tpu_hours"])
    if pool.remaining_h - timeout_h < reserve:
        raise QuotaInsufficient(
            f"{kind.upper()} quota is insufficient on the configured Kaggle account: "
            f"{pool.remaining_h:.1f} h remaining, job timeout {timeout_h:.1f} h, reserve {reserve:.1f} h. "
            f"Quota refreshes at {quota.refresh}. kgx never switches Kaggle accounts: shorten the job "
            "(hours), run it on CPU, or wait for the refresh.")


def job_timeout_s(kind: str | None, hours: float | None) -> int | None:
    q = config.load()["quota"]
    if hours is None:
        if kind is None:
            return None  # CPU jobs: Kaggle's own session limit applies; no quota is used
        hours = float(q["default_job_hours"])
    if hours <= 0:
        raise JobError("hours must be positive", code=64)
    if hours > float(q["max_job_hours"]):
        raise JobError(f"hours {hours} exceeds [quota] max_job_hours = {q['max_job_hours']}", code=64)
    return int(hours * 3600)


# ------------------------------------------------------------------ bundling ----

@dataclass
class Bundle:
    files: list[str] = field(default_factory=list)
    skipped_secret_names: list[str] = field(default_factory=list)
    bytes_raw: int = 0
    data: bytes = b""


def _candidate_files(root: Path) -> list[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "-co", "--exclude-standard"],
                             capture_output=True, check=True)
        names = [n for n in out.stdout.decode().split("\0") if n]
    except (subprocess.CalledProcessError, FileNotFoundError):
        names = []
        for d, dirs, fs in os.walk(root):
            dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS]
            names += [os.path.relpath(os.path.join(d, f), root) for f in fs]
    keep = []
    for n in sorted(set(names)):
        parts = Path(n).parts
        if any(p in EXCLUDE_DIRS for p in parts[:-1]) or n.endswith((".pyc", ".DS_Store")):
            continue
        if (root / n).is_file():
            keep.append(n)
    return keep


def scan_secrets(root: Path, files: list[str]) -> tuple[list[str], list[str]]:
    """Returns (files to keep, secret-looking file names skipped). Raises on secret-looking content."""
    keep, skipped, hits = [], [], []
    for n in files:
        if SECRET_NAME_RE.search(Path(n).name):
            skipped.append(n)
            continue
        p = root / n
        if p.stat().st_size <= 2_000_000:
            try:
                if SECRET_CONTENT_RE.search(p.read_text(errors="ignore")):
                    hits.append(n)
                    continue
            except OSError:
                pass
        keep.append(n)
    if hits:
        raise JobError("refusing to upload: these files contain what looks like a credential: "
                       + ", ".join(hits) + ". Remove the secret (use Kaggle Secrets on the notebook instead).",
                       code=65)
    return keep, skipped


def make_bundle(root: Path, only: list[str] | None = None) -> Bundle:
    files, skipped = scan_secrets(root, only if only is not None else _candidate_files(root))
    b = Bundle(files=files, skipped_secret_names=skipped)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for n in files:
            p = root / n
            b.bytes_raw += p.stat().st_size
            info = tf.gettarinfo(str(p), arcname=n)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with open(p, "rb") as fh:
                tf.addfile(info, fh)
    b.data = buf.getvalue()
    limit = float(config.load()["jobs"]["max_bundle_mb"]) * 1_000_000
    if len(b.data) > limit:
        raise JobError(f"code bundle is {len(b.data) / 1e6:.1f} MB compressed (limit {limit / 1e6:.1f} MB). "
                       "Move data and weights into a Kaggle dataset (kgx dataset push) and reference it "
                       "with --dataset.", code=65)
    return b


SECRETS_SNIPPET = """\
def _kgx_load_secrets(names):
    # Exports the requested kgx secrets from the private secrets dataset. Never prints values.
    import glob, json, os, sys
    path = os.environ.get("KGX_SECRETS_FILE") or next(iter(sorted(
        glob.glob("/kaggle/input/**/kgx-secrets/secrets.json", recursive=True))), None)
    if not path:
        print("kgx: secrets dataset is not mounted; continuing without secrets", file=sys.stderr)
        return
    with open(path) as fh:
        values = json.load(fh)
    for k in names:
        if k in values:
            os.environ[k] = values[k]
    if "HF_TOKEN" in os.environ:
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])
    print("kgx: secrets exported: " + ", ".join(k for k in names if k in values), file=sys.stderr)
"""

HARDWARE_SNIPPET = """\
def _kgx_check_hardware(shape, want_gpu, strict):
    # Reports the hardware Kaggle provided and stops when it is not what was requested
    # (Kaggle substitutes silently: L4 -> T4 and TPU -> CPU were observed).
    import glob, os, subprocess, sys
    try:
        gpus = [x.strip() for x in subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=60).stdout.splitlines() if x.strip()]
    except Exception:
        gpus = []
    tpu = bool(glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*") or os.environ.get("TPU_ACCELERATOR_TYPE"))
    if gpus:
        got = f"{len(gpus)}x {gpus[0]}" if len(set(gpus)) == 1 else ", ".join(gpus)
    elif tpu:
        got = ("TPU " + os.environ.get("TPU_ACCELERATOR_TYPE", "")).strip()
    else:
        got = f"CPU only ({os.cpu_count()} cores)"
    print("kgx: hardware: " + got, file=sys.stderr, flush=True)
    if not shape:
        return
    ok = tpu if shape.startswith("Tpu") else bool(gpus) and (not want_gpu or any(want_gpu in g for g in gpus))
    if not ok and strict:
        raise SystemExit(f"kgx: Kaggle provided {got} for a {shape} request; the job was stopped before it "
                         "started (kgx strict_hardware). Kaggle substitutes hardware the account is not "
                         "eligible for; TPUs need identity verification at kaggle.com/settings.")
"""

BOOTSTRAP = '''\
# Generated by kgx. Unpacks the bundled source into {src_dir} and runs {entry!r}.
# Files the entry point creates inside its working directory are copied to /kaggle/working
# (the notebook output) at the end; write large outputs to $KGX_OUTPUT_DIR directly.
import base64, io, os, runpy, shutil, subprocess, sys, tarfile
SRC = {src_dir!r}
OUT = os.environ.setdefault("KGX_OUTPUT_DIR", "/kaggle/working")
ENTRY, ARGS = {entry!r}, {args!r}
BUNDLE = {data!r}
SECRETS = {secrets!r}
{hardware_snippet}
_kgx_check_hardware({shape!r}, {want_gpu!r}, {strict!r})
{secrets_snippet}
if SECRETS:
    _kgx_load_secrets(SECRETS)
os.makedirs(SRC, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz") as tf:
    shipped = set(tf.getnames())
    try:
        tf.extractall(SRC, filter="data")
    except TypeError:  # Python without extraction filters: refuse unsafe member paths ourselves
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                raise SystemExit("kgx: unsafe path in bundle: " + m.name)
        tf.extractall(SRC)
req = os.path.join(SRC, "requirements.txt")
if os.path.exists(req) and os.environ.get("KGX_SKIP_PIP") != "1":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", req])
os.environ["KGX_SRC_DIR"] = SRC
os.chdir(SRC)
sys.path.insert(0, SRC)
sys.argv = [ENTRY, *ARGS]
try:
    runpy.run_path(ENTRY, run_name="__main__")
finally:
    if os.path.realpath(OUT) != os.path.realpath(SRC):
        for d, dirs, fs in os.walk(SRC):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in fs:
                rel = os.path.relpath(os.path.join(d, f), SRC)
                if rel not in shipped:
                    dst = os.path.join(OUT, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(os.path.join(d, f), dst)
'''


def _hardware_args(shape: str | None) -> dict[str, Any]:
    strict = bool(config.load()["jobs"]["strict_hardware"])
    return {"shape": shape, "want_gpu": session.EXPECTED_GPU.get(shape or ""), "strict": strict}


def render_bootstrap(bundle: Bundle, entry: str, args: list[str], src_dir: str = "/tmp/kgx-src",
                     secret_names: list[str] | None = None, shape: str | None = None) -> str:
    return BOOTSTRAP.format(src_dir=src_dir, entry=entry, args=list(args),
                            data=base64.b64encode(bundle.data).decode(),
                            secrets=list(secret_names or []), secrets_snippet=SECRETS_SNIPPET,
                            hardware_snippet=HARDWARE_SNIPPET, **_hardware_args(shape))


def notebook_with_prelude(nb_text: str, secret_names: list[str], shape: str | None = None) -> str:
    """Prepend a code cell that checks the hardware (accelerator jobs) and exports the requested secrets."""
    nb = json.loads(nb_text)
    src = ""
    if shape:
        h = _hardware_args(shape)
        src += HARDWARE_SNIPPET + f"_kgx_check_hardware({h['shape']!r}, {h['want_gpu']!r}, {h['strict']!r})\n"
    if secret_names:
        src += SECRETS_SNIPPET + f"_kgx_load_secrets({secret_names!r})\n"
    cell = {"cell_type": "code", "execution_count": None, "metadata": {"tags": ["kgx-prelude"]},
            "outputs": [], "source": src.splitlines(keepends=True)}
    nb.setdefault("cells", []).insert(0, cell)
    return json.dumps(nb)


def notebook_with_secrets(nb_text: str, secret_names: list[str]) -> str:
    return notebook_with_prelude(nb_text, secret_names)


# ------------------------------------------------------------------ submit ----

@dataclass
class RunSpec:
    source: str
    name: str | None = None
    entry: str | None = None
    args: list[str] = field(default_factory=list)
    accelerator: str | None = None
    hours: float | None = None
    internet: bool | None = None
    datasets: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    kernels: list[str] = field(default_factory=list)
    competitions: list[str] = field(default_factory=list)  # data sources only; never a submission
    secrets: list[str] | None = None  # None = config default when internet is on; [] = none
    mode: str | None = None  # auto (default) | session | batch; see config [jobs] gpu_mode


def kernel_metadata(ref: str, slug: str, code_file: str, kernel_type: str, shape: str | None,
                    internet: bool, spec: RunSpec) -> dict[str, Any]:
    kind = accel_kind(shape)
    return {
        "id": ref, "title": slug, "code_file": code_file, "language": "python",
        "kernel_type": kernel_type, "is_private": True,
        "enable_gpu": kind == "gpu", "enable_tpu": kind == "tpu", "enable_internet": internet,
        "machine_shape": shape or "",
        "dataset_sources": spec.datasets, "competition_sources": spec.competitions,
        "kernel_sources": spec.kernels, "model_sources": spec.models,
    }


def _refresh(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("status") in kapi.TERMINAL or job.get("status") == "PUSH_FAILED":
        return job
    if job.get("mode") == "session":  # the supervisor keeps the ledger current; make sure one runs
        session.ensure_supervisor(job)
        return job
    try:
        st = kapi.backend().status(f"{job['ref']}/{job['version']}" if job.get("version") else job["ref"])
    except Exception as e:
        if not re.search(r"cannot access kernel|not found|404|denied", str(e), re.I):
            raise
        st = {"status": "ERROR", "failure": f"the kernel {job['ref']} no longer exists (deleted?)"}
    fields: dict[str, Any] = {"status": st["status"], "status_at": ledger.now(), "failure": st["failure"]}
    if st["status"] == "RUNNING" and not job.get("started_at"):
        fields["started_at"] = ledger.now()
    if st["status"] in kapi.TERMINAL and not job.get("finished_at"):
        fields["finished_at"] = ledger.now()
    ledger.update_job(job["id"], **fields)
    job.update(fields)
    return job


MODES = ("auto", "session", "batch")


def resolve_mode(requested: str | None, shape: str | None, src: Path) -> str:
    m = (requested or "auto").strip().lower()
    if m not in MODES:
        raise JobError(f"mode must be one of {', '.join(MODES)}", code=64)
    if m == "auto":
        m = str(config.load()["jobs"]["gpu_mode"]) if accel_kind(shape) == "gpu" else "batch"
        if m == "session" and src.suffix == ".ipynb":
            m = "batch"
    if m == "session" and src.suffix == ".ipynb":
        raise JobError("session jobs run scripts: convert the notebook (jupyter nbconvert --to script) "
                       "or use mode batch", code=64)
    return m


def active_session_jobs(kind: str | None = None) -> list[dict[str, Any]]:
    rows = [j for j in ledger.list_jobs(limit=200, active_only=True) if j.get("mode") == "session"]
    if kind:
        rows = [j for j in rows if accel_kind(None if j.get("accelerator") == "cpu" else j.get("accelerator")) == kind]
    return rows


BATCH_LIMIT_RE = re.compile(r"maximum batch (gpu|tpu) session count", re.I)


def _push_refused(error: str, kind: str | None) -> JobError | None:
    """Kaggle's per-account batch limit (queued runs count): say so plainly, with exit 75."""
    if not BATCH_LIMIT_RE.search(error or ""):
        return None
    queued = [j["id"] for j in ledger.list_jobs(limit=200, active_only=True)
              if j.get("mode") != "session" and accel_kind(None if j.get("accelerator") == "cpu"
                                                          else j.get("accelerator")) == kind]
    return JobError(f"Kaggle refused the run: {error.strip()} Queued batch runs hold these slots until they "
                    f"start and finish ({', '.join(queued) or 'none started by kgx'}). Run GPU work as a "
                    "session (mode session, the default), or wait.", code=75)


def run(spec: RunSpec) -> dict[str, Any]:
    src = Path(spec.source).expanduser().resolve()
    if not src.exists():
        raise JobError(f"{src} does not exist", code=66)
    shape = resolve_accelerator(spec.accelerator)
    try:
        guard.check_shape(shape, list(config.load()["quota"]["allowed_shapes"]))
    except guard.Refused as e:
        raise JobError(str(e), code=77) from None
    kind = accel_kind(shape)
    timeout_s = job_timeout_s(kind, spec.hours)
    mode = resolve_mode(spec.mode, shape, src)
    known = session.known_substitution(shape) if config.load()["jobs"]["strict_hardware"] else None
    if known:
        raise JobError(session.substitution_message(shape, known["provided"], known["at"]), code=75)
    if mode == "session" and kind == "gpu":
        busy = active_session_jobs("gpu")
        if busy:
            raise JobError(f"the account's one interactive GPU session is in use by kgx job {busy[0]['id']} "
                           f"(started {busy[0].get('started_at') or busy[0]['created']}). Wait for it, cancel it "
                           "(kgx cancel), or queue in Kaggle's batch queue with mode batch (waits can be "
                           "hours).", code=75)
    be = kapi.backend()
    user = be.username()
    slug = slug_for(spec.name or src.stem)
    ref = f"{user}/{slug}"

    # one active run per kernel: pushing a new version over a running one is refused
    for j in ledger.list_jobs(limit=50, active_only=True):
        if j["ref"] == ref and _refresh(j).get("status") not in kapi.TERMINAL:
            raise JobError(f"job {j['id']} ({ref}) is still {j.get('status') or 'starting'}; wait for it "
                           "or choose another name", code=75)

    quota = be.quota() if kind else None
    if kind:
        check_quota(kind, (timeout_s or 0) / 3600, quota)

    job_id = (time.strftime("%Y%m%d-%H%M%S") + "-" + slug.removeprefix(config.load()["jobs"]["slug_prefix"])
              + "-" + secrets.token_hex(2))
    stage = paths.RUNS / job_id / "push"
    stage.mkdir(parents=True)
    skipped: list[str] = []
    internet = bool(spec.internet)
    if src.is_dir():
        entry = spec.entry or next((e for e in ("main.py", "train.py", "run.py") if (src / e).is_file()), None)
        if not entry or not (src / entry).is_file():
            raise JobError("directory jobs need an entry script (--entry), e.g. train.py", code=64)
        bundle = make_bundle(src)
        if entry not in bundle.files:
            raise JobError(f"entry {entry} is not part of the bundle (ignored by git or excluded?)", code=64)
        skipped = bundle.skipped_secret_names
        if spec.internet is None and "requirements.txt" in bundle.files:
            internet = True  # pip needs it
    else:
        if src.suffix not in (".py", ".ipynb"):
            raise JobError("a single-file job must be a .py script or an .ipynb notebook", code=64)
        if spec.args and src.suffix != ".py":
            raise JobError("arguments are only supported for scripts and directory jobs", code=64)
        scan_secrets(src.parent, [src.name])
    if any(vault.DATASET_SLUG in d.lower() for d in spec.datasets):
        raise JobError("attach secrets with `secrets` / --secret, not as a dataset", code=64)
    secret_names = vault.for_job(spec.secrets, internet)
    data_sources = list(spec.datasets)
    if secret_names:
        data_sources.append(vault.ensure_ready())
    check_hw = bool(shape) and bool(config.load()["jobs"]["strict_hardware"])
    if src.is_dir() or (src.suffix == ".py" and (secret_names or spec.args or check_hw or mode == "session")):
        if not src.is_dir():
            bundle, entry = make_bundle(src.parent, only=[src.name]), src.name
        code_file, kernel_type = f"{slug}.py", "script"
        (stage / code_file).write_text(render_bootstrap(bundle, entry, spec.args, secret_names=secret_names,
                                                        shape=shape))
    elif src.suffix == ".ipynb":
        code_file, kernel_type = src.name, "notebook"
        text = src.read_text()
        (stage / code_file).write_text(notebook_with_prelude(text, secret_names, shape if check_hw else None)
                                       if secret_names or check_hw else text)
    else:
        code_file, kernel_type = src.name, "script"
        shutil.copy2(src, stage / code_file)
    spec = RunSpec(**{**spec.__dict__, "datasets": data_sources})
    meta = kernel_metadata(ref, slug, code_file, kernel_type, shape, internet, spec)
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))

    row = {"id": job_id, "ref": ref, "accelerator": shape or "cpu", "timeout_s": timeout_s,
           "internet": int(internet), "source": str(src), "mode": mode}
    try:
        res = be.push(str(stage), timeout_s, shape, run=(mode == "batch"))
    except Exception as e:  # the library raises for some refusals instead of returning an error
        res = {"error": session._kaggle_message(e) if getattr(e, "response", None) is not None else str(e)}
    if res.get("error") or not res.get("version"):
        error = res.get("error") or "no version returned"
        ledger.add_job({**row, "status": "PUSH_FAILED", "failure": error})
        ledger.audit("run.push_failed", job=job_id, ref=ref, error=error)
        raise _push_refused(error, kind) or JobError(f"push failed: {error}")
    ledger.add_job({**row, "version": res["version"], "url": res.get("url"), "status": "QUEUED",
                    "status_at": ledger.now()})
    out = {"job": job_id, "kernel": ref, "version": res["version"], "url": res.get("url"),
           "accelerator": shape or "cpu", "timeout_s": timeout_s, "internet": internet, "mode": mode}
    if mode == "session":
        try:
            started = session.start(job_id, ref, shape, internet, (stage / code_file).read_text())
        except BaseException as e:
            msg = str(e.args[0] if e.args else e).removeprefix("kgx: ")
            ledger.update_job(job_id, status="ERROR", failure=f"session did not start: {msg}"[:2000],
                              status_at=ledger.now(), finished_at=ledger.now())
            ledger.audit("run.session_failed", job=job_id, ref=ref, error=msg[:300])
            if isinstance(e, session.SessionError):
                raise JobError(msg, code=e.code) from None
            raise
        ledger.update_job(job_id, status="RUNNING", status_at=ledger.now(), started_at=ledger.now(),
                          hardware=started["hardware"])
        session.spawn_supervisor(job_id)
        ledger.audit("run.session_started", job=job_id, ref=ref, accelerator=shape or "cpu",
                     hardware=started["hardware"], ready_s=started["ready_s"], timeout_s=timeout_s)
        out.update(status="RUNNING", hardware=started["hardware"], ready_s=started["ready_s"],
                   session_id=started["session_id"])
    else:
        ledger.audit("run.pushed", job=job_id, ref=ref, version=res["version"], accelerator=shape or "cpu",
                     timeout_s=timeout_s)
        out["status"] = "QUEUED"
        if kind == "gpu":
            out["note"] = ("queued in Kaggle's batch GPU queue, where waits of hours were observed; "
                           "mode session starts a GPU in about a minute")
    if res.get("invalid"):
        out["invalid_sources"] = res["invalid"]
    if secret_names:
        out["secrets_exported"] = secret_names
    if skipped:
        out["skipped_secret_looking_files"] = skipped
    if quota:
        out["quota_before"] = quota.as_dict()
    return out


# ------------------------------------------------------------------ follow-up ----

def _age_s(start: str | None, end: str | None = None) -> int | None:
    if not start:
        return None
    t0 = calendar.timegm(time.strptime(start, "%Y-%m-%dT%H:%M:%SZ"))
    t1 = calendar.timegm(time.strptime(end, "%Y-%m-%dT%H:%M:%SZ")) if end else time.time()
    return max(0, int(t1 - t0))


def status(job_id: str) -> dict[str, Any]:
    j = _refresh(ledger.get_job(job_id))
    j = {**j, **ledger.get_job(j["id"])} if j.get("mode") == "session" else j
    out = {k: j.get(k) for k in ("id", "ref", "version", "url", "mode", "accelerator", "hardware", "timeout_s",
                                 "status", "failure", "created", "started_at", "finished_at", "output_dir")}
    out["mode"] = out["mode"] or "batch"
    out["waited_s"] = _age_s(j.get("created"), j.get("started_at") or j.get("finished_at"))
    if j.get("started_at"):
        out["ran_s"] = _age_s(j["started_at"], j.get("finished_at"))
    if (out["mode"] == "batch" and j.get("status") == "QUEUED" and accel_kind(
            None if j.get("accelerator") == "cpu" else j.get("accelerator")) == "gpu"
            and (out["waited_s"] or 0) > 600):
        out["note"] = ("waiting in Kaggle's batch GPU queue. Kaggle's API cannot cancel a batch run (stop it at "
                       f"{j.get('url') or 'kaggle.com/code'}); new GPU work starts in about a minute with mode "
                       "session (the default)")
    return out


def wait(job_id: str, max_seconds: float, poll: float | None = None) -> dict[str, Any]:
    poll = float(poll or config.load()["jobs"]["poll_seconds"])
    deadline = time.monotonic() + max_seconds
    while True:
        st = status(job_id)
        if st["status"] in kapi.TERMINAL or st["status"] == "PUSH_FAILED" or time.monotonic() >= deadline:
            return st
        time.sleep(max(1.0, min(poll, deadline - time.monotonic())))


def logs(job_id: str, tail_lines: int = 200) -> str:
    j = ledger.get_job(job_id)
    if j.get("mode") == "session":
        local = Path(j["output_dir"]) / (j["ref"].split("/", 1)[1] + ".log") if j.get("output_dir") else None
        if local and local.exists():
            text = local.read_text(errors="replace")
        elif j.get("status") in kapi.TERMINAL:
            text = f"(no log: {j.get('failure') or 'the session ended without one'})"
        else:
            text = session.live_log(j) or "(the job has not written to its log yet)"
    else:
        text = _logs_to_text(kapi.backend().logs(f"{j['ref']}/{j['version']}"))
    lines = text.splitlines()
    return "\n".join(lines[-tail_lines:]) if tail_lines else text


def _logs_to_text(raw: str) -> str:
    """Kaggle returns logs as a JSON list of {stream_name, time, data}; fall back to raw text."""
    try:
        entries = json.loads(raw)
        if isinstance(entries, list):
            return "".join(str(e.get("data", "")) for e in entries if isinstance(e, dict))
    except (ValueError, TypeError):
        pass
    return raw


def pull(job_id: str, dest: str | None = None) -> dict[str, Any]:
    j = _refresh(ledger.get_job(job_id))
    if j.get("status") not in kapi.TERMINAL:
        raise JobError(f"job {j['id']} is {j.get('status')}; outputs are available once it finishes", code=75)
    target = Path(dest).expanduser().resolve() if dest else paths.RUNS / j["id"] / "output"
    target.mkdir(parents=True, exist_ok=True)
    if j.get("mode") == "session":
        have = paths.RUNS / j["id"] / "output"
        if not have.is_dir():
            raise JobError(f"job {j['id']} ended without outputs: {j.get('failure') or 'nothing was saved'}",
                           code=66)
        files = (session.copy_outputs(have, target) if have.resolve() != target
                 else [p.relative_to(have).as_posix() for p in sorted(have.rglob("*")) if p.is_file()])
        ledger.update_job(j["id"], output_dir=str(target))
        ledger.audit("run.pulled", job=j["id"], files=len(files))
        return {"job": j["id"], "status": j.get("status"), "output_dir": str(target), "files": files}
    files = kapi.backend().output(f"{j['ref']}/{j['version']}", str(target))
    ledger.update_job(j["id"], output_dir=str(target))
    ledger.audit("run.pulled", job=j["id"], files=len(files))
    return {"job": j["id"], "status": j.get("status"), "output_dir": str(target),
            "files": [os.path.relpath(f, target) if os.path.isabs(f) else f for f in files]}


def cancel(job_id: str, fetch: bool = False) -> dict[str, Any]:
    """Stop a session job (optionally downloading its outputs first). Kaggle's API has no way to stop a
    batch run: those are stopped in the Kaggle web UI."""
    j = ledger.get_job(job_id)
    if j.get("status") in kapi.TERMINAL or j.get("status") == "PUSH_FAILED":
        return {"job": j["id"], "status": j.get("status"), "cancelled": False, "reason": "already finished"}
    if j.get("mode") != "session":
        raise JobError(f"job {j['id']} is a batch run; Kaggle's API cannot stop batch runs. Stop it in the web UI: "
                       f"{j.get('url') or 'https://www.kaggle.com/work/code'}", code=64)
    files: list[str] = []
    out_dir = None
    if fetch and j.get("operation"):
        try:
            url = session.jupyter_url(j["operation"])
        except session.SessionClosed:
            url = None
        if url:
            out_dir, files = session.collect(j, session.Jupyter(url))
    if j.get("session_id"):
        try:
            session.cancel(j["session_id"])
        except Exception as e:  # already gone is fine
            ledger.audit("run.cancel_warning", job=j["id"], error=str(e)[:200])
    fields: dict[str, Any] = {"status": "CANCEL_ACKNOWLEDGED", "status_at": ledger.now(),
                              "finished_at": ledger.now(), "failure": f"cancelled by {ledger.requester()}"}
    if out_dir:
        fields["output_dir"] = str(out_dir)
    ledger.update_job(j["id"], **fields)
    ledger.audit("run.cancelled", job=j["id"], fetched=len(files))
    return {"job": j["id"], "status": "CANCEL_ACKNOWLEDGED", "cancelled": True, "fetched_files": files,
            "output_dir": str(out_dir) if out_dir else None}


# ------------------------------------------------------------------ datasets ----

def push_dataset(folder: str, name: str, notes: str = "updated by kgx") -> dict[str, Any]:
    src = Path(folder).expanduser().resolve()
    if not src.is_dir():
        raise JobError(f"{src} is not a directory", code=66)
    title = name.strip()
    slug = NAME_RE.sub("-", title.lower()).strip("-")
    if not 6 <= len(title) <= 50 or len(slug) < 3:
        raise JobError("dataset name must be 6-50 characters", code=64)
    entries = sorted(p for p in src.iterdir() if p.name not in EXCLUDE_DIRS and p.name != ".DS_Store")
    secret_names = [p.name for p in entries if SECRET_NAME_RE.search(p.name)]
    if secret_names:
        raise JobError("refusing to upload secret-looking files: " + ", ".join(secret_names), code=65)
    small = [os.path.relpath(os.path.join(d, f), src) for d, dirs, fs in os.walk(src)
             for f in fs if os.path.getsize(os.path.join(d, f)) <= 2_000_000]
    scan_secrets(src, [n for n in small if not SECRET_NAME_RE.search(Path(n).name)])
    if slug == vault.DATASET_SLUG:
        raise JobError("that name is reserved for kgx secrets (kgx secret sync)", code=64)
    be = kapi.backend()
    ref = f"{be.username()}/{slug}"
    (paths.RUNS / "datasets").mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}-", dir=paths.RUNS / "datasets"))
    for p in entries:
        (stage / p.name).symlink_to(p)
    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": ref, "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    if be.dataset_exists(ref):
        res = be.dataset_version(str(stage), notes)
        action = "version"
    else:
        res = be.dataset_create(str(stage))
        action = "create"
    ledger.audit(f"dataset.{action}", ref=ref, error=res.get("error"))
    if res.get("error"):
        raise JobError(f"dataset {action} failed: {res['error']}")
    return {"dataset": ref, "action": action, "private": True, **res}
