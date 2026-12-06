import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kgx import jobs, ledger, paths
from tests.conftest import write_config

FAKE_TOKEN = "KGAT_" + "ab12" * 6  # built at runtime: never a literal credential in the repo


def make_project(tmp_path: Path) -> Path:
    p = tmp_path / "proj"
    (p / "pkg").mkdir(parents=True)
    (p / "train.py").write_text(
        "import os, sys, json, pathlib\n"
        "from pkg.util import twice\n"
        "pathlib.Path('made_here.txt').write_text(json.dumps({'args': sys.argv[1:], 'v': twice(21)}))\n"
        "pathlib.Path(os.environ['KGX_OUTPUT_DIR'], 'direct.txt').write_text('d')\n")
    (p / "pkg" / "__init__.py").write_text("")
    (p / "pkg" / "util.py").write_text("def twice(x):\n    return 2 * x\n")
    (p / ".env").write_text("SECRET=1\n")
    (p / "__pycache__").mkdir()
    (p / "__pycache__" / "x.pyc").write_bytes(b"\0")
    return p


@pytest.mark.parametrize("alias,shape", [("cpu", None), ("t4", "NvidiaTeslaT4"), ("tpu", "TpuV5E8"),
                                         ("NvidiaL4X1", "NvidiaL4X1"), ("GPU", "NvidiaTeslaT4")])
def test_accelerators(alias, shape):
    assert jobs.resolve_accelerator(alias) == shape


def test_unknown_accelerator():
    with pytest.raises(jobs.JobError):
        jobs.resolve_accelerator("p100x9; rm -rf /")


def test_slug():
    assert jobs.slug_for("My Model_v2!") == "kgx-my-model-v2"
    assert jobs.slug_for("???") == "kgx-job"


def test_bundle_skips_secrets_and_caches(tmp_path):
    b = jobs.make_bundle(make_project(tmp_path))
    assert set(b.files) == {"train.py", "pkg/__init__.py", "pkg/util.py"}
    assert b.skipped_secret_names == [".env"]


def test_bundle_refuses_credential_content(tmp_path):
    p = make_project(tmp_path)
    (p / "config.py").write_text(f"TOKEN = '{FAKE_TOKEN}'\n")
    with pytest.raises(jobs.JobError) as e:
        jobs.make_bundle(p)
    assert "config.py" in str(e.value)


def test_bundle_size_cap(tmp_path):
    write_config("\n[jobs]\nmax_bundle_mb = 0.01\n")
    p = make_project(tmp_path)
    (p / "blob.bin").write_bytes(os.urandom(50_000))
    with pytest.raises(jobs.JobError):
        jobs.make_bundle(p)


def test_bootstrap_runs_entry_and_collects_outputs(tmp_path):
    """Execute the generated bootstrap locally, exactly as Kaggle would."""
    b = jobs.make_bundle(make_project(tmp_path))
    src, out = tmp_path / "vm-src", tmp_path / "vm-out"
    out.mkdir()
    script = tmp_path / "boot.py"
    script.write_text(jobs.render_bootstrap(b, "train.py", ["--epochs", "3"], src_dir=str(src)))
    env = {**os.environ, "KGX_OUTPUT_DIR": str(out), "KGX_SKIP_PIP": "1"}
    subprocess.run([sys.executable, "-I", str(script)], check=True, env=env, cwd=tmp_path)
    made = json.loads((out / "made_here.txt").read_text())
    assert made == {"args": ["--epochs", "3"], "v": 42}
    assert (out / "direct.txt").read_text() == "d"
    assert not (out / "train.py").exists()  # shipped source is not copied into the outputs


def test_run_gpu_job_metadata_and_ledger(tmp_path, backend):
    res = jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), name="exp1", entry="train.py",
                                accelerator="t4", hours=1, datasets=["tester/data"]))
    push = backend.pushes[-1]
    meta = push["meta"]
    assert meta["id"] == "tester/kgx-exp1" and meta["is_private"] is True
    assert meta["enable_gpu"] is True and meta["enable_tpu"] is False
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["dataset_sources"] == ["tester/data"]
    assert push["timeout_s"] == 3600 and push["accelerator"] == "NvidiaTeslaT4"
    assert FAKE_TOKEN not in push["code"]
    row = ledger.get_job(res["job"])
    assert row["version"] == 1 and row["timeout_s"] == 3600
    # GPU jobs default to an interactive session: quick-saved, not queued as a batch run
    assert push["run"] is False and row["mode"] == "session" and row["status"] == "RUNNING"
    assert row["hardware"] == "2x Tesla T4" and row["started_at"]
    assert backend.sessions.started[-1]["shape"] == "NvidiaTeslaT4"
    assert backend.sessions.supervised == [res["job"]]


def test_batch_mode_queues_a_run(tmp_path, backend):
    res = jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), name="exp1", entry="train.py",
                                accelerator="t4", hours=1, mode="batch"))
    row = ledger.get_job(res["job"])
    assert backend.pushes[-1]["run"] is True and row["mode"] == "batch" and row["status"] == "QUEUED"
    assert not backend.sessions.started and "batch GPU queue" in res["note"]


def test_run_refused_on_low_quota_pushes_nothing(tmp_path, backend):
    backend.gpu_left = 1.5
    with pytest.raises(jobs.QuotaInsufficient):
        jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), entry="train.py", accelerator="t4", hours=1))
    assert backend.pushes == []
    assert ledger.list_jobs() == []


def test_cpu_job_needs_no_quota(tmp_path, backend):
    backend.gpu_left = 0
    res = jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), entry="train.py"))
    assert res["accelerator"] == "cpu" and res["timeout_s"] is None


def test_second_run_of_active_kernel_refused(tmp_path, backend):
    spec = jobs.RunSpec(source=str(make_project(tmp_path)), name="same", entry="train.py")
    first = jobs.run(spec)
    with pytest.raises(jobs.JobError):
        jobs.run(spec)
    backend.statuses[f"tester/kgx-same/{first['version']}"] = "COMPLETE"
    assert jobs.run(spec)["version"] == 2


def test_push_failure_is_recorded(tmp_path, backend):
    backend.push_error = "invalid dataset"
    with pytest.raises(jobs.JobError):
        jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), name="bad", entry="train.py"))
    assert ledger.list_jobs()[0]["status"] == "PUSH_FAILED"


def test_status_logs_pull(tmp_path, backend):
    res = jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), name="flow", entry="train.py"))
    with pytest.raises(jobs.JobError):
        jobs.pull(res["job"])  # still running
    backend.statuses[f"tester/kgx-flow/{res['version']}"] = "COMPLETE"
    assert jobs.status(res["job"][:12] + res["job"][12:])["status"] == "COMPLETE"
    assert jobs.logs(res["job"]) == "line one\nline two"
    pulled = jobs.pull(res["job"])
    assert pulled["files"] == ["result.txt"]
    assert Path(pulled["output_dir"]).is_relative_to(paths.RUNS)


def test_single_file_job(tmp_path, backend):
    f = tmp_path / "nb.ipynb"
    f.write_text("{}")
    jobs.run(jobs.RunSpec(source=str(f)))
    assert backend.pushes[-1]["meta"]["kernel_type"] == "notebook"


def test_dataset_push_private_and_versioned(tmp_path, backend):
    d = tmp_path / "data"
    d.mkdir()
    (d / "a.csv").write_text("x\n1\n")
    r = jobs.push_dataset(str(d), "my dataset")
    assert r["action"] == "create" and r["private"] is True and r["dataset"] == "tester/my-dataset"
    backend.datasets.add("tester/my-dataset")
    assert jobs.push_dataset(str(d), "my dataset")["action"] == "version"
    (d / "access_token").write_text("x")
    with pytest.raises(jobs.JobError):
        jobs.push_dataset(str(d), "my dataset")
