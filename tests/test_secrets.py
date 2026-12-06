import json
import os
import subprocess
import sys

import anyio
import pytest
from mcp import Client

from kgx import guard, jobs, mcpserver, vault
from tests.test_jobs import make_project
from tests.test_mcp import FakeUpstream

VALUE = "hf_" + "x1y2" * 9  # built at runtime: never a literal token in the repo


@pytest.fixture
def stored(backend):
    vault.set_secret("HF_TOKEN", VALUE, verify=False)
    return backend


def test_set_refused_for_agents(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    with pytest.raises(vault.SecretError):
        vault.set_secret("HF_TOKEN", VALUE, verify=False)


def test_names_only_on_disk(stored, tmp_path):
    assert vault.names() == ["HF_TOKEN"]
    from kgx import paths
    for f in paths.STATE.rglob("*"):
        if f.is_file():
            assert VALUE not in f.read_text(errors="ignore"), f


def test_sync_uploads_once_and_cleans_up(stored):
    r = vault.sync(wait_s=0)
    assert r["action"] == "create" and stored.created[0]["files"] == ["dataset-metadata.json", "secrets.json"]
    assert json.loads(stored.created[0]["secrets"]) == {"HF_TOKEN": VALUE}
    assert not os.path.exists(stored.created[0]["folder"])  # temp dir removed
    assert vault.sync(wait_s=0)["action"] == "unchanged"
    vault.set_secret("WANDB_API_KEY", "abc", verify=False)
    assert vault.sync(wait_s=0)["action"] == "version" and stored.versions[0]["delete_old"] is True


def test_for_job_defaults(stored):
    assert vault.for_job(None, internet=True) == ["HF_TOKEN"]
    assert vault.for_job(None, internet=False) == []
    assert vault.for_job([], internet=True) == []
    with pytest.raises(vault.SecretError):
        vault.for_job(["NOPE"], internet=True)


def test_run_attaches_dataset_without_embedding_value(stored, tmp_path):
    res = jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), entry="train.py", internet=True))
    push = stored.pushes[-1]
    assert "tester/kgx-secrets" in push["meta"]["dataset_sources"]
    assert "'HF_TOKEN'" in push["code"] and VALUE not in push["code"]
    assert res["secrets_exported"] == ["HF_TOKEN"]


def test_no_secrets_without_internet_or_opt_out(stored, tmp_path):
    jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), name="a", entry="train.py"))
    jobs.run(jobs.RunSpec(source=str(make_project(tmp_path / "b")), name="b", entry="train.py",
                          internet=True, secrets=[]))
    assert all("tester/kgx-secrets" not in p["meta"]["dataset_sources"] for p in stored.pushes)


def test_bootstrap_exports_secret_to_entry(stored, tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "main.py").write_text("import os, pathlib\n"
                                  "pathlib.Path(os.environ['KGX_OUTPUT_DIR'], 'seen.txt').write_text("
                                  "str(len(os.environ.get('HF_TOKEN', ''))) + os.environ.get('HUGGING_FACE_HUB_TOKEN', '')[:3])\n")
    b = jobs.make_bundle(proj)
    sec = tmp_path / "secrets.json"
    sec.write_text(json.dumps({"HF_TOKEN": VALUE, "OTHER": "nope"}))
    out = tmp_path / "out"
    out.mkdir()
    script = tmp_path / "boot.py"
    script.write_text(jobs.render_bootstrap(b, "main.py", [], src_dir=str(tmp_path / "src"), secret_names=["HF_TOKEN"]))
    env = {**os.environ, "KGX_OUTPUT_DIR": str(out), "KGX_SECRETS_FILE": str(sec), "KGX_SKIP_PIP": "1"}
    r = subprocess.run([sys.executable, "-I", str(script)], env=env, capture_output=True, text=True, check=True)
    assert (out / "seen.txt").read_text() == f"{len(VALUE)}hf_"
    assert VALUE not in r.stdout + r.stderr
    assert not any(VALUE in f.read_text(errors="ignore") for f in out.rglob("*") if f.is_file())


def test_single_script_and_notebook_get_secrets(stored, tmp_path):
    py = tmp_path / "job.py"
    py.write_text("print(1)\n")
    jobs.run(jobs.RunSpec(source=str(py), name="py", internet=True))
    assert stored.pushes[-1]["meta"]["code_file"] == "kgx-py.py" and "_kgx_load_secrets" in stored.pushes[-1]["code"]
    nb = tmp_path / "nb.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["print(2)"], "metadata": {},
                                         "outputs": [], "execution_count": None}], "metadata": {},
                              "nbformat": 4, "nbformat_minor": 5}))
    jobs.run(jobs.RunSpec(source=str(nb), name="nb", internet=True))
    cells = json.loads(stored.pushes[-1]["code"])["cells"]
    assert "_kgx_load_secrets(['HF_TOKEN'])" in "".join(cells[0]["source"]) and cells[1]["source"] == ["print(2)"]


def test_secrets_dataset_is_off_limits(stored, tmp_path):
    with pytest.raises(jobs.JobError):
        jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), entry="train.py", datasets=["tester/kgx-secrets"]))
    d = tmp_path / "d"
    d.mkdir()
    (d / "a.txt").write_text("a")
    with pytest.raises(jobs.JobError):
        jobs.push_dataset(str(d), "kgx secrets")
    with pytest.raises(guard.Refused):
        guard.check_cli_argv(["datasets", "download", "tester/kgx-secrets"])
    up = FakeUpstream()

    async def go():
        async with Client(mcpserver.build_server(up)) as c:
            return await c.call_tool("save_notebook", {"request": {"datasetDataSources": ["tester/KGX-SECRETS"]}})
    r = anyio.run(go)
    assert r.is_error and up.calls == []
