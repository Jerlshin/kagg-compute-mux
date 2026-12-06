import pytest

from kgx import guard, jobs
from tests.test_jobs import make_project

FREE = ["NvidiaTeslaT4", "NvidiaL4", "NvidiaL4X1", "TpuV5E8", "TpuV6E8"]


@pytest.mark.parametrize("acc", ["a100", "h100", "rtxpro6000", "NvidiaTeslaP100"])
def test_billed_or_unlisted_shapes_are_refused_before_anything_is_pushed(backend, tmp_path, acc):
    with pytest.raises(jobs.JobError) as e:
        jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), entry="train.py", accelerator=acc, hours=1))
    assert e.value.code == 77 and "allowed_shapes" in str(e.value)
    assert backend.pushes == []


@pytest.mark.parametrize("acc", ["t4", "l4", "l4x1", "tpu", "v6e8", "cpu"])
def test_free_shapes_run(backend, tmp_path, acc):
    jobs.run(jobs.RunSpec(source=str(make_project(tmp_path)), entry="train.py", accelerator=acc, hours=1))
    assert len(backend.pushes) == 1


def test_proxied_notebook_shape_checked():
    req = {"request": {"machineShape": "NvidiaH100", "enableGpu": True}}
    with pytest.raises(guard.Refused):
        guard.check_notebook_request("save_notebook", req, allow_public=False, default_timeout_s=3600,
                                     max_timeout_s=9 * 3600, allowed_shapes=FREE)
    ok = guard.check_notebook_request("save_notebook", {"request": {"machineShape": "NvidiaL4"}},
                                      allow_public=False, default_timeout_s=3600, max_timeout_s=9 * 3600,
                                      allowed_shapes=FREE)
    assert ok["request"]["sessionTimeoutSeconds"] == 3600


def test_agents_may_delete_only_kgx_created_resources(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    guard.check_cli_argv(["kernels", "delete", "me/kgx-smoke", "-y"])
    guard.check_cli_argv(["datasets", "delete", "me/kgx-run-data", "-y"])
    for argv in (["kernels", "delete", "me/my-notebook"], ["datasets", "delete", "me/raw-data"],
                 ["models", "delete", "me/kgx-model"], ["datasets", "delete", "me/kgx-secrets"],
                 ["kernels", "delete"]):
        with pytest.raises(guard.Refused):
            guard.check_cli_argv(argv)
