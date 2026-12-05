import pytest

from kgx import guard

INCLUDE = ["get_accelerator_quota", "*notebook*", "*dataset*", "*competition*"]


@pytest.mark.parametrize("name", [
    "submit_to_competition", "create_code_competition_submission", "start_competition_submission_upload",
    "authorize", "delete_dataset", "update_competition_submission", "submit_benchmark",
])
def test_submission_and_delete_tools_are_denied_even_if_included(name):
    assert guard.tool_denied(name)
    assert not guard.tool_exposed(name, ["*"], [])


@pytest.mark.parametrize("name", [
    "get_competition_submission", "search_competition_submissions", "download_competition_submission",
    "list_team_public_submissions", "save_notebook", "get_competition",
])
def test_read_tools_are_not_denied(name):
    assert not guard.tool_denied(name)


def test_include_and_exclude_patterns():
    assert guard.tool_exposed("save_notebook", INCLUDE, [])
    assert not guard.tool_exposed("save_notebook", INCLUDE, ["save_*"])
    assert not guard.tool_exposed("list_forums", INCLUDE, [])


def _check(args, **kw):
    opts = {"allow_public": False, "default_timeout_s": 7200, "max_timeout_s": 32400, **kw}
    return guard.check_notebook_request("save_notebook", {"request": args}, **opts)["request"]


def test_public_notebook_refused_unless_allowed():
    with pytest.raises(guard.Refused):
        _check({"isPrivate": False, "hasIsPrivate": True})
    with pytest.raises(guard.Refused):
        _check({"isPrivateNullable": False})
    assert _check({"isPrivate": False}, allow_public=True)["isPrivate"] is False


def test_gpu_run_gets_default_timeout():
    req = _check({"enableGpu": True})
    assert req["sessionTimeoutSeconds"] == 7200 and req["hasSessionTimeoutSeconds"] is True


def test_gpu_run_timeout_cap():
    with pytest.raises(guard.Refused):
        _check({"machineShape": "NvidiaTeslaT4", "sessionTimeoutSeconds": 99999})


def test_cpu_run_untouched():
    assert "sessionTimeoutSeconds" not in _check({"text": "print(1)"})


@pytest.mark.parametrize("req,kind", [
    ({}, None), ({"machineShape": "NvidiaL4"}, "gpu"), ({"machineShapeNullable": "TpuV5E8"}, "tpu"),
    ({"enableTpu": True}, "tpu"), ({"enableGpuNullable": True}, "gpu"), ({"machineShape": "None"}, None),
])
def test_requested_accelerator(req, kind):
    assert guard.requested_accelerator(req) == kind


@pytest.mark.parametrize("argv", [
    ["competitions", "submit", "titanic", "-f", "x.csv", "-m", "m"],
    ["c", "submit", "-f", "x.csv", "-m", "m", "titanic"],
    ["competitions", "launch"],
    ["auth", "print-access-token"],
    ["auth", "login"],
    ["config", "set", "-n", "path", "-v", "/tmp"],
    ["config"],
])
def test_cli_refusals(argv):
    with pytest.raises(guard.Refused):
        guard.check_cli_argv(argv)


@pytest.mark.parametrize("argv", [
    ["kernels", "list", "--mine"], ["competitions", "download", "titanic"], ["config", "view"],
    ["datasets", "status", "a/b"], ["quota"], [],
])
def test_cli_allowed(argv):
    guard.check_cli_argv(argv)


def test_delete_refused_only_for_agents(monkeypatch):
    guard.check_cli_argv(["kernels", "delete", "a/b", "-y"])
    monkeypatch.setenv("CODEX_THREAD_ID", "t")
    with pytest.raises(guard.Refused):
        guard.check_cli_argv(["kernels", "delete", "a/b", "-y"])
