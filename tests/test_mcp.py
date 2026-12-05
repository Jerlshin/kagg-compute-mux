"""The MCP server, end to end in memory, with a fake official Kaggle MCP upstream."""

import json

import anyio
import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent, Tool

from kgx import mcpserver

UPSTREAM_TOOLS = ["submit_to_competition", "create_code_competition_submission", "authorize",
                  "save_notebook", "get_accelerator_quota", "search_content", "list_forums",
                  "get_competition", "get_competition_submission"]


class FakeUpstream:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        return [Tool(name=n, description=n, input_schema={"type": "object"}) for n in UPSTREAM_TOOLS]

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        return CallToolResult(content=[TextContent(type="text", text=f"upstream:{name}")])


def run(coro_fn):
    return anyio.run(coro_fn)


@pytest.fixture
def up():
    return FakeUpstream()


def test_tool_list_is_filtered(up):
    async def go():
        async with Client(mcpserver.build_server(up)) as c:
            return [t.name for t in (await c.list_tools()).tools]
    names = run(go)
    assert {"kgx_run", "kgx_status", "save_notebook", "get_competition", "get_competition_submission"} <= set(names)
    for hidden in ("submit_to_competition", "create_code_competition_submission", "authorize",
                   "search_content", "list_forums"):
        assert hidden not in names


def test_denied_tool_call_never_reaches_upstream(up):
    async def go():
        async with Client(mcpserver.build_server(up)) as c:
            return await c.call_tool("submit_to_competition", {"request": {"competitionName": "x"}})
    r = run(go)
    assert r.is_error and "disabled" in r.content[0].text
    assert up.calls == []


def test_gpu_notebook_gets_timeout_and_quota_check(up, backend):
    async def go(args):
        async with Client(mcpserver.build_server(up)) as c:
            return await c.call_tool("save_notebook", {"request": args})
    r = anyio.run(go, {"slug": "tester/x", "enableGpu": True})
    assert not r.is_error
    assert up.calls[-1][1]["request"]["sessionTimeoutSeconds"] == 7200
    backend.gpu_left = 2.0
    r = anyio.run(go, {"slug": "tester/x", "enableGpu": True})
    assert r.is_error and "quota is insufficient" in r.content[0].text
    assert len(up.calls) == 1


def test_public_notebook_refused(up):
    async def go():
        async with Client(mcpserver.build_server(up)) as c:
            return await c.call_tool("save_notebook", {"request": {"isPrivate": False}})
    r = run(go)
    assert r.is_error and up.calls == []


def test_local_status_and_relative_path_refusal(up, backend):
    async def go():
        async with Client(mcpserver.build_server(up)) as c:
            s = await c.call_tool("kgx_status", {})
            bad = await c.call_tool("kgx_run", {"source": "relative/path"})
            return s, bad
    s, bad = run(go)
    data = json.loads(s.content[0].text)
    assert data["account"]["username"] == "tester" and data["quota"]["gpu"]["remaining_h"] == 30.0
    assert bad.is_error and "absolute path" in bad.content[0].text


def test_upstream_outage_keeps_local_tools(backend):
    class Down(FakeUpstream):
        async def list_tools(self):
            raise ConnectionError("down")

    async def go():
        async with Client(mcpserver.build_server(Down())) as c:
            return [t.name for t in (await c.list_tools()).tools]
    assert set(run(go)) == mcpserver.LOCAL_NAMES


def test_jobs_are_attributed_to_the_mcp_client(up, backend, tmp_path):
    from kgx import ledger
    f = tmp_path / "job.py"
    f.write_text("print(1)\n")

    async def go():
        async with Client(mcpserver.build_server(up)) as c:
            return await c.call_tool("kgx_run", {"source": str(f), "name": "attr"})
    r = run(go)
    assert not r.is_error, r.content[0].text
    assert ledger.list_jobs()[0]["requested_by"] == "mcp:mcp"  # mcp.Client identifies itself as "mcp"
