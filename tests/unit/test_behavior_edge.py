"""cMCP as the cmcp edge of a behavior-trace run: what it signs, and when."""

from __future__ import annotations

import base64
import json
import pathlib
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from agentrust_trace import behavior, key_to_jwk
from agentrust_trace.edge import Committer, new_commitment_key, read_jsonl, start_run
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from cmcp_runtime.audit.chain import AuditChain
from cmcp_runtime.behavior_edge import RunContext, ToolEdge, block_decision, identifier
from cmcp_runtime.config import AttestationConfig, Config, EnforcementMode, load_config
from cmcp_runtime.errors import ConfigError, UpstreamToolError
from cmcp_runtime.session.state import SessionState
from tests.unit.conftest import wire_mock_gateway
from tests.unit.test_mcp_proxy import _make_catalog, _make_evaluator
from tests.unit.test_startup import _minimal_setup


class Recorder(list):
    def __call__(self, block: dict[str, Any]) -> None:
        self.append(block)


class Run:
    """A wrapper chain and the cmcp edge of one run, as the wrapper would set them up."""

    def __init__(self, tmp_path: pathlib.Path, *, every: int = 100) -> None:
        self.wrapper_key = Ed25519PrivateKey.generate()
        self.edge_key = Ed25519PrivateKey.generate()
        self.commitment_key = new_commitment_key()
        self.wrapper_blocks = Recorder()
        self.wrapper = start_run(self.wrapper_key, sink=self.wrapper_blocks)
        self.blocks_path = tmp_path / "cmcp.jsonl"
        self.context = RunContext(
            run_id=self.wrapper.run_id,
            edge_key=self.edge_key,
            commitment_key=self.commitment_key,
            blocks=self.blocks_path,
        )
        self.edge = ToolEdge(self.context, heartbeat_every_blocks=every)

    def edge_blocks(self) -> list[dict[str, Any]]:
        return read_jsonl(self.blocks_path) if self.blocks_path.exists() else []

    def verify(self) -> dict[str, Any]:
        self.wrapper.append("run_end", {"outcome": "completed"})
        pinned = {"wrapper": [key_to_jwk(self.wrapper_key)], "cmcp": [key_to_jwk(self.edge_key)]}
        return behavior.verify_run(list(self.wrapper_blocks) + self.edge_blocks(), pinned)


def _proxy(run: Run, *, evaluator=None, mode=EnforcementMode.ENFORCING, tools=("test.tool",), **gateway):
    from cmcp_runtime.mcp.proxy import CMCPProxy

    cfg = Config()
    cfg.attestation = AttestationConfig(enforcement_mode=mode)
    with patch("cmcp_runtime.mcp.proxy.MCPGateway"), patch("cmcp_runtime.mcp.proxy.MCPResponseScanner"):
        proxy = CMCPProxy(
            _make_catalog(*tools),
            evaluator or _make_evaluator(),
            SessionState(session_id="sess-001"),
            AuditChain("sess-001"),
            cfg,
            attestation_platform="software-only",
            behavior_edge=run.edge,
        )
    wire_mock_gateway(proxy, **gateway)
    return proxy


def _kinds(blocks: list[dict[str, Any]]) -> list[str]:
    return [b["kind"] for b in blocks]


# ── What each outcome signs ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_allowed_call_signs_the_call_then_its_result(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run, response_text="the answer")
    result = await proxy.call_tool("c1", "test.tool", {"q": "hello"})
    assert result.allowed
    call, outcome = run.edge_blocks()
    committer = Committer(run.commitment_key)
    assert call["kind"] == "tool_call"
    assert call["body"] == {
        "tool": "test.tool",
        "args": committer.json({"q": "hello"}),
        "decision": "allow",
        "server": identifier("https://test.example.com/mcp")[0],
    }
    assert outcome["kind"] == "tool_result"
    assert outcome["body"] == {"tool": "test.tool", "status": "ok", "result": committer.bytes(b"the answer")}
    assert outcome["parents"] == [behavior.block_digest(call)]
    assert run.verify() == {"classification": "verified", "codes": []}


@pytest.mark.asyncio
async def test_a_call_refused_by_policy_signs_only_the_refusal(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run, evaluator=_make_evaluator(allow=False))
    result = await proxy.call_tool("c1", "test.tool", {"q": "x"})
    assert not result.allowed
    proxy._forward_to_upstream.assert_not_awaited()
    [call] = run.edge_blocks()
    assert call["kind"] == "tool_call" and call["body"]["decision"] == "deny"
    assert "rule" in call["body"]
    assert call["body"]["server"] == identifier("https://test.example.com/mcp")[0]
    # A refusal commits to what the agent asked for, not to nothing.
    assert call["body"]["args"] == Committer(run.commitment_key).json({"q": "x"})
    assert run.verify()["classification"] == "verified"


@pytest.mark.asyncio
async def test_an_unknown_tool_is_recorded_as_refused(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run)
    await proxy.call_tool("c1", "not.in.catalog", {})
    [call] = run.edge_blocks()
    assert call["body"]["tool"] == "not.in.catalog" and call["body"]["decision"] == "deny"


@pytest.mark.asyncio
async def test_an_upstream_failure_is_an_error_result(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run)
    proxy._forward_to_upstream = AsyncMock(side_effect=UpstreamToolError("boom"))
    result = await proxy.call_tool("c1", "test.tool", {})
    assert not result.allowed
    call, outcome = run.edge_blocks()
    assert call["body"]["decision"] == "allow"
    assert outcome["body"] == {"tool": "test.tool", "status": "error"}
    assert run.verify()["classification"] == "verified"


@pytest.mark.asyncio
async def test_a_response_refused_after_it_arrived_records_both(tmp_path):
    """The tool ran and answered; the gateway then refused the answer."""
    run = Run(tmp_path)
    proxy = _proxy(run, response_text="x" * 64)
    proxy._config.max_response_size_bytes = 8
    result = await proxy.call_tool("c1", "test.tool", {})
    assert not result.allowed
    call, outcome, decided = run.edge_blocks()
    assert _kinds([call, outcome, decided]) == ["tool_call", "tool_result", "policy_decision"]
    assert outcome["body"]["status"] == "ok"
    assert decided["body"] == {"tool": "test.tool", "decision": "deny", "rule": "response_size_exceeded"}
    assert decided["parents"] == [behavior.block_digest(outcome)]
    assert run.verify()["classification"] == "verified"


@pytest.mark.asyncio
async def test_an_advisory_deny_is_recorded_once(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run, evaluator=_make_evaluator(would_deny=True), mode=EnforcementMode.ADVISORY)
    result = await proxy.call_tool("c1", "test.tool", {})
    assert result.allowed
    blocks = run.edge_blocks()
    assert _kinds(blocks) == ["tool_call", "tool_result"]
    assert blocks[0]["body"]["decision"] == "advisory_deny"


@pytest.mark.asyncio
async def test_a_call_that_cannot_be_recorded_does_not_happen(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run)

    def broken(_block):
        raise OSError("disk full")

    run.edge._chain._sink = broken
    result = await proxy.call_tool("c1", "test.tool", {"q": "x"})
    assert not result.allowed and result.deny_reason == "behavior_trace_unrecorded"
    proxy._forward_to_upstream.assert_not_awaited()
    entry = proxy._audit.entries[-1]
    assert entry.policy_decision == "deny"
    assert entry.policy_rule_matched == "behavior_trace:unrecorded"


@pytest.mark.asyncio
async def test_a_result_that_cannot_be_recorded_is_logged_not_undone(tmp_path, caplog):
    run = Run(tmp_path)
    proxy = _proxy(run)
    real = run.edge.result

    def broken(**kwargs):
        raise OSError("disk full")

    run.edge.result = broken
    result = await proxy.call_tool("c1", "test.tool", {})
    assert result.allowed  # the upstream already ran; the record is what is missing
    assert "could not record the result" in caplog.text
    run.edge.result = real


@pytest.mark.asyncio
async def test_a_tool_name_that_is_not_an_identifier_is_hashed_and_labelled(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run, tools=("écho",))
    await proxy.call_tool("c1", "écho", {})
    call = run.edge_blocks()[0]
    assert call["body"]["tool"] == identifier("écho")[0]
    assert call["body"]["tool"].startswith("sha256:")
    assert call["provenance"]["/body/tool"] == "derived"
    assert run.verify()["classification"] == "verified"


@pytest.mark.asyncio
async def test_many_calls_keep_one_chain_with_heartbeats(tmp_path):
    run = Run(tmp_path, every=4)
    proxy = _proxy(run)
    for i in range(10):
        await proxy.call_tool(f"c{i}", "test.tool", {"i": i})
    blocks = run.edge_blocks()
    assert [b["seq"] for b in blocks] == list(range(len(blocks)))
    beats = [b for b in blocks if b["kind"] == "heartbeat"]
    assert len(beats) == 5 and all(b["body"]["peers"] == {"wrapper": run.wrapper.run_id} for b in beats)
    assert run.verify()["classification"] == "verified"


@pytest.mark.asyncio
async def test_equal_arguments_commit_equally_within_a_run(tmp_path):
    run = Run(tmp_path)
    proxy = _proxy(run)
    await proxy.call_tool("c1", "test.tool", {"a": 1, "b": "x"})
    await proxy.call_tool("c2", "test.tool", {"b": "x", "a": 1.0})
    first, _, second, _ = run.edge_blocks()
    assert first["body"]["args"] == second["body"]["args"]


# ── Pieces ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name, hashed",
    [
        ("search", False),
        ("mcp:server/tool@v1+x", False),
        ("écho", True),
        ("my tool", True),
        ("a#b", True),
        ("x" * 257, True),
        ("", True),
        ("sha256:" + "a" * 64, True),  # never mistaken for a hashed name
    ],
)
def test_identifier(name: str, hashed: bool):
    value, was_hashed = identifier(name)
    assert was_hashed is hashed
    assert value == name if not hashed else value.startswith("sha256:") and len(value) == 71


def test_block_decision_maps_the_audit_vocabulary():
    for same in ("allow", "deny", "redact", "advisory_deny", "step_up", "defer"):
        assert block_decision(same) == same
    for none in ("fault", "n/a", None, "other"):
        assert block_decision(none) is None


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _run_file(tmp_path: pathlib.Path, **overrides: Any) -> pathlib.Path:
    key = Ed25519PrivateKey.generate().private_bytes_raw()
    doc = {
        "run_id": "sha256:" + "1" * 64,
        "edge_key": _b64(key),
        "commitment_key": _b64(new_commitment_key()),
        "blocks": str(tmp_path / "blocks.jsonl"),
        **overrides,
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps({k: v for k, v in doc.items() if v is not ...}), encoding="utf-8")
    return path


def test_run_context_loads_a_good_run_file(tmp_path):
    run = RunContext.load(_run_file(tmp_path))
    assert run.run_id == "sha256:" + "1" * 64 and len(run.commitment_key) == 32


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"run_id": "sha256:xyz"}, "run_id"),
        ({"edge_key": "AAAA"}, "32-byte"),
        ({"edge_key": "AB"}, "canonical"),
        ({"edge_key": 7}, "base64url"),
        ({"commitment_key": _b64(b"short")}, "at least 32"),
        ({"blocks": ""}, "path"),
        ({"blocks": ...}, "exactly"),
        ({"extra": 1}, "exactly"),
    ],
)
def test_run_context_refuses_a_bad_run_file(tmp_path, overrides, message):
    with pytest.raises(ConfigError, match=message):
        RunContext.load(_run_file(tmp_path, **overrides))


@pytest.mark.parametrize("text", ['{"run_id": "a", "run_id": "b"}', '{"x": NaN}', "not json"])
def test_run_context_reads_its_file_strictly(tmp_path, text):
    path = tmp_path / "run.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="Cannot read"):
        RunContext.load(path)
    with pytest.raises(ConfigError, match="Cannot read"):
        RunContext.load(tmp_path / "missing.json")


@pytest.mark.parametrize("every", [0, -1, True, "3"])
def test_tool_edge_refuses_a_bad_heartbeat_setting(tmp_path, every):
    with pytest.raises(ConfigError, match="heartbeat_every_blocks"):
        ToolEdge(RunContext.load(_run_file(tmp_path)), heartbeat_every_blocks=every)


@pytest.mark.parametrize(
    "section, message",
    [
        ({"run_file": "run.json"}, None),
        ({"run_file": "run.json", "heartbeat_every_blocks": 3}, None),
        ([], "must be a mapping"),
        ({}, "run_file"),
        ({"run_file": ""}, "run_file"),
        ({"run_file": "r", "heartbeat_every_blocks": 0}, "positive integer"),
        ({"run_file": "r", "extra": 1}, "Unknown behavior_trace key"),
    ],
)
def test_config_section(tmp_path, section, message):
    import yaml

    path = tmp_path / "cmcp-config.yaml"
    path.write_text(yaml.safe_dump({"behavior_trace": section}), encoding="utf-8")
    if message is None:
        assert load_config(str(path)).behavior_trace.run_file == section["run_file"]
    else:
        with pytest.raises(ConfigError, match=message):
            load_config(str(path))


def test_without_the_section_there_is_no_edge(tmp_path):
    path = tmp_path / "cmcp-config.yaml"
    path.write_text("{}", encoding="utf-8")
    assert load_config(str(path)).behavior_trace is None


# ── Startup ──────────────────────────────────────────────────────────────────


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """A dev-mode gateway config; returns a function that adds behavior_trace."""
    import cmcp_runtime.config as config_module

    monkeypatch.setenv("CMCP_DEV_MODE", "1")
    monkeypatch.setattr(config_module, "DEV_MODE", True)

    def make(run_file: pathlib.Path | None) -> str:
        extra = (
            f"behavior_trace:\n  run_file: {run_file}\n  heartbeat_every_blocks: 5\n"
            if run_file is not None
            else ""
        )
        return str(_minimal_setup(tmp_path, extra))

    return make


def test_startup_opens_the_runs_edge(gateway, tmp_path):
    from cmcp_runtime.startup import run_startup

    ctx = run_startup(gateway(_run_file(tmp_path)))
    assert isinstance(ctx.behavior_edge, ToolEdge)
    assert ctx.behavior_edge.run_id == "sha256:" + "1" * 64


def test_startup_without_the_section_has_no_edge(gateway):
    from cmcp_runtime.startup import run_startup

    assert run_startup(gateway(None)).behavior_edge is None


@pytest.mark.parametrize("problem", ["missing", "bad"])
def test_startup_refuses_a_run_it_cannot_record(gateway, tmp_path, caplog, problem):
    from cmcp_runtime.startup import run_startup

    run_file = tmp_path / "missing.json" if problem == "missing" else _run_file(tmp_path, run_id="x")
    config = gateway(run_file)
    with caplog.at_level("CRITICAL"), pytest.raises(SystemExit) as exc:
        run_startup(config)
    assert exc.value.code == 1
    assert "BEHAVIOR_TRACE_UNAVAILABLE" in caplog.text
