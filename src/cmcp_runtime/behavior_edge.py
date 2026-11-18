"""cMCP as an edge of a behavior-trace run (trace-spec docs/rfcs/behavior-trace.md).

With ``behavior_trace`` configured, the gateway signs a block for each tool call
it decides, each result it receives and each decision it makes after a result,
into the run the wrapper started. The run's settings come from a file the
wrapper writes, never from the agent:

    {"run_id": "sha256:<64 hex>",
     "edge_key": "<base64url Ed25519 private key, 32 bytes>",
     "commitment_key": "<base64url, at least 32 bytes>",
     "blocks": "<path the gateway appends its blocks to>"}

(read by agentrust_trace.edge.load_run_file). Arguments and results enter a block only as commitments under the run's key.
"""

from __future__ import annotations

import logging
import pathlib
from typing import TYPE_CHECKING, Any

from cmcp_runtime.errors import ConfigError

if TYPE_CHECKING:
    from agentrust_trace.edge import RunContext

logger = logging.getLogger(__name__)

#: cMCP's audit decisions that are block decisions. "fault" is an upstream
#: failure, recorded as an error result, and "n/a" is no decision.
_DECISIONS = frozenset({"allow", "deny", "redact", "advisory_deny", "step_up", "defer"})


def block_decision(audit_decision: str | None) -> str | None:
    """The block decision for a cMCP audit decision, or None for none."""
    return audit_decision if audit_decision in _DECISIONS else None


def load_run(path: str | pathlib.Path) -> RunContext:
    """The run file the wrapper wrote for this edge, as a config error if unusable."""
    from agentrust_trace.edge import load_run_file

    try:
        return load_run_file(path)
    except ValueError as exc:
        raise ConfigError(f"behavior_trace run file: {exc}") from exc


class ToolEdge:
    """Writes the cmcp edge's chain for one run.

    ``call`` is called before a call is forwarded, and the gateway refuses the
    call if it raises: an action that cannot be recorded does not happen.
    ``result`` and ``decision`` record what followed; the action already
    happened, so the gateway logs their failures rather than undoing anything.
    """

    def __init__(self, run: RunContext, *, heartbeat_every_blocks: int = 10) -> None:
        from agentrust_trace.edge import Committer, EdgeChain, JsonlSink

        if isinstance(heartbeat_every_blocks, bool) or not isinstance(heartbeat_every_blocks, int) or (
            heartbeat_every_blocks < 1
        ):
            raise ConfigError("behavior_trace heartbeat_every_blocks must be a positive integer")
        self.run_id = run.run_id
        self._commit = Committer(run.commitment_key)
        self._chain = EdgeChain("cmcp", run.edge_key, run_id=run.run_id, sink=JsonlSink(run.blocks))
        self._every = heartbeat_every_blocks
        self._since_heartbeat = 0

    @property
    def tip(self) -> str | None:
        return self._chain.tip

    def call(
        self,
        *,
        tool: str,
        arguments: Any,
        decision: str,
        server: str | None = None,
        rule: str | None = None,
        parents: tuple[str, ...] = (),
    ) -> str:
        """Record one decided call. Returns its block digest."""
        body: dict[str, Any] = {"args": self._commit.json(arguments), "decision": decision}
        provenance: dict[str, str] = {}
        self._name(body, provenance, "tool", tool)
        if server is not None:
            self._name(body, provenance, "server", server)
        if rule is not None:
            self._name(body, provenance, "rule", rule)
        return self._append("tool_call", body, provenance, parents)

    def result(self, *, tool: str, call: str, ok: bool, result: bytes | None = None) -> str:
        """Record what the upstream returned for ``call``, or that it failed."""
        body: dict[str, Any] = {"status": "ok" if ok else "error"}
        if result is not None:
            body["result"] = self._commit.bytes(result)
        provenance: dict[str, str] = {}
        self._name(body, provenance, "tool", tool)
        return self._append("tool_result", body, provenance, (call,))

    def decision(self, *, tool: str, after: str, decision: str, rule: str | None = None) -> str:
        """Record a decision taken after ``after``, such as refusing a response."""
        body: dict[str, Any] = {"decision": decision}
        provenance: dict[str, str] = {}
        self._name(body, provenance, "tool", tool)
        if rule is not None:
            self._name(body, provenance, "rule", rule)
        return self._append("policy_decision", body, provenance, (after,))

    @staticmethod
    def _name(body: dict[str, Any], provenance: dict[str, str], member: str, value: str) -> None:
        from agentrust_trace.edge import identifier

        body[member], hashed = identifier(value)
        if hashed:
            provenance[f"/body/{member}"] = "derived"

    def _append(
        self,
        kind: str,
        body: dict[str, Any],
        provenance: dict[str, str],
        parents: tuple[str, ...],
    ) -> str:
        from agentrust_trace.behavior import block_digest

        block = self._chain.append(kind, body, parents=parents, provenance=provenance or None)
        self._since_heartbeat += 1
        if self._since_heartbeat >= self._every:
            self._since_heartbeat = 0
            # Until edges exchange tips, the one peer known is the wrapper's run_start.
            self._chain.heartbeat({"wrapper": self.run_id})
        return block_digest(block)
