"""cMCP as an edge of a behavior-trace run (trace-spec docs/rfcs/behavior-trace.md).

With ``behavior_trace`` configured, the gateway signs a block for each tool call
it decides, each result it receives and each decision it makes after a result,
into the run the wrapper started. The run's settings come from a file the
wrapper writes, never from the agent:

    {"run_id": "sha256:<64 hex>",
     "edge_key": "<base64url Ed25519 private key, 32 bytes>",
     "commitment_key": "<base64url, at least 32 bytes>",
     "blocks": "<path the gateway appends its blocks to>"}

Arguments and results enter a block only as commitments under the run's key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import pathlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cmcp_runtime.errors import ConfigError

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

logger = logging.getLogger(__name__)

#: The block format's identifier rule (behavior-trace RFC section 2.2).
_IDENTIFIER = re.compile(r"[A-Za-z0-9._:/@+-]{1,256}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")

#: cMCP's audit decisions that are block decisions. "fault" is an upstream
#: failure, recorded as an error result, and "n/a" is no decision.
_DECISIONS = frozenset({"allow", "deny", "redact", "advisory_deny", "step_up", "defer"})


def identifier(value: str) -> tuple[str, bool]:
    """``value`` itself when it is a block identifier, else ``sha256:`` of its
    UTF-8 bytes. The flag says it was hashed, which the block labels derived.

    Unkeyed on purpose: tool and server names are not secret, and the same name
    then has the same identifier in every run.
    """
    if _IDENTIFIER.fullmatch(value) and not _DIGEST.fullmatch(value):
        return value, False
    return "sha256:" + hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest(), True


def block_decision(audit_decision: str | None) -> str | None:
    """The block decision for a cMCP audit decision, or None for none."""
    return audit_decision if audit_decision in _DECISIONS else None


@dataclass(frozen=True)
class RunContext:
    """What the wrapper hands the gateway for one run."""

    run_id: str
    edge_key: Ed25519PrivateKey
    commitment_key: bytes
    blocks: pathlib.Path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> RunContext:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        try:
            raw = json.loads(
                pathlib.Path(path).read_text(encoding="utf-8"),
                object_pairs_hook=_unique,
                parse_constant=_no_constant,
            )
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Cannot read behavior_trace run file: {exc}") from exc
        if not isinstance(raw, dict) or set(raw) != {
            "run_id", "edge_key", "commitment_key", "blocks",
        }:
            raise ConfigError(
                "behavior_trace run file must hold exactly run_id, edge_key, "
                "commitment_key and blocks"
            )
        if not isinstance(raw["run_id"], str) or not _DIGEST.fullmatch(raw["run_id"]):
            raise ConfigError("behavior_trace run_id must be sha256:<64 hex>")
        seed = _b64url(raw["edge_key"], "edge_key")
        if len(seed) != 32:
            raise ConfigError("behavior_trace edge_key must be a 32-byte Ed25519 key")
        commitment_key = _b64url(raw["commitment_key"], "commitment_key")
        if len(commitment_key) < 32:
            raise ConfigError("behavior_trace commitment_key must be at least 32 bytes")
        if not isinstance(raw["blocks"], str) or not raw["blocks"]:
            raise ConfigError("behavior_trace blocks must be a path")
        return cls(
            run_id=raw["run_id"],
            edge_key=Ed25519PrivateKey.from_private_bytes(seed),
            commitment_key=commitment_key,
            blocks=pathlib.Path(raw["blocks"]),
        )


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


def _b64url(value: Any, name: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value) or len(value) % 4 == 1:
        raise ConfigError(f"behavior_trace {name} must be unpadded base64url")
    raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode() != value:
        raise ConfigError(f"behavior_trace {name} must be canonical base64url")
    return raw


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON member {key!r}")
        out[key] = value
    return out


def _no_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token}")
