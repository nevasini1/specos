"""Tier 3: Cross-Modal Consensus (`GUI ≡ CLI` Canonical State-Hash Agreement)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from specos.models import Observation


@dataclass
class ConsensusResult:
    agreed: bool
    winning_branch_id: str | None
    canonical_hashes: dict[str, str]
    minimal_diff: str | None = None


class Tier3CrossModalConsensus:
    """Compares canonicalized semantic OS states across independent parallel CoW branches.

    Strips volatile fields (state_id, step counters, timestamps) so GUI and CLI branches that
    produce the exact same semantic workspace files & DOM form values hash identically and
    auto-commit with ZERO CEO calls.
    """

    def canonical_state(self, workspace_dir: Path, obs: Observation) -> dict[str, Any]:
        files_semantic: dict[str, Any] = {}
        for p in sorted(workspace_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(workspace_dir))
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            if rel.endswith(".json"):
                try:
                    files_semantic[rel] = json.loads(raw)
                    continue
                except json.JSONDecodeError:
                    pass
            # Normalize CRLF -> LF and strip trailing whitespace per line
            files_semantic[rel] = "\n".join(line.rstrip() for line in raw.splitlines())

        dom_inputs = dict(sorted(obs.dom_state.get("inputs", {}).items()))
        return {
            "files": files_semantic,
            "dom_inputs": dom_inputs,
            "visual_tag": obs.visual_tag,
        }

    def hash_canonical(self, canonical: dict[str, Any]) -> str:
        blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def evaluate(
        self,
        branches: list[tuple[str, Path, Observation]],
    ) -> ConsensusResult:
        if len(branches) < 2:
            return ConsensusResult(agreed=False, winning_branch_id=None, canonical_hashes={})

        canonicals: dict[str, dict[str, Any]] = {}
        hashes: dict[str, str] = {}
        for bid, ws_dir, obs in branches:
            c = self.canonical_state(ws_dir, obs)
            canonicals[bid] = c
            hashes[bid] = self.hash_canonical(c)

        unique_hashes = set(hashes.values())
        if len(unique_hashes) == 1:
            return ConsensusResult(
                agreed=True,
                winning_branch_id=branches[0][0],
                canonical_hashes=hashes,
            )

        # Build concise 1-line diff between first two disagreeing branches for Tier 4 tie-break
        b0, b1 = branches[0][0], branches[1][0]
        diff_parts: list[str] = []
        c0, c1 = canonicals[b0], canonicals[b1]
        for key in ("files", "dom_inputs", "visual_tag"):
            if c0[key] != c1[key]:
                diff_parts.append(f"{key}: {b0}={c0[key]!r} vs {b1}={c1[key]!r}")
        return ConsensusResult(
            agreed=False,
            winning_branch_id=None,
            canonical_hashes=hashes,
            minimal_diff="; ".join(diff_parts)[:500],
        )
