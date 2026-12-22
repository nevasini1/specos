"""C4: Dual-Graph Online Memory — Positive UI Automaton + Negative Rollback Taboo Graph."""

from __future__ import annotations

from dataclasses import dataclass, field

from specos.models import Action, MicroProgram, MicroStep


@dataclass
class AutomatonEdge:
    state_key: str
    subgoal_pattern: str
    steps: list[MicroStep]
    commits: int = 0
    rollbacks: int = 0


@dataclass
class TabooEntry:
    state_fingerprint: str
    action_signature: str
    reason: str


class DualGraphMemory:
    """Zero-weight continual learning across and within episodes.

    1. Positive Memory (Compiled UI Transition Automaton): promotes repeatedly committed
       sub-trajectories into 0ms / $0 deterministic micro-programs.
    2. Negative Memory (Rollback Taboo Graph): blocks the Intern from re-speculating
       any (state, action) pair that previously triggered a Tier 1 or Tier 2 rollback.
    """

    def __init__(self, promotion_threshold: int = 2) -> None:
        self.promotion_threshold = promotion_threshold
        self._automaton: dict[tuple[str, str], AutomatonEdge] = {}
        self._taboo: dict[str, list[TabooEntry]] = {}
        self.automaton_hits: int = 0
        self.taboo_blocks: int = 0

    def record_commit(self, state_key: str, subgoal_pattern: str, steps: list[MicroStep]) -> None:
        key = (state_key, subgoal_pattern)
        edge = self._automaton.get(key)
        if edge is None:
            self._automaton[key] = AutomatonEdge(
                state_key=state_key,
                subgoal_pattern=subgoal_pattern,
                steps=list(steps),
                commits=1,
            )
        else:
            edge.commits += 1
            edge.steps = list(steps)

    def lookup_automaton(self, state_key: str, subgoal_pattern: str) -> MicroProgram | None:
        edge = self._automaton.get((state_key, subgoal_pattern))
        if edge and edge.commits >= self.promotion_threshold and edge.rollbacks == 0:
            self.automaton_hits += 1
            return MicroProgram(
                subgoal_id=subgoal_pattern,
                steps=list(edge.steps),
                source="ui_automaton",
                draft_latency_ms=0.0,
            )
        return None

    def record_rollback(
        self,
        state_fingerprint: str,
        action: Action,
        reason: str,
        subgoal_pattern: str | None = None,
    ) -> None:
        sig = action.signature()
        entries = self._taboo.setdefault(state_fingerprint, [])
        if not any(e.action_signature == sig for e in entries):
            entries.append(TabooEntry(state_fingerprint, sig, reason))
        if subgoal_pattern:
            edge = self._automaton.get((state_fingerprint, subgoal_pattern))
            if edge:
                edge.rollbacks += 1

    def is_taboo(self, state_fingerprint: str, action: Action) -> bool:
        sig = action.signature()
        blocked = any(e.action_signature == sig for e in self._taboo.get(state_fingerprint, []))
        if blocked:
            self.taboo_blocks += 1
        return blocked

    def get_taboo_hints(self, state_fingerprint: str) -> list[str]:
        return [
            f"AVOID {e.action_signature} (failed earlier: {e.reason})"
            for e in self._taboo.get(state_fingerprint, [])
        ]
