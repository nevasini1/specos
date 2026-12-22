"""C3: Entropy-Triggered Speculative Tree Forking + Early Branch Pruning."""

from __future__ import annotations

from dataclasses import dataclass

from specos.models import MicroStep


@dataclass
class BranchCandidate:
    branch_id: str
    steps: list[MicroStep]
    survived: bool = True
    prune_reason: str | None = None
    snapshot_id: str | None = None


class EntropyTreeForker:
    """Decides when a draft step has high decision ambiguity and forks B parallel CoW branches.

    Instead of blindly duplicating whole horizons, forks strictly at steps where
    `confidence < entropy_threshold` and candidate `alternatives` exist.
    """

    def __init__(self, entropy_threshold: float = 0.72, max_branches: int = 3) -> None:
        self.entropy_threshold = entropy_threshold
        self.max_branches = max_branches

    def should_fork(self, step: MicroStep) -> bool:
        return bool(step.alternatives) and step.confidence < self.entropy_threshold

    def build_branch_plans(self, remaining_steps: list[MicroStep]) -> list[BranchCandidate]:
        """Splits a micro-program into B parallel branch candidates at its first high-entropy step."""
        if not remaining_steps:
            return []
        head = remaining_steps[0]
        tail = remaining_steps[1:]
        if not self.should_fork(head):
            return [BranchCandidate(branch_id="b0", steps=list(remaining_steps))]

        candidates = [
            BranchCandidate(
                branch_id="b0",
                steps=[MicroStep(action=head.action, guard=head.guard, confidence=head.confidence), *tail],
            )
        ]
        for idx, alt_action in enumerate(head.alternatives[: self.max_branches - 1], start=1):
            candidates.append(
                BranchCandidate(
                    branch_id=f"b{idx}",
                    steps=[MicroStep(action=alt_action, guard=head.guard, confidence=head.confidence), *tail],
                )
            )
        return candidates
