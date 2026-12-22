"""Irreversibility Commit Barrier & External Egress Guard (Module B runtime)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from specos.models import Action, SideEffectClass


class IrreversibilityBarrierError(RuntimeError):
    """Raised if speculative execution attempts to bypass the Irreversibility Commit Barrier."""


@dataclass
class EgressCommitBarrier:
    """Enforces the Zero-Leak Safety Invariant: no EXTERNAL_IRR action runs in speculative mode."""

    speculative_mode: bool = True
    staged_actions: list[Action] = field(default_factory=list)
    executed_external_log: list[dict[str, Any]] = field(default_factory=list)
    blocked_attempts: int = 0

    def intercept(self, action: Action, side_effect: SideEffectClass) -> bool:
        """Returns True if the action is blocked/staged at the Commit Barrier."""
        if side_effect == SideEffectClass.EXTERNAL_IRR and self.speculative_mode:
            self.staged_actions.append(action)
            self.blocked_attempts += 1
            return True
        return False

    def release_and_record(self, action: Action, approved_by: str = "tier4_ceo_gate") -> dict[str, Any]:
        """Executes a verified external action ONLY after exiting speculative mode."""
        if self.speculative_mode:
            raise IrreversibilityBarrierError(
                f"Refused to execute external action {action.signature()} while in speculative mode!"
            )
        entry = {
            "action": action.signature(),
            "channel": action.channel.value,
            "kind": action.kind,
            "params": dict(action.params),
            "approved_by": approved_by,
        }
        self.executed_external_log.append(entry)
        return entry
