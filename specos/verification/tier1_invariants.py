"""Tier 1: Deterministic OS & NOCA Runtime Invariants (0ms Instant Auto-Prune)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from specos.models import Observation, SideEffectClass, StepOutcome


@dataclass
class InvariantCheckResult:
    ok: bool
    violation: str | None = None
    detail: str = "ok"


class Tier1InvariantGuard:
    """Runs at 0ms after every speculative step inside CoW shadow execution.

    Catches dead clicks (no observable causal effect), unexpected modal/focus hijacks,
    NOCA stale `state_id` rejections, non-zero exit codes, HTTP 4xx/5xx, and corrupted JSON files.
    """

    def check_step(self, outcome: StepOutcome, workspace_dir: Path) -> InvariantCheckResult:
        # 1. Hard controller / NOCA observation-bound error
        if outcome.error:
            return InvariantCheckResult(
                ok=False,
                violation=outcome.error.split(":")[0],
                detail=f"Controller/NOCA error: {outcome.error}",
            )

        # 2. Focus hijack / unexpected modal alert
        if outcome.after_obs.modal_alert and outcome.before_obs.modal_alert != outcome.after_obs.modal_alert:
            return InvariantCheckResult(
                ok=False,
                violation="modal_hijack",
                detail=f"Unexpected modal hijacked focus: {outcome.after_obs.modal_alert}",
            )

        # 3. Causal Effect Check (Dead-Click Detector for mutating actions)
        if outcome.side_effect == SideEffectClass.LOCAL_REV:
            changed = self._has_observable_delta(outcome.before_obs, outcome.after_obs)
            if not changed:
                return InvariantCheckResult(
                    ok=False,
                    violation="dead_click_noop",
                    detail=f"Mutating action {outcome.action.signature()} caused zero OS/DOM/FS delta",
                )

        # 4. Terminal non-zero exit code
        if outcome.after_obs.last_exit_code != 0:
            return InvariantCheckResult(
                ok=False,
                violation="non_zero_exit",
                detail=f"Terminal returned exit code {outcome.after_obs.last_exit_code}",
            )

        # 5. Syntax sanity check on modified JSON files
        for rel, h in outcome.after_obs.file_hashes.items():
            if rel.endswith(".json") and outcome.before_obs.file_hashes.get(rel) != h:
                target = workspace_dir / rel
                if target.is_file():
                    try:
                        json.loads(target.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        return InvariantCheckResult(
                            ok=False,
                            violation="corrupt_json",
                            detail=f"Modified JSON file {rel} is invalid: {exc}",
                        )

        return InvariantCheckResult(ok=True)

    def _has_observable_delta(self, before: Observation, after: Observation) -> bool:
        return (
            before.state_id != after.state_id
            or before.file_hashes != after.file_hashes
            or before.dom_state != after.dom_state
            or before.active_window != after.active_window
            or before.visual_tag != after.visual_tag
        )
