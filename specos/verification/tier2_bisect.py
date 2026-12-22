"""Tier 2: Optimistic End-State Verification + O(log k) CoW `git bisect` Fault Isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from specos.models import Observation, Subgoal


@dataclass
class BisectResult:
    all_valid: bool
    committed_prefix_m: int
    first_bad_index: int | None  # 1-based step index that broke state, or None if all_valid
    checks_used: int
    checked_indices: list[int]
    reason: str


SingleStateVerifierFn = Callable[[Subgoal, Observation, int], tuple[bool, str]]


class Tier2EndStateBisector:
    """Eliminates multi-frame VLM filmstrip noise via Optimistic End-State + CoW `git bisect`.

    Step 1: Verify ONLY the single final state s_k (1 clean frame, zero intermediate noise).
            If s_k passes -> commit all k steps in 1 check!
    Step 2: Only if s_k fails -> run binary search (`git bisect`) across saved CoW snapshots
            [s_0, s_1, ..., s_k] in O(log2 k) crisp single-frame checks to pinpoint the exact
            longest valid prefix m and exact first broken step m+1.
    """

    def verify_or_bisect(
        self,
        subgoal: Subgoal,
        observations: list[Observation],
        verify_fn: SingleStateVerifierFn,
    ) -> BisectResult:
        """`observations` has length k + 1: [s_0 (pre-chunk base), s_1, ..., s_k]."""
        k = len(observations) - 1
        if k <= 0:
            return BisectResult(
                all_valid=True,
                committed_prefix_m=0,
                first_bad_index=None,
                checks_used=0,
                checked_indices=[],
                reason="empty_chunk",
            )

        checked: list[int] = [k]
        ok_end, reason_end = verify_fn(subgoal, observations[k], k)
        if ok_end:
            return BisectResult(
                all_valid=True,
                committed_prefix_m=k,
                first_bad_index=None,
                checks_used=1,
                checked_indices=checked,
                reason=f"optimistic_end_state_pass:{reason_end}",
            )

        # s_0 is committed base (assumed valid); s_k is bad -> bisect in O(log2 k)
        lo, hi = 0, k
        last_bad_reason = reason_end
        while hi - lo > 1:
            mid = (lo + hi) // 2
            checked.append(mid)
            ok_mid, reason_mid = verify_fn(subgoal, observations[mid], mid)
            if ok_mid:
                lo = mid
            else:
                hi = mid
                last_bad_reason = reason_mid

        return BisectResult(
            all_valid=False,
            committed_prefix_m=lo,
            first_bad_index=hi,
            checks_used=len(checked),
            checked_indices=checked,
            reason=f"bisected_bad_step_{hi}:{last_bad_reason}",
        )
