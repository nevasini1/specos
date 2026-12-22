"""C6: Pipelined Lookahead Speculation (Zero-Idle CPU Pipelining).

While Chunk N is waiting on a slow Tier 2 or Tier 4 CEO verification call, SpecOS
optimistically spawns a lookahead CoW overlay on top of Chunk N's end state and drafts/runs
Chunk N+1 concurrently. If Chunk N commits, Chunk N+1 is immediately ready (hiding latency);
if Chunk N rolls back, the lookahead overlay is discarded in <50ms.
"""

from __future__ import annotations

from dataclasses import dataclass

from specos.models import MicroProgram


@dataclass
class LookaheadBuffer:
    subgoal_id: str
    base_snapshot_id: str
    end_snapshot_id: str
    program: MicroProgram
    work_ms: float
    valid: bool = True


class PipelinedLookahead:
    """Tracks overlapped lookahead speculation and computes hidden latency savings."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.pending: LookaheadBuffer | None = None
        self.hits: int = 0
        self.discards: int = 0
        self.hidden_ms: float = 0.0

    def stage(self, buf: LookaheadBuffer) -> None:
        self.pending = buf

    def consume_if_matches(self, subgoal_id: str, committed_snapshot_id: str, verify_window_ms: float) -> LookaheadBuffer | None:
        if not self.enabled or self.pending is None:
            return None
        buf = self.pending
        self.pending = None
        if buf.subgoal_id == subgoal_id and buf.base_snapshot_id == committed_snapshot_id and buf.valid:
            self.hits += 1
            # Overlap hides up to the verification window duration
            self.hidden_ms += min(buf.work_ms, verify_window_ms)
            return buf
        self.discards += 1
        return None

    def discard(self) -> None:
        if self.pending is not None:
            self.pending = None
            self.discards += 1
