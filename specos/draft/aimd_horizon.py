"""C7: Adaptive AIMD Speculative Horizon Controller k_t."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AIMDHorizonController:
    """TCP-style Additive-Increase / Multiplicative-Decrease horizon controller.

    Expands k on clean commits (high predictability) and halves k immediately on rollbacks
    (chaotic visual canvases or unexpected modals).
    """

    k: int = 3
    k_min: int = 1
    k_max: int = 8
    history: list[int] | None = None

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = [self.k]

    def on_commit(self, committed_m: int, proposed_k: int) -> int:
        if proposed_k > 0 and committed_m >= proposed_k:
            self.k = min(self.k + 1, self.k_max)
        elif committed_m < proposed_k:
            self.k = max(self.k // 2, self.k_min)
        assert self.history is not None
        self.history.append(self.k)
        return self.k

    def on_rollback(self) -> int:
        self.k = max(self.k // 2, self.k_min)
        assert self.history is not None
        self.history.append(self.k)
        return self.k
