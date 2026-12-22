"""Core typed data models shared across SpecOS drafting, CoW execution, and 5-Tier verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Channel(str, Enum):
    COMPUTER = "computer"
    BROWSER = "browser"
    TERMINAL = "terminal"


class SideEffectClass(str, Enum):
    READ = "READ"
    LOCAL_REV = "LOCAL_REV"
    EXTERNAL_IRR = "EXTERNAL_IRR"


class VerificationTier(str, Enum):
    TIER0_CONTRACT = "tier0_contract"
    TIER1_INVARIANT = "tier1_invariant"
    TIER2_ENDSTATE = "tier2_endstate"
    TIER2_BISECT = "tier2_bisect"
    TIER3_CONSENSUS = "tier3_consensus"
    TIER4_CEO_GATE = "tier4_ceo_gate"
    NAIVE_FILMSTRIP = "naive_filmstrip"


@dataclass(frozen=True)
class Action:
    """Single atomic operation routed through NOCA's computer, browser, or terminal controllers."""

    channel: Channel
    kind: str  # e.g. click, type, key, run_cmd, write_file, navigate, post_request, click_dom
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    # Optional NOCA observation binding
    expected_state_id: str | None = None

    def signature(self) -> str:
        items = sorted((k, repr(v)) for k, v in self.params.items())
        return f"{self.channel.value}:{self.kind}({','.join(f'{k}={v}' for k, v in items)})"


@dataclass
class MicroGuard:
    """Inline fast expectation checked locally after each step of a C1 micro-program."""

    kind: str  # state_changed | exit_code_zero | no_modal | file_exists | dom_contains | window_title
    target: str = ""
    expected: Any = None


@dataclass
class MicroStep:
    """One guarded step inside a C1 1-call micro-program."""

    action: Action
    guard: MicroGuard | None = None
    confidence: float = 0.95
    alternatives: list[Action] = field(default_factory=list)


@dataclass
class MicroProgram:
    """Guarded k-step speculative micro-program emitted in a single draft call (or automaton hit)."""

    subgoal_id: str
    steps: list[MicroStep]
    source: str = "fast_draft"  # fast_draft | ui_automaton | lowered_cli | ceo_fix
    draft_latency_ms: float = 0.0
    channel_lowered: bool = False


@dataclass
class ContractPredicate:
    """Tier 0 machine-checkable OS/DOM/FS assertion synthesized upfront by the Planner."""

    kind: str  # csv_cell | file_exists | file_clean | json_path | file_contains | dom_value | exit_code | window_title
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class StrategicBlueprint:
    """C5: ~100-token upfront strategic blueprint handed from CEO to Smart Intern."""

    preferred_channels: dict[str, Channel] = field(default_factory=dict)
    landmines: list[str] = field(default_factory=list)
    ui_landmarks: list[str] = field(default_factory=list)


@dataclass
class Subgoal:
    """A single decomposed milestone in a task plan."""

    id: str
    description: str
    contracts: list[ContractPredicate] = field(default_factory=list)
    requires_external_commit: bool = False
    semantic_visual_only: bool = False
    consensus_eligible: bool = False


@dataclass
class Observation:
    """Unified NOCA-style state snapshot across desktop A11y, browser DOM, and terminal FS."""

    state_id: str
    active_window: str
    modal_alert: str | None
    a11y_nodes: list[dict[str, Any]]
    dom_state: dict[str, Any]
    last_exit_code: int
    last_stdout: str
    last_stderr: str
    file_hashes: dict[str, str]
    external_log: list[dict[str, Any]] = field(default_factory=list)
    visual_tag: str = ""

    def fingerprint(self) -> str:
        nodes = ",".join(
            f"{n.get('role')}:{n.get('name')}" for n in self.a11y_nodes[:12]
        )
        return f"{self.active_window}|{self.modal_alert or 'ok'}|{nodes}|{self.dom_state.get('url', '')}"


@dataclass
class StepOutcome:
    """Recorded execution trace of one speculative step inside a CoW shadow state."""

    step_index: int
    action: Action
    side_effect: SideEffectClass
    before_obs: Observation
    after_obs: Observation
    snapshot_id: str
    exec_ms: float
    blocked_at_barrier: bool = False
    error: str | None = None


@dataclass
class CommitTicket:
    """Tier 4 clean-payload approval ticket presented to the CEO at an Irreversibility Commit Barrier."""

    subgoal: str
    verified_local_facts: list[str]
    staged_action: Action
    payload_preview: dict[str, Any]
    branch_diff: str | None = None


@dataclass
class TraceEvent:
    """Structured timeline event for benchmark metrics and interactive visualization."""

    t_ms: float
    event_type: str
    subgoal_id: str
    detail: str
    tier: str | None = None
    branch_id: str = "main"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    """Complete benchmark result of running one task under a given policy/ablation."""

    scenario_id: str
    config_name: str
    success: bool
    partial_credit: float
    simulated_wall_ms: float
    real_exec_ms: float
    ceo_calls: int
    draft_calls: int
    automaton_hits: int
    committed_steps: int
    rolled_back_steps: int
    rollbacks: int
    rollback_overhead_ms: float
    irreversible_leaks: int
    tier_counts: dict[str, int] = field(default_factory=dict)
    traces: list[TraceEvent] = field(default_factory=list)
