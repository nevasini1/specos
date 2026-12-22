"""Typed Trace IR, Parameterized Slot Lifting, and Inline Cache Shape Guards for SpecOS-JIT."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from specos.models import Action, Channel, ContractPredicate


class JITTier(str, Enum):
    INTERPRETER = "INTERPRETER"          # Tier 1: Frontier VLM (cold)
    BASELINE_JIT = "BASELINE_JIT"        # Tier 2: Speculative Smart Intern + CoW (warm)
    OPTIMIZING_JIT = "OPTIMIZING_JIT"    # Tier 3: Compiled $0 native OS bytecode (hot)


@dataclass(frozen=True)
class ShapeGuard:
    """V8-style runtime guard embedded before a compiled JIT bytecode instruction.

    If ANY guard fails at runtime (UI drifted, button renamed, modal popped up, file schema changed),
    SpecOS-JIT triggers an instant CoW rollback + De-optimization bailout (OSR).
    """

    guard_id: str
    kind: str  # ui_element_present | no_modal | window_matches | file_exists | not_external_irr
    target: str = ""
    expected: Any = None

    def materialize(self, bindings: dict[str, Any]) -> "ShapeGuard":
        return ShapeGuard(
            guard_id=self.guard_id,
            kind=self.kind,
            target=_substitute(self.target, bindings),
            expected=_substitute(self.expected, bindings),
        )


@dataclass
class TraceOp:
    """Single parameterized instruction in a compiled SpecOS-JIT trace."""

    ip: int
    channel: Channel
    kind: str
    params_template: dict[str, Any]  # Values may contain "{slot_name}" placeholders
    guards: list[ShapeGuard] = field(default_factory=list)
    description: str = ""

    def materialize(self, bindings: dict[str, Any]) -> Action:
        """Substitutes runtime slot bindings (e.g., {quarter}, {amount}) into a concrete Action."""
        concrete = _substitute(self.params_template, bindings)
        return Action(
            channel=self.channel,
            kind=self.kind,
            params=concrete,
            description=_substitute(self.description, bindings),
        )


def _substitute(obj: Any, bindings: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        out = obj
        for k, v in bindings.items():
            out = out.replace("{" + k + "}", str(v))
        return out
    if isinstance(obj, dict):
        return {k: _substitute(v, bindings) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, bindings) for v in obj]
    return copy.deepcopy(obj)


def _lift_value(obj: Any, bindings: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        out = obj
        # Sort longest values first so partial substrings don't collide
        for k, v in sorted(bindings.items(), key=lambda kv: len(str(kv[1])), reverse=True):
            sv = str(v)
            if sv and sv in out:
                out = out.replace(sv, "{" + k + "}")
        return out
    if isinstance(obj, dict):
        return {k: _lift_value(v, bindings) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_lift_value(v, bindings) for v in obj]
    return copy.deepcopy(obj)


def lift_action_to_template(action: Action, bindings: dict[str, Any]) -> dict[str, Any]:
    """Parameterizes a concrete recorded Action into reusable Trace IR by lifting known bindings."""
    return _lift_value(action.params, bindings)


def lift_guards(guards: list[ShapeGuard], bindings: dict[str, Any]) -> list[ShapeGuard]:
    """Parameterizes concrete ShapeGuard targets/expectations into reusable Trace IR guards."""
    return [
        ShapeGuard(
            guard_id=g.guard_id,
            kind=g.kind,
            target=_lift_value(g.target, bindings),
            expected=_lift_value(g.expected, bindings),
        )
        for g in guards
    ]


@dataclass
class PolymorphicShapeEntry:
    """One observed UI shape variant inside a V8-style Polymorphic Inline Cache (PIC)."""

    shape_key: str  # e.g. "ui_v1:Export CSV" or "ui_v2:Download Report (v2)"
    ops: list[TraceOp]
    hits: int = 0


@dataclass
class SideExitBridge:
    """LuaJIT/TraceMonkey-style side-exit bridge attached directly at a failing IP."""

    parent_ip: int
    trigger_shape: str
    tail_ops: list[TraceOp]
    hits: int = 0


@dataclass
class SubTraceEntry:
    """Reusable compiled sub-trace shared across distinct workflows (Trace Library)."""

    subtrace_key: str
    ops: list[TraceOp]
    hits: int = 0


@dataclass
class CompiledTrace:
    """Compiled native OS bytecode unit with Polymorphic Inline Cache (PIC), Side Exits & Megamorphic cap."""

    workflow_id: str
    version: int
    tier: JITTier
    hotness: int = 0
    deopt_count: int = 0
    max_pic_entries: int = 4
    pic_entries: list[PolymorphicShapeEntry] = field(default_factory=list)
    side_exits: dict[int, list[SideExitBridge]] = field(default_factory=dict)
    megamorphic_ips: set[int] = field(default_factory=set)
    is_megamorphic: bool = False
    contract_templates: list[ContractPredicate] = field(default_factory=list)
    compiled_at_ms: float = 0.0

    def match_pic(self, shape_key: str) -> PolymorphicShapeEntry | None:
        for entry in self.pic_entries:
            if entry.shape_key == shape_key:
                return entry
        return None

    def match_side_exit(self, ip: int, shape_key: str) -> SideExitBridge | None:
        for bridge in self.side_exits.get(ip, []):
            if bridge.trigger_shape == shape_key:
                return bridge
        return None

    def attach_side_exit(self, parent_ip: int, trigger_shape: str, tail_ops: list[TraceOp]) -> None:
        bridges = self.side_exits.setdefault(parent_ip, [])
        for b in bridges:
            if b.trigger_shape == trigger_shape:
                b.tail_ops = list(tail_ops)
                return
        if len(bridges) >= self.max_pic_entries:
            self.megamorphic_ips.add(parent_ip)
            self.is_megamorphic = True
            return
        bridges.append(SideExitBridge(parent_ip=parent_ip, trigger_shape=trigger_shape, tail_ops=list(tail_ops)))

    def upsert_pic(self, shape_key: str, ops: list[TraceOp]) -> bool:
        """Upserts a shape entry unless the IC has transitioned to MEGAMORPHIC (returns False if capped)."""
        for entry in self.pic_entries:
            if entry.shape_key == shape_key:
                entry.ops = list(ops)
                return True
        if len(self.pic_entries) >= self.max_pic_entries:
            self.is_megamorphic = True
            return False
        self.pic_entries.append(PolymorphicShapeEntry(shape_key=shape_key, ops=list(ops), hits=0))
        return True

    @property
    def ic_state(self) -> str:
        if self.is_megamorphic:
            return "MEGAMORPHIC"
        n = len(self.pic_entries)
        if n == 0:
            return "UNINITIALIZED"
        if n == 1:
            return "MONOMORPHIC"
        if n <= self.max_pic_entries:
            return f"POLYMORPHIC({n})"
        return "MEGAMORPHIC"

    def disassemble(self) -> list[str]:
        """Human-readable bytecode disassembly for debugging and live visualizer inspection."""
        lines = [
            f"; SpecOS-JIT Trace '{self.workflow_id}' v{self.version} "
            f"[{self.tier.value} | IC={self.ic_state} | hotness={self.hotness} | deopts={self.deopt_count}]"
        ]
        if self.megamorphic_ips:
            lines.append(f"  ; Partial de-opt pinned IPs (MEGAMORPHIC): {sorted(self.megamorphic_ips)}")
        for idx, entry in enumerate(self.pic_entries):
            lines.append(f"  IC_BRANCH[{idx}] shape == {entry.shape_key!r} (hits={entry.hits}):")
            for op in entry.ops:
                g_str = ", ".join(f"{g.kind}({g.target or g.expected})" for g in op.guards)
                lines.append(
                    f"    IP {op.ip:02d}: [{op.channel.value}.{op.kind}] {op.description} "
                    + (f"| GUARDS: [{g_str}]" if g_str else "")
                )
        for parent_ip, bridges in sorted(self.side_exits.items()):
            for b_idx, br in enumerate(bridges):
                lines.append(f"  SIDE_EXIT[IP={parent_ip}.{b_idx}] on {br.trigger_shape!r} (hits={br.hits}):")
                for op in br.tail_ops:
                    lines.append(f"    IP {op.ip:02d}: [{op.channel.value}.{op.kind}] {op.description}")
        return lines
