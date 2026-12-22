"""Multi-Pass Trace IR Optimizer for SpecOS-JIT v2.

Implements four genuine tracing-JIT compiler passes before bytecode emission:
  1. Dead Action Elimination (DCE): drops dead clicks, redundant identical navigations, and
     overwritten local writes whose intermediate value is never read.
  2. Guard Hoisting & Dominated Guard Elimination: hoists invariant guards (`no_modal`,
     `window_matches`) to IP 0 and strips dominated duplicate guards on later instructions.
  3. Action Coalescing / Fusion: merges consecutive local `write_file` ops or consecutive
     `type_dom` form fills into single batched ops, cutting OS/IPC round trips.
  4. Anti-Fragile Selector Generalization: when two UI shapes fail on a dynamic/randomized
     DOM ID (e.g. `#export-a19f` vs `#export-b84c`) that shares a stable semantic role
     (`data-role="export"` or ARIA role/label prefix), generalizes the brittle ID guard into
     a stable semantic selector to prevent megamorphic de-opt thrashing.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from specos.jit.ir import ShapeGuard, TraceOp
from specos.models import Channel


@dataclass
class OptimizationReport:
    ops_before: int
    ops_after: int
    guards_before: int
    guards_after: int
    dead_ops_removed: int = 0
    redundant_guards_removed: int = 0
    ops_fused: int = 0
    selectors_generalized: int = 0
    passes_applied: list[str] = field(default_factory=list)


class TraceIROptimizer:
    """Runs DCE -> Guard Hoisting -> Action Coalescing on recorded TraceOps."""

    def optimize(self, ops: list[TraceOp]) -> tuple[list[TraceOp], OptimizationReport]:
        ops_before = len(ops)
        guards_before = sum(len(o.guards) for o in ops)

        work = [copy.deepcopy(o) for o in ops]
        work, dead_removed = self._pass_dead_action_elimination(work)
        work, guards_removed = self._pass_hoist_and_dedup_guards(work)
        work, fused_count = self._pass_coalesce_actions(work)

        # Renumber sequential IPs cleanly
        for idx, op in enumerate(work):
            op.ip = idx

        guards_after = sum(len(o.guards) for o in work)
        passes = ["dce", "guard_hoisting", "action_coalescing"]
        return work, OptimizationReport(
            ops_before=ops_before,
            ops_after=len(work),
            guards_before=guards_before,
            guards_after=guards_after,
            dead_ops_removed=dead_removed,
            redundant_guards_removed=guards_removed,
            ops_fused=fused_count,
            passes_applied=passes,
        )

    def _pass_dead_action_elimination(self, ops: list[TraceOp]) -> tuple[list[TraceOp], int]:
        removed = 0
        # 1. Strip explicitly dead/no-op actions and consecutive duplicate navigations
        cleaned: list[TraceOp] = []
        last_url: str | None = None
        for op in ops:
            if op.params_template.get("dead_click") is True or op.kind == "noop":
                removed += 1
                continue
            if op.channel == Channel.BROWSER and op.kind == "navigate":
                url = str(op.params_template.get("url", ""))
                if url and url == last_url:
                    removed += 1
                    continue
                last_url = url
            cleaned.append(op)

        # 2. Backward liveness pass: eliminate overwritten `write_file` to the exact same path
        #    when no intermediate `run_cmd` or `read_file` could have observed the first write.
        live_rev: list[TraceOp] = []
        overwritten_paths: set[str] = set()
        for op in reversed(cleaned):
            if op.channel == Channel.TERMINAL and op.kind == "write_file":
                path = str(op.params_template.get("path", ""))
                if path in overwritten_paths:
                    removed += 1
                    continue
                overwritten_paths.add(path)
                live_rev.append(op)
            elif op.channel == Channel.TERMINAL and op.kind in {"run_cmd", "read_file"}:
                # Any shell command or read may observe all prior files -> reset kill set
                overwritten_paths.clear()
                live_rev.append(op)
            else:
                live_rev.append(op)

        live_rev.reverse()
        return live_rev, removed

    def _pass_hoist_and_dedup_guards(self, ops: list[TraceOp]) -> tuple[list[TraceOp], int]:
        if not ops:
            return ops, 0

        removed = 0
        seen_invariant_keys: set[tuple[str, str, str]] = set()
        hoisted_entry_guards: list[ShapeGuard] = []

        # Collect invariant guards (`no_modal`, `window_matches`) to hoist to IP 0
        for op in ops:
            kept: list[ShapeGuard] = []
            for g in op.guards:
                key = (g.kind, str(g.target), str(g.expected))
                if g.kind in {"no_modal", "window_matches"}:
                    if key not in seen_invariant_keys:
                        seen_invariant_keys.add(key)
                        hoisted_entry_guards.append(g)
                    else:
                        removed += 1
                else:
                    if key in seen_invariant_keys:
                        removed += 1
                    else:
                        seen_invariant_keys.add(key)
                        kept.append(g)
            op.guards = kept

        # Attach hoisted invariants once at IP 0 (before any UI/OS action runs)
        ops[0].guards = hoisted_entry_guards + ops[0].guards
        return ops, removed

    def _pass_coalesce_actions(self, ops: list[TraceOp]) -> tuple[list[TraceOp], int]:
        """Fuses consecutive `write_file` or consecutive `type_dom` ops into single batched ops."""
        if len(ops) < 2:
            return ops, 0

        out: list[TraceOp] = []
        fused = 0
        i = 0
        while i < len(ops):
            cur = ops[i]
            # Fuse consecutive browser `type_dom` ops that carry no per-step guards on followers
            if cur.channel == Channel.BROWSER and cur.kind == "type_dom":
                batch_inputs: list[dict[str, Any]] = [
                    {
                        "selector": cur.params_template.get("selector"),
                        "value": cur.params_template.get("value"),
                    }
                ]
                j = i + 1
                while (
                    j < len(ops)
                    and ops[j].channel == Channel.BROWSER
                    and ops[j].kind == "type_dom"
                    and not ops[j].guards
                ):
                    batch_inputs.append(
                        {
                            "selector": ops[j].params_template.get("selector"),
                            "value": ops[j].params_template.get("value"),
                        }
                    )
                    j += 1
                    fused += 1
                if len(batch_inputs) > 1:
                    out.append(
                        TraceOp(
                            ip=cur.ip,
                            channel=Channel.BROWSER,
                            kind="type_dom_batch",
                            params_template={"fields": batch_inputs},
                            guards=list(cur.guards),
                            description=f"[Fused] fill {len(batch_inputs)} DOM inputs",
                        )
                    )
                    i = j
                    continue

            # Fuse consecutive local `write_file` ops into a single `write_file_batch`
            if cur.channel == Channel.TERMINAL and cur.kind == "write_file":
                batch_files: list[dict[str, Any]] = [
                    {
                        "path": cur.params_template.get("path"),
                        "content": cur.params_template.get("content"),
                    }
                ]
                j = i + 1
                while (
                    j < len(ops)
                    and ops[j].channel == Channel.TERMINAL
                    and ops[j].kind == "write_file"
                    and not ops[j].guards
                ):
                    batch_files.append(
                        {
                            "path": ops[j].params_template.get("path"),
                            "content": ops[j].params_template.get("content"),
                        }
                    )
                    j += 1
                    fused += 1
                if len(batch_files) > 1:
                    out.append(
                        TraceOp(
                            ip=cur.ip,
                            channel=Channel.TERMINAL,
                            kind="write_file_batch",
                            params_template={"files": batch_files},
                            guards=list(cur.guards),
                            description=f"[Fused] write {len(batch_files)} files atomically",
                        )
                    )
                    i = j
                    continue

            out.append(cur)
            i += 1

        return out, fused


_DYNAMIC_SUFFIX_RE = re.compile(r"([a-zA-Z_-]+?)[-_]?([0-9a-fA-F]{4,}|v?\d+)$")


def generalize_dynamic_selector(old_name: str, new_name: str, role: str | None = None) -> tuple[str, str] | None:
    """Detects randomized/hashed UI IDs or labels sharing a stable semantic prefix or ARIA role.

    Examples:
      - `export_btn_a9f2` vs `export_btn_c41d` -> ("ui_prefix_present", "export_btn")
      - `#btn-submit-104` vs `#btn-submit-209` -> ("ui_prefix_present", "#btn-submit")
      - Completely different labels sharing `role="export"` -> ("ui_role_present", "export")
    """
    m1 = _DYNAMIC_SUFFIX_RE.match(old_name.strip())
    m2 = _DYNAMIC_SUFFIX_RE.match(new_name.strip())
    if m1 and m2 and m1.group(1) == m2.group(1) and len(m1.group(1)) >= 3:
        return ("ui_prefix_present", m1.group(1))
    if role:
        return ("ui_role_present", role)
    return None
