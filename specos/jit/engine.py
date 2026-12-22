"""SpecOS-JIT v2 Compiler, Runtime Executor, Lazy CoW, Trace Trees, OSR & Megamorphic Guard."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from specos.classifier.side_effect_router import SideEffectClassifier
from specos.cow_engine.egress_barrier import EgressCommitBarrier
from specos.cow_engine.overlay_manager import CoWShadowManager
from specos.jit.ir import (
    CompiledTrace,
    JITTier,
    ShapeGuard,
    SubTraceEntry,
    TraceOp,
    _substitute,
    lift_action_to_template,
    lift_guards,
)
from specos.jit.optimizer import (
    OptimizationReport,
    TraceIROptimizer,
    generalize_dynamic_selector,
)
from specos.models import Action, ContractPredicate, Observation, SideEffectClass
from specos.noca_bridge.lite_client import LocalTransactionalOSEnv
from specos.verification.tier0_contracts import Tier0ContractEvaluator


@dataclass
class DeoptFrame:
    """Captured state when a compiled JIT guard fails — drives instant CoW rollback & OSR."""

    workflow_id: str
    failed_ip: int
    guard: ShapeGuard
    reason: str
    committed_prefix_ops: int
    rollback_ms: float
    observed_shape: str


@dataclass
class JITRunEvent:
    t_ms: float
    kind: str
    detail: str
    ip: int | None = None
    tier: str = ""


@dataclass
class JITRunResult:
    run_number: int
    workflow_id: str
    bindings: dict[str, Any]
    start_tier: JITTier
    end_tier: JITTier
    ic_state: str
    success: bool
    llm_calls: int
    ceo_calls: int
    draft_calls: int
    estimated_cost_usd: float
    simulated_wall_ms: float
    real_exec_ms: float
    deopt_frame: DeoptFrame | None = None
    osr_reused_steps: int = 0
    subtrace_reused_ops: int = 0
    cow_snapshots_taken: int = 0
    selectors_generalized: int = 0
    optimization_report: OptimizationReport | None = None
    compiled_new_version: int | None = None
    disassembly: list[str] = field(default_factory=list)
    events: list[JITRunEvent] = field(default_factory=list)


InterpreterOracleFn = Callable[[dict[str, Any], Observation, int], list[tuple[Action, list[ShapeGuard]]]]
DeoptPatchOracleFn = Callable[[DeoptFrame, dict[str, Any], Observation], list[tuple[Action, list[ShapeGuard]]]]


class SpecOSJITEngine:
    """V8/LuaJIT-style 3-Tier Tracing JIT Engine (v2) for Stateful OS Agents.

    v2 Compiler Optimizations (all toggleable for clean v1 vs v2 ablations):
      - `enable_ir_optimizer`: DCE + Guard Hoisting/Dedup + Action Coalescing (fusion)
      - `enable_lazy_cow`: Single epoch CoW checkpoint on proven hot traces instead of per-IP snapshots
      - `enable_subtrace_cache`: Cross-workflow shared prefix sub-trace reuse on Run 1 of unseen tasks
      - `enable_selector_generalization`: Lifts randomized `#btn_<hash>` IDs into stable semantic guards
      - `max_pic_entries`: Caps IC growth at 4 -> transitions chaotic IPs to MEGAMORPHIC partial de-opt
    """

    def __init__(
        self,
        hot_threshold: int = 2,
        ceo_call_ms: float = 5500.0,
        draft_call_ms: float = 320.0,
        action_settle_ms: float = 80.0,
        ceo_cost_usd: float = 0.030,
        draft_cost_usd: float = 0.001,
        enable_ir_optimizer: bool = True,
        enable_lazy_cow: bool = True,
        enable_subtrace_cache: bool = True,
        enable_selector_generalization: bool = True,
        max_pic_entries: int = 4,
    ) -> None:
        self.hot_threshold = hot_threshold
        self.ceo_call_ms = ceo_call_ms
        self.draft_call_ms = draft_call_ms
        self.action_settle_ms = action_settle_ms
        self.ceo_cost_usd = ceo_cost_usd
        self.draft_cost_usd = draft_cost_usd

        self.enable_ir_optimizer = enable_ir_optimizer
        self.enable_lazy_cow = enable_lazy_cow
        self.enable_subtrace_cache = enable_subtrace_cache
        self.enable_selector_generalization = enable_selector_generalization
        self.max_pic_entries = max_pic_entries

        self.traces: dict[str, CompiledTrace] = {}
        self.subtrace_cache: dict[str, SubTraceEntry] = {}
        self.optimizer = TraceIROptimizer()
        self.classifier = SideEffectClassifier()
        self.tier0 = Tier0ContractEvaluator()
        self._run_counter = 0

    def extract_shape_key(self, obs: Observation) -> str:
        """Extracts a concise structural UI shape signature (V8 Hidden Class / Map)."""
        buttons = sorted(
            str(n.get("name", ""))
            for n in obs.a11y_nodes
            if n.get("role") in {"button", "menuitem"}
        )
        return f"{obs.active_window}|buttons={','.join(buttons)}|url={obs.dom_state.get('url', '')}"

    def _check_guard(self, guard: ShapeGuard, obs: Observation, workspace_dir: Path) -> tuple[bool, str]:
        if guard.kind == "no_modal":
            ok = obs.modal_alert is None
            return ok, "ok" if ok else f"modal_present:{obs.modal_alert}"
        if guard.kind == "ui_element_present":
            names = {str(n.get("name", "")) for n in obs.a11y_nodes}
            ok = str(guard.target) in names
            return ok, "ok" if ok else f"missing_ui_element:{guard.target} (saw {sorted(names)})"
        if guard.kind == "ui_prefix_present":
            prefix = str(guard.target)
            ok = any(str(n.get("name", "")).startswith(prefix) for n in obs.a11y_nodes)
            return ok, "ok" if ok else f"missing_ui_prefix:{prefix}"
        if guard.kind == "ui_role_present":
            role = str(guard.target)
            ok = any(str(n.get("data_role", n.get("role", ""))) == role for n in obs.a11y_nodes)
            return ok, "ok" if ok else f"missing_ui_role:{role}"
        if guard.kind == "window_matches":
            ok = str(guard.expected).lower() in obs.active_window.lower()
            return ok, "ok" if ok else f"window_mismatch:{obs.active_window}"
        if guard.kind == "file_exists":
            rel = guard.target.lstrip("/")
            ok = (workspace_dir / rel).is_file()
            return ok, "ok" if ok else f"missing_file:{rel}"
        return True, "ok"

    def _materialize_contracts(
        self,
        templates: list[ContractPredicate],
        bindings: dict[str, Any],
    ) -> list[ContractPredicate]:
        return [
            ContractPredicate(
                kind=c.kind,
                params=_substitute(c.params, bindings),
                description=_substitute(c.description, bindings),
            )
            for c in templates
        ]

    def _resolve_dynamic_action(self, act: Action, obs: Observation) -> Action:
        """If an op uses a generalized prefix/role target, bind it to the live element name."""
        prefix = act.params.get("match_prefix")
        if prefix:
            for node in obs.a11y_nodes:
                name = str(node.get("name", ""))
                if name.startswith(str(prefix)):
                    new_params = dict(act.params)
                    new_params["name"] = name
                    return Action(act.channel, act.kind, new_params, act.description)
        return act

    def _index_subtrace_prefix(self, prefix_tag: str | None, ops: list[TraceOp]) -> None:
        if not self.enable_subtrace_cache or not prefix_tag or len(ops) < 2:
            return
        prefix_ops = ops[:2]
        if prefix_tag not in self.subtrace_cache:
            self.subtrace_cache[prefix_tag] = SubTraceEntry(subtrace_key=prefix_tag, ops=list(prefix_ops))

    def run_workflow(
        self,
        workflow_id: str,
        bindings: dict[str, Any],
        env: LocalTransactionalOSEnv,
        contract_templates: list[ContractPredicate],
        interpreter_oracle: InterpreterOracleFn,
        deopt_patch_oracle: DeoptPatchOracleFn,
        force_vanilla: bool = False,
        shared_prefix_tag: str | None = None,
    ) -> JITRunResult:
        self._run_counter += 1
        run_no = self._run_counter
        t0_real = time.perf_counter()

        cow = CoWShadowManager(env.workspace_dir, initial_ui_state=env.export_ui_state())
        barrier = EgressCommitBarrier(speculative_mode=True)
        events: list[JITRunEvent] = []
        sim_ms = 0.0
        ceo_calls = 0
        draft_calls = 0
        deopt_frame: DeoptFrame | None = None
        osr_reused = 0
        subtrace_reused = 0
        selectors_generalized = 0
        opt_report: OptimizationReport | None = None
        compiled_ver: int | None = None
        cow_snaps = 0

        def take_snap(ws: Path, ui: dict[str, Any], prefix: str) -> str:
            nonlocal cow_snaps
            cow_snaps += 1
            return cow.snapshot(ws, ui, prefix=prefix).snapshot_id

        def emit(kind: str, detail: str, ip: int | None = None, tier: JITTier | None = None) -> None:
            events.append(
                JITRunEvent(
                    t_ms=round(sim_ms, 2),
                    kind=kind,
                    detail=detail,
                    ip=ip,
                    tier=tier.value if tier else "",
                )
            )

        trace = self.traces.get(workflow_id)
        if force_vanilla or trace is None:
            start_tier = JITTier.INTERPRETER
        elif trace.tier == JITTier.OPTIMIZING_JIT:
            start_tier = JITTier.OPTIMIZING_JIT
        else:
            start_tier = JITTier.BASELINE_JIT

        end_tier = start_tier

        try:
            obs0 = env.observe()
            shape0 = self.extract_shape_key(obs0)
            base_snap_id = take_snap(env.workspace_dir, env.export_ui_state(), "jit_base")

            # =====================================================================
            # TIER 3: OPTIMIZING_JIT (Lazy Epoch CoW + Side-Exit Trace Trees + PIC)
            # =====================================================================
            if not force_vanilla and trace is not None and start_tier == JITTier.OPTIMIZING_JIT:
                pic_entry = trace.match_pic(shape0)
                if pic_entry is None and trace.pic_entries:
                    pic_entry = trace.pic_entries[0]

                # Lazy Epoch Checkpointing: skip per-IP CoW snapshots on proven hot traces!
                use_lazy_cow = self.enable_lazy_cow and trace.deopt_count == 0 and trace.hotness >= 2
                emit(
                    "tier_enter",
                    f"Entered OPTIMIZING_JIT v{trace.version} (IC={trace.ic_state}, lazy_cow={use_lazy_cow})",
                    tier=JITTier.OPTIMIZING_JIT,
                )
                assert pic_entry is not None

                shadow_snap = cow.fork_branch(base_snap_id, branch_name="jit_hot")
                cow_snaps += 1
                shadow_env = LocalTransactionalOSEnv(
                    shadow_snap.workspace_dir,
                    shadow_snap.ui_state,
                    fault_schedule=env.fault_schedule,
                )
                step_snaps: list[str] = [shadow_snap.snapshot_id]
                executed_ops: list[TraceOp] = []

                active_ops = list(pic_entry.ops)
                idx = 0
                while idx < len(active_ops):
                    op = active_ops[idx]
                    cur_obs = shadow_env.observe()

                    # Partial Megamorphic De-Opt: if ONLY this IP is pinned megamorphic,
                    # call the VLM for just this IP while keeping all other IPs compiled at $0!
                    if op.ip in trace.megamorphic_ips:
                        ceo_calls += 1
                        sim_ms += self.ceo_call_ms
                        pseudo_frame = DeoptFrame(
                            workflow_id=workflow_id,
                            failed_ip=op.ip,
                            guard=ShapeGuard(f"mega_ip{op.ip}", "megamorphic_pin"),
                            reason="megamorphic_ip_pinned",
                            committed_prefix_ops=len(executed_ops),
                            rollback_ms=0.0,
                            observed_shape=self.extract_shape_key(cur_obs),
                        )
                        patch_steps = deopt_patch_oracle(pseudo_frame, bindings, cur_obs)
                        if patch_steps:
                            act, _ = patch_steps[0]
                            _, exec_ms, _ = shadow_env.execute(act, allow_external=False)
                            sim_ms += exec_ms
                            executed_ops.append(op)
                            if not use_lazy_cow:
                                step_snaps.append(take_snap(shadow_env.workspace_dir, shadow_env.export_ui_state(), f"jit_mega_ip{op.ip}"))
                            emit("mega_ip_vlm", f"Megamorphic IP={op.ip} ran via VLM (surrounding IPs stayed $0)", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)
                            idx += 1
                            continue

                    # Check embedded ShapeGuards BEFORE executing instruction
                    guard_failed: tuple[ShapeGuard, str] | None = None
                    for g in op.guards:
                        mg = g.materialize(bindings)
                        g_ok, g_reason = self._check_guard(mg, cur_obs, shadow_env.workspace_dir)
                        if not g_ok:
                            guard_failed = (mg, g_reason)
                            break

                    # Before de-opting, check if a Side-Exit Bridge already handles this exact UI shape at this IP!
                    if guard_failed is not None:
                        side = trace.match_side_exit(op.ip, self.extract_shape_key(cur_obs))
                        if side is not None:
                            side.hits += 1
                            emit("side_exit_hit", f"Trace Tree Side-Exit hit at IP={op.ip} (0 LLM calls!)", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)
                            active_ops = list(executed_ops) + list(side.tail_ops)
                            continue

                        bad_guard, bad_reason = guard_failed
                        if use_lazy_cow and len(executed_ops) > 0:
                            # Lazy CoW recovery: rollback to epoch base s_0 and replay deterministic prefix 0..ip-1
                            ui, rb_ms = cow.rollback_to(base_snap_id, env.workspace_dir)
                            env.load_ui_state(ui)
                            for prev_op in executed_ops:
                                env.execute(self._resolve_dynamic_action(prev_op.materialize(bindings), env.observe()), allow_external=False)
                        else:
                            safe_snap = step_snaps[-1]
                            ui, rb_ms = cow.rollback_to(safe_snap, env.workspace_dir)
                            cow.commit_snapshot(safe_snap)
                            env.load_ui_state(ui)

                        sim_ms += rb_ms
                        trace.deopt_count += 1
                        deopt_frame = DeoptFrame(
                            workflow_id=workflow_id,
                            failed_ip=op.ip,
                            guard=bad_guard,
                            reason=bad_reason,
                            committed_prefix_ops=len(executed_ops),
                            rollback_ms=round(rb_ms, 2),
                            observed_shape=self.extract_shape_key(cur_obs),
                        )
                        emit(
                            "deopt_bailout",
                            f"DE-OPT BAILOUT at IP={op.ip}: {bad_guard.kind} failed ({bad_reason})! CoW rollback in {rb_ms:.2f}ms",
                            ip=op.ip,
                            tier=JITTier.OPTIMIZING_JIT,
                        )
                        break

                    act = self._resolve_dynamic_action(op.materialize(bindings), cur_obs)
                    se = self.classifier.classify(act)
                    if barrier.intercept(act, se):
                        emit("commit_barrier", f"Commit Barrier froze {act.signature()} at IP={op.ip}", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)
                        ceo_calls += 1
                        sim_ms += self.ceo_call_ms
                        barrier.speculative_mode = False
                        barrier.release_and_record(act)
                        _, exec_ms, _ = shadow_env.execute(act, allow_external=True)
                        barrier.speculative_mode = True
                    else:
                        _, exec_ms, err = shadow_env.execute(act, allow_external=False)
                        env.fault_schedule = shadow_env.fault_schedule
                        if err:
                            safe_snap = step_snaps[-1]
                            ui, rb_ms = cow.rollback_to(safe_snap, env.workspace_dir)
                            cow.commit_snapshot(safe_snap)
                            env.load_ui_state(ui)
                            if shadow_env.ui_state.get("modal_alert"):
                                env.ui_state["modal_alert"] = shadow_env.ui_state["modal_alert"]
                            sim_ms += rb_ms
                            trace.deopt_count += 1
                            deopt_frame = DeoptFrame(
                                workflow_id=workflow_id,
                                failed_ip=op.ip,
                                guard=ShapeGuard(f"rt_ip{op.ip}", "runtime_invariant", act.kind),
                                reason=err,
                                committed_prefix_ops=len(executed_ops),
                                rollback_ms=round(rb_ms, 2),
                                observed_shape=self.extract_shape_key(shadow_env.observe()),
                            )
                            emit("deopt_bailout", f"RUNTIME DE-OPT at IP={op.ip} ({err}) -> CoW rollback {rb_ms:.2f}ms", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)
                            break

                    sim_ms += exec_ms
                    executed_ops.append(op)
                    if not use_lazy_cow:
                        step_snaps.append(take_snap(shadow_env.workspace_dir, shadow_env.export_ui_state(), f"jit_ip{op.ip}"))
                    emit("op_exec", f"Native JIT IP={op.ip}: {act.description} ({exec_ms:.2f}ms, $0)", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)
                    idx += 1

                # Handle De-Optimization: OSR + Selector Generalization + Side-Exit / Polymorphic Recompile
                if deopt_frame is not None:
                    osr_reused = deopt_frame.committed_prefix_ops
                    ceo_calls += 1
                    sim_ms += self.ceo_call_ms
                    emit(
                        "osr_patch",
                        f"OSR resumed at IP={deopt_frame.failed_ip} (reused {osr_reused} ops) -> VLM patching tail",
                        ip=deopt_frame.failed_ip,
                        tier=JITTier.INTERPRETER,
                    )
                    patch_steps = deopt_patch_oracle(deopt_frame, bindings, env.observe())
                    patched_tail: list[TraceOp] = []
                    next_ip = len(executed_ops)
                    generalized_hit = False

                    for p_idx, (act, guards) in enumerate(patch_steps):
                        se = self.classifier.classify(act)
                        _, exec_ms, _ = env.execute(act, allow_external=(se == SideEffectClass.EXTERNAL_IRR))
                        sim_ms += exec_ms + self.action_settle_ms
                        if act.kind == "dismiss_modal":
                            continue

                        lifted_p = lift_action_to_template(act, bindings)
                        lifted_g = lift_guards(guards, bindings)

                        # Pass 4: Anti-Fragile Dynamic Selector Generalization!
                        if (
                            self.enable_selector_generalization
                            and p_idx == 0
                            and deopt_frame.guard.kind == "ui_element_present"
                        ):
                            old_target = str(deopt_frame.guard.target)
                            new_target = str(act.params.get("name", ""))
                            gen = generalize_dynamic_selector(old_target, new_target)
                            if gen is not None:
                                gen_kind, gen_val = gen
                                lifted_p["match_prefix"] = gen_val
                                lifted_g = [
                                    ShapeGuard(f"gen_{gen_val}", gen_kind, target=gen_val)
                                    if g.kind == "ui_element_present"
                                    else g
                                    for g in lifted_g
                                ]
                                selectors_generalized += 1
                                generalized_hit = True
                                emit(
                                    "selector_generalized",
                                    f"Generalized dynamic selector {old_target!r} / {new_target!r} -> {gen_kind}({gen_val!r})",
                                    ip=next_ip,
                                    tier=JITTier.OPTIMIZING_JIT,
                                )

                        patched_tail.append(
                            TraceOp(
                                ip=next_ip,
                                channel=act.channel,
                                kind=act.kind,
                                params_template=lifted_p,
                                guards=lifted_g,
                                description=lift_action_to_template(
                                    Action(act.channel, act.kind, {"d": act.description}), bindings
                                )["d"],
                            )
                        )
                        next_ip += 1

                    full_patched = list(executed_ops) + patched_tail
                    if self.enable_ir_optimizer:
                        full_patched, opt_report = self.optimizer.optimize(full_patched)
                        opt_report.selectors_generalized = selectors_generalized

                    trace.version += 1
                    if generalized_hit and trace.pic_entries:
                        # Update primary IC entry with the anti-fragile generalized selector (stays MONOMORPHIC!)
                        trace.pic_entries[0].ops = full_patched
                    else:
                        # Attach Trace Tree side-exit at failed_ip AND attempt PIC upsert (capped at max_pic_entries!)
                        trace.attach_side_exit(deopt_frame.failed_ip, deopt_frame.observed_shape, patched_tail)
                        ok_upsert = trace.upsert_pic(shape0, full_patched)
                        if not ok_upsert:
                            # Megamorphic cap reached! Pin ONLY this chaotic IP to VLM; keep rest compiled!
                            trace.megamorphic_ips.add(deopt_frame.failed_ip)
                            emit(
                                "megamorphic_cap",
                                f"IC hit MEGAMORPHIC cap ({trace.max_pic_entries}) -> pinned IP={deopt_frame.failed_ip} only",
                                ip=deopt_frame.failed_ip,
                                tier=JITTier.OPTIMIZING_JIT,
                            )

                    trace.tier = JITTier.OPTIMIZING_JIT
                    end_tier = JITTier.OPTIMIZING_JIT
                    compiled_ver = trace.version
                    emit("jit_compile", f"Recompiled JIT v{trace.version} (IC={trace.ic_state})", tier=JITTier.OPTIMIZING_JIT)
                else:
                    contracts = self._materialize_contracts(contract_templates, bindings)
                    rep = self.tier0.evaluate(contracts, shadow_env.workspace_dir, shadow_env.observe())
                    if rep.passed:
                        end_snap = (
                            take_snap(shadow_env.workspace_dir, shadow_env.export_ui_state(), "jit_hot_commit")
                            if use_lazy_cow
                            else step_snaps[-1]
                        )
                        cow.commit_snapshot(end_snap)
                        ui, _ = cow.rollback_to(end_snap, env.workspace_dir)
                        env.load_ui_state(ui)
                        pic_entry.hits += 1
                        trace.hotness += 1
                        emit(
                            "tier0_pass",
                            f"Tier 0 PASS ({rep.eval_ms:.2f}ms) -> OPTIMIZING_JIT committed (0 LLM, cow_snaps={cow_snaps})",
                            tier=JITTier.OPTIMIZING_JIT,
                        )
                    else:
                        emit("deopt_bailout", f"Tier 0 postcondition mismatch: {rep.failed_facts}", tier=JITTier.OPTIMIZING_JIT)

            # =====================================================================
            # TIER 2: BASELINE_JIT (Warm Path + Multi-Pass IR Optimization on Promote)
            # =====================================================================
            elif not force_vanilla and trace is not None and start_tier == JITTier.BASELINE_JIT:
                emit(
                    "tier_enter",
                    f"Entered BASELINE_JIT (hotness={trace.hotness}/{self.hot_threshold})",
                    tier=JITTier.BASELINE_JIT,
                )
                draft_calls += 1
                sim_ms += self.draft_call_ms
                pic_entry = trace.match_pic(shape0) or trace.pic_entries[0]
                shadow_snap = cow.fork_branch(base_snap_id, branch_name="jit_warm")
                cow_snaps += 1
                shadow_env = LocalTransactionalOSEnv(shadow_snap.workspace_dir, shadow_snap.ui_state)

                for op in pic_entry.ops:
                    act = self._resolve_dynamic_action(op.materialize(bindings), shadow_env.observe())
                    se = self.classifier.classify(act)
                    if barrier.intercept(act, se):
                        ceo_calls += 1
                        sim_ms += self.ceo_call_ms
                        barrier.speculative_mode = False
                        barrier.release_and_record(act)
                        _, exec_ms, _ = shadow_env.execute(act, allow_external=True)
                        barrier.speculative_mode = True
                    else:
                        _, exec_ms, _ = shadow_env.execute(act, allow_external=False)
                    sim_ms += exec_ms + self.action_settle_ms
                    emit("op_exec", f"Baseline JIT IP={op.ip}: {act.description}", ip=op.ip, tier=JITTier.BASELINE_JIT)

                contracts = self._materialize_contracts(contract_templates, bindings)
                rep = self.tier0.evaluate(contracts, shadow_env.workspace_dir, shadow_env.observe())
                if rep.passed:
                    win_snap = take_snap(shadow_env.workspace_dir, shadow_env.export_ui_state(), "jit_warm_ok")
                    cow.commit_snapshot(win_snap)
                    ui, _ = cow.rollback_to(win_snap, env.workspace_dir)
                    env.load_ui_state(ui)
                    trace.hotness += 1
                    pic_entry.hits += 1
                    emit("tier0_pass", f"Tier 0 PASS in {rep.eval_ms:.2f}ms (0 CEO calls)", tier=JITTier.BASELINE_JIT)
                    if trace.hotness >= self.hot_threshold:
                        # Run multi-pass IR Optimizer on promotion to OPTIMIZING_JIT!
                        if self.enable_ir_optimizer:
                            opt_ops, opt_report = self.optimizer.optimize(pic_entry.ops)
                            pic_entry.ops = opt_ops
                            emit(
                                "ir_optimize",
                                f"IR Optimizer: ops {opt_report.ops_before}->{opt_report.ops_after}, "
                                f"guards {opt_report.guards_before}->{opt_report.guards_after} "
                                f"(DCE={opt_report.dead_ops_removed}, fused={opt_report.ops_fused})",
                                tier=JITTier.OPTIMIZING_JIT,
                            )
                        self._index_subtrace_prefix(shared_prefix_tag, pic_entry.ops)
                        trace.tier = JITTier.OPTIMIZING_JIT
                        trace.version += 1
                        end_tier = JITTier.OPTIMIZING_JIT
                        compiled_ver = trace.version
                        emit("jit_compile", f"PROMOTED to OPTIMIZING_JIT v{trace.version}", tier=JITTier.OPTIMIZING_JIT)

            # =====================================================================
            # TIER 1: INTERPRETER (Cold Path + Cross-Task Sub-Trace Prefix Reuse!)
            # =====================================================================
            else:
                emit("tier_enter", "Entered INTERPRETER (Cold Path)", tier=JITTier.INTERPRETER)
                raw_steps = interpreter_oracle(bindings, obs0, 0)
                recorded_ops: list[TraceOp] = []

                # Check Cross-Task Sub-Trace Library BEFORE calling the VLM on shared prefixes!
                cached_sub = (
                    self.subtrace_cache.get(shared_prefix_tag)
                    if (not force_vanilla and self.enable_subtrace_cache and shared_prefix_tag)
                    else None
                )
                start_from_ip = 0
                if cached_sub is not None and len(cached_sub.ops) < len(raw_steps):
                    cached_sub.hits += 1
                    for sub_op in cached_sub.ops:
                        act = sub_op.materialize(bindings)
                        _, exec_ms, _ = env.execute(act, allow_external=False)
                        sim_ms += exec_ms
                        recorded_ops.append(sub_op)
                        subtrace_reused += 1
                    start_from_ip = len(cached_sub.ops)
                    emit(
                        "subtrace_reuse",
                        f"Cross-Task Sub-Trace hit '{shared_prefix_tag}': ran {subtrace_reused} ops at 0 LLM calls on Run 1!",
                        tier=JITTier.OPTIMIZING_JIT,
                    )

                for ip in range(start_from_ip, len(raw_steps)):
                    act, guards = raw_steps[ip]
                    ceo_calls += 1
                    sim_ms += self.ceo_call_ms
                    se = self.classifier.classify(act)
                    _, exec_ms, _ = env.execute(act, allow_external=(se == SideEffectClass.EXTERNAL_IRR))
                    sim_ms += exec_ms + self.action_settle_ms
                    emit("op_exec", f"Interpreter step {ip+1}: {act.description}", ip=ip, tier=JITTier.INTERPRETER)
                    recorded_ops.append(
                        TraceOp(
                            ip=ip,
                            channel=act.channel,
                            kind=act.kind,
                            params_template=lift_action_to_template(act, bindings),
                            guards=lift_guards(guards, bindings),
                            description=lift_action_to_template(
                                Action(act.channel, act.kind, {"d": act.description}), bindings
                            )["d"],
                        )
                    )

                if not force_vanilla:
                    if self.enable_ir_optimizer:
                        recorded_ops, opt_report = self.optimizer.optimize(recorded_ops)
                    compiled = CompiledTrace(
                        workflow_id=workflow_id,
                        version=1,
                        tier=JITTier.BASELINE_JIT,
                        hotness=1,
                        max_pic_entries=self.max_pic_entries,
                        contract_templates=list(contract_templates),
                        compiled_at_ms=round((time.perf_counter() - t0_real) * 1000.0, 2),
                    )
                    compiled.upsert_pic(shape0, recorded_ops)
                    self._index_subtrace_prefix(shared_prefix_tag, recorded_ops)
                    self.traces[workflow_id] = compiled
                    end_tier = JITTier.BASELINE_JIT
                    compiled_ver = 1
                    emit("jit_compile", f"Lifted {len(recorded_ops)} optimized ops into Trace IR v1 -> BASELINE_JIT", tier=JITTier.BASELINE_JIT)

            final_contracts = self._materialize_contracts(contract_templates, bindings)
            final_rep = self.tier0.evaluate(final_contracts, env.workspace_dir, env.observe())
            success = final_rep.passed
        finally:
            cow.cleanup()

        real_ms = (time.perf_counter() - t0_real) * 1000.0
        cost_usd = round(ceo_calls * self.ceo_cost_usd + draft_calls * self.draft_cost_usd, 4)
        cur_trace = self.traces.get(workflow_id)
        return JITRunResult(
            run_number=run_no,
            workflow_id=workflow_id,
            bindings=dict(bindings),
            start_tier=start_tier,
            end_tier=end_tier,
            ic_state=cur_trace.ic_state if cur_trace else "VANILLA",
            success=success,
            llm_calls=ceo_calls + draft_calls,
            ceo_calls=ceo_calls,
            draft_calls=draft_calls,
            estimated_cost_usd=cost_usd,
            simulated_wall_ms=round(sim_ms, 2),
            real_exec_ms=round(real_ms, 2),
            deopt_frame=deopt_frame,
            osr_reused_steps=osr_reused,
            subtrace_reused_ops=subtrace_reused,
            cow_snapshots_taken=cow_snaps,
            selectors_generalized=selectors_generalized,
            optimization_report=opt_report,
            compiled_new_version=compiled_ver,
            disassembly=cur_trace.disassemble() if cur_trace else [],
            events=events,
        )
