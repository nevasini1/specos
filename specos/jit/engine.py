"""SpecOS-JIT Compiler, Runtime Executor, De-Optimization Bailout & On-Stack Replacement (OSR)."""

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
    TraceOp,
    _substitute,
    lift_action_to_template,
    lift_guards,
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
    kind: str  # tier_enter | op_exec | guard_ok | deopt_bailout | cow_rollback | osr_patch | jit_compile | tier0_pass | commit_barrier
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
    compiled_new_version: int | None = None
    disassembly: list[str] = field(default_factory=list)
    events: list[JITRunEvent] = field(default_factory=list)


# Callbacks allowing either live LLM models or deterministic research oracles to drive cold/deopt paths
InterpreterOracleFn = Callable[[dict[str, Any], Observation, int], list[tuple[Action, list[ShapeGuard]]]]
DeoptPatchOracleFn = Callable[[DeoptFrame, dict[str, Any], Observation], list[tuple[Action, list[ShapeGuard]]]]


class SpecOSJITEngine:
    """V8-style 3-Tier Tracing JIT Engine for Stateful OS Agents.

    - Run 1 (Cold):  INTERPRETER (Frontier VLM) records actions -> lifts into parameterized Trace IR
    - Run 2 (Warm):  BASELINE_JIT (Smart Intern + CoW) validates via Tier 0 -> promotes to OPTIMIZING_JIT
    - Run 3+ (Hot):  OPTIMIZING_JIT executes pure compiled native bytecode (0 LLM calls, $0.00!)
    - On UI Drift:   Guard fails -> CoW rollback (<5ms) -> De-opt + OSR (reuses steps 0..ip-1!) ->
                     VLM patches only drifted tail -> recompiles Polymorphic Inline Cache (PIC)!
    """

    def __init__(
        self,
        hot_threshold: int = 2,
        ceo_call_ms: float = 5500.0,
        draft_call_ms: float = 320.0,
        action_settle_ms: float = 80.0,
        ceo_cost_usd: float = 0.030,
        draft_cost_usd: float = 0.001,
    ) -> None:
        self.hot_threshold = hot_threshold
        self.ceo_call_ms = ceo_call_ms
        self.draft_call_ms = draft_call_ms
        self.action_settle_ms = action_settle_ms
        self.ceo_cost_usd = ceo_cost_usd
        self.draft_cost_usd = draft_cost_usd

        self.traces: dict[str, CompiledTrace] = {}
        self.classifier = SideEffectClassifier()
        self.tier0 = Tier0ContractEvaluator()
        self._run_counter = 0

    def extract_shape_key(self, obs: Observation) -> str:
        """Extracts a concise structural UI shape signature (analogous to V8 Hidden Class / Map)."""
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

    def run_workflow(
        self,
        workflow_id: str,
        bindings: dict[str, Any],
        env: LocalTransactionalOSEnv,
        contract_templates: list[ContractPredicate],
        interpreter_oracle: InterpreterOracleFn,
        deopt_patch_oracle: DeoptPatchOracleFn,
        force_vanilla: bool = False,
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
        compiled_ver: int | None = None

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
            base_snap = cow.snapshot(env.workspace_dir, env.export_ui_state(), prefix="jit_base")

            # =====================================================================
            # TIER 3: OPTIMIZING_JIT (0 LLM calls, $0.00, Native Guarded Bytecode!)
            # =====================================================================
            if not force_vanilla and trace is not None and start_tier == JITTier.OPTIMIZING_JIT:
                pic_entry = trace.match_pic(shape0)
                if pic_entry is None and trace.pic_entries:
                    # Try executing primary IC branch so exact guard pinpoints drift IP for OSR!
                    pic_entry = trace.pic_entries[0]

                emit(
                    "tier_enter",
                    f"Entered OPTIMIZING_JIT v{trace.version} (IC={trace.ic_state}, 0 LLM calls)",
                    tier=JITTier.OPTIMIZING_JIT,
                )
                assert pic_entry is not None

                shadow_snap = cow.fork_branch(base_snap.snapshot_id, branch_name="jit_hot")
                shadow_env = LocalTransactionalOSEnv(
                    shadow_snap.workspace_dir,
                    shadow_snap.ui_state,
                    fault_schedule=env.fault_schedule,
                )
                step_snaps: list[str] = [shadow_snap.snapshot_id]
                executed_ops: list[TraceOp] = []

                for op in pic_entry.ops:
                    cur_obs = shadow_env.observe()
                    # Check embedded ShapeGuards BEFORE executing instruction
                    guard_failed: tuple[ShapeGuard, str] | None = None
                    for g in op.guards:
                        mg = g.materialize(bindings)
                        g_ok, g_reason = self._check_guard(mg, cur_obs, shadow_env.workspace_dir)
                        if not g_ok:
                            guard_failed = (mg, g_reason)
                            break

                    if guard_failed is not None:
                        bad_guard, bad_reason = guard_failed
                        # Instant CoW Rollback to last committed IP (exact OSR resume point!)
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

                    act = op.materialize(bindings)
                    se = self.classifier.classify(act)
                    if barrier.intercept(act, se):
                        emit("commit_barrier", f"Commit Barrier froze {act.signature()} at IP={op.ip}", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)
                        # Tier 4 approval for external action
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
                            # Runtime fault (e.g. surprise popup triggered mid-instruction!) -> DE-OPT!
                            safe_snap = step_snaps[-1]
                            ui, rb_ms = cow.rollback_to(safe_snap, env.workspace_dir)
                            cow.commit_snapshot(safe_snap)
                            env.load_ui_state(ui)
                            # Preserve modal state if fault injected one so OSR patcher sees it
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
                            emit(
                                "deopt_bailout",
                                f"RUNTIME DE-OPT at IP={op.ip} ({err})! CoW rollback in {rb_ms:.2f}ms -> OSR",
                                ip=op.ip,
                                tier=JITTier.OPTIMIZING_JIT,
                            )
                            break

                    sim_ms += exec_ms
                    executed_ops.append(op)
                    step_snaps.append(cow.snapshot(shadow_env.workspace_dir, shadow_env.export_ui_state(), prefix=f"jit_ip{op.ip}").snapshot_id)
                    emit("op_exec", f"Native JIT IP={op.ip}: {act.description} ({exec_ms:.2f}ms, $0)", ip=op.ip, tier=JITTier.OPTIMIZING_JIT)

                # Handle De-Optimization via On-Stack Replacement (OSR) + Polymorphic Recompilation!
                if deopt_frame is not None:
                    end_tier = JITTier.INTERPRETER
                    osr_reused = deopt_frame.committed_prefix_ops
                    ceo_calls += 1
                    sim_ms += self.ceo_call_ms
                    emit(
                        "osr_patch",
                        f"OSR resumed at IP={deopt_frame.failed_ip} (reused {osr_reused} committed steps) -> VLM patching drifted tail",
                        ip=deopt_frame.failed_ip,
                        tier=JITTier.INTERPRETER,
                    )
                    patch_steps = deopt_patch_oracle(deopt_frame, bindings, env.observe())
                    patched_ops: list[TraceOp] = list(executed_ops)
                    next_ip = len(patched_ops)
                    for act, guards in patch_steps:
                        se = self.classifier.classify(act)
                        _, exec_ms, _ = env.execute(act, allow_external=(se == SideEffectClass.EXTERNAL_IRR))
                        sim_ms += exec_ms + self.action_settle_ms
                        # Only record durable (non-one-off-modal-dismissal) ops into the new Polymorphic IC shape
                        if act.kind != "dismiss_modal":
                            patched_ops.append(
                                TraceOp(
                                    ip=next_ip,
                                    channel=act.channel,
                                    kind=act.kind,
                                    params_template=lift_action_to_template(act, bindings),
                                    guards=lift_guards(guards, bindings),
                                    description=lift_action_to_template(
                                        Action(act.channel, act.kind, {"d": act.description}), bindings
                                    )["d"],
                                )
                            )
                            next_ip += 1

                    # Recompile into Polymorphic Inline Cache (PIC) for the new drifted UI shape!
                    trace.version += 1
                    trace.upsert_pic(shape0, patched_ops)
                    trace.tier = JITTier.OPTIMIZING_JIT
                    end_tier = JITTier.OPTIMIZING_JIT
                    compiled_ver = trace.version
                    emit(
                        "jit_compile",
                        f"Recompiled Polymorphic JIT v{trace.version} (IC={trace.ic_state}) covering drifted UI shape!",
                        tier=JITTier.OPTIMIZING_JIT,
                    )
                else:
                    # Clean 0-LLM Optimizing JIT completion -> verify Tier 0 contracts in ~0.2ms!
                    contracts = self._materialize_contracts(contract_templates, bindings)
                    rep = self.tier0.evaluate(contracts, shadow_env.workspace_dir, shadow_env.observe())
                    if rep.passed:
                        cow.commit_snapshot(step_snaps[-1])
                        ui, _ = cow.rollback_to(step_snaps[-1], env.workspace_dir)
                        env.load_ui_state(ui)
                        pic_entry.hits += 1
                        trace.hotness += 1
                        emit(
                            "tier0_pass",
                            f"Tier 0 Contracts PASS in {rep.eval_ms:.2f}ms -> OPTIMIZING_JIT committed (0 LLM calls, $0.00!)",
                            tier=JITTier.OPTIMIZING_JIT,
                        )
                    else:
                        emit("deopt_bailout", f"Tier 0 postcondition mismatch: {rep.failed_facts}", tier=JITTier.OPTIMIZING_JIT)

            # =====================================================================
            # TIER 2: BASELINE_JIT (Warm Path: Smart Intern + CoW + Shape Feedback)
            # =====================================================================
            elif not force_vanilla and trace is not None and start_tier == JITTier.BASELINE_JIT:
                emit(
                    "tier_enter",
                    f"Entered BASELINE_JIT (hotness={trace.hotness}/{self.hot_threshold}) — 1-call Smart Intern + CoW",
                    tier=JITTier.BASELINE_JIT,
                )
                draft_calls += 1
                sim_ms += self.draft_call_ms
                pic_entry = trace.match_pic(shape0) or trace.pic_entries[0]
                shadow_snap = cow.fork_branch(base_snap.snapshot_id, branch_name="jit_warm")
                shadow_env = LocalTransactionalOSEnv(shadow_snap.workspace_dir, shadow_snap.ui_state)

                for op in pic_entry.ops:
                    act = op.materialize(bindings)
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
                    win_snap = cow.snapshot(shadow_env.workspace_dir, shadow_env.export_ui_state(), prefix="jit_warm_ok")
                    cow.commit_snapshot(win_snap.snapshot_id)
                    ui, _ = cow.rollback_to(win_snap.snapshot_id, env.workspace_dir)
                    env.load_ui_state(ui)
                    trace.hotness += 1
                    pic_entry.hits += 1
                    emit("tier0_pass", f"Tier 0 Contracts PASS in {rep.eval_ms:.2f}ms (0 CEO verify calls)", tier=JITTier.BASELINE_JIT)
                    if trace.hotness >= self.hot_threshold:
                        trace.tier = JITTier.OPTIMIZING_JIT
                        trace.version += 1
                        end_tier = JITTier.OPTIMIZING_JIT
                        compiled_ver = trace.version
                        emit(
                            "jit_compile",
                            f"PROMOTED to OPTIMIZING_JIT v{trace.version}! Future runs execute at 0 LLM calls / $0.00",
                            tier=JITTier.OPTIMIZING_JIT,
                        )

            # =====================================================================
            # TIER 1: INTERPRETER (Cold Path: Frontier VLM records Trace IR)
            # =====================================================================
            else:
                emit("tier_enter", "Entered INTERPRETER (Cold Path — Frontier VLM recording Trace IR)", tier=JITTier.INTERPRETER)
                raw_steps = interpreter_oracle(bindings, obs0, 0)
                recorded_ops: list[TraceOp] = []
                for ip, (act, guards) in enumerate(raw_steps):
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
                    compiled = CompiledTrace(
                        workflow_id=workflow_id,
                        version=1,
                        tier=JITTier.BASELINE_JIT,
                        hotness=1,
                        contract_templates=list(contract_templates),
                        compiled_at_ms=round((time.perf_counter() - t0_real) * 1000.0, 2),
                    )
                    compiled.upsert_pic(shape0, recorded_ops)
                    self.traces[workflow_id] = compiled
                    end_tier = JITTier.BASELINE_JIT
                    compiled_ver = 1
                    emit(
                        "jit_compile",
                        f"Lifted {len(recorded_ops)} ops into parameterized Trace IR v1 -> promoted to BASELINE_JIT",
                        tier=JITTier.BASELINE_JIT,
                    )

            # Final ground-truth contract verification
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
            compiled_new_version=compiled_ver,
            disassembly=cur_trace.disassemble() if cur_trace else [],
            events=events,
        )
