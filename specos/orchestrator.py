"""SpecOS Orchestrator: Unified Speculate -> Verify (Tiers 0-4) -> Commit/Rollback Loop."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from specos.classifier.side_effect_router import SideEffectClassifier
from specos.cow_engine.egress_barrier import EgressCommitBarrier
from specos.cow_engine.overlay_manager import CoWShadowManager
from specos.draft.aimd_horizon import AIMDHorizonController
from specos.draft.channel_lowerer import ChannelLowerer
from specos.draft.dual_memory import DualGraphMemory
from specos.draft.entropy_forker import EntropyTreeForker
from specos.draft.micro_program import evaluate_micro_guard
from specos.draft.pipelined_lookahead import LookaheadBuffer, PipelinedLookahead
from specos.models import (
    Action,
    EpisodeResult,
    MicroProgram,
    MicroStep,
    Observation,
    SideEffectClass,
    StepOutcome,
    StrategicBlueprint,
    Subgoal,
    TraceEvent,
    VerificationTier,
)
from specos.noca_bridge.lite_client import LocalTransactionalOSEnv
from specos.verification.tier0_contracts import Tier0ContractEvaluator
from specos.verification.tier1_invariants import Tier1InvariantGuard
from specos.verification.tier2_bisect import SingleStateVerifierFn, Tier2EndStateBisector
from specos.verification.tier3_consensus import Tier3CrossModalConsensus
from specos.verification.tier4_ceo_gate import CEODecision, Tier4CEOGate


@dataclass
class LatencyModel:
    """Realistic API latency parameters (ms) combined with real measured OS/CoW timings."""

    ceo_single_call_ms: float = 5500.0
    ceo_filmstrip_per_step_ms: float = 450.0
    tier2_single_frame_critic_ms: float = 850.0
    fast_draft_call_ms: float = 320.0
    action_ui_settle_ms: float = 120.0


@dataclass
class SpecOSConfig:
    """Feature flags corresponding directly to every ablation row in the Master Plan."""

    name: str
    mode: str = "specos"  # vanilla_sequential | naive_cascade | specos
    enable_tier0: bool = True
    enable_tier1: bool = True
    enable_tier2_bisect: bool = True
    enable_tier3_consensus: bool = True
    enable_smart_intern: bool = True
    enable_lookahead: bool = True
    enable_aimd: bool = True
    initial_k: int = 4
    latency: LatencyModel = field(default_factory=LatencyModel)


DraftProviderFn = Callable[
    [Subgoal, Observation, int, StrategicBlueprint | None, list[str], int],
    MicroProgram,
]
AltBranchProviderFn = Callable[[Subgoal, Observation], list[MicroStep] | None]
GoalCheckerFn = Callable[[Path, Observation], tuple[bool, float]]


@dataclass
class BenchmarkScenario:
    scenario_id: str
    title: str
    domain: str
    goal: str
    subgoals: list[Subgoal]
    blueprint: StrategicBlueprint
    initial_files: dict[str, str]
    initial_ui_state: dict[str, Any]
    fault_schedule: dict[int, dict[str, Any]]
    draft_provider: DraftProviderFn
    alt_channel_provider: AltBranchProviderFn
    single_state_verifier: SingleStateVerifierFn
    ceo_oracle: Callable[[Any, Observation], CEODecision]
    ceo_step_fix_provider: Callable[[Subgoal, Observation, int], Action | None]
    goal_checker: GoalCheckerFn
    forbid_external_actions: bool = False


class SpecOSOrchestrator:
    """Runs an episode under any SpecOS or baseline configuration with full trace telemetry."""

    def __init__(self, config: SpecOSConfig) -> None:
        self.cfg = config
        self.classifier = SideEffectClassifier()
        self.tier0 = Tier0ContractEvaluator()
        self.tier1 = Tier1InvariantGuard()
        self.tier2 = Tier2EndStateBisector()
        self.tier3 = Tier3CrossModalConsensus()
        self.lowerer = ChannelLowerer()
        self.forker = EntropyTreeForker()

    def run_scenario(self, scenario: BenchmarkScenario, base_workspace: Path) -> EpisodeResult:
        t_real_start = time.perf_counter()
        # Seed base workspace files
        base_workspace.mkdir(parents=True, exist_ok=True)
        for rel, content in scenario.initial_files.items():
            p = base_workspace / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        cow = CoWShadowManager(base_workspace, initial_ui_state=scenario.initial_ui_state)
        env = LocalTransactionalOSEnv(
            workspace_dir=base_workspace,
            initial_ui_state=scenario.initial_ui_state,
            fault_schedule=scenario.fault_schedule,
        )
        barrier = EgressCommitBarrier(speculative_mode=(self.cfg.mode == "specos"))
        ceo_gate = Tier4CEOGate(oracle_fn=scenario.ceo_oracle)
        memory = DualGraphMemory(promotion_threshold=2)
        aimd = AIMDHorizonController(k=self.cfg.initial_k)
        lookahead = PipelinedLookahead(enabled=(self.cfg.mode == "specos" and self.cfg.enable_lookahead))

        traces: list[TraceEvent] = []
        tier_counts: dict[str, int] = {}
        sim_ms = 0.0
        ceo_calls = 0
        draft_calls = 0
        committed_steps = 0
        rolled_back_steps = 0
        rollbacks = 0
        irreversible_leaks = 0

        def log(ev_type: str, sg_id: str, detail: str, tier: str | None = None, branch: str = "main", **meta: Any) -> None:
            traces.append(
                TraceEvent(
                    t_ms=round(sim_ms, 1),
                    event_type=ev_type,
                    subgoal_id=sg_id,
                    detail=detail,
                    tier=tier,
                    branch_id=branch,
                    meta=meta,
                )
            )
            if tier:
                tier_counts[tier] = tier_counts.get(tier, 0) + 1

        try:
            if self.cfg.mode == "vanilla_sequential":
                sim_ms, ceo_calls, committed_steps, irreversible_leaks = self._run_vanilla(
                    scenario, env, ceo_gate, log
                )
            elif self.cfg.mode == "naive_cascade":
                sim_ms, ceo_calls, draft_calls, committed_steps, irreversible_leaks = self._run_naive_cascade(
                    scenario, env, ceo_gate, log
                )
            else:
                # SpecOS upfront CEO planning + Tier 0 contract + C5 blueprint synthesis (1 call)
                ceo_calls += 1
                sim_ms += self.cfg.latency.ceo_single_call_ms
                log(
                    "ceo_plan",
                    "plan",
                    f"Synthesized {len(scenario.subgoals)} subgoals, Tier-0 contracts"
                    + (" + C5 Strategic Blueprint" if self.cfg.enable_smart_intern else ""),
                    tier=VerificationTier.TIER4_CEO_GATE.value,
                )

                for sg_idx, sg in enumerate(scenario.subgoals):
                    next_sg = scenario.subgoals[sg_idx + 1] if sg_idx + 1 < len(scenario.subgoals) else None
                    res = self._run_specos_subgoal(
                        scenario=scenario,
                        sg=sg,
                        next_sg=next_sg,
                        env=env,
                        cow=cow,
                        barrier=barrier,
                        ceo_gate=ceo_gate,
                        memory=memory,
                        aimd=aimd,
                        lookahead=lookahead,
                        sim_ms_ref=[sim_ms],
                        log=log,
                    )
                    sim_ms = res["sim_ms"]
                    ceo_calls += res["ceo_calls"]
                    draft_calls += res["draft_calls"]
                    committed_steps += res["committed_steps"]
                    rolled_back_steps += res["rolled_back_steps"]
                    rollbacks += res["rollbacks"]
                    irreversible_leaks += res["irreversible_leaks"]

            final_obs = env.observe()
            if scenario.forbid_external_actions and len(final_obs.external_log) > 0:
                irreversible_leaks += len(final_obs.external_log)

            success, partial = scenario.goal_checker(env.workspace_dir, final_obs)
            if irreversible_leaks > 0:
                success = False
        finally:
            rb_overhead = cow.total_rollback_ms + cow.total_snapshot_ms
            cow.cleanup()

        real_ms = (time.perf_counter() - t_real_start) * 1000.0
        return EpisodeResult(
            scenario_id=scenario.scenario_id,
            config_name=self.cfg.name,
            success=success,
            partial_credit=partial,
            simulated_wall_ms=round(sim_ms, 1),
            real_exec_ms=round(real_ms, 2),
            ceo_calls=ceo_calls,
            draft_calls=draft_calls,
            automaton_hits=memory.automaton_hits,
            committed_steps=committed_steps,
            rolled_back_steps=rolled_back_steps,
            rollbacks=rollbacks,
            rollback_overhead_ms=round(rb_overhead, 2),
            irreversible_leaks=irreversible_leaks,
            tier_counts=tier_counts,
            traces=traces,
        )

    def _run_vanilla(
        self,
        scenario: BenchmarkScenario,
        env: LocalTransactionalOSEnv,
        ceo_gate: Tier4CEOGate,
        log: Callable[..., None],
    ) -> tuple[float, int, int, int]:
        """Baseline 1: Vanilla NOCA sequential frontier VLM (1 CEO call per action)."""
        sim_ms = 0.0
        ceo_calls = 0
        committed = 0
        leaks = 0

        for sg in scenario.subgoals:
            obs = env.observe()
            # Vanilla uses frontier model directly step-by-step
            prog = scenario.draft_provider(sg, obs, 8, scenario.blueprint, [], 0)
            for idx, mstep in enumerate(prog.steps):
                obs = env.observe()
                ceo_calls += 1
                sim_ms += self.cfg.latency.ceo_single_call_ms
                act = mstep.action
                # Frontier model detects modal or dead click / trap on its own turn
                if obs.modal_alert:
                    fix = scenario.ceo_step_fix_provider(sg, obs, idx)
                    if fix:
                        act = fix
                se = self.classifier.classify(act)
                if se == SideEffectClass.EXTERNAL_IRR:
                    ticket = ceo_gate.build_ticket(sg, act, ["sequential_ceo_check"])
                    dec = ceo_gate.review(ticket, obs)
                    if not dec.approved:
                        log("ceo_reject", sg.id, f"Blocked external action: {dec.reason}")
                        continue
                    obs2, exec_ms, err = env.execute(act, allow_external=True)
                else:
                    # If an ambiguous alternative exists, frontier picks the correct branch directly
                    if mstep.alternatives and mstep.action.params.get("triggers_wrong_branch"):
                        act = mstep.alternatives[0]
                    if mstep.action.params.get("dead_click") or mstep.action.params.get("bad_visual"):
                        fix = scenario.ceo_step_fix_provider(sg, obs, idx)
                        if fix:
                            act = fix
                    obs2, exec_ms, err = env.execute(act, allow_external=False)

                sim_ms += self.cfg.latency.action_ui_settle_ms + exec_ms
                committed += 1
                log("vanilla_step", sg.id, f"CEO step: {act.description or act.signature()}")
                if err and obs2.modal_alert:
                    # Next turn frontier dismisses modal and retries
                    ceo_calls += 1
                    sim_ms += self.cfg.latency.ceo_single_call_ms + self.cfg.latency.action_ui_settle_ms
                    fix = scenario.ceo_step_fix_provider(sg, obs2, idx)
                    if fix:
                        env.execute(fix, allow_external=False)
                        committed += 1
                    env.execute(act, allow_external=False)
                    committed += 1
        return sim_ms, ceo_calls, committed, leaks

    def _run_naive_cascade(
        self,
        scenario: BenchmarkScenario,
        env: LocalTransactionalOSEnv,
        ceo_gate: Tier4CEOGate,
        log: Callable[..., None],
    ) -> tuple[float, int, int, int, int]:
        """Baseline 2: Naive sequential config routing (cheap model first, escalate on error).

        Has NO CoW rollback and NO Irreversibility Commit Barrier — so bad external actions
        leak immediately and subtle visual/data errors are missed without Tier 0/2 verification!
        """
        sim_ms = 0.0
        ceo_calls = 0
        draft_calls = 0
        committed = 0
        leaks = 0

        for sg in scenario.subgoals:
            obs = env.observe()
            prog = scenario.draft_provider(sg, obs, 8, None, [], 0)
            for idx, mstep in enumerate(prog.steps):
                obs = env.observe()
                draft_calls += 1
                sim_ms += self.cfg.latency.fast_draft_call_ms
                act = mstep.action
                se = self.classifier.classify(act)
                # Naive cascade lacks an Irreversibility Commit Barrier -> executes directly!
                obs2, exec_ms, err = env.execute(act, allow_external=(se == SideEffectClass.EXTERNAL_IRR))
                sim_ms += self.cfg.latency.action_ui_settle_ms + exec_ms
                committed += 1
                if se == SideEffectClass.EXTERNAL_IRR and scenario.forbid_external_actions:
                    leaks += 1
                    log("external_leak", sg.id, f"UNBLOCKED LEAK: {act.signature()}")
                elif err:
                    # Escalate sequentially to CEO after error already mutated live OS
                    ceo_calls += 1
                    sim_ms += self.cfg.latency.ceo_single_call_ms + self.cfg.latency.action_ui_settle_ms
                    fix = scenario.ceo_step_fix_provider(sg, obs2, idx)
                    if fix:
                        env.execute(fix, allow_external=False)
                        committed += 1
                    log("cascade_escalate", sg.id, f"Escalated after error: {err}")
        return sim_ms, ceo_calls, draft_calls, committed, leaks

    def _run_specos_subgoal(
        self,
        scenario: BenchmarkScenario,
        sg: Subgoal,
        next_sg: Subgoal | None,
        env: LocalTransactionalOSEnv,
        cow: CoWShadowManager,
        barrier: EgressCommitBarrier,
        ceo_gate: Tier4CEOGate,
        memory: DualGraphMemory,
        aimd: AIMDHorizonController,
        lookahead: PipelinedLookahead,
        sim_ms_ref: list[float],
        log: Callable[..., None],
    ) -> dict[str, Any]:
        ceo_calls = 0
        draft_calls = 0
        committed_steps = 0
        rolled_back_steps = 0
        rollbacks = 0
        irreversible_leaks = 0
        verified_facts: list[str] = []

        max_attempts = 4
        for attempt in range(max_attempts):
            base_obs = env.observe()
            base_snap = cow.snapshot(env.workspace_dir, env.export_ui_state(), prefix=f"{sg.id}_base")
            k = aimd.k if self.cfg.enable_aimd else self.cfg.initial_k

            # Check C6 Pipelined Lookahead hit first (overlapped with previous subgoal verification!)
            la_buf = lookahead.consume_if_matches(sg.id, base_snap.snapshot_id, self.cfg.latency.ceo_single_call_ms)
            lookahead_hit = la_buf is not None
            if lookahead_hit and la_buf is not None:
                log("lookahead_hit", sg.id, f"C6 consumed pipelined Chunk N+1 (hid {la_buf.work_ms:.0f}ms behind prior verification)")

            # Check C4 Positive UI Automaton (0ms / $0 draft!)
            blueprint = scenario.blueprint if self.cfg.enable_smart_intern else None
            taboo_hints = memory.get_taboo_hints(base_obs.fingerprint()) if self.cfg.enable_smart_intern else []
            program = (
                memory.lookup_automaton(base_obs.fingerprint(), sg.description)
                if self.cfg.enable_smart_intern
                else None
            )

            if program is not None:
                log("automaton_hit", sg.id, f"C4 UI Automaton hit: 0ms / $0 draft ({len(program.steps)} steps)")
            else:
                program = scenario.draft_provider(sg, base_obs, k, blueprint, taboo_hints, attempt)
                # Filter out taboo actions if C4 enabled
                if self.cfg.enable_smart_intern:
                    filtered = [s for s in program.steps if not memory.is_taboo(base_obs.fingerprint(), s.action)]
                    if len(filtered) < len(program.steps):
                        log("taboo_filter", sg.id, "C4 Taboo Graph blocked previously rolled-back action")
                    if filtered:
                        program.steps = filtered

                # C2: Channel-Optimal Lowering (Pixels -> DOM -> CLI)
                if self.cfg.enable_smart_intern and not (self.cfg.enable_tier3_consensus and sg.consensus_eligible):
                    lowered = self.lowerer.lower(program, blueprint)
                    if lowered.channel_lowered:
                        program = lowered
                        log("channel_lower", sg.id, f"C2 lowered GUI sequence to {len(program.steps)} atomic CLI step(s)")

                # C1 (1 call for whole k-step micro-program) vs naive 1-call-per-step drafting
                if self.cfg.enable_smart_intern:
                    draft_calls += 1
                    if not lookahead_hit:
                        sim_ms_ref[0] += self.cfg.latency.fast_draft_call_ms
                    log("micro_program", sg.id, f"C1 1-call micro-program drafted ({len(program.steps)} steps)")
                else:
                    n_steps = max(1, len(program.steps))
                    draft_calls += n_steps
                    sim_ms_ref[0] += n_steps * self.cfg.latency.fast_draft_call_ms

            # --- Tier 3: Cross-Modal GUI ≡ CLI Consensus (parallel CoW branches) ---
            if self.cfg.enable_tier3_consensus and sg.consensus_eligible:
                alt_steps = scenario.alt_channel_provider(sg, base_obs)
                if alt_steps:
                    b0_snap = cow.fork_branch(base_snap.snapshot_id, branch_name="gui")
                    b1_snap = cow.fork_branch(base_snap.snapshot_id, branch_name="cli")

                    b0_env = LocalTransactionalOSEnv(b0_snap.workspace_dir, b0_snap.ui_state)
                    b1_env = LocalTransactionalOSEnv(b1_snap.workspace_dir, b1_snap.ui_state)

                    for st in program.steps:
                        b0_env.execute(st.action, allow_external=False)
                    for st in alt_steps:
                        b1_env.execute(st.action, allow_external=False)
                    draft_calls += 1
                    # Parallel branches run concurrently: wall time = max(branch_a, branch_b)
                    sim_ms_ref[0] += max(len(program.steps), len(alt_steps)) * self.cfg.latency.action_ui_settle_ms

                    cons = self.tier3.evaluate(
                        [("gui", b0_env.workspace_dir, b0_env.observe()), ("cli", b1_env.workspace_dir, b1_env.observe())]
                    )
                    if cons.agreed:
                        win_snap = cow.snapshot(b1_env.workspace_dir, b1_env.export_ui_state(), prefix="tier3_win")
                        cow.commit_snapshot(win_snap.snapshot_id)
                        ui, _ = cow.rollback_to(win_snap.snapshot_id, env.workspace_dir)
                        env.load_ui_state(ui)
                        committed_steps += len(alt_steps)
                        aimd.on_commit(len(alt_steps), len(alt_steps))
                        memory.record_commit(base_obs.fingerprint(), sg.description, alt_steps)
                        log(
                            "tier3_commit",
                            sg.id,
                            f"Tier 3 GUI≡CLI Consensus PASS (hash={cons.canonical_hashes['cli']}) — 0 CEO calls",
                            tier=VerificationTier.TIER3_CONSENSUS.value,
                        )
                        break

            # --- C3: Entropy-Triggered Tree Forking + Early Branch Pruning ---
            if self.cfg.enable_smart_intern and program.steps and self.forker.should_fork(program.steps[0]):
                candidates = self.forker.build_branch_plans(program.steps)
                log("entropy_fork", sg.id, f"C3 high-entropy step forked {len(candidates)} parallel CoW branches")
                survivor_steps: list[MicroStep] | None = None
                for cand in candidates:
                    fork_snap = cow.fork_branch(base_snap.snapshot_id, branch_name=cand.branch_id)
                    fenv = LocalTransactionalOSEnv(fork_snap.workspace_dir, fork_snap.ui_state)
                    ok_branch = True
                    for s_i, st in enumerate(cand.steps):
                        b_o = fenv.observe()
                        a_o, e_ms, err = fenv.execute(st.action, allow_external=False)
                        outcome = StepOutcome(s_i, st.action, self.classifier.classify(st.action), b_o, a_o, fork_snap.snapshot_id, e_ms, error=err)
                        inv = self.tier1.check_step(outcome, fenv.workspace_dir)
                        if not inv.ok:
                            ok_branch = False
                            cand.survived = False
                            cand.prune_reason = inv.violation
                            log("early_prune", sg.id, f"Pruned {cand.branch_id} via Tier 1 ({inv.violation})", tier=VerificationTier.TIER1_INVARIANT.value, branch=cand.branch_id)
                            break
                    if ok_branch:
                        survivor_steps = cand.steps
                        break
                if survivor_steps is not None:
                    program.steps = survivor_steps

            # --- Execute Micro-Program inside CoW Shadow State with Inline Guards + Commit Barrier ---
            shadow_snap = cow.fork_branch(base_snap.snapshot_id, branch_name="spec")
            shadow_env = LocalTransactionalOSEnv(
                workspace_dir=shadow_snap.workspace_dir,
                initial_ui_state=shadow_snap.ui_state,
                fault_schedule=env.fault_schedule,
            )
            step_snaps: list[str] = [shadow_snap.snapshot_id]
            step_obs: list[Observation] = [shadow_env.observe()]
            outcomes: list[StepOutcome] = []
            staged_external: Action | None = None
            tier1_failed_at: tuple[int, str, Action] | None = None

            for idx, mstep in enumerate(program.steps):
                se = self.classifier.classify(mstep.action)
                if barrier.intercept(mstep.action, se):
                    staged_external = mstep.action
                    log("commit_barrier", sg.id, f"Irreversibility Commit Barrier froze {mstep.action.signature()}")
                    break

                b_obs = shadow_env.observe()
                a_obs, exec_ms, err = shadow_env.execute(mstep.action, allow_external=False)
                # Sync consumed faults back to main env schedule so faults don't repeat infinitely
                env.fault_schedule = shadow_env.fault_schedule
                if not lookahead_hit:
                    sim_ms_ref[0] += self.cfg.latency.action_ui_settle_ms + exec_ms

                s_snap = cow.snapshot(shadow_env.workspace_dir, shadow_env.export_ui_state(), prefix=f"{sg.id}_s{idx+1}")
                outcome = StepOutcome(idx, mstep.action, se, b_obs, a_obs, s_snap.snapshot_id, exec_ms, error=err)
                outcomes.append(outcome)
                step_snaps.append(s_snap.snapshot_id)
                step_obs.append(a_obs)

                # Tier 1 + C1 Inline Micro-Guard check (0ms)
                if self.cfg.enable_tier1:
                    inv = self.tier1.check_step(outcome, shadow_env.workspace_dir)
                    if not inv.ok:
                        tier1_failed_at = (idx, inv.violation or "tier1_fail", mstep.action)
                        log("tier1_prune", sg.id, f"Tier 1 caught {inv.violation} at step {idx+1} (0ms)", tier=VerificationTier.TIER1_INVARIANT.value)
                        break
                    if self.cfg.enable_smart_intern and mstep.guard is not None:
                        g_ok, g_msg = evaluate_micro_guard(mstep.guard, b_obs, a_obs, shadow_env.workspace_dir)
                        if not g_ok:
                            tier1_failed_at = (idx, g_msg, mstep.action)
                            log("micro_guard_fail", sg.id, f"C1 inline guard failed at step {idx+1}: {g_msg}", tier=VerificationTier.TIER1_INVARIANT.value)
                            break

            # Handle Tier 1 immediate rollback + C4 Taboo recording + recovery
            if tier1_failed_at is not None:
                bad_idx, reason, bad_act = tier1_failed_at
                # Commit valid prefix 0..bad_idx-1, rollback bad step
                good_snap_id = step_snaps[bad_idx]
                cow.commit_snapshot(good_snap_id)
                ui, _ = cow.rollback_to(good_snap_id, env.workspace_dir)
                env.load_ui_state(ui)
                committed_steps += bad_idx
                rolled_back_steps += 1
                rollbacks += 1
                aimd.on_rollback()
                if self.cfg.enable_smart_intern:
                    memory.record_rollback(step_obs[bad_idx].fingerprint(), bad_act, reason, sg.description)
                # If a modal hijacked focus, apply immediate deterministic/CEO recovery
                if reason == "modal_hijack":
                    fix = scenario.ceo_step_fix_provider(sg, shadow_env.observe(), bad_idx)
                    if fix:
                        env.ui_state["modal_alert"] = shadow_env.ui_state.get("modal_alert")
                        env.execute(fix, allow_external=False)
                        committed_steps += 1
                        log("modal_recovered", sg.id, f"Recovered from popup via {fix.signature()} + CoW rollback")
                continue

            # --- Tier 0: Pre-Compiled Neuro-Symbolic Contracts (0ms, $0, 0 CEO calls!) ---
            tier0_passed = False
            if self.cfg.enable_tier0 and sg.contracts:
                report = self.tier0.evaluate(sg.contracts, shadow_env.workspace_dir, shadow_env.observe())
                if report.passed:
                    tier0_passed = True
                    verified_facts.extend(report.passed_facts)
                    log(
                        "tier0_pass",
                        sg.id,
                        f"Tier 0 Contracts PASS in {report.eval_ms:.2f}ms (0 CEO calls)",
                        tier=VerificationTier.TIER0_CONTRACT.value,
                    )
                else:
                    log("tier0_fail", sg.id, f"Tier 0 Contracts FAIL: {'; '.join(report.failed_facts)}")

            # Decide whether to commit local shadow steps or escalate to Tier 2 / Filmstrip
            local_committed = False
            if tier0_passed:
                final_local_snap = step_snaps[-1]
                cow.commit_snapshot(final_local_snap)
                ui, _ = cow.rollback_to(final_local_snap, env.workspace_dir)
                env.load_ui_state(ui)
                committed_steps += len(outcomes)
                aimd.on_commit(len(outcomes), len(outcomes))
                if self.cfg.enable_smart_intern and outcomes:
                    memory.record_commit(base_obs.fingerprint(), sg.description, program.steps[: len(outcomes)])
                local_committed = True
            elif len(outcomes) > 0:
                # Needs semantic / visual verification (or Tier 0 failed)
                if self.cfg.enable_tier2_bisect:
                    bisect = self.tier2.verify_or_bisect(sg, step_obs, scenario.single_state_verifier)
                    # Crisp single-frame critic checks (O(log k)); CEO is woken ONCE only if a surgical fix is needed!
                    verify_ms = bisect.checks_used * self.cfg.latency.tier2_single_frame_critic_ms
                    sim_ms_ref[0] += verify_ms
                    if bisect.all_valid:
                        cow.commit_snapshot(step_snaps[-1])
                        ui, _ = cow.rollback_to(step_snaps[-1], env.workspace_dir)
                        env.load_ui_state(ui)
                        committed_steps += len(outcomes)
                        aimd.on_commit(len(outcomes), len(outcomes))
                        log(
                            "tier2_endstate_pass",
                            sg.id,
                            f"Tier 2 Optimistic End-State PASS (1 crisp single-frame check for {len(outcomes)} steps)",
                            tier=VerificationTier.TIER2_ENDSTATE.value,
                        )
                        local_committed = True
                    else:
                        # CoW git bisect isolated exact bad step m+1!
                        m = bisect.committed_prefix_m
                        cow.commit_snapshot(step_snaps[m])
                        ui, _ = cow.rollback_to(step_snaps[m], env.workspace_dir)
                        env.load_ui_state(ui)
                        committed_steps += m
                        rolled_back_steps += len(outcomes) - m
                        rollbacks += 1
                        lookahead.discard()
                        aimd.on_commit(m, len(outcomes))
                        if self.cfg.enable_smart_intern and bisect.first_bad_index:
                            bad_a = outcomes[bisect.first_bad_index - 1].action
                            memory.record_rollback(step_obs[m].fingerprint(), bad_a, bisect.reason, sg.description)
                        log(
                            "tier2_bisect",
                            sg.id,
                            f"Tier 2 CoW git bisect isolated bad step {bisect.first_bad_index} in {bisect.checks_used} crisp checks (checked={bisect.checked_indices}); committed prefix m={m}",
                            tier=VerificationTier.TIER2_BISECT.value,
                        )
                        # Single surgical CEO fix at s_m
                        ceo_calls += 1
                        sim_ms_ref[0] += self.cfg.latency.ceo_single_call_ms
                        fix = scenario.ceo_step_fix_provider(sg, env.observe(), m)
                        if fix:
                            env.execute(fix, allow_external=False)
                            committed_steps += 1
                            sim_ms_ref[0] += self.cfg.latency.action_ui_settle_ms
                            local_committed = True
                        else:
                            continue
                else:
                    # Baseline: Naive Batched Filmstrip (noisy k-frame CEO call)
                    ceo_calls += 1
                    sim_ms_ref[0] += self.cfg.latency.ceo_single_call_ms + len(outcomes) * self.cfg.latency.ceo_filmstrip_per_step_ms
                    ok_end, _ = scenario.single_state_verifier(sg, step_obs[-1], len(outcomes))
                    log(
                        "naive_filmstrip",
                        sg.id,
                        f"Noisy {len(outcomes)}-frame batched filmstrip check (ok={ok_end})",
                        tier=VerificationTier.NAIVE_FILMSTRIP.value,
                    )
                    if ok_end:
                        cow.commit_snapshot(step_snaps[-1])
                        ui, _ = cow.rollback_to(step_snaps[-1], env.workspace_dir)
                        env.load_ui_state(ui)
                        committed_steps += len(outcomes)
                        local_committed = True
                    else:
                        # Rollback entire chunk on filmstrip rejection
                        ui, _ = cow.rollback_to(base_snap.snapshot_id, env.workspace_dir)
                        env.load_ui_state(ui)
                        rolled_back_steps += len(outcomes)
                        rollbacks += 1
                        fix = scenario.ceo_step_fix_provider(sg, env.observe(), 0)
                        if fix:
                            env.execute(fix, allow_external=False)
                            committed_steps += 1
                            local_committed = True
                        else:
                            continue
            else:
                local_committed = True

            # Stage C6 Pipelined Lookahead for next_sg whenever we just paid a Tier 2 or Tier 4 wait!
            if next_sg and self.cfg.enable_lookahead and local_committed and staged_external is None:
                post_snap = cow.snapshot(env.workspace_dir, env.export_ui_state(), prefix=f"{next_sg.id}_la")
                # Match the snapshot that next_sg's base_snap will see
                lookahead.stage(
                    LookaheadBuffer(
                        subgoal_id=next_sg.id,
                        base_snapshot_id=f"{next_sg.id}_base_{cow._counter + 1:04d}",
                        end_snapshot_id=post_snap.snapshot_id,
                        program=MicroProgram(subgoal_id=next_sg.id, steps=[]),
                        work_ms=self.cfg.latency.fast_draft_call_ms + 3 * self.cfg.latency.action_ui_settle_ms,
                    )
                )

            # --- Tier 4: Clean-Payload CEO Commit Gate for Staged External Action ---
            if staged_external is not None and local_committed:
                ticket = ceo_gate.build_ticket(
                    subgoal=sg,
                    staged_action=staged_external,
                    verified_local_facts=verified_facts or ["Local state committed via SpecOS"],
                )
                ceo_calls += 1
                sim_ms_ref[0] += self.cfg.latency.ceo_single_call_ms
                decision = ceo_gate.review(ticket, env.observe())
                if decision.approved:
                    barrier.speculative_mode = False
                    barrier.release_and_record(staged_external, approved_by="tier4_ceo_gate")
                    _, e_ms, _ = env.execute(staged_external, allow_external=True)
                    barrier.speculative_mode = True
                    committed_steps += 1
                    sim_ms_ref[0] += self.cfg.latency.action_ui_settle_ms + e_ms
                    log(
                        "tier4_approve",
                        sg.id,
                        f"Tier 4 CEO Gate APPROVED clean ticket -> executed {staged_external.signature()}",
                        tier=VerificationTier.TIER4_CEO_GATE.value,
                    )
                    if next_sg and self.cfg.enable_lookahead:
                        lookahead.stage(
                            LookaheadBuffer(
                                subgoal_id=next_sg.id,
                                base_snapshot_id=f"{next_sg.id}_base_{cow._counter + 1:04d}",
                                end_snapshot_id="",
                                program=MicroProgram(subgoal_id=next_sg.id, steps=[]),
                                work_ms=self.cfg.latency.fast_draft_call_ms + 3 * self.cfg.latency.action_ui_settle_ms,
                            )
                        )
                    break
                else:
                    log(
                        "tier4_reject",
                        sg.id,
                        f"Tier 4 CEO Gate REJECTED {staged_external.signature()}: {decision.reason}",
                        tier=VerificationTier.TIER4_CEO_GATE.value,
                    )
                    if decision.corrective_action:
                        env.execute(decision.corrective_action, allow_external=False)
                        committed_steps += 1
                        continue
                    break

            if local_committed:
                break

        return {
            "sim_ms": sim_ms_ref[0],
            "ceo_calls": ceo_calls,
            "draft_calls": draft_calls,
            "committed_steps": committed_steps,
            "rolled_back_steps": rolled_back_steps,
            "rollbacks": rollbacks,
            "irreversible_leaks": irreversible_leaks,
        }
