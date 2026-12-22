"""Comprehensive unit & integration tests for SpecOS (CoW, Classifier, Smart Intern C1-C7, Tiers 0-4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specos.classifier.side_effect_router import SideEffectClassifier
from specos.cow_engine.egress_barrier import EgressCommitBarrier, IrreversibilityBarrierError
from specos.cow_engine.overlay_manager import CoWShadowManager
from specos.draft.aimd_horizon import AIMDHorizonController
from specos.draft.channel_lowerer import ChannelLowerer
from specos.draft.dual_memory import DualGraphMemory
from specos.draft.entropy_forker import EntropyTreeForker
from specos.draft.pipelined_lookahead import LookaheadBuffer, PipelinedLookahead
from specos.eval.runner import run_ablation_suite
from specos.models import (
    Action,
    Channel,
    ContractPredicate,
    MicroProgram,
    MicroStep,
    Observation,
    SideEffectClass,
    StrategicBlueprint,
    Subgoal,
)
from specos.verification.tier0_contracts import Tier0ContractEvaluator
from specos.verification.tier2_bisect import Tier2EndStateBisector
from specos.verification.tier3_consensus import Tier3CrossModalConsensus


def _obs(state_id: str = "st_1", visual_tag: str = "ok", modal: str | None = None) -> Observation:
    return Observation(
        state_id=state_id,
        active_window="App",
        modal_alert=modal,
        a11y_nodes=[],
        dom_state={"url": "https://app.local", "inputs": {"to": "alex@co.com"}},
        last_exit_code=0,
        last_stdout="",
        last_stderr="",
        file_hashes={},
        visual_tag=visual_tag,
    )


def test_cow_sub_100ms_snapshot_and_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "budget.csv").write_text("item,amount\nGPU,100\n")

    cow = CoWShadowManager(ws, initial_ui_state={"step": 0})
    try:
        s0 = cow.snapshot(ws, {"step": 0}, prefix="base")
        (ws / "budget.csv").write_text("CORRUPTED")
        (ws / "extra.tmp").write_text("junk")

        ui, rb_ms = cow.rollback_to(s0.snapshot_id, ws)
        assert ui == {"step": 0}
        assert rb_ms < 100.0
        assert (ws / "budget.csv").read_text() == "item,amount\nGPU,100\n"
        assert not (ws / "extra.tmp").exists()
    finally:
        cow.cleanup()


def test_side_effect_classifier_and_zero_leak_barrier() -> None:
    clf = SideEffectClassifier()
    barrier = EgressCommitBarrier(speculative_mode=True)

    read_act = Action(Channel.TERMINAL, "run_cmd", {"command": "git status"})
    rev_act = Action(Channel.TERMINAL, "write_file", {"path": "budget.csv", "content": "a,b\n1,2\n"})
    irr_git = Action(Channel.TERMINAL, "run_cmd", {"command": "git push origin main"})
    irr_ui = Action(Channel.COMPUTER, "click", {"name": "Send Email"})
    irr_post = Action(Channel.BROWSER, "post_request", {"url": "https://pay.local/charge", "method": "POST"})

    assert clf.classify(read_act) == SideEffectClass.READ
    assert clf.classify(rev_act) == SideEffectClass.LOCAL_REV
    assert clf.classify(irr_git) == SideEffectClass.EXTERNAL_IRR
    assert clf.classify(irr_ui) == SideEffectClass.EXTERNAL_IRR
    assert clf.classify(irr_post) == SideEffectClass.EXTERNAL_IRR

    assert barrier.intercept(irr_post, SideEffectClass.EXTERNAL_IRR) is True
    with pytest.raises(IrreversibilityBarrierError):
        barrier.release_and_record(irr_post)

    barrier.speculative_mode = False
    rec = barrier.release_and_record(irr_post)
    assert rec["approved_by"] == "tier4_ceo_gate"


def test_tier0_contracts_and_path_traversal_guard(tmp_path: Path) -> None:
    (tmp_path / "budget.csv").write_text("item,amount\nA,10\nB,250\n")
    (tmp_path / "meta.json").write_text(json.dumps({"nested": {"ok": True}}))

    ev = Tier0ContractEvaluator()
    rep = ev.evaluate(
        [
            ContractPredicate("csv_cell", {"path": "budget.csv", "row": 1, "col": "amount", "val": "250"}),
            ContractPredicate("json_path", {"path": "meta.json", "key": "nested.ok", "val": True}),
            ContractPredicate("dom_value", {"selector": "to", "val": "alex@co.com"}),
        ],
        tmp_path,
        _obs(),
    )
    assert rep.passed is True
    assert rep.eval_ms < 25.0

    with pytest.raises(ValueError):
        ev.evaluate([ContractPredicate("file_exists", {"path": "../../etc/passwd"})], tmp_path, _obs())


def test_tier2_cow_git_bisect_ologk() -> None:
    bisector = Tier2EndStateBisector()
    sg = Subgoal(id="sg", description="visual task")
    # 8-step rollout: steps 0..4 good, step 5 breaks state (5..8 bad)
    observations = [_obs(f"st_{i}", visual_tag="good" if i <= 4 else "bad") for i in range(9)]

    res = bisector.verify_or_bisect(sg, observations, lambda _sg, o, _idx: (o.visual_tag == "good", o.visual_tag))
    assert res.all_valid is False
    assert res.committed_prefix_m == 4
    assert res.first_bad_index == 5
    # 1 optimistic end-state check + log2(8)=3 bisection checks = 4 total checks (vs 8 linear!)
    assert res.checks_used == 4


def test_tier3_cross_modal_gui_cli_consensus(tmp_path: Path) -> None:
    ws_gui = tmp_path / "gui"
    ws_cli = tmp_path / "cli"
    ws_gui.mkdir()
    ws_cli.mkdir()
    # Different JSON formatting (pretty vs compact) -> canonical hash MUST match!
    (ws_gui / "invoice.json").write_text(json.dumps({"total": 330, "tax": 30}, indent=2))
    (ws_cli / "invoice.json").write_text(json.dumps({"tax": 30, "total": 330}))

    t3 = Tier3CrossModalConsensus()
    res = t3.evaluate([("gui", ws_gui, _obs("st_a")), ("cli", ws_cli, _obs("st_b"))])
    assert res.agreed is True
    assert res.canonical_hashes["gui"] == res.canonical_hashes["cli"]


def test_smart_intern_c2_c3_c4_c6_c7() -> None:
    # C2: Lower multi-step GUI file write to 1 atomic CLI write
    lowerer = ChannelLowerer()
    prog = MicroProgram(
        subgoal_id="sg1",
        steps=[
            MicroStep(Action(Channel.COMPUTER, "click", {"name": "Open"})),
            MicroStep(Action(Channel.COMPUTER, "click", {"name": "Edit", "write_file": {"path": "a.txt", "content": "hi"}})),
        ],
    )
    low = lowerer.lower(prog, StrategicBlueprint(preferred_channels={"sg1": Channel.TERMINAL}))
    assert low.channel_lowered is True
    assert len(low.steps) == 1 and low.steps[0].action.channel == Channel.TERMINAL

    # C3: Entropy forking
    forker = EntropyTreeForker(entropy_threshold=0.72)
    a1 = Action(Channel.BROWSER, "click_dom", {"label": "A"})
    a2 = Action(Channel.BROWSER, "click_dom", {"label": "B"})
    branches = forker.build_branch_plans([MicroStep(a1, confidence=0.5, alternatives=[a2])])
    assert len(branches) == 2

    # C4: Dual-Graph Automaton + Taboo Graph
    mem = DualGraphMemory(promotion_threshold=2)
    mem.record_commit("fp1", "export", [MicroStep(a1)])
    assert mem.lookup_automaton("fp1", "export") is None
    mem.record_commit("fp1", "export", [MicroStep(a1)])
    hit = mem.lookup_automaton("fp1", "export")
    assert hit is not None and hit.source == "ui_automaton" and hit.draft_latency_ms == 0.0
    mem.record_rollback("fp2", a2, "dead_click")
    assert mem.is_taboo("fp2", a2) is True

    # C6: Pipelined lookahead
    la = PipelinedLookahead(enabled=True)
    la.stage(LookaheadBuffer("sg2", "snap_1", "snap_2", prog, work_ms=600.0))
    got = la.consume_if_matches("sg2", "snap_1", verify_window_ms=5500.0)
    assert got is not None and la.hidden_ms == 600.0

    # C7: AIMD horizon
    aimd = AIMDHorizonController(k=4, k_min=1, k_max=8)
    assert aimd.on_commit(4, 4) == 5
    assert aimd.on_rollback() == 2


def test_full_ablation_suite_end_to_end() -> None:
    data = run_ablation_suite()
    summary = {row["config"]: row for row in data["summary"]}

    vanilla = summary["1. Vanilla NOCA (Sequential)"]
    cascade = summary["2. Naive Cascade (Config Routing)"]
    full = summary["8. Full SpecOS (Tiers 0-4 + C1-C7)"]

    assert full["success_pct"] == 100.0
    assert full["irreversible_leaks"] == 0
    assert cascade["irreversible_leaks"] >= 1  # Proves Naive Cascade leaks without Commit Barrier!
    assert full["speedup"] >= 3.0
    assert full["ceo_calls"] < vanilla["ceo_calls"]
    assert full["automaton_hits"] >= 1
