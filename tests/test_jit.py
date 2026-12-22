"""Unit & integration tests for SpecOS-JIT (IR lifting, 3-tier promotion, 0-LLM hot path, CoW De-opt OSR, Polymorphic IC)."""

from __future__ import annotations

from specos.jit.benchmark import run_jit_drift_benchmark
from specos.jit.ir import Action, Channel, lift_action_to_template


def test_trace_ir_parameterization_and_lifting() -> None:
    act = Action(
        channel=Channel.TERMINAL,
        kind="write_file",
        params={"path": "report_Q1.csv", "content": "quarter,amount\nQ1,180\n"},
    )
    lifted = lift_action_to_template(act, {"quarter": "Q1", "amount": 180, "report_file": "report_Q1.csv"})
    assert lifted["path"] == "{report_file}"
    assert "{quarter}" in lifted["content"]
    assert "{amount}" in lifted["content"]


def test_six_run_jit_lifecycle_deopt_osr_and_polymorphic_ic() -> None:
    data = run_jit_drift_benchmark()
    summary = data["summary"]
    runs = data["runs"]

    assert summary["all_succeeded"] is True
    assert summary["cumulative_speedup"] >= 3.5
    assert summary["steady_state_hot_speedup"] >= 40.0
    assert summary["final_ic_state"] == "POLYMORPHIC(2)"

    # Run 1: Cold INTERPRETER
    assert runs[0]["jit"]["start_tier"] == "INTERPRETER"
    assert runs[0]["jit"]["end_tier"] == "BASELINE_JIT"
    assert runs[0]["jit"]["llm_calls"] == 4

    # Run 2: Warm BASELINE_JIT -> promotes to OPTIMIZING_JIT
    assert runs[1]["jit"]["start_tier"] == "BASELINE_JIT"
    assert runs[1]["jit"]["end_tier"] == "OPTIMIZING_JIT"
    assert runs[1]["jit"]["llm_calls"] == 1

    # Runs 3 & 4: Hot OPTIMIZING_JIT on brand-new Q3 & Q4 inputs -> ZERO LLM calls, $0.00!
    for idx in (2, 3):
        assert runs[idx]["jit"]["start_tier"] == "OPTIMIZING_JIT"
        assert runs[idx]["jit"]["llm_calls"] == 0
        assert runs[idx]["jit"]["estimated_cost_usd"] == 0.0

    # Run 5: Live UI v2 Drift -> Guard trips at IP=2, CoW rollback <100ms, OSR reuses 2 ops, Polymorphic IC!
    r5 = runs[4]["jit"]
    assert r5["deopt_frame"] is not None
    assert r5["deopt_frame"]["failed_ip"] == 2
    assert r5["deopt_frame"]["rollback_ms"] < 100.0
    assert r5["osr_reused_steps"] == 2
    assert r5["llm_calls"] == 1  # Only 1 VLM call to patch the drifted tail!
    assert r5["ic_state"] == "POLYMORPHIC(2)"

    # Run 6: Hot Polymorphic OPTIMIZING_JIT on UI v2 -> back to ZERO LLM calls, $0.00!
    r6 = runs[5]["jit"]
    assert r6["start_tier"] == "OPTIMIZING_JIT"
    assert r6["llm_calls"] == 0
    assert r6["estimated_cost_usd"] == 0.0
    assert r6["deopt_frame"] is None
