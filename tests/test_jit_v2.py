"""Unit & integration tests for SpecOS-JIT v2 compiler passes and runtime loop optimizations."""

from __future__ import annotations

from specos.jit.benchmark_v2 import run_jit_v1_vs_v2_benchmark
from specos.jit.optimizer import generalize_dynamic_selector


def test_dynamic_selector_generalization_helper() -> None:
    assert generalize_dynamic_selector("export_btn_a10f", "export_btn_b92c") == ("ui_prefix_present", "export_btn")
    assert generalize_dynamic_selector("Alpha", "Bravo") is None
    assert generalize_dynamic_selector("Alpha", "Bravo", role="export") == ("ui_role_present", "export")


def test_jit_v1_vs_v2_compiler_improvements() -> None:
    res = run_jit_v1_vs_v2_benchmark()

    # 1. IR Optimizer shrinks ops & guards AND Lazy Epoch CoW slashes hot-path snapshots
    ir = res["ir_optimizer_and_lazy_cow"]
    assert ir["v2_success"] is True
    assert ir["v2_ops"] < ir["v1_ops"]
    assert ir["ops_reduction_pct"] >= 50.0
    assert ir["v2_guards"] < ir["v1_guards"]
    assert ir["v2_hot_cow_snapshots"] < ir["v1_hot_cow_snapshots"]

    # 2. Cross-task Sub-Trace cache cuts Run-1 LLM calls on a brand-new unseen workflow
    sub = res["cross_task_subtrace_reuse"]
    assert sub["v2_success"] is True
    assert sub["v2_reused_prefix_ops"] == 2
    assert sub["v2_unseen_run1_llm_calls"] < sub["v1_unseen_run1_llm_calls"]

    # 3. Anti-fragile selector generalization eliminates de-opt thrashing on randomized DOM IDs
    dyn = res["dynamic_selector_generalization"]
    assert dyn["v2_deopts_across_6_runs"] == 1
    assert dyn["v1_deopts_across_6_runs"] >= 4
    assert dyn["v2_total_llm_calls"] < dyn["v1_total_llm_calls"]
    assert dyn["v2_final_ic_state"] == "MONOMORPHIC"

    # 4. Truly chaotic unrelated labels cleanly hit MEGAMORPHIC cap without unbounded IC growth
    mega = res["megamorphic_guardrail"]
    assert mega["final_ic_state"] == "MEGAMORPHIC"
    assert mega["pic_entries_capped_at"] == 4
    assert mega["megamorphic_pinned_ips"] == [1]
    assert mega["last_run_success"] is True
