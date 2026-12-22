"""Head-to-Head SpecOS-JIT v1 (Raw Trace) vs. SpecOS-JIT v2 (Optimizing Compiler) Benchmark."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from specos.jit.engine import DeoptFrame, SpecOSJITEngine
from specos.jit.ir import ShapeGuard
from specos.models import Action, Channel, ContractPredicate, Observation
from specos.noca_bridge.lite_client import LocalTransactionalOSEnv


def _make_ui(button_name: str, url: str = "https://finance.local/reports") -> dict[str, Any]:
    return {
        "active_window": "Finance Portal",
        "modal_alert": None,
        "a11y_nodes": [
            {"role": "menuitem", "name": "File"},
            {"role": "button", "name": button_name},
        ],
        "dom_state": {"url": url, "inputs": {}},
        "last_exit_code": 0,
        "external_log": [],
        "step_counter": 0,
        "state_version": 1,
    }


def run_jit_v1_vs_v2_benchmark() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. IR Optimizer Pass (DCE + Guard Hoisting + Action Coalescing)
    # ------------------------------------------------------------------
    def noisy_oracle(b: dict[str, Any], obs: Observation, _: int) -> list[tuple[Action, list[ShapeGuard]]]:
        q, amt = b["quarter"], b["amount"]
        return [
            (Action(Channel.BROWSER, "navigate", {"url": f"https://finance.local/{q}"}, f"Open {q}"), [ShapeGuard("g1", "no_modal")]),
            (Action(Channel.BROWSER, "navigate", {"url": f"https://finance.local/{q}"}, f"Duplicate open {q}"), [ShapeGuard("g2", "no_modal")]),
            (Action(Channel.COMPUTER, "click", {"name": "Dead pixel", "dead_click": True}, "Dead click"), [ShapeGuard("g3", "no_modal")]),
            (Action(Channel.TERMINAL, "write_file", {"path": "draft.txt", "content": "temp_old"}, "Overwritten write"), [ShapeGuard("g4", "no_modal")]),
            (Action(Channel.TERMINAL, "write_file", {"path": "draft.txt", "content": f"final:{q}:{amt}"}, "Final draft write"), [ShapeGuard("g5", "no_modal")]),
            (Action(Channel.TERMINAL, "write_file", {"path": "meta.json", "content": json.dumps({"q": q, "amt": amt})}, "Write meta.json"), []),
            (Action(Channel.BROWSER, "type_dom", {"selector": "#q", "value": q}, "Fill quarter"), [ShapeGuard("g6", "no_modal")]),
            (Action(Channel.BROWSER, "type_dom", {"selector": "#amt", "value": str(amt)}, "Fill amount"), []),
        ]

    contracts_1 = [
        ContractPredicate("file_contains", {"path": "draft.txt", "substring": "final:{quarter}:{amount}"}),
        ContractPredicate("json_path", {"path": "meta.json", "key": "q", "val": "{quarter}"}),
        ContractPredicate("dom_value", {"selector": "#amt", "val": "{amount}"}),
    ]

    v1_eng = SpecOSJITEngine(
        enable_ir_optimizer=False,
        enable_lazy_cow=False,
        enable_subtrace_cache=False,
        enable_selector_generalization=False,
    )
    v2_eng = SpecOSJITEngine(
        enable_ir_optimizer=True,
        enable_lazy_cow=True,
        enable_subtrace_cache=True,
        enable_selector_generalization=True,
    )

    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        for q, amt in (("Q1", 100), ("Q2", 200), ("Q3", 300)):
            r1 = v1_eng.run_workflow("noisy_wf", {"quarter": q, "amount": amt}, LocalTransactionalOSEnv(Path(t1) / q, _make_ui("Export")), contracts_1, noisy_oracle, lambda f, b, o: [])
            r2 = v2_eng.run_workflow("noisy_wf", {"quarter": q, "amount": amt}, LocalTransactionalOSEnv(Path(t2) / q, _make_ui("Export")), contracts_1, noisy_oracle, lambda f, b, o: [])

    v1_ops = len(v1_eng.traces["noisy_wf"].pic_entries[0].ops)
    v2_ops = len(v2_eng.traces["noisy_wf"].pic_entries[0].ops)
    v1_guards = sum(len(o.guards) for o in v1_eng.traces["noisy_wf"].pic_entries[0].ops)
    v2_guards = sum(len(o.guards) for o in v2_eng.traces["noisy_wf"].pic_entries[0].ops)

    results["ir_optimizer_and_lazy_cow"] = {
        "v1_ops": v1_ops,
        "v2_ops": v2_ops,
        "ops_reduction_pct": round(100.0 * (1.0 - v2_ops / max(1, v1_ops)), 1),
        "v1_guards": v1_guards,
        "v2_guards": v2_guards,
        "guards_reduction_pct": round(100.0 * (1.0 - v2_guards / max(1, v1_guards)), 1),
        "v1_hot_cow_snapshots": r1.cow_snapshots_taken,
        "v2_hot_cow_snapshots": r2.cow_snapshots_taken,
        "v2_success": r2.success,
    }

    # ------------------------------------------------------------------
    # 2. Cross-Task Sub-Trace Prefix Reuse on Brand-New Unseen Workflow
    # ------------------------------------------------------------------
    def finance_wf(b: dict[str, Any], obs: Observation, _: int) -> list[tuple[Action, list[ShapeGuard]]]:
        q = b["quarter"]
        return [
            (Action(Channel.BROWSER, "navigate", {"url": f"https://portal.local/{q}"}, "Open portal"), [ShapeGuard("m0", "no_modal")]),
            (Action(Channel.TERMINAL, "write_file", {"path": "session.txt", "content": q}, "Stage session"), []),
            (Action(Channel.TERMINAL, "write_file", {"path": "finance_out.txt", "content": f"fin:{q}"}, "Write finance"), []),
            (Action(Channel.TERMINAL, "write_file", {"path": "done.txt", "content": "ok"}, "Mark done"), []),
        ]

    def unseen_tax_wf(b: dict[str, Any], obs: Observation, _: int) -> list[tuple[Action, list[ShapeGuard]]]:
        q = b["quarter"]
        return [
            (Action(Channel.BROWSER, "navigate", {"url": f"https://portal.local/{q}"}, "Open portal"), [ShapeGuard("m0", "no_modal")]),
            (Action(Channel.TERMINAL, "write_file", {"path": "session.txt", "content": q}, "Stage session"), []),
            (Action(Channel.TERMINAL, "write_file", {"path": "tax_audit.txt", "content": f"tax:{q}"}, "Write tax audit"), []),
            (Action(Channel.TERMINAL, "write_file", {"path": "tax_done.txt", "content": "ok"}, "Mark tax done"), []),
        ]

    with tempfile.TemporaryDirectory() as t_sub:
        c_fin = [ContractPredicate("file_exists", {"path": "finance_out.txt"})]
        c_tax = [ContractPredicate("file_contains", {"path": "tax_audit.txt", "substring": "tax:{quarter}"})]
        # Warm workflow A on both v1 and v2
        v1_eng.run_workflow("fin_a", {"quarter": "Q1"}, LocalTransactionalOSEnv(Path(t_sub) / "v1_a", _make_ui("Go")), c_fin, finance_wf, lambda f, b, o: [], shared_prefix_tag="portal_open_stage")
        v2_eng.run_workflow("fin_a", {"quarter": "Q1"}, LocalTransactionalOSEnv(Path(t_sub) / "v2_a", _make_ui("Go")), c_fin, finance_wf, lambda f, b, o: [], shared_prefix_tag="portal_open_stage")
        # Now run brand-new unseen workflow B (Run 1!)
        r1_unseen = v1_eng.run_workflow("tax_b", {"quarter": "Q9"}, LocalTransactionalOSEnv(Path(t_sub) / "v1_b", _make_ui("Go")), c_tax, unseen_tax_wf, lambda f, b, o: [], shared_prefix_tag="portal_open_stage")
        r2_unseen = v2_eng.run_workflow("tax_b", {"quarter": "Q9"}, LocalTransactionalOSEnv(Path(t_sub) / "v2_b", _make_ui("Go")), c_tax, unseen_tax_wf, lambda f, b, o: [], shared_prefix_tag="portal_open_stage")

    results["cross_task_subtrace_reuse"] = {
        "v1_unseen_run1_llm_calls": r1_unseen.llm_calls,
        "v2_unseen_run1_llm_calls": r2_unseen.llm_calls,
        "v2_reused_prefix_ops": r2_unseen.subtrace_reused_ops,
        "v2_success": r2_unseen.success,
    }

    # ------------------------------------------------------------------
    # 3. Dynamic Randomized DOM IDs (`export_btn_<hash>` across 6 runs)
    # ------------------------------------------------------------------
    dyn_ids = [
        "export_btn_a10f",
        "export_btn_a10f",  # Run 2 promotes to OPTIMIZING_JIT
        "export_btn_b92c",  # Run 3 mutates hash -> v2 generalizes to prefix `export_btn`!
        "export_btn_c44e",  # Run 4: v1 de-opts again, v2 hits 0 LLM!
        "export_btn_d71a",  # Run 5: v1 de-opts again, v2 hits 0 LLM!
        "export_btn_f009",  # Run 6: v1 de-opts again, v2 hits 0 LLM!
    ]

    def dyn_oracle(b: dict[str, Any], obs: Observation, _: int) -> list[tuple[Action, list[ShapeGuard]]]:
        btn = [n["name"] for n in obs.a11y_nodes if n["role"] == "button"][0]
        q = b["quarter"]
        return [
            (Action(Channel.BROWSER, "navigate", {"url": f"https://dyn.local/{q}"}, "Open dyn"), [ShapeGuard("d0", "no_modal")]),
            (Action(Channel.COMPUTER, "click", {"name": btn, "write_file": {"path": f"out_{q}.txt", "content": f"ok:{q}"}}, f"Click {btn}"), [ShapeGuard("d1", "ui_element_present", target=btn)]),
        ]

    def dyn_patch(frame: DeoptFrame, b: dict[str, Any], obs: Observation) -> list[tuple[Action, list[ShapeGuard]]]:
        btn = [n["name"] for n in obs.a11y_nodes if n["role"] == "button"][0]
        q = b["quarter"]
        return [
            (Action(Channel.COMPUTER, "click", {"name": btn, "write_file": {"path": f"out_{q}.txt", "content": f"ok:{q}"}}, f"Click {btn}"), [ShapeGuard("d1_p", "ui_element_present", target=btn)]),
        ]

    c_dyn = [ContractPredicate("file_contains", {"path": "out_{quarter}.txt", "substring": "ok:{quarter}"})]
    v1_dyn_deopts, v2_dyn_deopts = 0, 0
    v1_dyn_llm, v2_dyn_llm = 0, 0

    with tempfile.TemporaryDirectory() as t_dyn:
        for i, bid in enumerate(dyn_ids):
            q = f"R{i+1}"
            rr1 = v1_eng.run_workflow("dyn_wf", {"quarter": q}, LocalTransactionalOSEnv(Path(t_dyn) / f"v1_{q}", _make_ui(bid)), c_dyn, dyn_oracle, dyn_patch)
            rr2 = v2_eng.run_workflow("dyn_wf", {"quarter": q}, LocalTransactionalOSEnv(Path(t_dyn) / f"v2_{q}", _make_ui(bid)), c_dyn, dyn_oracle, dyn_patch)
            v1_dyn_deopts += 1 if rr1.deopt_frame else 0
            v2_dyn_deopts += 1 if rr2.deopt_frame else 0
            v1_dyn_llm += rr1.llm_calls
            v2_dyn_llm += rr2.llm_calls

    results["dynamic_selector_generalization"] = {
        "v1_deopts_across_6_runs": v1_dyn_deopts,
        "v2_deopts_across_6_runs": v2_dyn_deopts,
        "v1_total_llm_calls": v1_dyn_llm,
        "v2_total_llm_calls": v2_dyn_llm,
        "v2_final_ic_state": v2_eng.traces["dyn_wf"].ic_state,
    }

    # ------------------------------------------------------------------
    # 4. Truly Chaotic Unrelated Labels -> Megamorphic Cap & Partial IP Pin
    # ------------------------------------------------------------------
    chaos_labels = ["Alpha", "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"]
    with tempfile.TemporaryDirectory() as t_ch:
        for i, lbl in enumerate(chaos_labels):
            q = f"C{i+1}"
            rc = v2_eng.run_workflow("chaos_wf", {"quarter": q}, LocalTransactionalOSEnv(Path(t_ch) / q, _make_ui(lbl)), c_dyn, dyn_oracle, dyn_patch)
    ct = v2_eng.traces["chaos_wf"]
    results["megamorphic_guardrail"] = {
        "final_ic_state": ct.ic_state,
        "pic_entries_capped_at": len(ct.pic_entries),
        "megamorphic_pinned_ips": sorted(ct.megamorphic_ips),
        "last_run_success": rc.success,
    }

    return results


if __name__ == "__main__":
    report = run_jit_v1_vs_v2_benchmark()
    print(json.dumps(report, indent=2))
