"""6-Run Progressive SpecOS-JIT Lifecycle & Live UI-Drift Benchmark (Zero GPU)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from specos.jit.engine import DeoptFrame, JITRunResult, SpecOSJITEngine
from specos.jit.ir import ShapeGuard
from specos.models import Action, Channel, ContractPredicate, Observation
from specos.noca_bridge.lite_client import LocalTransactionalOSEnv


UI_V1_STATE = {
    "active_window": "Finance Portal v1",
    "modal_alert": None,
    "a11y_nodes": [
        {"role": "menuitem", "name": "File"},
        {"role": "button", "name": "Export CSV"},
        {"role": "button", "name": "Refresh"},
    ],
    "dom_state": {"url": "https://finance.local/v1/reports", "inputs": {}},
    "last_exit_code": 0,
    "external_log": [],
    "step_counter": 0,
    "state_version": 1,
}

UI_V2_DRIFTED_STATE = {
    "active_window": "Finance Portal v2 (Redesigned)",
    "modal_alert": None,
    "a11y_nodes": [
        {"role": "menuitem", "name": "File"},
        {"role": "button", "name": "Download Report (v2)"},  # Renamed button! Triggers De-opt!
        {"role": "button", "name": "Refresh"},
    ],
    "dom_state": {"url": "https://finance.local/v2/reports", "inputs": {}},
    "last_exit_code": 0,
    "external_log": [],
    "step_counter": 0,
    "state_version": 1,
}


def _contract_templates() -> list[ContractPredicate]:
    return [
        ContractPredicate("csv_cell", {"path": "{report_file}", "row": 0, "col": "quarter", "val": "{quarter}"}),
        ContractPredicate("csv_cell", {"path": "{report_file}", "row": 0, "col": "amount", "val": "{amount}"}),
        ContractPredicate("json_path", {"path": "audit_{quarter}.json", "key": "verified", "val": True}),
    ]


def _interpreter_oracle(
    bindings: dict[str, Any],
    obs: Observation,
    _attempt: int,
) -> list[tuple[Action, list[ShapeGuard]]]:
    q = bindings["quarter"]
    amt = bindings["amount"]
    rf = bindings["report_file"]
    export_btn = (
        "Download Report (v2)"
        if any(n.get("name") == "Download Report (v2)" for n in obs.a11y_nodes)
        else "Export CSV"
    )
    csv_body = f"quarter,amount\n{q},{amt}\n"
    return [
        (
            Action(Channel.BROWSER, "navigate", {"url": f"https://finance.local/reports/{q}"}, f"Open {q} report page"),
            [ShapeGuard("g_ip0_modal", "no_modal")],
        ),
        (
            Action(Channel.TERMINAL, "write_file", {"path": f"staging_{q}.txt", "content": f"staged:{q}:{amt}"}, f"Stage {q} parameters"),
            [ShapeGuard("g_ip1_modal", "no_modal")],
        ),
        (
            Action(
                Channel.COMPUTER,
                "click",
                {"name": export_btn, "write_file": {"path": rf, "content": csv_body}},
                f"Click '{export_btn}' -> save {rf}",
            ),
            [
                ShapeGuard("g_ip2_modal", "no_modal"),
                ShapeGuard("g_ip2_btn", "ui_element_present", target=export_btn),
            ],
        ),
        (
            Action(
                Channel.TERMINAL,
                "run_cmd",
                {
                    "command": (
                        f"python3 -c \"import csv,json; r=list(csv.DictReader(open('{rf}')))[0]; "
                        f"assert r['amount']=='{amt}'; "
                        f"open('audit_{q}.json','w').write(json.dumps({{'quarter':'{q}','amount':{amt},'verified':True}}))\""
                    )
                },
                f"Validate {rf} and emit audit_{q}.json",
            ),
            [ShapeGuard("g_ip3_file", "file_exists", target=rf)],
        ),
    ]


def _deopt_patch_oracle(
    frame: DeoptFrame,
    bindings: dict[str, Any],
    obs: Observation,
) -> list[tuple[Action, list[ShapeGuard]]]:
    """VLM OSR patcher: repairs ONLY the drifted tail starting from `frame.failed_ip`!"""
    q = bindings["quarter"]
    amt = bindings["amount"]
    rf = bindings["report_file"]
    csv_body = f"quarter,amount\n{q},{amt}\n"
    steps: list[tuple[Action, list[ShapeGuard]]] = []
    if obs.modal_alert:
        steps.append((Action(Channel.COMPUTER, "dismiss_modal", {}, "Dismiss surprise modal"), []))
    steps.append(
        (
            Action(
                Channel.COMPUTER,
                "click",
                {"name": "Download Report (v2)", "write_file": {"path": rf, "content": csv_body}},
                f"Click 'Download Report (v2)' -> save {rf}",
            ),
            [
                ShapeGuard("g_ip2_modal_v2", "no_modal"),
                ShapeGuard("g_ip2_btn_v2", "ui_element_present", target="Download Report (v2)"),
            ],
        )
    )
    steps.append(
        (
            Action(
                Channel.TERMINAL,
                "run_cmd",
                {
                    "command": (
                        f"python3 -c \"import csv,json; r=list(csv.DictReader(open('{rf}')))[0]; "
                        f"assert r['amount']=='{amt}'; "
                        f"open('audit_{q}.json','w').write(json.dumps({{'quarter':'{q}','amount':{amt},'verified':True}}))\""
                    )
                },
                f"Validate {rf} and emit audit_{q}.json",
            ),
            [ShapeGuard("g_ip3_file_v2", "file_exists", target=rf)],
        )
    )
    return steps


def run_jit_drift_benchmark(output_json: Path | None = None) -> dict[str, Any]:
    workload = [
        {"quarter": "Q1", "amount": 180, "report_file": "report_Q1.csv", "ui": UI_V1_STATE, "label": "Run 1: Cold (INTERPRETER)"},
        {"quarter": "Q2", "amount": 240, "report_file": "report_Q2.csv", "ui": UI_V1_STATE, "label": "Run 2: Warm (BASELINE_JIT -> Compile)"},
        {"quarter": "Q3", "amount": 310, "report_file": "report_Q3.csv", "ui": UI_V1_STATE, "label": "Run 3: Hot (OPTIMIZING_JIT, 0 LLM)"},
        {"quarter": "Q4", "amount": 495, "report_file": "report_Q4.csv", "ui": UI_V1_STATE, "label": "Run 4: Hot (OPTIMIZING_JIT, 0 LLM)"},
        {"quarter": "Q5", "amount": 520, "report_file": "report_Q5.csv", "ui": UI_V2_DRIFTED_STATE, "label": "Run 5: UI DRIFT v2 (DE-OPT + OSR + Polymorphic Recompile)"},
        {"quarter": "Q6", "amount": 610, "report_file": "report_Q6.csv", "ui": UI_V2_DRIFTED_STATE, "label": "Run 6: Hot Polymorphic v2 (OPTIMIZING_JIT, 0 LLM)"},
    ]

    jit_engine = SpecOSJITEngine(hot_threshold=2)
    vanilla_engine = SpecOSJITEngine(hot_threshold=999)
    contracts = _contract_templates()

    jit_runs: list[JITRunResult] = []
    vanilla_runs: list[JITRunResult] = []

    for item in workload:
        bindings = {"quarter": item["quarter"], "amount": item["amount"], "report_file": item["report_file"]}
        with tempfile.TemporaryDirectory(prefix=f"specos_jit_{item['quarter']}_") as tmp_j:
            env_j = LocalTransactionalOSEnv(Path(tmp_j), initial_ui_state=item["ui"])
            res_j = jit_engine.run_workflow(
                workflow_id="quarterly_finance_export",
                bindings=bindings,
                env=env_j,
                contract_templates=contracts,
                interpreter_oracle=_interpreter_oracle,
                deopt_patch_oracle=_deopt_patch_oracle,
            )
            jit_runs.append(res_j)

        with tempfile.TemporaryDirectory(prefix=f"specos_van_{item['quarter']}_") as tmp_v:
            env_v = LocalTransactionalOSEnv(Path(tmp_v), initial_ui_state=item["ui"])
            res_v = vanilla_engine.run_workflow(
                workflow_id="quarterly_finance_export",
                bindings=bindings,
                env=env_v,
                contract_templates=contracts,
                interpreter_oracle=_interpreter_oracle,
                deopt_patch_oracle=_deopt_patch_oracle,
                force_vanilla=True,
            )
            vanilla_runs.append(res_v)

    total_van_ms = sum(r.simulated_wall_ms for r in vanilla_runs)
    total_jit_ms = sum(r.simulated_wall_ms for r in jit_runs)
    total_van_llm = sum(r.llm_calls for r in vanilla_runs)
    total_jit_llm = sum(r.llm_calls for r in jit_runs)
    total_van_cost = round(sum(r.estimated_cost_usd for r in vanilla_runs), 4)
    total_jit_cost = round(sum(r.estimated_cost_usd for r in jit_runs), 4)

    hot_avg_ms = sum(r.simulated_wall_ms for r in (jit_runs[2], jit_runs[3], jit_runs[5])) / 3.0
    van_avg_ms = total_van_ms / len(vanilla_runs)

    payload = {
        "summary": {
            "total_vanilla_wall_s": round(total_van_ms / 1000.0, 2),
            "total_jit_wall_s": round(total_jit_ms / 1000.0, 2),
            "cumulative_speedup": round(total_van_ms / max(1.0, total_jit_ms), 2),
            "steady_state_hot_speedup": round(van_avg_ms / max(1.0, hot_avg_ms), 1),
            "total_vanilla_llm_calls": total_van_llm,
            "total_jit_llm_calls": total_jit_llm,
            "llm_call_reduction_pct": round(100.0 * (1.0 - total_jit_llm / max(1, total_van_llm)), 1),
            "total_vanilla_cost_usd": total_van_cost,
            "total_jit_cost_usd": total_jit_cost,
            "final_ic_state": jit_runs[-1].ic_state,
            "all_succeeded": all(r.success for r in jit_runs),
        },
        "runs": [
            {
                "label": workload[i]["label"],
                "jit": asdict(jit_runs[i]),
                "vanilla": asdict(vanilla_runs[i]),
            }
            for i in range(len(workload))
        ],
        "final_disassembly": jit_runs[-1].disassembly,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def print_jit_report(data: dict[str, Any]) -> None:
    print("| Run | Start -> End Tier | IC State | LLM Calls (SpecOS vs Vanilla) | Wall Time (SpecOS vs Vanilla) | Cost ($) | Notes |")
    print("|---|---|---|---:|---:|---:|---|")
    for row in data["runs"]:
        j = row["jit"]
        v = row["vanilla"]
        note = ""
        if j["deopt_frame"]:
            df = j["deopt_frame"]
            note = f"DE-OPT IP={df['failed_ip']} ({df['rollback_ms']}ms CoW RB, OSR reused {j['osr_reused_steps']} ops)"
        elif j["compiled_new_version"]:
            note = f"Compiled v{j['compiled_new_version']}"
        elif j["llm_calls"] == 0:
            note = "0 LLM / $0.00 Native Bytecode!"
        print(
            f"| {row['label'].split(':')[0]} ({j['bindings']['quarter']}) | "
            f"{j['start_tier']} → {j['end_tier']} | {j['ic_state']} | "
            f"**{j['llm_calls']}** vs {v['llm_calls']} | "
            f"**{j['simulated_wall_ms']/1000:.3f}s** vs {v['simulated_wall_ms']/1000:.1f}s | "
            f"${j['estimated_cost_usd']:.3f} | {note} |"
        )
    s = data["summary"]
    print(
        f"\nCumulative 6-Run Speedup: {s['cumulative_speedup']}x | "
        f"Steady-State Hot Speedup: {s['steady_state_hot_speedup']}x | "
        f"LLM Calls Saved: {s['llm_call_reduction_pct']}% ({s['total_vanilla_llm_calls']} -> {s['total_jit_llm_calls']}) | "
        f"Cost: ${s['total_vanilla_cost_usd']} -> ${s['total_jit_cost_usd']} | Final IC: {s['final_ic_state']}"
    )
    print("\n--- Final Polymorphic JIT Disassembly ---")
    print("\n".join(data["final_disassembly"]))


if __name__ == "__main__":
    out = Path("eval_results/jit_drift_results.json")
    report = run_jit_drift_benchmark(output_json=out)
    print_jit_report(report)
    print(f"\nSaved JIT trace JSON to {out}")
