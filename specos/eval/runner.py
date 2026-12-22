"""Full 8-Configuration Ablation Benchmark Runner & JSON Trace Exporter."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from specos.eval.scenarios import build_all_scenarios
from specos.models import EpisodeResult
from specos.orchestrator import SpecOSConfig, SpecOSOrchestrator


def build_ablation_configs() -> list[SpecOSConfig]:
    return [
        SpecOSConfig(name="1. Vanilla NOCA (Sequential)", mode="vanilla_sequential"),
        SpecOSConfig(name="2. Naive Cascade (Config Routing)", mode="naive_cascade"),
        SpecOSConfig(
            name="3. SpecOS (Naive 1-Step + Filmstrip)",
            mode="specos",
            enable_tier0=False,
            enable_tier1=False,
            enable_tier2_bisect=False,
            enable_tier3_consensus=False,
            enable_smart_intern=False,
            enable_lookahead=False,
            enable_aimd=False,
        ),
        SpecOSConfig(
            name="4. + Tier 0 Contracts + Tier 1 Invariants",
            mode="specos",
            enable_tier0=True,
            enable_tier1=True,
            enable_tier2_bisect=False,
            enable_tier3_consensus=False,
            enable_smart_intern=False,
            enable_lookahead=False,
            enable_aimd=False,
        ),
        SpecOSConfig(
            name="5. + Tier 2 End-State & CoW git bisect",
            mode="specos",
            enable_tier0=True,
            enable_tier1=True,
            enable_tier2_bisect=True,
            enable_tier3_consensus=False,
            enable_smart_intern=False,
            enable_lookahead=False,
            enable_aimd=False,
        ),
        SpecOSConfig(
            name="6. + Tier 3 GUI≡CLI Consensus",
            mode="specos",
            enable_tier0=True,
            enable_tier1=True,
            enable_tier2_bisect=True,
            enable_tier3_consensus=True,
            enable_smart_intern=False,
            enable_lookahead=False,
            enable_aimd=False,
        ),
        SpecOSConfig(
            name="7. + Smart Intern (C1-C5)",
            mode="specos",
            enable_tier0=True,
            enable_tier1=True,
            enable_tier2_bisect=True,
            enable_tier3_consensus=True,
            enable_smart_intern=True,
            enable_lookahead=False,
            enable_aimd=False,
        ),
        SpecOSConfig(
            name="8. Full SpecOS (Tiers 0-4 + C1-C7)",
            mode="specos",
            enable_tier0=True,
            enable_tier1=True,
            enable_tier2_bisect=True,
            enable_tier3_consensus=True,
            enable_smart_intern=True,
            enable_lookahead=True,
            enable_aimd=True,
        ),
    ]


def run_ablation_suite(output_json: Path | None = None) -> dict[str, Any]:
    scenarios = build_all_scenarios()
    configs = build_ablation_configs()

    all_results: dict[str, list[EpisodeResult]] = {}
    for cfg in configs:
        orch = SpecOSOrchestrator(cfg)
        cfg_results: list[EpisodeResult] = []
        for sc in scenarios:
            with tempfile.TemporaryDirectory(prefix=f"specos_eval_{sc.scenario_id}_") as tmp:
                res = orch.run_scenario(sc, Path(tmp))
                cfg_results.append(res)
        all_results[cfg.name] = cfg_results

    vanilla_wall = sum(r.simulated_wall_ms for r in all_results[configs[0].name])
    vanilla_ceo = sum(r.ceo_calls for r in all_results[configs[0].name])

    summary_rows: list[dict[str, Any]] = []
    for cfg in configs:
        rows = all_results[cfg.name]
        total_wall = sum(r.simulated_wall_ms for r in rows)
        total_ceo = sum(r.ceo_calls for r in rows)
        total_draft = sum(r.draft_calls for r in rows)
        total_leaks = sum(r.irreversible_leaks for r in rows)
        total_rb = sum(r.rollbacks for r in rows)
        avg_rb_ms = (
            sum(r.rollback_overhead_ms for r in rows) / max(1, len(rows))
        )
        success_rate = 100.0 * sum(1 for r in rows if r.success) / len(rows)
        partial_rate = 100.0 * sum(r.partial_credit for r in rows) / len(rows)
        speedup = vanilla_wall / max(1.0, total_wall)
        ceo_pct = 100.0 * total_ceo / max(1, vanilla_ceo)

        summary_rows.append(
            {
                "config": cfg.name,
                "speedup": round(speedup, 2),
                "total_wall_s": round(total_wall / 1000.0, 2),
                "success_pct": round(success_rate, 1),
                "partial_pct": round(partial_rate, 1),
                "ceo_calls": total_ceo,
                "ceo_calls_pct_of_vanilla": round(ceo_pct, 1),
                "draft_calls": total_draft,
                "automaton_hits": sum(r.automaton_hits for r in rows),
                "rollbacks": total_rb,
                "avg_cow_overhead_ms": round(avg_rb_ms, 2),
                "irreversible_leaks": total_leaks,
            }
        )

    payload = {
        "scenarios": [
            {
                "id": s.scenario_id,
                "title": s.title,
                "domain": s.domain,
                "goal": s.goal,
            }
            for s in scenarios
        ],
        "summary": summary_rows,
        "episodes": {
            cfg_name: [asdict(r) for r in res_list]
            for cfg_name, res_list in all_results.items()
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def print_markdown_table(summary: list[dict[str, Any]]) -> None:
    print(
        "| Configuration | Speedup | Wall Time (s) | Success % | CEO Calls (% of Vanilla) | Draft Calls | Avg CoW Overhead (ms) | Leaks |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary:
        print(
            f"| {r['config']} | **{r['speedup']:.2f}x** | {r['total_wall_s']:.1f}s | "
            f"{r['success_pct']:.1f}% | {r['ceo_calls']} ({r['ceo_calls_pct_of_vanilla']:.1f}%) | "
            f"{r['draft_calls']} | {r['avg_cow_overhead_ms']:.2f}ms | {r['irreversible_leaks']} |"
        )


if __name__ == "__main__":
    out_path = Path("eval_results/ablation_results.json")
    data = run_ablation_suite(output_json=out_path)
    print_markdown_table(data["summary"])
    print(f"\nSaved full JSON traces to {out_path}")
