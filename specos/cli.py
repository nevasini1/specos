"""Unified SpecOS CLI (`specos compile-noca`, `specos bench`, `specos jit-demo`, `specos chrome-demo`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from specos.compiler.noca_compiler import compile_noca_log
from specos.eval.runner import print_markdown_table, run_ablation_suite
from specos.jit.benchmark import print_jit_report, run_jit_drift_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="specos",
        description="SpecOS: Transactional Speculative Execution & Tracing JIT Compiler for OS Agents on NVIDIA NOCA",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser("compile-noca", help="Compile a NOCA Lite SQLite/JSON trace into a standalone $0 JIT Python script")
    p_comp.add_argument("input_path", type=Path, help="Path to NOCA lite.sqlite3 or JSON trace")
    p_comp.add_argument("-o", "--out", type=Path, default=Path("compiled_noca_agent.py"), help="Output Python script path")
    p_comp.add_argument("--slot", action="append", default=[], help="Slot binding to parameterize, e.g. --slot quarter=Q1")

    p_bench = sub.add_parser("bench", help="Run full 64-episode ablation benchmark suite")
    p_bench.add_argument("-o", "--out", type=Path, default=Path("eval_results/ablation_results.json"))

    p_jit = sub.add_parser("jit-demo", help="Run 6-run progressive SpecOS-JIT UI-drift benchmark")
    p_jit.add_argument("-o", "--out", type=Path, default=Path("eval_results/jit_drift_results.json"))

    sub.add_parser("jit-v2", help="Run head-to-head JIT v1 vs v2 compiler optimization benchmark")

    p_chr = sub.add_parser("chrome-demo", help="Run real headless Chromium SpecOS-JIT + Network Commit Barrier demo")
    p_chr.add_argument("-o", "--out-dir", type=Path, default=Path("docs/assets"))

    args = parser.parse_args()

    if args.cmd == "compile-noca":
        slots = dict(item.split("=", 1) for item in args.slot if "=" in item)
        res = compile_noca_log(args.input_path, args.out, slots=slots)
        print(f"Compiled NOCA trace '{res.workflow_id}' -> {res.output_script}")
        print(f"  Total ops: {res.total_ops} (reversible={res.reversible_ops}, commit_barriers={res.barrier_ops})")
        print(f"  Parameterized slots: {res.slots}")
        print("\n".join(res.disassembly))
    elif args.cmd == "bench":
        data = run_ablation_suite(output_json=args.out)
        print_markdown_table(data["summary"])
    elif args.cmd == "jit-demo":
        data = run_jit_drift_benchmark(output_json=args.out)
        print_jit_report(data)
    elif args.cmd == "jit-v2":
        import json
        from specos.jit.benchmark_v2 import run_jit_v1_vs_v2_benchmark
        print(json.dumps(run_jit_v1_vs_v2_benchmark(), indent=2))
    elif args.cmd == "chrome-demo":
        from specos.browser_live.chromium_jit import run_live_chromium_jit_demo
        res = run_live_chromium_jit_demo(args.out_dir)
        print(f"Real Chromium Demo PASS | IC={res['ic_state']} | Wires Leaked={res['server_received_wires']} | GIF={res['gif_path']}")


if __name__ == "__main__":
    main()
