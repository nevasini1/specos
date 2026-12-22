"""SpecOS-JIT: V8-Style Tracing JIT Compiler for Computer-Use Agents.

3-Tier Execution Architecture:
  1. INTERPRETER    (Frontier VLM)   — Cold path; records parameterized Trace IR
  2. BASELINE_JIT   (Smart Intern)   — Warm path; CoW speculation + Shape Feedback (Inline Cache)
  3. OPTIMIZING_JIT (Native Bytecode)— Hot path; 0 LLM calls, $0.00 cost, guarded by CoW De-opt
"""
