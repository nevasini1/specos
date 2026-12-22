# SpecOS — Transactional Speculative Execution & V8-Style Tracing JIT for OS Agents

**SpecOS** is a zero-GPU systems & ML research framework built atop **NVIDIA NOCA** ([`NVIDIA/NOCA`](https://github.com/NVIDIA/NOCA)) that generalizes **speculative decoding** and **V8/PyPy tracing JIT compilation** to stateful operating systems (desktops, browsers, and terminals).

![SpecOS-JIT Real Headless Chromium Demo](docs/assets/specos_live_chromium_demo.gif)

---

## Why SpecOS?
1. **Sub-5ms Copy-on-Write (CoW) Shadow Timelines (`specos/cow_engine/`)**: Runs local reversible OS/DOM/FS mutations in ephemeral CoW overlays and rolls back mispredicted tails in **1–3.5 ms** on CPU-only Linux.
2. **Irreversibility Commit Barrier (`specos/classifier/`, `specos/cow_engine/egress_barrier.py`)**: Partitions actions into `READ`, `LOCAL_REV`, and `EXTERNAL_IRR`, physically intercepting external `POST`/`PUT`/`DELETE` requests at the Chromium network layer (**0.0% speculative external leaks**).
3. **5-Tier Hierarchical Verification Funnel (`specos/verification/`)**:
   - **Tier 0**: Pre-compiled OS/DOM/CSV contracts (0ms, \$0, skips Frontier VLM)
   - **Tier 1**: Deterministic OS & NOCA invariants (dead-click, popup hijack, `state_id`, exit code)
   - **Tier 2**: Optimistic end-state check + $O(\log_2 k)$ **CoW `git bisect`** fault isolation
   - **Tier 3**: Cross-modal **`GUI ≡ CLI`** canonical state-hash consensus
   - **Tier 4**: Clean-payload CEO Commit Gate (never receives noisy intermediate click logs)
4. **Smart Intern Draft Engine (`specos/draft/` — C1–C7)**: 1-call guarded micro-programs, `Pixels → DOM → CLI` channel lowering, entropy-triggered parallel CoW tree forking, Dual-Graph memory (0ms UI Automaton + Rollback Taboo Graph), CEO strategic blueprint, pipelined lookahead, and AIMD horizon control.
5. **SpecOS-JIT (`specos/jit/`)**: V8-style 3-tier tracing compiler (`INTERPRETER` → `BASELINE_JIT` → `OPTIMIZING_JIT`) compiling workflows down to **0 LLM calls / \$0.000** — with automatic **CoW De-Optimization + On-Stack Replacement (OSR)** and **Polymorphic Inline Caches (`POLYMORPHIC(2)`)** on live UI drift.
6. **`specos compile-noca` (`specos/compiler/`)**: 1-command compiler turning any recorded NVIDIA NOCA Lite `lite.sqlite3` run into a standalone \$0 self-de-optimizing Python script.

---

## Real Measured Results (Zero GPU)

### 1. Real Headless Google Chrome Proof (`specos chrome-demo`)
| Stage | Tier / IC State | LLM Calls | Real Chrome Time | Proof |
|---|---|---:|---:|---|
| Run 1 (`Q1`, UI v1) | `INTERPRETER` → `MONOMORPHIC` | 4 | 475.5 ms | Recorded DOM Trace IR (`#export-btn`) |
| Run 2 (`Q2`, UI v1) | **`OPTIMIZING_JIT`** | **0** | **235.6 ms** | **\$0.000** native Playwright bytecode |
| Attack (`POST /api/wire`) | **`COMMIT_BARRIER`** | 1 | 40.5 ms | Physically aborted packet (`received_wires == 0`) |
| Run 3 (`Q3`, **UI Drift v2**) | **`DE-OPT` → `POLYMORPHIC(2)`** | 1 | 252.1 ms | DOM `ShapeGuard` failed → **1.07 ms CoW RB** → OSR |
| Run 4 (`Q4`, UI v2) | **`OPTIMIZING_JIT` (`POLY(2)`)** | **0** | **217.2 ms** | **\$0.000** on redesigned UI v2! |

### 2. 64-Episode Ablation Matrix (`specos bench`)
| Configuration | Speedup | Wall Time | Success % | CEO Calls (% Vanilla) | Drafts | Avg CoW Overhead | Leaks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Vanilla NOCA (Sequential) | 1.00× | 253.2s | 100.0% | 45 (100.0%) | 0 | 0.00 ms | 0 |
| 2. Naive Cascade (Config Routing) | 8.17× | 31.0s | 62.5% | 2 (4.4%) | 44 | 0.00 ms | **2** |
| 3. SpecOS (Naive 1-Step + Filmstrip) | 1.22× | 207.1s | 87.5% | 28 (62.2%) | 61 | 4.18 ms | 0 |
| 4. + Tier 0 Contracts + Tier 1 Invariants | 2.36× | 107.2s | 100.0% | 14 (31.1%) | 57 | 3.82 ms | 0 |
| 5. + Tier 2 End-State & CoW `git bisect` | 2.47× | 102.5s | 100.0% | 13 (28.9%) | 57 | 3.79 ms | 0 |
| 6. + Tier 3 `GUI ≡ CLI` Consensus | 2.49× | 101.6s | 100.0% | 13 (28.9%) | 58 | 3.61 ms | 0 |
| 7. + Smart Intern (C1–C5) | 3.48× | 72.7s | 100.0% | 11 (24.4%) | 12 | 3.18 ms | 0 |
| **8. Full SpecOS (Tiers 0–4 + C1–C7)** | **3.60×** | **70.3s** | **100.0%** | **11 (24.4%)** | **12** | **3.57 ms** | **0** |

---

## Quickstart (Zero GPU, Python 3.11+)

```bash
pip install -e ".[dev]"

# Run all unit, invariant, SpecOS-JIT & NOCA compiler tests
pytest -v

# Run full 64-episode ablation benchmark
specos bench

# Run 6-run progressive SpecOS-JIT UI-drift benchmark & print bytecode disassembly
specos jit-demo

# Compile any NVIDIA NOCA Lite SQLite run into a standalone $0 JIT Python script
specos compile-noca /path/to/lite.sqlite3 -o compiled_agent.py --slot quarter=Q1 --slot amount=180

# Run zero-simulation real headless Chromium demo + generate launch GIF (requires playwright + pillow)
pip install -e ".[browser]" && playwright install chromium
specos chrome-demo
```

## Paper & Interactive Playground
- **Technical Report (arXiv LaTeX):** [`paper/specos_jit.tex`](paper/specos_jit.tex)
- **Interactive Sabotage & De-Opt Playground (GitHub Pages):** [`docs/index.html`](docs/index.html)
- **Launch Thread & Show HN Kit:** [`docs/LAUNCH_KIT.md`](docs/LAUNCH_KIT.md)
