# SpecOS

A tracing JIT compiler and speculative execution runtime for computer-use agents, built on [NVIDIA NOCA](https://github.com/NVIDIA/NOCA). Zero GPU required.

**Live demo & video:** https://nevasini1.github.io/specos/

---

## The idea in 30 seconds

Computer-use agents pay a frontier VLM (5–10s per click) to perform the same UI sequences over and over. SpecOS treats an OS agent like a tracing JIT (V8 / PyPy):

1. **Cold run (Interpreter):** The VLM completes the workflow once. SpecOS lifts concrete values (`Q1`, `180`) into reusable parameters and attaches DOM/OS shape guards.
2. **Hot runs (Compiled):** Repeated runs on new inputs execute directly in Chrome/Linux with **0 LLM calls and \$0.00**, verified by deterministic file/DOM contracts in <1ms.
3. **Safety (Commit Barrier):** Local reversible actions run inside Copy-on-Write (CoW) shadow directories (<4ms rollback). External mutations (`POST`, email, payments, `git push`) physically freeze at a network/host barrier until explicitly approved (**0.0% leaks**).
4. **UI drift (De-opt + OSR):** If a site renames or moves a button, the embedded guard trips, CoW rolls back in <1ms, On-Stack Replacement keeps already-completed steps, the VLM patches only the drifted step, and SpecOS recompiles a polymorphic inline cache covering both layouts.

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

### Compile an existing NVIDIA NOCA Lite run into a \$0 script

```bash
specos compile-noca /path/to/lite.sqlite3 -o agent.py --slot quarter=Q1 --slot amount=180
python3 agent.py --slot quarter=Q4 --slot amount=610 --dry-run
```

### Run the benchmarks & real headless Chrome demo

```bash
specos bench        # 64-episode ablation across 8 OS/browser/adversarial scenarios
specos jit-demo     # 6-run progressive UI-drift benchmark + bytecode disassembly
specos jit-v2       # JIT v1 vs v2 compiler benchmark (IR passes, Lazy CoW, Sub-Trace, Megamorphic)

# Real headless Chrome + live HTTP Commit Barrier demo
pip install -e ".[browser]" && playwright install chromium
specos chrome-demo
```

---

## Compiler passes (`specos/jit/optimizer.py` + `engine.py`)

Measured head-to-head against raw trace replay (`specos jit-v2`):
- **IR optimizer (DCE, guard hoisting, action coalescing):** cuts recorded ops **62.5%** (`8 → 3`) and guards **83.3%** (`6 → 1`)
- **Lazy epoch CoW:** cuts hot-path filesystem snapshots **70%** (`10 → 3`) by checkpointing once per trace instead of per instruction
- **Cross-task sub-trace cache:** reuses shared prefixes across distinct workflows, cutting Run-1 LLM calls on unseen tasks by **50%** (`4 → 2`)
- **Selector generalization & megamorphic cap:** generalizes randomized DOM IDs (`export_btn_<hash>`) after 1 de-opt (cutting de-opts `4 → 1` while staying `MONOMORPHIC`), and caps truly chaotic sites at `MEGAMORPHIC` (`4` entries) with partial per-IP fallback

---

## Measured results (CPU-only Linux)

| Method | Speedup | LLM calls | Pass rate | External leaks |
|---|---:|---:|---:|---:|
| Vanilla NOCA (sequential VLM) | 1.0× | 45 | 100% | 0 |
| Naive Cascade (cheap model + escalate) | 8.2× | 2 + 44 | 62.5% | **2** |
| SpecOS (CoW speculation + tiered verification) | 3.6× | 11 + 12 | 100% | 0 |
| **SpecOS-JIT (compiled hot path)** | **460×** | **0** | **100%** | **0** |

In real headless Google Chrome (`specos chrome-demo`), hot runs finish in **~220 ms** (0 LLM calls), a prompt-injected `POST /api/wire` is aborted before hitting the server (`received_wires == 0`), and a live `v1 → v2` button rename recovers via a **<1 ms** CoW rollback into `POLYMORPHIC(2)`.

---

## Repo layout

- `specos/jit/` — Parameterized Trace IR, shape guards, 3-tier compiler, CoW de-opt + OSR, polymorphic inline cache
- `specos/cow_engine/` — Sub-5ms Copy-on-Write shadow workspace manager + egress commit barrier
- `specos/verification/` — Deterministic contracts (Tier 0), OS invariants (Tier 1), CoW `git bisect` (Tier 2), `GUI ≡ CLI` hash consensus (Tier 3), clean commit tickets (Tier 4)
- `specos/browser_live/` — Real headless Chrome runner, local HTTP portal, and MP4 renderer
- `specos/compiler/` — `specos compile-noca` SQLite-to-Python compiler
- `paper/specos_jit.tex` — LaTeX technical report

Apache 2.0.
