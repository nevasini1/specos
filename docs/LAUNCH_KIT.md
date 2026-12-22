# Launch Copy (X / Twitter & Show HN)

## X / Twitter (Clean, direct, zero-hype style)

### Tweet 1 (Attach `docs/assets/specos_x_demo.mp4` — NO link in Tweet 1)
> Built a tracing JIT compiler for computer-use agents on top of @NVIDIAAI's NOCA.
>
> Run a browser/OS task once with a VLM. Future runs compile down to 0 LLM calls ($0.00) with deterministic checks.
>
> External POSTs stop at a network barrier. If the UI changes, it rolls back via Copy-on-Write in <1ms, calls the VLM once to patch, and goes back to $0.

### Tweet 2 (Immediate reply)
> Code, paper, and interactive walkthrough (Apache 2.0, zero GPU):
> https://nevasini1.github.io/specos/
> https://github.com/nevasini1/specos
>
> Also works on existing NOCA SQLite logs:
> `specos compile-noca lite.sqlite3 -o agent.py --slot quarter=Q1`

### Tweet 3 (Reply — attach `docs/assets/specos_disassembly_card.png`)
> What the compiled trace looks like after a live button rename (`Export CSV` -> `Download Report`). Both UI layouts sit in a polymorphic inline cache so either version runs with 0 LLM calls.

---

## Show HN

**Title:**
`Show HN: SpecOS – A tracing JIT compiler for computer-use agents on NVIDIA NOCA`

**Body:**
> Computer-use agents spend 20+ seconds and several frontier VLM calls repeating the same UI clicks. Unlike speculative decoding for tokens, you can't naively speculate on an OS because actions mutate files and send irreversible network requests.
>
> I built SpecOS (Apache 2.0, Python, zero GPU) on top of NVIDIA NOCA to treat OS workflows like a V8-style tracing JIT:
>
> - Run 1 executes with a VLM and lifts concrete values into parameterized slots with DOM/OS shape guards.
> - Repeated runs execute directly with 0 LLM calls ($0.00), verified by deterministic file/DOM contracts in <1ms (falling back to CoW `git bisect` only for visual steps).
> - Local mutations run in Copy-on-Write shadow directories (<4ms rollback); external POST/email/payment actions are aborted at the Chromium network barrier until approved.
> - When a webpage renames a button, the guard fails, CoW rolls back in <1ms, OSR keeps already-completed steps, the VLM patches only the broken step, and the trace recompiles into a polymorphic inline cache.
>
> Includes `specos compile-noca` to turn a recorded NOCA Lite SQLite log into a standalone $0 Python script.
>
> Demo & walkthrough: https://nevasini1.github.io/specos/
> Repo: https://github.com/nevasini1/specos
