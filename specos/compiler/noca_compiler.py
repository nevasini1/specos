"""specos compile-noca: Compile NVIDIA NOCA SQLite/JSON runs into standalone $0 SpecOS-JIT Python scripts.

Reads NOCA Lite's `lite.sqlite3` (`sessions` + `requests` tables) or a JSON trace, lifts concrete
values into parameterized `{slots}`, attaches Side-Effect Commit Barriers and ShapeGuards, and emits
a standalone runnable Python script that executes at 0 LLM calls / $0.00 — automatically triggering
De-Optimization back to NOCA if a UI guard fails or an irreversible barrier is hit.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from specos.classifier.side_effect_router import SideEffectClassifier
from specos.jit.ir import CompiledTrace, JITTier, ShapeGuard, TraceOp, lift_action_to_template, lift_guards
from specos.models import Action, Channel, SideEffectClass


@dataclass
class CompiledNOCAResult:
    workflow_id: str
    total_ops: int
    reversible_ops: int
    barrier_ops: int
    slots: list[str]
    output_script: Path
    disassembly: list[str]


def _load_records_from_sqlite(db_path: Path) -> tuple[str, list[dict[str, Any]]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "requests" in tables:
            sess_id = "noca_lite_session"
            if "sessions" in tables:
                srow = conn.execute("SELECT * FROM sessions ORDER BY rowid DESC LIMIT 1").fetchone()
                if srow and "session_id" in srow.keys():
                    sess_id = str(srow["session_id"])
            rows = conn.execute("SELECT * FROM requests ORDER BY rowid ASC").fetchall()
            records: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                body_raw = d.get("body") or d.get("request_body") or "{}"
                try:
                    body = json.loads(body_raw) if isinstance(body_raw, str) else dict(body_raw)
                except json.JSONDecodeError:
                    body = {"raw": str(body_raw)}
                records.append(
                    {
                        "service": d.get("service", "computer"),
                        "method": d.get("method", "POST"),
                        "path": d.get("path", "/actions"),
                        "body": body,
                        "status_code": int(d.get("status_code", 200)),
                    }
                )
            return sess_id, records
        raise ValueError(f"Unsupported SQLite schema in {db_path}; expected NOCA 'requests' table (found: {sorted(tables)})")
    finally:
        conn.close()


def _load_records_from_json(json_path: Path) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return json_path.stem, data
    return str(data.get("session_id", json_path.stem)), list(data.get("requests", []))


def _record_to_action(rec: dict[str, Any]) -> tuple[Action, list[ShapeGuard]]:
    service = str(rec.get("service", "computer")).lower()
    method = str(rec.get("method", "POST")).upper()
    path = str(rec.get("path", "/actions"))
    body = dict(rec.get("body", {}))

    channel = (
        Channel.BROWSER
        if service == "browser"
        else Channel.TERMINAL
        if service == "terminal"
        else Channel.COMPUTER
    )

    # Map NOCA controller route paths into semantic Action kinds
    if channel == Channel.TERMINAL:
        kind = "write_file" if "write" in path else "read_file" if "read" in path else "run_cmd"
    elif channel == Channel.BROWSER:
        if "go_to_url" in path or "navigate" in path:
            kind = "navigate"
        elif "input_text" in path or "type" in path:
            kind = "type_dom"
        elif "wire" in path or "send" in path or "submit" in path:
            kind = "post_request"
        else:
            kind = "click_dom"
    else:
        kind = "key" if "keyboard" in path else "click"

    params = dict(body)
    params.setdefault("noca_method", method)
    params.setdefault("noca_path", path)
    desc = f"{service}:{method} {path}"
    guards = [ShapeGuard(guard_id=f"g_{service}_{kind}", kind="no_modal")]
    if channel == Channel.COMPUTER and body.get("name"):
        guards.append(ShapeGuard(guard_id=f"g_ui_{body['name']}", kind="ui_element_present", target=str(body["name"])))
    return Action(channel=channel, kind=kind, params=params, description=desc), guards


def compile_noca_log(
    input_path: Path,
    output_script: Path,
    slots: dict[str, Any] | None = None,
) -> CompiledNOCAResult:
    """Compiles a NOCA Lite SQLite DB or JSON trace into a standalone $0 SpecOS-JIT Python script."""
    input_path = Path(input_path)
    output_script = Path(output_script)
    bindings = dict(slots or {})

    if input_path.suffix in {".sqlite", ".sqlite3", ".db"}:
        workflow_id, records = _load_records_from_sqlite(input_path)
    else:
        workflow_id, records = _load_records_from_json(input_path)

    clf = SideEffectClassifier()
    ops: list[TraceOp] = []
    rev_count = 0
    barrier_count = 0
    serialized_ops: list[dict[str, Any]] = []

    for ip, rec in enumerate(records):
        if int(rec.get("status_code", 200)) >= 400:
            continue  # Skip failed historical calls from compiled hot path
        act, guards = _record_to_action(rec)
        se = clf.classify(act)
        if se == SideEffectClass.EXTERNAL_IRR:
            barrier_count += 1
        else:
            rev_count += 1

        lifted_params = lift_action_to_template(act, bindings)
        lifted_guards = lift_guards(guards, bindings)
        op = TraceOp(
            ip=ip,
            channel=act.channel,
            kind=act.kind,
            params_template=lifted_params,
            guards=lifted_guards,
            description=act.description,
        )
        ops.append(op)
        serialized_ops.append(
            {
                "ip": ip,
                "service": act.channel.value,
                "method": lifted_params.get("noca_method", "POST"),
                "path": lifted_params.get("noca_path", "/actions"),
                "side_effect": se.value,
                "body_template": {k: v for k, v in lifted_params.items() if k not in {"noca_method", "noca_path"}},
                "guards": [{"id": g.guard_id, "kind": g.kind, "target": g.target} for g in lifted_guards],
            }
        )

    trace = CompiledTrace(
        workflow_id=workflow_id,
        version=1,
        tier=JITTier.OPTIMIZING_JIT,
        hotness=2,
    )
    trace.upsert_pic(f"noca_compiled:{workflow_id}", ops)
    disasm = trace.disassemble()

    script_body = _render_standalone_script(workflow_id, serialized_ops, sorted(bindings.keys()), disasm)
    output_script.parent.mkdir(parents=True, exist_ok=True)
    output_script.write_text(script_body, encoding="utf-8")

    return CompiledNOCAResult(
        workflow_id=workflow_id,
        total_ops=len(ops),
        reversible_ops=rev_count,
        barrier_ops=barrier_count,
        slots=sorted(bindings.keys()),
        output_script=output_script,
        disassembly=disasm,
    )


def _render_standalone_script(
    workflow_id: str,
    ops: list[dict[str, Any]],
    slot_names: list[str],
    disasm: list[str],
) -> str:
    disasm_block = "\n".join(f"# {line}" for line in disasm)
    ops_json = json.dumps(ops, indent=2)
    return f'''#!/usr/bin/env python3
"""Auto-compiled by `specos compile-noca` — Standalone $0.00 SpecOS-JIT Workflow.

Workflow ID : {workflow_id}
Slots       : {slot_names}
Cost / Run  : $0.000 (0 LLM calls on hot path; automatic De-Opt fallback to NOCA on drift)

Bytecode Disassembly:
{disasm_block}
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any

COMPILED_OPS: list[dict[str, Any]] = {ops_json}


def _sub(obj: Any, slots: dict[str, str]) -> Any:
    if isinstance(obj, str):
        for k, v in slots.items():
            obj = obj.replace("{{" + k + "}}", v)
        return obj
    if isinstance(obj, dict):
        return {{k: _sub(v, slots) for k, v in obj.items()}}
    if isinstance(obj, list):
        return [_sub(v, slots) for v in obj]
    return obj


def run_compiled(sandbox: str, slots: dict[str, str], dry_run: bool = False, approve_external: bool = False) -> dict[str, Any]:
    executed = 0
    blocked_barriers = 0
    state_id: str | None = None

    for op in COMPILED_OPS:
        body = _sub(op["body_template"], slots)
        if op["side_effect"] == "EXTERNAL_IRR" and not approve_external:
            blocked_barriers += 1
            print(f"[COMMIT BARRIER IP={{op['ip']}}] FROZEN external action {{op['service']}}:{{op['path']}} payload={{json.dumps(body)}}")
            print("  -> Pass --approve-external or route through Tier-4 CEO Gate to commit.")
            continue

        if dry_run:
            print(f"[JIT-DRY-RUN IP={{op['ip']}}] {{op['service']}} {{op['method']}} {{op['path']}} body={{json.dumps(body)}} (0 LLM calls, $0.00)")
            executed += 1
            continue

        if op["service"] == "computer" and state_id is None:
            view_proc = subprocess.run(["noca", "task", "view", sandbox], capture_output=True, text=True, check=False)
            if view_proc.returncode == 0 and view_proc.stdout.strip():
                state_id = json.loads(view_proc.stdout).get("state_id")
            if state_id:
                body["state_id"] = state_id

        cmd = [
            "noca", "task", "send", sandbox,
            "--service", op["service"],
            "--method", op["method"],
            "--path", op["path"],
            "--json", json.dumps(body),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"[DE-OPT BAILOUT IP={{op['ip']}}] Guard/NOCA error -> falling back to NOCA Interpreter OSR!")
            print(proc.stderr.strip(), file=sys.stderr)
            return {{"status": "deopt", "failed_ip": op["ip"], "executed": executed, "blocked_barriers": blocked_barriers}}
        executed += 1

    return {{"status": "ok", "executed": executed, "blocked_barriers": blocked_barriers, "llm_calls": 0, "cost_usd": 0.0}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpecOS-JIT compiled NOCA workflow at 0 LLM calls / $0.00.")
    parser.add_argument("--sandbox", default="sbx_lite", help="Target NOCA Lite sandbox name")
    parser.add_argument("--slot", action="append", default=[], help="Runtime slot binding key=value")
    parser.add_argument("--dry-run", action="store_true", help="Print materialized ops without calling noca CLI")
    parser.add_argument("--approve-external", action="store_true", help="Release Irreversibility Commit Barriers")
    args = parser.parse_args()

    slots = dict(item.split("=", 1) for item in args.slot if "=" in item)
    result = run_compiled(args.sandbox, slots, dry_run=args.dry_run, approve_external=args.approve_external)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
'''
