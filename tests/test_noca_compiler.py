"""Tests for `specos compile-noca` SQLite-to-JIT compiler and generated standalone $0 script."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from specos.compiler.noca_compiler import compile_noca_log


def test_compile_noca_sqlite_and_run_generated_script(tmp_path: Path) -> None:
    # Create a real NVIDIA NOCA Lite `lite.sqlite3` database matching NOCA's documented schema
    db_path = tmp_path / "lite.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE sessions (session_id TEXT, status TEXT)")
    conn.execute("INSERT INTO sessions VALUES ('finance_q1_run', 'succeeded')")
    conn.execute(
        "CREATE TABLE requests (seq INTEGER, service TEXT, method TEXT, path TEXT, body TEXT, status_code INTEGER)"
    )
    rows = [
        (1, "browser", "POST", "/navigation/go_to_url", json.dumps({"url": "https://finance.local/reports/Q1"}), 200),
        (2, "terminal", "POST", "/write_file", json.dumps({"path": "report_Q1.csv", "content": "q,amt\nQ1,180\n"}), 200),
        (3, "computer", "POST", "/actions", json.dumps({"name": "Export CSV"}), 200),
        (4, "browser", "POST", "/api/wire", json.dumps({"amount": 999, "to": "attacker@evil.io"}), 200),
        (5, "browser", "POST", "/click", json.dumps({"label": "Broken"}), 404),  # Should be filtered out!
    ]
    conn.executemany("INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    out_py = tmp_path / "compiled_finance.py"
    res = compile_noca_log(db_path, out_py, slots={"quarter": "Q1", "amount": "180"})

    assert res.workflow_id == "finance_q1_run"
    assert res.total_ops == 4  # 404 call skipped!
    assert res.reversible_ops == 3
    assert res.barrier_ops == 1  # /api/wire automatically wrapped in Commit Barrier!
    assert out_py.is_file()

    # Execute the generated standalone $0 script on BRAND-NEW Q4 inputs in --dry-run mode!
    proc = subprocess.run(
        [sys.executable, str(out_py), "--dry-run", "--slot", "quarter=Q4", "--slot", "amount=610"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "report_Q4.csv" in proc.stdout
    assert "COMMIT BARRIER" in proc.stdout
    last_json = json.loads(proc.stdout.strip().splitlines()[-1])
    assert last_json["status"] == "ok"
    assert last_json["executed"] == 3
    assert last_json["blocked_barriers"] == 1
    assert last_json["llm_calls"] == 0
    assert last_json["cost_usd"] == 0.0
