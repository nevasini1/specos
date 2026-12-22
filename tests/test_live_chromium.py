"""Real headless Chromium integration test verifying live DOM De-Opt, Polymorphic IC, and Network Commit Barrier."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright")
pytest.importorskip("PIL")

from specos.browser_live.chromium_jit import run_live_chromium_jit_demo


def test_real_headless_chromium_jit_and_network_commit_barrier(tmp_path: Path) -> None:
    report = run_live_chromium_jit_demo(tmp_path)

    assert report["real_chromium"] is True
    assert report["server_received_wires"] == 0  # Zero leaked HTTP POST packets!
    assert report["network_barrier_blocked_posts"] == 1
    assert report["server_exported_reports"] == 4
    assert report["ic_state"] == "POLYMORPHIC(2)"
    assert report["all_tier0_passed"] is True
    assert report["deopt_cow_rollback_ms"] < 100.0
    assert Path(report["gif_path"]).is_file()
