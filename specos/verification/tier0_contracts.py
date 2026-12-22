"""Tier 0: Pre-Compiled Neuro-Symbolic OS/DOM/FS Contract Evaluator (0ms, $0, Zero Noise)."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from specos.models import ContractPredicate, Observation


@dataclass
class ContractReport:
    passed: bool
    passed_facts: list[str] = field(default_factory=list)
    failed_facts: list[str] = field(default_factory=list)
    eval_ms: float = 0.0


class Tier0ContractEvaluator:
    """Evaluates safe, side-effect-free OS/DOM/FS predicates directly against target state.

    When all contracts for a subgoal pass (and Tier 1 invariants hold), SpecOS auto-commits
    without waking the frontier CEO VLM at all.
    """

    def evaluate(
        self,
        contracts: list[ContractPredicate],
        workspace_dir: Path,
        obs: Observation,
    ) -> ContractReport:
        t0 = time.perf_counter()
        if not contracts:
            return ContractReport(passed=False, failed_facts=["no_tier0_contracts"], eval_ms=0.0)

        passed_facts: list[str] = []
        failed_facts: list[str] = []
        for pred in contracts:
            ok, detail = self._check_one(pred, workspace_dir, obs)
            if ok:
                passed_facts.append(f"Tier 0 PASS: {detail}")
            else:
                failed_facts.append(f"Tier 0 FAIL: {detail}")

        elapsed = (time.perf_counter() - t0) * 1000.0
        return ContractReport(
            passed=len(failed_facts) == 0,
            passed_facts=passed_facts,
            failed_facts=failed_facts,
            eval_ms=elapsed,
        )

    def _resolve(self, workspace_dir: Path, raw_path: str) -> Path:
        rel = raw_path.lstrip("/")
        if rel.startswith("workspace/"):
            rel = rel[len("workspace/"):]
        resolved = (workspace_dir / rel).resolve()
        # Containment check: never escape workspace_dir
        ws_root = workspace_dir.resolve()
        if ws_root not in resolved.parents and resolved != ws_root:
            raise ValueError(f"Contract path escapes workspace: {raw_path}")
        return resolved

    def _check_one(
        self,
        pred: ContractPredicate,
        workspace_dir: Path,
        obs: Observation,
    ) -> tuple[bool, str]:
        p = pred.params
        if pred.kind == "file_exists":
            target = self._resolve(workspace_dir, p["path"])
            ok = target.is_file()
            return ok, f"file_exists({p['path']}) == {ok}"

        if pred.kind == "file_clean":
            target = self._resolve(workspace_dir, p["path"])
            lock = target.with_name(f".~lock.{target.name}#")
            ok = target.is_file() and not lock.exists()
            return ok, f"file_clean({p['path']}) == {ok}"

        if pred.kind == "file_contains":
            target = self._resolve(workspace_dir, p["path"])
            if not target.is_file():
                return False, f"file_contains({p['path']}): missing"
            text = target.read_text(encoding="utf-8", errors="replace")
            expected = str(p["substring"])
            ok = expected in text
            return ok, f"file_contains({p['path']}, {expected!r}) == {ok}"

        if pred.kind == "csv_cell":
            target = self._resolve(workspace_dir, p["path"])
            if not target.is_file():
                return False, f"csv_cell({p['path']}): missing"
            with target.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            row_idx = int(p["row"])
            col = str(p["col"])
            expected = str(p["val"])
            if row_idx < 0 or row_idx >= len(rows):
                return False, f"csv_cell({p['path']}[{row_idx}]): out_of_bounds"
            actual = str(rows[row_idx].get(col, "")).strip()
            ok = actual == expected
            return ok, f"{p['path']}[row={row_idx}, col={col!r}] == {actual!r} (expected {expected!r})"

        if pred.kind == "json_path":
            target = self._resolve(workspace_dir, p["path"])
            if not target.is_file():
                return False, f"json_path({p['path']}): missing"
            try:
                data: Any = json.loads(target.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return False, f"json_path({p['path']}): invalid_json"
            cur = data
            for key in str(p["key"]).split("."):
                if isinstance(cur, dict) and key in cur:
                    cur = cur[key]
                else:
                    return False, f"json_path({p['path']}:{p['key']}): missing_key"
            ok = cur == p["val"]
            return ok, f"{p['path']}:{p['key']} == {cur!r} (expected {p['val']!r})"

        if pred.kind == "dom_value":
            inputs = obs.dom_state.get("inputs", {})
            actual = inputs.get(p["selector"])
            ok = actual == p["val"]
            return ok, f"dom[{p['selector']!r}] == {actual!r} (expected {p['val']!r})"

        if pred.kind == "dom_url_contains":
            url = str(obs.dom_state.get("url", ""))
            ok = str(p["val"]) in url
            return ok, f"dom.url({url!r}) contains {p['val']!r} == {ok}"

        if pred.kind == "exit_code":
            expected = int(p.get("val", 0))
            ok = obs.last_exit_code == expected
            return ok, f"exit_code == {obs.last_exit_code} (expected {expected})"

        if pred.kind == "window_title":
            expected = str(p["val"])
            ok = expected.lower() in obs.active_window.lower()
            return ok, f"window({obs.active_window!r}) contains {expected!r} == {ok}"

        return False, f"unsupported_contract_kind:{pred.kind}"
