"""C1: 1-Call Guarded Micro-Program Drafter + Local Native-Speed Executor.

Supports both:
- `OpenAICompatibleMicroProgramDrafter`: Real zero-GPU API client (works with Gemini Flash,
  Groq Llama, OpenAI mini, Anthropic via OpenAI-compat router, or NOCA's host router at
  `http://host.openshell.internal:8090/v1`) using Python stdlib only.
- Inline `evaluate_micro_guard`: Checks C1 `expect:` guards locally at ~0ms between steps.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from specos.draft.blueprint_seed import render_blueprint_prompt
from specos.models import (
    Action,
    Channel,
    MicroGuard,
    MicroProgram,
    MicroStep,
    Observation,
    StrategicBlueprint,
    Subgoal,
)


def evaluate_micro_guard(
    guard: MicroGuard | None,
    before: Observation,
    after: Observation,
    workspace_dir: Path,
) -> tuple[bool, str]:
    """Evaluates a C1 inline `expect:` guard locally at ~0ms with zero LLM calls."""
    if guard is None:
        return True, "no_guard"
    if guard.kind == "state_changed":
        ok = after.state_id != before.state_id
        return ok, "state_changed" if ok else "guard_failed:state_unchanged"
    if guard.kind == "exit_code_zero":
        ok = after.last_exit_code == 0
        return ok, "exit_zero" if ok else f"guard_failed:exit_{after.last_exit_code}"
    if guard.kind == "no_modal":
        ok = after.modal_alert is None
        return ok, "no_modal" if ok else f"guard_failed:modal:{after.modal_alert}"
    if guard.kind == "file_exists":
        rel = guard.target.lstrip("/")
        if rel.startswith("workspace/"):
            rel = rel[len("workspace/"):]
        ok = (workspace_dir / rel).exists()
        return ok, f"file_exists:{rel}" if ok else f"guard_failed:missing_file:{rel}"
    if guard.kind == "dom_contains":
        haystack = json.dumps(after.dom_state)
        ok = str(guard.expected) in haystack
        return ok, "dom_ok" if ok else f"guard_failed:dom_missing:{guard.expected}"
    if guard.kind == "window_title":
        ok = str(guard.expected).lower() in after.active_window.lower()
        return ok, "window_ok" if ok else f"guard_failed:window:{after.active_window}"
    return True, "unknown_guard_pass"


class OpenAICompatibleMicroProgramDrafter:
    """Real API-backed C1 drafter emitting a k-step guarded micro-program in 1 fast call."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def draft(
        self,
        subgoal: Subgoal,
        obs: Observation,
        k: int,
        blueprint: StrategicBlueprint,
        taboo_hints: list[str],
    ) -> MicroProgram:
        briefing = render_blueprint_prompt(blueprint, subgoal, taboo_hints)
        system_prompt = (
            "You are the SpecOS Smart Intern. Emit a JSON object with key `steps`: a list of "
            f"at most {k} guarded OS actions. Prefer terminal/DOM over GUI clicks when possible. "
            "Each step has: channel (terminal|browser|computer), kind, params, description, "
            "confidence (0..1), guard ({kind, target, expected}). Return JSON only."
        )
        user_prompt = (
            f"{briefing}\n"
            f"STATE_ID: {obs.state_id}\n"
            f"WINDOW: {obs.active_window}\n"
            f"DOM: {json.dumps(obs.dom_state)[:600]}\n"
            f"FILES: {list(obs.file_hashes.keys())[:20]}\n"
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        content = raw["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        steps: list[MicroStep] = []
        for item in parsed.get("steps", [])[:k]:
            g = item.get("guard")
            steps.append(
                MicroStep(
                    action=Action(
                        channel=Channel(item["channel"]),
                        kind=item["kind"],
                        params=item.get("params", {}),
                        description=item.get("description", ""),
                        expected_state_id=obs.state_id if item["channel"] == "computer" else None,
                    ),
                    guard=MicroGuard(**g) if isinstance(g, dict) and g.get("kind") else None,
                    confidence=float(item.get("confidence", 0.9)),
                )
            )
        return MicroProgram(subgoal_id=subgoal.id, steps=steps, source="fast_draft")
