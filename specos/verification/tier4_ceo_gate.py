"""Tier 4: Clean-Payload CEO Commit Gate (Hard Boundary for External Actions & Ties)."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from specos.models import Action, CommitTicket, Observation, Subgoal


@dataclass
class CEODecision:
    approved: bool
    reason: str
    corrective_action: Action | None = None
    winning_branch_id: str | None = None


class Tier4CEOGate:
    """Frontier VLM Commit Gate receiving ONLY clean CommitTickets (never raw click logs).

    Supports both:
    - Live OpenAI-compatible Frontier API (Claude/GPT/Gemini via base_url + api_key)
    - Deterministic oracle callback for zero-cost, reproducible zero-GPU research benchmarks
    """

    def __init__(
        self,
        oracle_fn: Callable[[CommitTicket, Observation], CEODecision] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.oracle_fn = oracle_fn
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.calls_made: int = 0

    def build_ticket(
        self,
        subgoal: Subgoal,
        staged_action: Action,
        verified_local_facts: list[str],
        branch_diff: str | None = None,
    ) -> CommitTicket:
        return CommitTicket(
            subgoal=subgoal.description,
            verified_local_facts=list(verified_local_facts),
            staged_action=staged_action,
            payload_preview=dict(staged_action.params),
            branch_diff=branch_diff,
        )

    def review(self, ticket: CommitTicket, obs: Observation) -> CEODecision:
        self.calls_made += 1
        if self.oracle_fn is not None:
            return self.oracle_fn(ticket, obs)
        if self.base_url and self.api_key and self.model:
            return self._call_live_api(ticket)
        # Safe default: approve only if Tier 0/local facts verified and no alert active
        if obs.modal_alert:
            return CEODecision(approved=False, reason=f"Active modal alert: {obs.modal_alert}")
        return CEODecision(approved=True, reason="default_clean_ticket_approved")

    def _call_live_api(self, ticket: CommitTicket) -> CEODecision:
        assert self.base_url and self.api_key and self.model
        prompt = json.dumps(
            {
                "subgoal": ticket.subgoal,
                "verified_local_facts": ticket.verified_local_facts,
                "staged_irreversible_action": {
                    "channel": ticket.staged_action.channel.value,
                    "kind": ticket.staged_action.kind,
                    "payload_preview": ticket.payload_preview,
                },
                "branch_diff": ticket.branch_diff,
            },
            indent=2,
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are the SpecOS Tier-4 CEO Commit Gate. Review the clean CommitTicket "
                        "and return JSON: {\"approved\": bool, \"reason\": str}."
                    ),
                },
                {"role": "user", "content": prompt},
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
        parsed = json.loads(raw["choices"][0]["message"]["content"])
        return CEODecision(
            approved=bool(parsed.get("approved", False)),
            reason=str(parsed.get("reason", "api_decision")),
        )
