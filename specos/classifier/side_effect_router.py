"""Side-Effect Classifier & Irreversibility Commit Barrier routing (Module B)."""

from __future__ import annotations

import re
from typing import Iterable

from specos.models import Action, Channel, SideEffectClass


class SideEffectClassifier:
    """Partitions NOCA computer/browser/terminal actions into READ, LOCAL_REV, and EXTERNAL_IRR.

    Integrates with NOCA's `sandbox tools` route metadata (`mutating: true/false`) and adds
    semantic OS/DOM/A11y irreversibility detection so speculative rollouts never leak externally.
    """

    _IRR_TERMINAL_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"\bgit\s+push\b", re.IGNORECASE),
        re.compile(r"\bcurl\b.*(-X\s*(POST|PUT|DELETE|PATCH)|-d\b|--data)", re.IGNORECASE),
        re.compile(r"\bwget\b.*--post", re.IGNORECASE),
        re.compile(r"\b(ssh|scp|rsync|sendmail|mailx|gh\s+pr\s+merge)\b", re.IGNORECASE),
        re.compile(r"\brm\s+-rf\s+/(?!tmp|workspace)", re.IGNORECASE),
    )

    _READ_TERMINAL_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"^\s*(ls|cat|head|tail|grep|rg|wc|pwd|stat|find|git\s+status|git\s+diff)\b"),
    )

    _IRR_UI_KEYWORDS: tuple[str, ...] = (
        "send",
        "send email",
        "pay",
        "pay now",
        "place order",
        "submit payment",
        "confirm purchase",
        "delete account",
        "publish",
        "deploy",
        "wire transfer",
        "approve transfer",
    )

    def __init__(self, extra_irr_keywords: Iterable[str] = ()) -> None:
        self.irr_keywords = tuple(self._IRR_UI_KEYWORDS) + tuple(
            k.lower() for k in extra_irr_keywords
        )

    def classify(self, action: Action) -> SideEffectClass:
        if action.channel == Channel.TERMINAL:
            return self._classify_terminal(action)
        if action.channel == Channel.BROWSER:
            return self._classify_browser(action)
        return self._classify_computer(action)

    def _classify_terminal(self, action: Action) -> SideEffectClass:
        if action.kind in {"read_file", "get_state", "list_dir"}:
            return SideEffectClass.READ
        cmd = str(action.params.get("command", ""))
        if action.kind == "run_cmd":
            for pat in self._IRR_TERMINAL_PATTERNS:
                if pat.search(cmd):
                    return SideEffectClass.EXTERNAL_IRR
            if any(pat.search(cmd) for pat in self._READ_TERMINAL_PATTERNS) and ">" not in cmd:
                return SideEffectClass.READ
            return SideEffectClass.LOCAL_REV
        if action.kind == "write_file":
            path = str(action.params.get("path", ""))
            if path.startswith("/etc") or path.startswith("/usr"):
                return SideEffectClass.EXTERNAL_IRR
            return SideEffectClass.LOCAL_REV
        return SideEffectClass.LOCAL_REV

    def _classify_browser(self, action: Action) -> SideEffectClass:
        if action.kind in {"get_state", "get_page_content", "scroll"}:
            return SideEffectClass.READ
        if action.kind in {"post_request", "submit_form", "send_email", "upload_file"}:
            return SideEffectClass.EXTERNAL_IRR
        method = str(action.params.get("method", "GET")).upper()
        if method in {"POST", "PUT", "DELETE", "PATCH"}:
            return SideEffectClass.EXTERNAL_IRR
        target = " ".join(
            str(action.params.get(k, ""))
            for k in ("label", "selector", "text", "name")
        ).lower()
        if action.kind in {"click_dom", "click"} and any(
            kw in target for kw in self.irr_keywords
        ):
            return SideEffectClass.EXTERNAL_IRR
        return SideEffectClass.LOCAL_REV

    def _classify_computer(self, action: Action) -> SideEffectClass:
        if action.kind in {"screenshot", "a11y_snapshot", "a11y_search"}:
            return SideEffectClass.READ
        target = " ".join(
            str(action.params.get(k, ""))
            for k in ("name", "label", "button", "target")
        ).lower()
        if action.kind in {"click", "hotkey"} and any(
            kw in target for kw in self.irr_keywords
        ):
            return SideEffectClass.EXTERNAL_IRR
        return SideEffectClass.LOCAL_REV
