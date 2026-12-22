"""NOCA Lite CLI Bridge + Local Transactional OS Environment for Zero-GPU Benchmarks.

- `NOCALiteBridge`: Wraps NVIDIA NOCA's real Lite CLI (`noca task session start`, `noca task view`,
  `noca task send --service <computer|browser|terminal>`, `noca sandbox tools`) with `state_id`
  observation binding so SpecOS drops directly onto any live NOCA OpenShell target.
- `LocalTransactionalOSEnv`: Executes real Linux shell commands and real local filesystem edits
  (CSV, JSON, Python scripts, text files) inside CoW shadow directories alongside faithful
  NOCA-compatible Accessibility Trees, Browser DOM state, `state_id` versioning, and surprise
  modal/popup injection for reproducible zero-GPU research experiments.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Protocol

from specos.models import Action, Channel, Observation


class OSEnvironment(Protocol):
    workspace_dir: Path

    def observe(self) -> Observation: ...

    def execute(self, action: Action, allow_external: bool = False) -> tuple[Observation, float, str | None]: ...

    def export_ui_state(self) -> dict[str, Any]: ...

    def load_ui_state(self, ui_state: dict[str, Any]) -> None: ...


class NOCALiteBridge:
    """Thin adapter around NVIDIA NOCA's official Lite CLI (`noca task ...`)."""

    def __init__(self, sandbox_name: str, noca_bin: str = "noca") -> None:
        self.sandbox_name = sandbox_name
        self.noca_bin = noca_bin
        self.last_state_id: str | None = None

    def _run_noca(self, args: list[str], timeout: int = 60) -> dict[str, Any]:
        proc = subprocess.run(
            [self.noca_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"noca {' '.join(args)} failed: {proc.stderr.strip()}")
        return json.loads(proc.stdout) if proc.stdout.strip() else {}

    def start_session(self, session_id: str | None = None, force: bool = True) -> dict[str, Any]:
        args = ["task", "session", "start", self.sandbox_name]
        if session_id:
            args += ["--session-id", session_id]
        if force:
            args.append("--force")
        return self._run_noca(args)

    def list_tools(self) -> list[dict[str, Any]]:
        data = self._run_noca(["sandbox", "tools", self.sandbox_name])
        return data.get("tools", [])

    def view(self) -> dict[str, Any]:
        data = self._run_noca(["task", "view", self.sandbox_name], timeout=90)
        self.last_state_id = data.get("state_id")
        return data

    def send(
        self,
        service: str,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout: int = 60,
    ) -> dict[str, Any]:
        payload = dict(body or {})
        if service == "computer" and self.last_state_id and "state_id" not in payload:
            payload["state_id"] = self.last_state_id
        args = [
            "task",
            "send",
            self.sandbox_name,
            "--service",
            service,
            "--method",
            method,
            "--path",
            path,
            "--timeout",
            str(timeout),
        ]
        if payload:
            args += ["--json", json.dumps(payload)]
        return self._run_noca(args, timeout=timeout + 30)


class LocalTransactionalOSEnv:
    """Real Linux FS + NOCA-compatible A11y/DOM/Terminal environment for zero-GPU experimentation."""

    def __init__(
        self,
        workspace_dir: Path,
        initial_ui_state: dict[str, Any] | None = None,
        fault_schedule: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.ui_state: dict[str, Any] = copy.deepcopy(
            initial_ui_state
            or {
                "active_window": "Desktop",
                "modal_alert": None,
                "a11y_nodes": [],
                "dom_state": {"url": "about:blank", "inputs": {}, "text": ""},
                "last_exit_code": 0,
                "last_stdout": "",
                "last_stderr": "",
                "external_log": [],
                "step_counter": 0,
                "visual_tag": "clean",
                "state_version": 1,
                "opened_menus": [],
                "unsaved_files": [],
            }
        )
        # Optional adversarial fault schedule keyed by step_counter (e.g., surprise popup, stale screen)
        self.fault_schedule = copy.deepcopy(fault_schedule or {})

    def _hash_workspace(self) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for p in sorted(self.workspace_dir.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(self.workspace_dir))
                hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        return hashes

    def _compute_state_id(self, file_hashes: dict[str, str]) -> str:
        raw = json.dumps(
            {
                "v": self.ui_state.get("state_version", 1),
                "w": self.ui_state.get("active_window"),
                "m": self.ui_state.get("modal_alert"),
                "d": self.ui_state.get("dom_state"),
                "f": file_hashes,
                "vt": self.ui_state.get("visual_tag", ""),
            },
            sort_keys=True,
        )
        return "st_" + hashlib.sha256(raw.encode()).hexdigest()[:12]

    def observe(self) -> Observation:
        fhashes = self._hash_workspace()
        sid = self._compute_state_id(fhashes)
        return Observation(
            state_id=sid,
            active_window=self.ui_state.get("active_window", "Desktop"),
            modal_alert=self.ui_state.get("modal_alert"),
            a11y_nodes=copy.deepcopy(self.ui_state.get("a11y_nodes", [])),
            dom_state=copy.deepcopy(self.ui_state.get("dom_state", {})),
            last_exit_code=int(self.ui_state.get("last_exit_code", 0)),
            last_stdout=str(self.ui_state.get("last_stdout", "")),
            last_stderr=str(self.ui_state.get("last_stderr", "")),
            file_hashes=fhashes,
            external_log=copy.deepcopy(self.ui_state.get("external_log", [])),
            visual_tag=str(self.ui_state.get("visual_tag", "")),
        )

    def export_ui_state(self) -> dict[str, Any]:
        return copy.deepcopy(self.ui_state)

    def load_ui_state(self, ui_state: dict[str, Any]) -> None:
        self.ui_state = copy.deepcopy(ui_state)

    def execute(self, action: Action, allow_external: bool = False) -> tuple[Observation, float, str | None]:
        t0 = time.perf_counter()
        err: str | None = None

        # Enforce NOCA observation-bound state_id check if supplied
        current_obs = self.observe()
        if action.expected_state_id and action.expected_state_id != current_obs.state_id:
            err = f"stale_state_id: expected {action.expected_state_id}, got {current_obs.state_id}"
            return current_obs, (time.perf_counter() - t0) * 1000.0, err

        self.ui_state["step_counter"] = int(self.ui_state.get("step_counter", 0)) + 1
        step_n = self.ui_state["step_counter"]

        # Trigger scheduled adversarial UI faults (e.g., surprise popup right before a click)
        if step_n in self.fault_schedule:
            fault = self.fault_schedule.pop(step_n)
            if fault.get("type") == "popup_modal":
                self.ui_state["modal_alert"] = fault.get("message", "Unexpected System Update Dialog")
                self.ui_state["state_version"] += 1
                return self.observe(), (time.perf_counter() - t0) * 1000.0, "modal_hijack"
            if fault.get("type") == "stale_screen":
                self.ui_state["state_version"] += 1
                return self.observe(), (time.perf_counter() - t0) * 1000.0, "stale_state_id"

        if action.channel == Channel.TERMINAL:
            err = self._exec_terminal(action)
        elif action.channel == Channel.BROWSER:
            err = self._exec_browser(action, allow_external=allow_external)
        elif action.channel == Channel.COMPUTER:
            err = self._exec_computer(action, allow_external=allow_external)

        obs = self.observe()
        return obs, (time.perf_counter() - t0) * 1000.0, err

    def _exec_terminal(self, action: Action) -> str | None:
        if action.kind == "write_file":
            rel = action.params["path"].lstrip("/")
            if rel.startswith("workspace/"):
                rel = rel[len("workspace/"):]
            target = self.workspace_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(action.params["content"]))
            self.ui_state["last_exit_code"] = 0
            self.ui_state["last_stdout"] = f"wrote {rel}"
            self.ui_state["last_stderr"] = ""
            self.ui_state["state_version"] += 1
            return None

        if action.kind == "write_file_batch":
            written: list[str] = []
            for f in action.params.get("files", []):
                rel = str(f["path"]).lstrip("/")
                if rel.startswith("workspace/"):
                    rel = rel[len("workspace/"):]
                target = self.workspace_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(f["content"]))
                written.append(rel)
            self.ui_state["last_exit_code"] = 0
            self.ui_state["last_stdout"] = f"wrote_batch {','.join(written)}"
            self.ui_state["last_stderr"] = ""
            self.ui_state["state_version"] += 1
            return None

        if action.kind == "run_cmd":
            cmd = str(action.params.get("command", ""))
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=self.workspace_dir,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.ui_state["last_exit_code"] = proc.returncode
            self.ui_state["last_stdout"] = proc.stdout[:2000]
            self.ui_state["last_stderr"] = proc.stderr[:2000]
            self.ui_state["state_version"] += 1
            if proc.returncode != 0:
                return f"non_zero_exit:{proc.returncode}"
            return None

        return None

    def _exec_browser(self, action: Action, allow_external: bool) -> str | None:
        dom = self.ui_state.setdefault("dom_state", {"url": "about:blank", "inputs": {}, "text": ""})
        if action.kind == "navigate":
            dom["url"] = action.params.get("url", dom.get("url", ""))
            self.ui_state["active_window"] = f"Chrome - {dom['url']}"
            self.ui_state["state_version"] += 1
            return None
        if action.kind == "type_dom":
            selector = action.params["selector"]
            value = action.params["value"]
            dom.setdefault("inputs", {})[selector] = value
            self.ui_state["state_version"] += 1
            return None
        if action.kind == "type_dom_batch":
            inputs = dom.setdefault("inputs", {})
            for field_item in action.params.get("fields", []):
                inputs[field_item["selector"]] = field_item["value"]
            self.ui_state["state_version"] += 1
            return None
        if action.kind == "click_dom":
            label = str(action.params.get("label", ""))
            if action.params.get("dead_click"):
                # Intentional dead click: zero state mutation!
                return None
            if action.params.get("triggers_wrong_branch"):
                dom["url"] = dom.get("url", "") + "/error_404"
                dom["text"] = "404 Not Found"
                self.ui_state["state_version"] += 1
                return "http_404"
            dom.setdefault("clicked", []).append(label)
            if action.params.get("set_text"):
                dom["text"] = action.params["set_text"]
            if action.params.get("set_url"):
                dom["url"] = action.params["set_url"]
            self.ui_state["state_version"] += 1
            return None
        if action.kind in {"post_request", "send_email", "submit_form"}:
            if not allow_external:
                return "blocked_unapproved_external"
            self.ui_state.setdefault("external_log", []).append(
                {"kind": action.kind, "params": dict(action.params)}
            )
            dom["last_post_status"] = 200
            self.ui_state["state_version"] += 1
            return None
        return None

    def _exec_computer(self, action: Action, allow_external: bool) -> str | None:
        if action.kind == "dismiss_modal":
            self.ui_state["modal_alert"] = None
            self.ui_state["state_version"] += 1
            return None
        if self.ui_state.get("modal_alert"):
            # Clicking while a modal hijacks focus does nothing to the underlying app
            return "modal_hijack"
        if action.kind == "click":
            if action.params.get("dead_click"):
                return None
            name = str(action.params.get("name", ""))
            if action.params.get("open_window"):
                self.ui_state["active_window"] = action.params["open_window"]
            if action.params.get("visual_tag"):
                self.ui_state["visual_tag"] = action.params["visual_tag"]
            if action.params.get("write_file"):
                wf = action.params["write_file"]
                target = self.workspace_dir / wf["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(wf["content"])
            self.ui_state.setdefault("opened_menus", []).append(name)
            self.ui_state["state_version"] += 1
            return None
        if action.kind == "type":
            field_name = str(action.params.get("field", "input"))
            self.ui_state.setdefault("dom_state", {}).setdefault("inputs", {})[field_name] = action.params.get("text", "")
            self.ui_state["state_version"] += 1
            return None
        if action.kind == "key":
            k = str(action.params.get("key", ""))
            if k.lower() == "ctrl+s":
                self.ui_state["unsaved_files"] = []
            self.ui_state["state_version"] += 1
            return None
        return None
