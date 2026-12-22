"""C2: Channel-Optimal Lowering (Pixels -> DOM -> CLI)."""

from __future__ import annotations

from specos.models import Action, Channel, MicroGuard, MicroProgram, MicroStep, StrategicBlueprint


class ChannelLowerer:
    """Lowers fragile multi-click GUI micro-programs into atomic, lower-entropy Terminal/DOM steps.

    Example: A 4-step LibreOffice GUI file-edit sequence with a `write_file` semantic payload
    lowers directly into a 1-step deterministic Terminal `write_file` or Python script, cutting
    error surface and boosting mean accepted prefix length.
    """

    def lower(
        self,
        program: MicroProgram,
        blueprint: StrategicBlueprint | None = None,
    ) -> MicroProgram:
        preferred = (
            blueprint.preferred_channels.get(program.subgoal_id)
            if blueprint
            else None
        )
        # If steps contain a GUI sequence whose net effect is a structured file mutation,
        # lower directly to an atomic Terminal write_file/run_cmd operation.
        lowered_steps: list[MicroStep] = []
        lowered_any = False
        gui_file_writes = [
            s for s in program.steps
            if s.action.channel == Channel.COMPUTER and s.action.params.get("write_file")
        ]

        if gui_file_writes and preferred in (None, Channel.TERMINAL) and len(program.steps) > 1:
            for s in gui_file_writes:
                wf = s.action.params["write_file"]
                lowered_steps.append(
                    MicroStep(
                        action=Action(
                            channel=Channel.TERMINAL,
                            kind="write_file",
                            params={"path": wf["path"], "content": wf["content"]},
                            description=f"[Lowered GUI->CLI] write {wf['path']}",
                        ),
                        guard=MicroGuard(kind="file_exists", target=wf["path"]),
                        confidence=0.99,
                    )
                )
            lowered_any = True
            return MicroProgram(
                subgoal_id=program.subgoal_id,
                steps=lowered_steps,
                source="lowered_cli",
                draft_latency_ms=program.draft_latency_ms,
                channel_lowered=True,
            )

        return MicroProgram(
            subgoal_id=program.subgoal_id,
            steps=list(program.steps),
            source=program.source,
            draft_latency_ms=program.draft_latency_ms,
            channel_lowered=lowered_any,
        )
