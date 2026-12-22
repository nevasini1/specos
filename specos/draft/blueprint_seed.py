"""C5: CEO-Seeded Strategic Blueprint helper (upfront asymmetric knowledge transfer)."""

from __future__ import annotations

from specos.models import StrategicBlueprint, Subgoal


def render_blueprint_prompt(blueprint: StrategicBlueprint, subgoal: Subgoal, taboo_hints: list[str]) -> str:
    """Renders a compact (~100-token) strategic briefing injected into the Intern's draft prompt."""
    lines = [f"SUBGOAL: {subgoal.description}"]
    pref = blueprint.preferred_channels.get(subgoal.id)
    if pref:
        lines.append(f"PREFERRED_CHANNEL: {pref.value}")
    if blueprint.landmines:
        lines.append("LANDMINES: " + " | ".join(blueprint.landmines))
    if blueprint.ui_landmarks:
        lines.append("UI_LANDMARKS: " + " | ".join(blueprint.ui_landmarks))
    if taboo_hints:
        lines.append("TABOO_ACTIONS: " + " | ".join(taboo_hints))
    return "\n".join(lines)
