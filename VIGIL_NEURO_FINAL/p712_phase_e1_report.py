"""Generate the historical correction from raw episode rows; preserve the frozen E.1 ledger."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs" / "p712-phase-e1"
DESTINATION = ROOT / "runs" / "p712-phase-e2"


def historical_results(source=SOURCE):
    panels = {}
    for panel in ("factorial_confirm_e", "discriminative_gate_eval", "fresh_confirm_e1_eval"):
        archive = json.loads((source / (panel + ".json")).read_text())
        panels[panel] = {}
        for controller, rows in archive["raw_rows"].items():
            result = dict(episodes=len(rows), goals=sum(r["collision_free_goal_completion"] for r in rows),
                          collision_episodes=sum(r["body_collisions"] > 0 for r in rows),
                          collision_events=sum(r["body_collisions"] for r in rows))
            old = archive["controllers"][controller]["overall"]
            for key, legacy in (("episodes","episodes"), ("goals","collision_free_goals"),
                                ("collision_episodes","collision_episodes"), ("collision_events","total_body_collision_events")):
                if result[key] != old[legacy]:
                    raise ValueError(f"Historical aggregate mismatch for {panel}/{controller}/{key}")
            panels[panel][controller] = result
    return panels


def build_phase_e1_report():
    panels = historical_results()
    lines = ["# Phase E.1 historical correction", "",
             "Goal and collision counts below are derived from preserved simulator episode rows. "
             "The archived reveal flag allowed forward progress as a proxy. The archived flip flag measured "
             "lateral excursion. Both causal claims are withdrawn. The scored gate variants also used "
             "different tint seeds. See the paired Phase E.2 experiment for controlled evidence."]
    for panel, variants in panels.items():
        lines.extend(["", "## " + panel, "", "| Controller | Goals / episodes | Collision episodes | Contact events |",
                      "|---|---:|---:|---:|"])
        for name, row in variants.items():
            lines.append(f"| {name} | {row['goals']}/{row['episodes']} | {row['collision_episodes']} | {row['collision_events']} |")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    (DESTINATION / "historical_correction.json").write_text(json.dumps(panels, indent=2))
    (DESTINATION / "PHASE_E1_CORRECTION.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    build_phase_e1_report()
