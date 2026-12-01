"""Paired, single-worker P7.11 contact replay. Run from the repository root."""
import json
from pathlib import Path
from unittest.mock import patch

import p710_matched_eval as evaluator
from motion_lattice_planner import MotionLatticePlanner
from p711_safety import EmergencyBrakePlanner


def replay(scenario, seed, planner):
    # Scope the experimental planner to this serial episode. The reference
    # evaluator and its saved P7.10 implementation remain exactly reproducible.
    with patch.object(evaluator, "MotionLatticePlanner", planner):
        row = evaluator.run_matched_episode(
            scenario, "lattice_sensor_only", seed,
            Path("runs/p700-threat-loop/gpu/p700_weights.npz"), "real_world",
            "known_contacts", max_steps=120, record_frames=True,
        )
    frames = row.pop("frames")
    row["decisions"] = [
        {key: frame[key] for key in ("step", "time_s", "action", "reason", "body_contact")}
        for frame in frames
    ]
    return row


if __name__ == "__main__":
    results = {}
    for scenario, seeds in (("corridor_pedestrian", (78008, 78009)),
                            ("warehouse_forklift_cross", (74007, 75000))):
        for seed in seeds:
            results[str(seed)] = {
                name: replay(scenario, seed, planner)
                for name, planner in (("reference", MotionLatticePlanner),
                                      ("hard_brake", EmergencyBrakePlanner))
            }
    out = Path("runs/p711-safety/contact_replay.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
