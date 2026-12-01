"""Profile the worst recorded timing case under both controllers on the same laptop."""
import cProfile
import pstats
from pathlib import Path
from unittest.mock import patch

import p710_matched_eval as evaluator
from motion_lattice_planner import MotionLatticePlanner
from p711_crossing import MotionConfirmedPlanner


if __name__ == "__main__":
    weights = Path("runs/p700-threat-loop/gpu/p700_weights.npz")
    out = Path("runs/p711-safety")
    evaluator._get_assets(weights)
    for name, planner in (("p710", MotionLatticePlanner), ("p711", MotionConfirmedPlanner)):
        profile = cProfile.Profile()
        with patch.object(evaluator, "MotionLatticePlanner", planner), profile:
            result = evaluator.run_matched_episode(
                "warehouse_forklift_cross", "lattice_sensor_only", 75000,
                weights, "real_world", "profile", max_steps=120,
            )
        path = out / f"{name}-75000.prof"
        profile.dump_stats(str(path))
        with path.with_suffix(".txt").open("w", encoding="utf-8") as stream:
            stats = pstats.Stats(profile, stream=stream).strip_dirs()
            stats.sort_stats("cumulative").print_stats(40)
            stats.sort_stats("tottime").print_stats(40)
        print(name, "contact events", result["body_collisions"], "profile", path, flush=True)
