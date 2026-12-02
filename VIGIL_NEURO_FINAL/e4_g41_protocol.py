"""Preregistered G4.1 action repertoire and comparison sequences."""
from typing import Literal

from e4_g2_planner import build_extended_general_lattice

Arm = Literal["A", "B", "C", "D"]
HORIZON_TICKS = 80


def comparison_candidates(arm: Arm, yaw_rad: float, goal_bearing_rad: float):
    """Yield (name, executable commands, scored commands) in frozen tie-break order."""
    if arm not in ("A", "B", "C", "D"):
        raise ValueError(f"Unknown G4.1 arm {arm!r}")
    candidates = list(build_extended_general_lattice(yaw_rad, goal_bearing_rad))
    if arm in ("B", "D"):
        durations = sorted({len(seq) for _, seq in candidates})
        seen = {tuple(seq) for _, seq in candidates}
        for duration in durations:
            for action in ("forward", "slow"):
                seq = (action,) * duration
                if seq not in seen:
                    candidates.append((f"g41_{action}_{duration}", seq))
                    seen.add(seq)
    for name, commands in candidates:
        commands = tuple(commands)
        scored = commands
        if arm in ("C", "D"):
            scored = (commands + ("brake",) * HORIZON_TICKS)[:HORIZON_TICKS]
        yield name, commands, scored
