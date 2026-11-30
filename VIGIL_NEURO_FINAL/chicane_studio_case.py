"""Export the sensor-only 75004 decision trace and evaluator-only protected maneuvers."""
import base64
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pybullet as pb

from footprint_turn_checker import FootprintTurnChecker
from p698_replay import CONFIG
from p69_matched_eval import ACTIONS, _load_ensemble_for_config, load_replay_assets, run_p69_episode
from research_studio import _png_bytes

ROOT = Path("runs/p699-pilot")
MOVES = [(a,) for a in ACTIONS] + [
    ("left", "forward"), ("right", "forward"), ("left", "forward", "right"),
    ("right", "forward", "left"), ("left", "forward", "right", "forward"),
    ("right", "forward", "left", "forward"),
]


def measure(sim, barriers):
    """RoverSim open-loop physics uses whiskers internally; rendering has no actuator input."""
    initial = sim.evaluator()
    saved = pb.saveState(physicsClientId=sim.client)
    fields = ("tick", "speed", "turn", "events", "touch")
    values = [getattr(sim, k) for k in fields]

    def restore():
        pb.restoreState(saved, physicsClientId=sim.client)
        for k, v in zip(fields, values):
            setattr(sim, k, v)

    branches = {}
    try:
        with patch.object(sim, "update_camera", lambda: None):
            for moves in MOVES:
                restore()
                path = [[initial["x_m"], initial["y_m"]]]
                first_hit = None
                for tick in range(48):
                    cmd = moves[tick // 6] if tick < 6 * len(moves) else "brake"
                    sim.step(cmd)
                    ev = sim.evaluator()
                    if first_hit is None and ev["body_contact_events"] > initial["body_contact_events"]:
                        first_hit = tick + 1
                    if tick % 3 == 2:
                        path.append([ev["x_m"], ev["y_m"]])
                rear = pb.getAABB(sim.rover, physicsClientId=sim.client)[0][0]
                branches[" / ".join(moves)] = dict(hit_tick=first_hit, path=path,
                    gain_m=ev["x_m"] - initial["x_m"], clear_first=rear > barriers[0][1][0])
    finally:
        restore()
        pb.removeState(saved, physicsClientId=sim.client)
    return branches


def main():
    weights = ROOT / "gpu/pilot_weights.npz"
    assets, compass, arr = load_replay_assets(weights)
    ensemble, variant, recovery = _load_ensemble_for_config(arr, CONFIG, (7, 17, 27))
    args = ("chicane_slalom", CONFIG, 75004, assets, compass, "untouched", ensemble, variant, recovery, "reserved")
    def checker():
        return FootprintTurnChecker(check_approach=True, refresh_visible=True)

    def execute(observer, trace, controller):
        return run_p69_episode(*args, turn_checker=controller, decision_observer=observer, decision_trace=trace)

    baseline, counts = [], []
    def record_count(sim, *_):
        counts.append(sim.evaluator()["body_contact_events"])

    summary = execute(record_count, baseline, checker())
    archived = json.loads((ROOT / "forklift_refresh_trial.json").read_text())
    assert summary == next(r["candidate"] for r in archived if r["seed"] == 75004)
    contact = next(i for i, (a, b) in enumerate(zip(counts, counts[1:] + [summary["body_collisions"]])) if b > a)
    frames, trace, geometry = [], [], []
    controller = checker()
    member = ensemble.policies[0]
    encode = member.encode_norm
    activity = []
    def record_encode(seq):
        z = encode(seq)
        activity[:] = z.tolist()
        return z

    def observe(sim, belief, step, action, reason, predictions):
        obs = sim.observe()
        if not geometry:
            geometry.extend(pb.getAABB(body, physicsClientId=sim.client) for body in sim.solids)
        snap = belief.snapshot(obs["time_s"])
        state = sim.evaluator()
        frames.append(dict(step=step, time=obs["time_s"], age=obs["frame_age_s"],
            camera=base64.b64encode(_png_bytes(obs["rgb"])).decode("ascii"), yaw=snap["yaw_est_rad"],
            uncertainty=snap["heading_uncertainty_rad"], sectors=snap["sector_states"],
            activity=activity.copy(), predictions=predictions, diagnostics=controller.last_diagnostics.copy(),
            position=[state["x_m"], state["y_m"]], contact_events=state["body_contact_events"],
            branches=measure(sim, geometry) if step <= contact else {}))

    with patch.object(member, "encode_norm", record_encode):
        repeated = execute(observe, trace, controller)
    assert repeated == summary and baseline == trace
    for frame, decision in zip(frames, trace):
        frame.update(decision)
    pre = frames[:contact + 1]
    brake = max((f["step"] for f in pre if f["branches"]["brake"]["hit_tick"] is None), default=None)
    alternatives = [(f["step"], [a for a in ACTIONS if a not in (f["action"], "brake")
                     and f["branches"][a]["hit_tick"] is None]) for f in pre]
    last_alt = next(((i, a) for i, a in reversed(alternatives) if a), (None, []))
    unsafe = next((f["step"] for f in pre if f["branches"][f["action"]]["hit_tick"] is not None), None)
    data = dict(seed=75004, checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                summary=summary, barriers=geometry, frames=frames, impact=contact, first_unsafe=unsafe,
                last_brake=brake, last_alternative=last_alt)
    (ROOT / "chicane_75004.json").write_text(json.dumps(data, allow_nan=False))
    print(dict(impact=contact, first_unsafe=unsafe, last_brake=brake, last_alternative=last_alt))


if __name__ == "__main__":
    main()
