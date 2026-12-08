"""ORACLE DEMO controller (studio only, user-authorized hardcoding). NOT deployable, NOT validated, NOT learned.

It reads the simulator's ground-truth rover pose (privileged information a real rover does not have) and follows
hand-designed waypoints: move to a side lane away from the corridor centre, wait for the scripted pedestrian to pass
(by tick count, from scene design knowledge), then edge past the goal line and hold. It never reads actor positions.
Exists only to show that the corridor goal is geometrically achievable; P7.10 remains the frozen operational baseline.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARAMS_FILE = HERE / "oracle_params.json"


class OracleDodge:
    def __init__(self, goal_x: float, lane_y: float, wait_x: float, release_tick: int, final_x: float):
        self.goal_x, self.lane_y, self.wait_x, self.release, self.final_x = goal_x, lane_y, wait_x, release_tick, final_x
        self.tick = 0

    def act(self, sim) -> str:
        import pybullet as pb
        (x, y, _), q = pb.getBasePositionAndOrientation(sim.rover, physicsClientId=sim.client)
        yaw = pb.getEulerFromQuaternion(q)[2]
        self.tick += 1
        target_x = self.wait_x if self.tick < self.release else self.final_x
        if x >= target_x:
            return "brake"
        desired = math.atan2(self.lane_y - y, 0.22)          # look-ahead pursuit of the lane line
        err = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
        if err > 0.15:
            return "left"
        if err < -0.15:
            return "right"
        return "slow" if target_x - x < 0.06 else "forward"


def default_params(scene: str):
    data = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    return data.get(scene, {}).get("params")


def _episode(args):
    scene, seed, prm, steps = args
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT.parent)
    from closed_loop_benchmark import build_scenario
    from evaluation_metrics_v2 import SCENARIO_SPECS
    gx = SCENARIO_SPECS[scene]["goal_x"]
    ctl = OracleDodge(gx, **prm)
    with build_scenario(scene, seed, env_mode="real_world") as sim:
        sim.observe()
        for _ in range(steps):
            sim.step(ctl.act(sim))
        ev = sim.evaluator()
    col = int(ev["body_contact_events"])
    return json.dumps(prm, sort_keys=True), bool(ev["x_m"] >= gx and col == 0), col


def _score(pool, scene, prms, seeds, steps):
    out = pool.map(_episode, [(scene, s, p, steps) for p in prms for s in seeds], chunksize=2)
    agg = {}
    for k, clean, col in out:
        a = agg.setdefault(k, [0, 0])
        a[0] += clean
        a[1] += col > 0
    return sorted(((v[0], -v[1], json.loads(k)) for k, v in agg.items()), key=lambda t: (t[0], t[1]), reverse=True)


if __name__ == "__main__":
    scene, base = sys.argv[1], int(sys.argv[2])
    grid = [dict(lane_y=s * ly, wait_x=wx, release_tick=rt, final_x=fx) for s, ly, wx, rt, fx in itertools.product(
        (1, -1), (0.24, 0.28), (0.40, 0.46), (0, 66, 72), (0.58, 0.62))]
    with get_context("spawn").Pool(12) as pool:
        dev = _score(pool, scene, grid, list(range(base, base + 20)), 80)
        print("dev top-5:", dev[:5])
        best = dev[0][2]
        held = {st: _score(pool, scene, [best], list(range(base + 100, base + 140)), st)[0] for st in (80, 120)}
    print("HELD-OUT 40:", {st: (c, -k) for st, (c, k, _) in held.items()}, best)
    data = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    data[scene] = {"params": best, "dev20_clean": dev[0][0],
                   "heldout40_clean_80": held[80][0], "heldout40_contact_eps_80": -held[80][1],
                   "heldout40_clean_120": held[120][0], "heldout40_contact_eps_120": -held[120][1]}
    PARAMS_FILE.write_text(json.dumps(data, indent=1))
