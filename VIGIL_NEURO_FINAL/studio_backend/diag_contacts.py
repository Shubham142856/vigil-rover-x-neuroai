"""Diagnostic only: where are the rover and the dynamic actor at each new body contact?

Uses evaluator truth strictly for post-hoc diagnosis (never fed to the controller).
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT.parent)


class Probe:
    def __init__(self, sim, log):
        object.__setattr__(self, "_sim", sim)
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_t", 0)
        object.__setattr__(self, "_ev", 0)

    def __getattr__(self, n):
        return getattr(self._sim, n)

    def __setattr__(self, n, v):
        setattr(self._sim, n, v)

    def step(self, action):
        import pybullet as pb
        obs = self._sim.step(action)
        object.__setattr__(self, "_t", self._t + 1)
        ev = self._sim.evaluator()
        actors = []
        for o in getattr(self._sim, "_dynamic_objs", []):
            p, _ = pb.getBasePositionAndOrientation(o.body, physicsClientId=self._sim.client)
            actors.append([round(p[0], 3), round(p[1], 3)])
        if ev["body_contact_events"] > self._ev:
            object.__setattr__(self, "_ev", ev["body_contact_events"])
            self._log.append({"tick": self._t, "action": action, "rover": [round(ev["x_m"], 3), round(ev["y_m"], 3),
                              round(ev["yaw_rad"], 3)], "speed": round(ev["speed_m_s"], 3), "actors": actors})
        return obs


class Ctx:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log

    def __enter__(self):
        return Probe(self.ctx.__enter__(), self.log)

    def __exit__(self, *a):
        return self.ctx.__exit__(*a)


def job(args):
    scene, seed, steps = args
    import p710_matched_eval as pme
    from closed_loop_benchmark import build_scenario
    log = []
    w = ROOT.parent / "runs" / "p700-threat-loop" / "gpu" / "p700_weights.npz"
    rec = pme.run_matched_episode(scene, "lattice_sensor_only", seed, w, "real_world", "diag", max_steps=steps,
                                  world_factory=lambda sc, sd: Ctx(build_scenario(sc, sd, env_mode="real_world"), log))
    return {"seed": seed, "contacts": log, "final_x": round(rec["x_m"], 3), "actions": rec["actions"]}


if __name__ == "__main__":
    scene, base, n, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    with get_context("spawn").Pool(12) as p:
        out = p.map(job, [(scene, base + i, steps) for i in range(n)])
    for r in out:
        print(r["seed"], "final_x", r["final_x"], "contacts:", json.dumps(r["contacts"]))
