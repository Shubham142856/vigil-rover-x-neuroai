"""Matched-endpoint camera assay of the frozen T4/T5 directional response."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pybullet as pb

from e4_g41_evidence import archive_source
from real_world_env import RealWorldEnv
from t4_t5_vision import DualPathwayT4T5Vision


def trial(scene, seed, direction):
    vision = DualPathwayT4T5Vision()
    scores = []
    with RealWorldEnv(scene=scene, seed=seed, sensor_noise=True) as sim:
        obj, = sim._dynamic_objs
        pos, orn = pb.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
        for index in range(9):
            # Positive world Y is camera-left at the initial forward heading.
            y = direction * (8 - index) * 0.032
            pb.resetBasePositionAndOrientation(obj.body_id, (pos[0], y, pos[2]), orn,
                                               physicsClientId=sim.client)
            image = sim.render()
            out = vision.step(image, dt=0.1, gyro_z_rad_s=0.0, gyro_y_rad_s=0.0)
            scores.append(float(np.mean(out["spatial_bio_13"][:3])))
    return dict(scene=scene, seed=seed, image_direction=direction, scores=scores,
                score=float(np.mean(scores[-3:])), endpoint_sha256=hashlib.sha256(image.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir()
    archive_source(out)
    rows = [trial(scene, seed, direction)
            for scene in ("corridor_pedestrian", "warehouse_forklift_cross")
            for seed in range(945000, 945005) for direction in (-1, 0, 1)]
    (out / "trials.json").write_text(json.dumps(rows, indent=2))
    pairs = []
    for left, still, right in zip(rows[::3], rows[1::3], rows[2::3]):
        pairs.append(dict(scene=left["scene"], seed=left["seed"],
                          left=left["score"], still=still["score"], right=right["score"],
                          ordered=left["score"] < still["score"] < right["score"],
                          correct_signs=left["score"] < 0 < right["score"],
                          identical_endpoints=len({r["endpoint_sha256"] for r in (left, still, right)}) == 1))
    (out / "pairs.json").write_text(json.dumps(pairs, indent=2))
    print("Ordered:", sum(p["ordered"] for p in pairs), "signed:",sum(p["correct_signs"] for p in pairs),
          "identical endpoints:", sum(p["identical_endpoints"] for p in pairs), "of", len(pairs))


if __name__ == "__main__":
    main()
