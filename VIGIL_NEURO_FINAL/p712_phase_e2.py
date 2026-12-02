"""Offline paired-camera interventions for Phase E.2. Oracle masks stay in the evaluator."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pybullet as pb

import p712_phase_e1_eval as eval1
from p712_phase_e1_worlds import make_discriminative_gate_world

OUT = Path("runs/p712-phase-e2")
VARIANTS = ("left_open_right_blocked", "right_open_left_blocked")
FIELDS = ("tick", "speed", "turn", "events", "touch", "queue", "packet", "last_center", "growth")
CONTROLLERS = {
    "engineered": "E1_Context_Gated_VOI", "generic": "E1_Context_Gated_VOI",
    "learned": "E1_Context_Gated_Learned", "protected": "E1_Context_Gated_Protected",
    "sensing_disabled": "Factorial_A_Orig_NoCausal", "fixed": "Fixed_Blind_Right",
    "passive_geometry": "E1_Context_Gated_VOI", "random_encoder": "E1_Context_Gated_Learned", "matched_ig": "E1_Context_Gated_VOI",
    "conventional": "E1_Context_Gated_Learned", "random_projection": "E1_Context_Gated_Learned",
    "naive": "Naive_IG", "no_neural": "E1_Context_Gated_VOI",
}


def serial(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def obs_digest(obs):
    h = hashlib.sha256(obs["rgb"].tobytes())
    h.update(json.dumps({k:v for k,v in obs.items() if k != "rgb"}, default=serial, sort_keys=True).encode())
    return h.hexdigest()


def transcript(path, data):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, default=serial, separators=(",", ":"))


class Experiment:
    def __init__(self, sim, neutral, mode, recording):
        self.sim, self.neutral = sim, neutral
        self.generic = mode == "generic"
        self.no_neural = mode == "no_neural"
        self.utility_mode = {"matched_ig":"naive_ig", "passive_geometry":"disabled"}.get(mode,"causal_voi")
        self.recording = recording
        self.checkpoint = None
        self.arm = "actual"
        self.mask = None
        self.prior_rgb = self.delivered = None
        self.last_capture = None
        self.acquired = False
        self.previous_center = self.center = self.growth = 0.
        self.records, self.frames = [], []
        self.first = None

    def prepare(self, t, obs):
        self.fresh = obs["capture_s"] != self.last_capture
        if not self.fresh:
            return False
        # Gate worlds use immediate healthy captures every other tick.
        if obs["capture_s"] != obs["time_s"] or not obs["frame_valid"]:
            raise ValueError("This assay requires capture-time geometry")
        pos, quat = pb.getBasePositionAndOrientation(self.sim.rover, physicsClientId=self.sim.client)
        pb.resetBasePositionAndOrientation(self.neutral.rover, pos, quat, physicsClientId=self.neutral.client)
        image = self.sim.camera_image()
        ids = np.asarray(image[4]).reshape(obs["rgb"].shape[:2])
        native = (np.asarray(image[2]).reshape(96,128,4)[:,:,:3]*self.sim.tint).astype(np.uint8)
        np.testing.assert_array_equal(native, obs["rgb"])
        self.background = self.neutral.render()
        self.mask = (ids == self.sim.solids[-1]) & np.any(native != self.background, axis=-1)
        return self.checkpoint is None and self.mask.any()

    def save(self, t, controller):
        self.first = t
        sensor = {k:deepcopy(getattr(self,k)) for k in ("last_capture","delivered","prior_rgb",
                  "previous_center","center","growth","acquired")}
        self.checkpoint = (t, pb.saveState(physicsClientId=self.sim.client),
                           {k:deepcopy(getattr(self.sim,k)) for k in FIELDS}, deepcopy(controller),
                           sensor, list(self.records), list(self.frames), obs_digest(self.sim.observe()))

    def restore(self):
        t, state, python_state, controller, sensor, records, frames, expected = self.checkpoint
        pb.restoreState(state, physicsClientId=self.sim.client)
        for k,v in python_state.items():
            setattr(self.sim,k,deepcopy(v))
        for k,v in sensor.items():
            setattr(self,k,deepcopy(v))
        self.records, self.frames = list(records), list(frames)
        if obs_digest(self.sim.observe()) != expected:
            raise RuntimeError("Restored observation differs")
        return t, deepcopy(controller)

    def deliver(self, t, obs):
        if self.fresh:
            rgb = obs["rgb"].copy()
            self.prior_rgb = self.delivered
            # Single capture treatment persists until the next camera delivery.
            if t == self.first or (self.arm in ("sustained_withheld","sustained_sham") and self.mask.any()):
                if self.arm in ("withheld","sustained_withheld"):
                    rgb[self.mask] = self.background[self.mask]
                elif self.arm in ("sham","sustained_sham"):
                    # Same pixel count; transplant the same per-channel perturbation into a disjoint region.
                    yy, xx = np.nonzero(self.mask)
                    for shift in range(rgb.shape[1]//2, rgb.shape[1]):
                        dest = (xx + shift) % rgb.shape[1]
                        if not self.mask[yy,dest].any():
                            break
                    else:
                        raise ValueError("No disjoint sham region")
                    delta = self.background[self.mask].astype(int)-rgb[self.mask].astype(int)
                    rgb[yy,dest] = np.clip(rgb[yy,dest].astype(int)+delta,0,255)
                elif self.arm == "delayed":
                    if self.prior_rgb is None:
                        raise ValueError("No prior frame")
                    rgb = self.prior_rgb.copy()
            self.delivered = rgb
            self.last_capture = obs["capture_s"]
            self.previous_center = self.center
            center = rgb[:,44:84].astype(float)
            self.center = float(np.mean(center[:,:,0]>1.7*np.maximum(1,center[:,:,1])))
            self.growth = self.center-self.previous_center
        out = dict(obs, rgb=self.delivered.copy(), brightness=float(self.delivered.mean()/255),
                   contrast=float(self.delivered.std()/255), obstacle_center=self.center, looming_center=self.growth)
        self.native_hash = obs_digest(obs)
        self.changed_pixels = int(np.any(self.delivered != obs["rgb"],axis=-1).sum())
        self.retained = int(np.any(self.delivered[self.mask] != self.background[self.mask],axis=-1).sum())
        if self.fresh and self.mask.any() and self.retained and not (t == self.first and self.arm == "delayed"):
            self.acquired = True
        return out

    def record(self,t,obs,act,reason,trace,vo,occ,belief,integrity):
        self.records.append(dict(tick=t, capture=obs["capture_s"], delivery=obs["delivery_s"],
             age=obs["frame_age_s"], healthy=bool(integrity.camera_healthy), oracle_pixels=int(self.mask.sum()),
             retained_contrast_pixels=self.retained, altered_pixels=self.changed_pixels,
             native=self.native_hash, observation=obs_digest(obs), action=act, reason=reason,
             physical_pose=self.sim.pose(), map_hash=digest(occ.log_odds.tobytes()),
             occupancy_counts=[int((occ.log_odds<0).sum()),int((occ.log_odds>0).sum())],
             uncertainty=belief.get("task_uncertainty"), vision=list(vo["spatial_bio_13"]),
             candidates=trace))
        if self.recording:
            self.frames.append(obs["rgb"].copy())

    def close(self):
        if self.checkpoint:
            pb.removeState(self.checkpoint[1],physicsClientId=self.sim.client)


class HeadControl:
    """Same physical training labels and downstream scoring; conventional small readout."""
    def __init__(self, mode):
        from p712_phase_e1_audit import _fit_logreg
        self.projection = None
        with np.load("runs/p712-phase-e/phase_e_train_val.npz") as d:
            if mode == "random_projection":
                width = d["train_emb"].shape[1]
                self.projection = np.random.default_rng(777).normal(0, width**-0.5, (width, 32)).astype(np.float32)
            x = self.build_features_batch(d["train_emb"],d["train_m"],d["train_sc"])
            self.model = _fit_logreg(x,d["train_yrec"].ravel(),steps=150)
            normalized = (x-self.model[0])/self.model[1]
            target = d["train_ydu"].ravel()
            self.bias = target.mean()
            self.coef = np.linalg.solve(normalized.T@normalized + np.eye(x.shape[1]),normalized.T@(target-self.bias))

    def build_features_batch(self, emb, maneuvers, scalars):
        parts = [maneuvers,scalars]
        if self.projection is not None:
            projected = np.tanh(emb@self.projection)
            parts.append(np.broadcast_to(projected,(len(maneuvers),self.projection.shape[1])))
        return np.column_stack(parts)

    def predict_batch(self, x):
        from p712_phase_e1_audit import _eval_logreg
        return _eval_logreg(self.model,x), np.clip((x-self.model[0])/self.model[1]@self.coef+self.bias,-1,1)


def worker(job):
    mode, seed, variant, gate_x, out = job
    spec = dict(scenario="ambiguous_flank_gate",seed=seed,backend="gate",variant=variant,
                hidden_side=-1 if variant==VARIANTS[0] else 1,horizon=200)
    with ExitStack() as stack:
        sim, neutral = [stack.enter_context(make_discriminative_gate_world(variant,seed,gate_x=gate_x))
                        for _ in range(2)]
        pb.removeBody(neutral.solids.pop(),physicsClientId=neutral.client)
        recording = mode=="engineered" and seed==897100
        exp = Experiment(sim,neutral,mode,recording)
        stack.callback(exp.close)
        outcomes, prefix = {}, []
        arms = ("actual","repeat","withheld","sham","delayed","sustained_withheld","sustained_sham") if mode in ("engineered","generic","learned") else ("actual",)
        pred = None
        if mode in ("conventional", "random_projection"):
            pred = HeadControl(mode)
        ens = None
        if mode == "random_encoder":
            # Distribution-preserving encoder scrambling. Same topology, readouts and compute.
            # This tests dependency on the fitted encoder, not topology superiority.
            ens = deepcopy(eval1._WORKER["ens"])
            rng = np.random.default_rng(712)
            for network in ens.models:
                for key in ("enc_w", "enc_b"):
                    w = network[key]
                    network[key] = rng.permutation(w.ravel()).reshape(w.shape)
        baseline = None
        for arm in arms:
            if arm != "actual" and exp.checkpoint is None:
                break
            exp.arm = arm
            row = eval1.run_e1_episode(CONTROLLERS[mode],spec,experiment=exp,ens=ens,rec_pred=pred,deadline_ms=float("inf"))
            records = exp.records
            tag = f"{mode}-{seed}-{variant}-{arm}"
            transcript(out/(tag+".json.gz"),records)
            if recording:
                np.savez_compressed(out/(tag+".npz"),rgb=np.stack(exp.frames))
            sig = [(r["native"],r["observation"],r["action"],r["map_hash"]) for r in records]
            if arm=="actual":
                baseline = sig
                prefix = [r["observation"] for r in records]
            elif arm=="repeat" and sig != baseline:
                raise RuntimeError(f"Actual replay failed for {tag}")
            changed = next((i for i,(a,b) in enumerate(zip(sig,baseline)) if a[2]!=b[2]),None)
            outcomes[arm] = dict(goal=row["collision_free_goal_completion"], collisions=row["body_collisions"],
                x=row["x_m"], observed=row["observed_reveal"], crossed=row["flank_crossed"],
                first_changed_action=changed,record=tag+".json.gz")
        return dict(mode=mode,seed=seed,variant=variant,gate_x=gate_x,first=exp.first,
                    prefix=prefix,arms=outcomes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,choices=range(1,9),default=4)
    p.add_argument("--pairs",type=int,choices=range(1,9),default=3)
    p.add_argument("--modes",nargs="+",choices=CONTROLLERS,default=[m for m in CONTROLLERS if m not in ("passive_geometry","random_encoder","matched_ig")])
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=[(mode,897100+i,v,(1.10,1.04,1.16)[i%3],a.out) for mode in a.modes for i in range(a.pairs) for v in VARIANTS]
    (a.out/"manifest.json").write_text(json.dumps([list(j[:-1]) for j in jobs],indent=2))
    weights=("runs/p712-phase-d/weights_cond_D.npz","runs/p712-phase-e/weights_phase_e_rec.npz")
    with ProcessPoolExecutor(max_workers=a.workers,initializer=eval1._init_worker,initargs=weights) as pool:
        rows=list(pool.map(worker,jobs))
    for left,right in zip(rows[::2],rows[1::2]):
        n=min(200 if r["first"] is None else r["first"] for r in (left,right))
        if n == 0 or left["prefix"][:n] != right["prefix"][:n]:
            raise ValueError(f"Non-equivalent input prefix {left['mode']} {left['seed']}")
        for r in (left,right):
            r["verified_common_ticks"]=n
            del r["prefix"]
    (a.out/"interventions.json").write_text(json.dumps(rows,indent=2))
    print("Verified paired input histories and wrote",len(rows),"world/controller rows")


if __name__=="__main__":
    main()

