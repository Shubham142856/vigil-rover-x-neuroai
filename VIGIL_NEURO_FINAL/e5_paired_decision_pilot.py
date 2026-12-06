"""Two-action, matched-image crossing pilot. Physics supplies both potential outcomes."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def make_spec(pair, direction):
    rng = np.random.default_rng(961000 + pair)
    x = rng.uniform(.43,.59)
    endpoint = (-1 if pair % 2 else 1) * rng.uniform(.24,.34)
    speed = rng.uniform(.24,.34)
    return dict(seed=961000+pair, name=f"pilot_{pair}_{direction}", split="pilot",layout_family="open_cart",
                pair_id=str(pair),mirror_sign=direction,regime="crossing",appearance="gray",
                base_scene="open", goal_xy=[.88,0], goal_tol_m=.1,horizon=156,statics=[],
                dynamic=dict(kind="cart", x0=x, y0=0, span=2.5, speed=speed,
                             init_y=endpoint-direction*speed*.8, init_dir=direction))


def episode(job):
    from e4_bio_crossing_worlds import build_crossing_env
    from t4_t5_vision import DualPathwayT4T5Vision
    pair, direction, wait = job
    spec = make_spec(pair,direction)
    features = []
    vision = DualPathwayT4T5Vision()
    with build_crossing_env(spec) as sim:
        for tick in range(17):
            obs = sim.observe()
            if tick % 2 == 0:
                image = obs["rgb"]
                vo = vision.step(image, dt=.1, gyro_z_rad_s=0., gyro_y_rad_s=0.)
                features.append(list(vo["spatial_bio_13"]))
            if tick < 16:
                sim.step("brake")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        contact = None
        for tick in range(1,141):
            sim.step("brake" if tick <= wait else "forward")
            result = sim.evaluator()
            if result["body_contact_events"] and contact is None:
                contact = tick
            success = contact is None and np.hypot(.88-result["x_m"], result["y_m"]) <= .1
            if success or contact is not None:
                break
    return dict(pair=pair, direction=direction, wait=wait, endpoint=digest, features=features,
                goal=bool(success), first_contact=contact, ticks=tick,
                utility=float(1-tick/140 if success else -1))


def planner_episode(job):
    from unittest.mock import patch
    import e4_bio_crossing_eval as ev
    base = ev.BioCrossingPlanner

    class Warmup(base):
        def step(self, *args, **kwargs):
            if args[0]["time_s"] < .8-1e-8:
                return "brake","pilot_history"
            return super().step(*args,**kwargs)

    with patch.object(ev,"BioCrossingPlanner",Warmup):
        result=ev.run_bio_crossing_episode(make_spec(*job),"Planner_Only",deadline_ms=float("inf"))
    return dict(pair=job[0],direction=job[1],goal=result["goal_reached"],contacts=result["contacts"])


def train(rows, out, arm):
    from malecns_batch_learn import load_cached_connectome_subgraph, apply_circuit_ablation
    from malecns_v2_arch import MaleCNSV2Network
    graph = load_cached_connectome_subgraph(ROOT/"data/male-cns-v1.0/cache","mode3_realtime_sub")
    if arm == "rewired":
        graph["indptr"],graph["indices"],graph["syn_counts"],graph["edge_signs"] = apply_circuit_ablation(
            graph["groups"],graph["indptr"],graph["indices"],graph["edge_signs"],graph["syn_counts"],None,42)
    args = {k:graph[k] for k in ("n_nodes","indptr","indices","syn_counts","edge_signs","sensory_idx","readout_idx","groups")}
    net = MaleCNSV2Network(**args, device="cuda", seed=71203)
    xp = net.xp
    if arm == "conventional":
        # Dense recurrent control with the same heads, data, optimizer and update budget.
        width=64
        ids=np.arange(width,dtype=np.int32)
        net=MaleCNSV2Network(width,np.arange(0,width*width+1,width,dtype=np.int32),
                             np.tile(ids,width),np.ones(width*width,np.float32),
                             np.random.default_rng(71203).choice([-1.,1.],width*width).astype(np.float32),
                             ids,ids,{k:np.zeros(width,bool) for k in graph["groups"]},device="cuda",seed=71203)
        net.m_sens_dev[:]=1
    train_mask = np.array([r["pair"]<24 for r in rows])
    f = np.array([r["features"] for r in rows],np.float32)
    scale = np.maximum(f[train_mask].std(axis=(0,1)),.001)
    x = np.zeros((*f.shape[:2],171),np.float32)
    x[:,:,138:151] = np.clip(f/scale,-6,6)
    if arm == "ablated":
        x[:,:,138:151] = 0
    a = np.zeros((len(rows),18),np.float32)
    a[np.arange(len(rows)),[int(r["wait"]>0) for r in rows]]=1
    utility = np.array([r["utility"] for r in rows],np.float32)
    hazards = np.zeros((len(rows),5),np.float32)
    masks = np.zeros_like(hazards)
    for i,r in enumerate(rows):
        for j,end in enumerate((5,10,20,40,80)):
            hit = r["first_contact"]
            if hit is not None and hit <= end:
                masks[i,j]=hazards[i,j]=1
                break
            if r["ticks"] >= end:
                masks[i,j]=1
    m = {k:xp.zeros_like(v) for k,v in net.params.items()}
    v = {k:xp.zeros_like(p) for k,p in net.params.items()}
    rng = np.random.default_rng(71203)
    losses=[]
    step=0
    for epoch in range(15):
        for idx in np.array_split(rng.permutation(np.flatnonzero(train_mask)),6):
            loss,g,_ = net.forward_sequence_and_grads(x[idx],a[idx],y_surv_q=hazards[idx],
                                                     y_surv_m=masks[idx],y_util=utility[idx])
            losses.append(loss)
            step+=1
            for k,p in net.params.items():
                m[k] = .9*m[k]+.1*g[k]
                v[k] = .999*v[k]+.001*g[k]**2
                p -= .002*(m[k]/(1-.9**step))/(xp.sqrt(v[k]/(1-.999**step))+1e-8)
    np.savez_compressed(out/(arm+".npz"),scale=scale,**{k:xp.asnumpy(p) for k,p in net.params.items()})
    choices=[]
    for i in range(sum(train_mask),len(rows),2):
        net.reset_online_state()
        for obs in x[i]:
            z=net.step_observation(obs)
        pred=net.decode_candidates(z,a[i:i+2])["pred_util"]
        j=i+int(np.argmax(pred))
        choices.append(dict(pair=rows[j]["pair"],direction=rows[j]["direction"],wait=rows[j]["wait"],
                            goal=rows[j]["goal"],ticks=rows[j]["ticks"], predicted=pred.tolist()))
    return dict(device=net.device, first_loss=losses[0],last_loss=losses[-1],choices=choices)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path)
    parser.add_argument("--planner",type=Path)
    parser.add_argument("--arm",choices=("intact","ablated","rewired","conventional"))
    config=parser.parse_args()
    if config.planner:
        with ProcessPoolExecutor(max_workers=4) as pool:
            baseline=list(pool.map(planner_episode,[(p,d) for p in range(24,36) for d in (-1,1)]))
        (config.planner/"planner.json").write_text(json.dumps(baseline,indent=2))
        raise SystemExit(0)
    if config.train is None:
        out=ROOT/"runs"/("e5-paired-pilot-"+datetime.now().strftime("%Y%m%d-%H%M%S"))
        out.mkdir()
        jobs=[(p,d,w) for p in range(36) for d in (-1,1) for w in (0,45)]
        print(out,flush=True)
        with ProcessPoolExecutor(max_workers=6) as pool:
            rows=list(pool.map(episode,jobs))
        (out/"physics.json").write_text(json.dumps(rows))
        raise SystemExit(0)
    out=config.train
    rows=json.loads((out/"physics.json").read_text())
    for i in range(0,len(rows),4):
        assert len({r["endpoint"] for r in rows[i:i+4]})==1
        assert rows[i]["features"]==rows[i+1]["features"] and rows[i+2]["features"]==rows[i+3]["features"]
    path=out/"evaluation.json"
    results=json.loads(path.read_text()) if path.exists() else {}
    for arm in ([config.arm] if config.arm else ("intact","ablated","rewired","conventional")):
        results[arm]=train(rows,out,arm)
        (out/"evaluation.json").write_text(json.dumps(results,indent=2))
        print(arm,sum(r["goal"] for r in results[arm]["choices"]),flush=True)
