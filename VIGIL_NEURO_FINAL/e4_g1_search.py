"""Offline privileged feasibility diagnostics, isolated from all controller inference."""
import gzip
import hashlib
import heapq
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pybullet as pb

from p712_phase_e3_worlds import make_phase_e3_world

ROOT=Path("runs")
OUT=ROOT/"e4-g1"
PANEL=ROOT/"e4-g0-corrected"
CONFIG=dict(turn_ticks=[8,14],forward_ticks=[22,38],grid_m=0.04,grid_margin_m=[0.11,0.15],
            grid_bounds=[-0.8,2.8,-1.5,1.5],tracking_tolerance_rad=0.105)


def replay(spec, commands, waypoints=None):
    actions=[]
    with make_phase_e3_world(spec) as sim:
        index=0
        for tick in range(spec["horizon"]):
            if waypoints is None:
                if tick>=len(commands):
                    break
                action=commands[tick]
            else:
                pos,yaw=sim.pose()
                while index+1<len(waypoints) and math.dist(pos[:2],waypoints[index])<0.07:
                    index+=1
                x,y=waypoints[index]
                error=math.remainder(math.atan2(y-pos[1],x-pos[0])-yaw,2*math.pi)
                action="forward" if abs(error)<CONFIG["tracking_tolerance_rad"] else ("left" if error>0 else "right")
            actions.append(action)
            sim.step(action)
            ev=sim.evaluator()
            if ev["goal_reached"] or ev["body_contact_events"]:
                break
        return dict(success=bool(ev["goal_reached"] and not ev["body_contact_events"]),
                    contacts=ev["body_contact_events"],progress=ev["along_goal_m"],actions=actions)


def route(spec, margin):
    """Eight-neighbor A* on inflated initial world AABBs, followed by line-of-sight shortening."""
    with make_phase_e3_world(spec) as sim:
        boxes=[pb.getAABB(b,physicsClientId=sim.client) for b in sim.solids]
        start=sim.pose()[0][:2]
        goal=sim.goal_xy
    res=CONFIG["grid_m"]
    bounds=CONFIG["grid_bounds"]
    xs=np.arange(bounds[0],bounds[1]+res,res)
    ys=np.arange(bounds[2],bounds[3]+res,res)
    x,y=np.meshgrid(xs,ys,indexing="ij")
    blocked=np.zeros(x.shape,bool)
    for lo,hi in boxes:
        blocked|=(x>=lo[0]-margin)&(x<=hi[0]+margin)&(y>=lo[1]-margin)&(y<=hi[1]+margin)
    def cell(point):
        return (int(np.argmin(abs(xs-point[0]))),int(np.argmin(abs(ys-point[1]))))
    a,b=cell(start),cell(goal)
    if blocked[a] or blocked[b]:
        return []
    queue=[(math.dist(a,b),0,a)]
    cost={a:0}; parent={}
    while queue:
        _,g,u=heapq.heappop(queue)
        if g!=cost[u]:
            continue
        if u==b:
            break
        for dx,dy in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1)):
            v=(u[0]+dx,u[1]+dy)
            if not(0<=v[0]<len(xs) and 0<=v[1]<len(ys)) or blocked[v] or blocked[u[0],v[1]] or blocked[v[0],u[1]]:
                continue
            ng=g+math.hypot(dx,dy)
            if ng<cost.get(v,math.inf):
                cost[v]=ng; parent[v]=u
                heapq.heappush(queue,(ng+math.dist(v,b),ng,v))
    if b not in cost:
        return []
    path=[b]
    while path[-1]!=a:
        path.append(parent[path[-1]])
    path.reverse()
    points=[]; i=0
    while i<len(path)-1:
        j=len(path)-1
        while j>i+1:
            samples=np.rint(np.linspace(path[i],path[j],max(2,int(4*math.dist(path[i],path[j]))))).astype(int)
            if not blocked[samples[:,0],samples[:,1]].any():
                break
            j-=1
        points.append((xs[path[j][0]],ys[path[j][1]])); i=j
    return points


def diagnose(job):
    spec,entries=job
    trials=[]
    def save(kind,name,result):
        if result is None:
            trials.append(dict(kind=kind,name=name,success=False,status="no grid route"))
            return
        if result["success"]:
            repeat=replay(spec,result["actions"])
            if result!=repeat:
                raise ValueError("Physical replay diverged")
        trials.append(dict(kind=kind,name=name,**result))
    # Realized action sequences preserve the original online replanning choices.
    for r in entries:
        if r["goal"] and r["collisions"]==0:
            with gzip.open(PANEL/r["trace"],"rt") as stream:
                actions=json.load(stream)["ordinary"]["actions"]
            result=replay(spec,actions)
            if not result["success"]:
                raise ValueError("Frozen success did not reproduce")
            save("realized_lattice",r["model"],result)
    for side,back in (("left","right"),("right","left")):
        for turn in CONFIG["turn_ticks"]:
            for n in CONFIG["forward_ticks"]:
                commands=[side]*turn+["forward"]*n+[back]*turn+["forward"]*spec["horizon"]
                save("expanded",f"{side}-{turn}-{n}",replay(spec,commands))
    for margin in CONFIG["grid_margin_m"]:
        points=route(spec,margin)
        save("grid_astar",str(margin),replay(spec,None,points) if points else None)
    return dict(spec=spec,trials=trials)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    (OUT/"search-config.json").write_text(json.dumps(CONFIG,indent=2))
    specs=json.loads((ROOT/"p712-phase-e3/e3_manifests.json").read_text())["confirm_e3"]
    entries=json.loads((PANEL/"leaderboard.json").read_text())["episodes"]
    def key(r):return r["seed"],r["variant"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(diagnose,[(s,[r for r in entries if key(r)==key(s)]) for s in specs]))
    (OUT/"search.json").write_text(json.dumps(results))
    counts={}
    for kind in ("realized_lattice","expanded","grid_astar"):
        counts[kind]=sum(any(t["success"] and t["kind"]==kind for t in r["trials"]) for r in results)
    print(counts,flush=True)
