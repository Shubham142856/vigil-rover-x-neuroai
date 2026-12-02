"""Validate paired raw records and generate the E.2 report, first-exposure ledger and camera replay."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageDraw

from p712_phase_e2 import OUT


def load_json(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        return json.load(stream)


def candidate_order(tick):
    trace=tick["candidates"] or {}
    pool=trace.get("recovery") if trace.get("selected_mode")=="active_sensing" else trace.get("ordinary")
    if pool is None:
        return None
    return [row[0] for row in sorted(pool,key=lambda row:row[2],reverse=True) if row[1]]


def collect(root):
    ledger=[]
    for folder in (root,root/"extra-controls",root/"passive-control"):
        manifest=load_json(folder/"manifest.json")
        rows=load_json(folder/"interventions.json")
        if [[r[k] for k in ("mode","seed","variant","gate_x")] for r in rows]!=manifest:
            raise ValueError("Manifest mismatch")
        for r in rows:
            actual=load_json(folder/r["arms"]["actual"]["record"])
            if any(t["native"] != t["observation"] for t in actual):
                raise ValueError("Actual arm modified a native sensor packet")
            first=r["first"]
            for arm,outcome in r["arms"].items():
                ticks=load_json(folder/outcome["record"])
                if len(ticks)!=len(actual) or ticks[:first]!=actual[:first]:
                    raise ValueError("Branch prefix differs")
                changes=[i for i,(a,b) in enumerate(zip(actual,ticks)) if a["action"]!=b["action"]]
                if next(iter(changes),None)!=outcome["first_changed_action"]:
                    raise ValueError("Action-change ledger mismatch")
                if arm=="repeat" and any(outcome[k]!=r["arms"]["actual"][k] for k in ("goal","collisions","x","observed","crossed")):
                    raise ValueError("Restored physical outcome mismatch")
                if any((a["capture"],a["delivery"],a["age"]) != (b["capture"],b["delivery"],b["age"]) for a,b in zip(actual,ticks)):
                    raise ValueError("Camera clock changed between branches")
                if arm=="repeat" and ticks!=actual:
                    raise ValueError("Exact replay telemetry mismatch")
                if first is not None:
                    moment=ticks[first]
                    if moment["oracle_pixels"]<=0 or moment["capture"]!=moment["delivery"]:
                        raise ValueError("Invalid trigger")
                    if arm in ("withheld","sustained_withheld") and moment["retained_contrast_pixels"]!=0:
                        raise ValueError("Withheld evidence remains")
                    if arm in ("sham","sustained_sham") and moment["retained_contrast_pixels"]!=moment["oracle_pixels"]:
                        raise ValueError("Sham removed target evidence")
                ranks=[(i,candidate_order(t)) for i,t in enumerate(ticks)]
                before=[(i,order) for i,order in ranks if first is not None and i<first and order is not None]
                after=[(i,order) for i,order in ranks if first is not None and i>=first and order is not None]
                mismatch=next((i for i,(a,b) in enumerate(zip(actual,ticks)) if
                               candidate_order(a) is not None and candidate_order(b) is not None
                               and candidate_order(a)!=candidate_order(b)),None)
                pos=np.asarray([t["physical_pose"][0] for t in ticks])
                travelled=float(np.linalg.norm(np.diff(pos[:first+1,:2],axis=0),axis=1).sum()) if first is not None else None
                ledger.append(dict(mode=r["mode"],seed=r["seed"],variant=r["variant"],arm=arm,
                    first_evidence=first,verified_common_ticks=r["verified_common_ticks"],distance_to_evidence_m=travelled,
                    last_ranking_before=before[-1] if before else None,first_ranking_after=after[0] if after else None,
                    first_same_tick_rank_difference=mismatch,**outcome))
    return ledger


def render_recording(root):
    rows=load_json(root/"interventions.json")
    r=next(r for r in rows if r["mode"]=="engineered" and r["variant"].startswith("left") and r["seed"]==897100)
    arms=("actual","withheld","sham","delayed")
    ticks=[load_json(root/r["arms"][arm]["record"]) for arm in arms]
    cameras=[np.load(root/r["arms"][arm]["record"].replace(".json.gz",".npz"))["rgb"] for arm in arms]
    preview=[]
    for t in range(len(ticks[0])):
        screen=Image.new("RGB",(512,266))
        draw=ImageDraw.Draw(screen)
        for i,arm in enumerate(arms):
            x,y=(i%2)*256,(i//2)*133
            screen.paste(Image.fromarray(cameras[i][t]).resize((128,96)),(x,y))
            row=ticks[i][t]; trace=row["candidates"] or {}
            draw.text((x+132,y+2),arm,fill="white")
            draw.text((x+132,y+20),f"tick {t}  {row['action']}",fill="white")
            draw.text((x+132,y+38),f"gate pixels {row['oracle_pixels']}",fill="white")
            draw.text((x+132,y+56),f"edited {row['altered_pixels']}",fill="white")
            draw.text((x,y+98),f"map occupied cells {row['occupancy_counts'][1]}",fill="white")
            order=candidate_order(row)
            draw.text((x,y+114),str(order[0] if order else trace.get("plan_name","queued / no ranking"))[:38],fill="white")
        preview.append(screen)
    preview[0].save(root/"paired-camera-replay.gif",save_all=True,append_images=preview[1:],duration=50,loop=0)


def report(root=OUT):
    ledger=collect(root)
    (root/"decision_ledger.json").write_text(json.dumps(ledger,indent=2))
    groups=defaultdict(list)
    for row in ledger:
        groups[row["mode"],row["arm"]].append(row)
    lines=["# Phase E.2 paired observation audit","",
           "The historical claim of causally verified decision flips is withdrawn. See [the raw-row correction](PHASE_E1_CORRECTION.md). "
           "This experiment distinguishes gate pixels, physical crossing, replanning, action changes and simulator outcomes.","",
           "## Results","","Each denominator counts world variants. Opposite variants share a nuisance seed. "
           "Each action change is measured against the same variant and controller with unmodified observations.","",
           "| Controller | Intervention | Goals / episodes | Contact episodes | Exposed to gate pixels | Actions changed |",
           "|---|---|---:|---:|---:|---:|"]
    for (mode,arm),rows in groups.items():
        lines.append(f"| {mode} | {arm} | {sum(r['goal'] for r in rows)}/{len(rows)} | "
                     f"{sum(r['collisions']>0 for r in rows)} | {sum(r['observed'] for r in rows)} | "
                     f"{sum(r['first_changed_action'] is not None for r in rows)} |")
    lines += ["","## Interpretation",""]
    for mode in ("engineered","generic","learned"):
        by_arm={arm:{(r["seed"],r["variant"]):r for r in rows} for (m,arm),rows in groups.items() if m==mode}
        actual=by_arm["actual"]
        matched=[k for k in actual if k in by_arm["withheld"] and k in by_arm["sham"]]
        specific=sum(actual[k]["goal"] and by_arm["sham"][k]["goal"] and not by_arm["withheld"][k]["goal"] for k in matched)
        reverse=sum(not actual[k]["goal"] and not by_arm["sham"][k]["goal"] and by_arm["withheld"][k]["goal"] for k in matched)
        lines.append(f"- {mode}: actual and sham reached the goal while the single-frame targeted intervention failed in {specific}/{len(matched)} restored comparisons. The reverse pattern occurred in {reverse}/{len(matched)}.")
    lines += ["","The passive_geometry arm retains the engineered gates, motion library, cross-aisle reward and learned maneuver scorer with the recovery score withheld. The matched_ig arm changes only its information score. The sample supports case-specific intervention effects. A change after withholding alone does not isolate gate information when sham editing also changes behavior. "
              "The no-neural arm removes learned maneuver scoring from decisions; the baseline retains fly-inspired sensor processing. The generic arm removes the named cross-aisle reward, absolute-position gate and normal-progress trigger. "
              "Its contrast estimates their combined contribution. Authored motion primitives, physical checks and remaining controller thresholds still apply. "
              "The random projection baseline uses existing embeddings, and the separately scrambled encoder retains the trained downstream readouts. Neither tests biological topology superiority.","",
              "## Measurement and controls","",
              "All branches start immediately before the first delivery whose RGB differs from a matched no-gate render on gate-segmentation pixels. The segmentation mask and neutral renderer are evaluator-only. "
              "A visible pixel is an opportunity for observation, not proof that the controller interpreted it. "
              "Whole sensor histories are checked until the first such exposure in either variant. The recorded capture and delivery times remain intact. "
              "A delayed-content arm reuses the previous image with current delivery metadata. Sham applies the masked color deltas at a disjoint horizontal offset; clipping and background semantics can change its perceptual strength. "
              "Sustained interventions modify subsequent visible captures as well. Rank lists exist on replan ticks; queue continuation is recorded without inventing a new ranking.","",
              "Snapshot replay restores the PyBullet client, camera scheduler, sensor memory, estimator, neural history, candidate caches, planner queue and RNG. The repeat arm is compared tick by tick, including observations, occupancy, action and physical pose. "
              "Diagnostic runs use an unbounded planning-time budget to separate intervention effects from scheduler jitter. This experiment supplies no new operational timing claim. "
              "Paired geometries cover a narrow mirrored gate family. A sensing-disabled comparison tests whether the expanded behavior reaches exposing viewpoints; incidental exposure and successful detouring are possible. "
              "These controls do not establish that a learned policy deliberately values information or that it transfers to hardware.","",
              "## Replay","", "From D:\\rover, run these commands in PowerShell.","","~~~powershell",
              r".\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2.py --pairs 3 --workers 6 --modes engineered generic learned protected sensing_disabled fixed conventional random_projection naive no_neural",
              r".\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2.py --pairs 3 --workers 4 --modes matched_ig random_encoder --out runs\p712-phase-e2\extra-controls",
              r".\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2.py --pairs 3 --workers 4 --modes passive_geometry --out runs\p712-phase-e2\passive-control",
              r".\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e1_report.py",
              r".\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2_report.py","~~~","",
              "The manifest fixes nuisance seeds and gate geometry. Raw gzip files contain delivered observation hashes, visual features, map changes, candidate scores and controller reasons. "
              "The NPZ recordings contain the delivered RGB arrays. [Camera replay](paired-camera-replay.gif) and [decision ledger](decision_ledger.json)."]
    (root/"PHASE_E2_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    render_recording(root)
    paths=[p for p in root.rglob("*") if p.is_file() and p.name!="SHA256.json"]
    paths += [Path("VIGIL_NEURO_FINAL")/(n+".py") for n in ("p712_phase_e2","p712_phase_e2_report","p712_phase_e1_eval","p712_phase_e1_arbitrator","p712_phase_e1_worlds","rover_sim")]
    paths += [Path("runs/p712-phase-d/weights_cond_D.npz"),Path("runs/p712-phase-e/weights_phase_e_rec.npz"),Path("runs/p712-phase-e/phase_e_train_val.npz")]
    (root/"SHA256.json").write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},indent=2))


if __name__=="__main__":
    report()
