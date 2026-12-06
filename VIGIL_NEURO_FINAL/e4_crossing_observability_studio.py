"""Generate Interactive Crossing Observability & Write-Provenance Studio HTML.

Records full closed-loop PyBullet episodes comparing frozen Baseline (Full_T4T5 /
Planner_Only) against isolated Experiment P0-1 (flat camera pitch=0.0 matching
PyBullet render extrinsics), capturing:
  - 96x128 onboard RGB frames + 128-column detection classes (hit / clipped / free)
  - 2D metric SensorLocalOccupancyMap (discrete states & quantized log-odds heatmap)
  - Write-level diagnostics per tick: occ.pitch_rad vs camera 0.0, imu_gyro_y, n_clip,
    max single-cell raw np.add.at hit pileup, replan reason, candidate J & neural scores
  - Explicitly separated Evaluator-Only Ground Truth toggle (true rover pose, static
    walls, moving actor AABB, past actor trail, corridor occupancy, body contacts)

Outputs: runs/research-studio/crossing-observability.html
Zero modifications to frozen controller/simulator source files or checkpoints.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pybullet as pb

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e4_bio_crossing_eval as ev
from e4_bio_crossing_features import (
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    assemble_state_by_mode,
    extract_shared_base_state,
)
from e4_bio_crossing_planner import BioCrossingPlanner
from e4_bio_crossing_train import PortableBioCrossingPredictor
from e4_bio_crossing_worlds import SEALED_SEEDS, build_crossing_env
from e4_crossing_capture_pose_replay import CKPT_PATH
from e4_crossing_clearance_replay import SOURCE, mask_box
from ground_range_estimator import CAM_OFFSET_X_M
from p710_audit_observability import detect_column_ground_points as _ORIG_DETECT
from p712_phase_e3_geometry import compute_goal_corridor_roi
from research_studio import _png_bytes
import sensor_occupancy_map as som
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX

CLR_RUN = ev.ROOT / "runs" / "clearance-replay-20261203-180753-817063"
P01_DEFAULT = sorted((ev.ROOT / "runs").glob("p01-camera-pitch-*"))[-1]


def _rle_encode_bytes(arr: np.ndarray) -> List[int]:
    """Run-length encode a flat uint8 array as [val0, cnt0, val1, cnt1, ...] for compact HTML JSON."""
    flat = np.asarray(arr, dtype=np.uint8).ravel()
    if flat.size == 0:
        return []
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    out: List[int] = []
    for s, e in zip(starts, ends):
        out.append(int(flat[s]))
        out.append(int(e - s))
    return out


def _detect_flat_cam(obs: dict, pose_xyy=(0.0, 0.0, 0.0), pitch_rad: float = 0.0):
    """Experimental P0-1 wrapper aligning ground projection pitch with flat PyBullet render."""
    del pitch_rad
    return _ORIG_DETECT(obs, pose_xyy=pose_xyy, pitch_rad=0.0)


def _record_episode(spec: dict, arm: str, use_p01: bool, episode_id: str, title: str, highlight: str) -> dict:
    """Execute one closed-loop episode and capture rich per-tick observability telemetry."""
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")

    predictor = None
    mode = None
    if arm == "Full_T4T5":
        w = np.load(CKPT_PATH, allow_pickle=False)
        predictor = PortableBioCrossingPredictor({k: w[k] for k in w.files}, mode="Full_T4T5")
        mode = "Full_T4T5"

    vis = ev.DualPathwayT4T5Vision()
    conv = ConvOpticalFlowEstimator()
    sb = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon = ev.ObservationIntegrityMonitor()
    occ = som.SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    hist = MotionHistoryBuffer()
    planner = BioCrossingPlanner(predictor=predictor, mode_name=arm, total_budget_ms=48.0)

    horizon = int(spec["horizon"])
    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    goal_tol = float(spec.get("goal_tol_m", 0.22))
    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
    conv_13 = np.zeros(13, dtype=np.float32)

    cameras_b64: List[str] = []
    cam_index_by_cap: Dict[float, int] = {}
    frames: List[dict] = []
    static_boxes: Optional[List[List[float]]] = None
    past_actor_trail: List[Optional[List[float]]] = []
    goal_reached = False
    total_contacts = 0

    detect_fn = _detect_flat_cam if use_p01 else _ORIG_DETECT
    with patch.object(som, "detect_column_ground_points", detect_fn), build_crossing_env(spec) as sim:
        dyn_ids = {o.body_id for o in sim._dynamic_objs}
        static_ids = set(sim.solids) - dyn_ids
        static_boxes = []
        for sb_id in static_ids:
            lo, hi = pb.getAABB(sb_id, physicsClientId=sim.client)
            static_boxes.append([round(float(lo[0]), 3), round(float(lo[1]), 3), round(float(hi[0]), 3), round(float(hi[1]), 3)])

        for t in range(horizon):
            obs = sim.observe()
            now_val = float(obs["time_s"])
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                conv_13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                last_cap = cap
            bs = sb.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)

            cap_before = occ.last_capture_s
            occ.update(obs, prev, bs, ir, compute_metrics=False)
            cam_applied = (occ.last_capture_s != cap_before)

            # Inspect detector columns & max single-cell raw np.add.at write multiplicity
            det_used = detect_fn(obs, pose_xyy=tuple(float(v) for v in occ.pose), pitch_rad=occ.pitch_rad)
            col_codes = np.zeros(128, dtype=np.uint8)  # 0=other, 1=free, 2=hit, 3=clipped
            col_codes[det_used["free_cols"]] = 1
            col_codes[det_used["hit_cols"]] = 2
            col_codes[det_used["clipped_cols"]] = 3
            n_clip = int(len(det_used["clipped_cols"]))
            n_hit = int(len(det_used["hit_cols"]))
            n_free = int(len(det_used["free_cols"]))

            max_pileup = 0
            if cam_applied and len(det_used["points_xy"]):
                cy, sy = math.cos(float(occ.pose[2])), math.sin(float(occ.pose[2]))
                cam_x = float(occ.pose[0]) + CAM_OFFSET_X_M * cy
                cam_y = float(occ.pose[1]) + CAM_OFFSET_X_M * sy
                pts = det_used["points_xy"]
                dx, dy = pts[:, 0] - cam_x, pts[:, 1] - cam_y
                dist = np.hypot(dx, dy)
                ok_d = dist > 0.06
                if np.any(ok_d):
                    ux, uy = dx[ok_d] / dist[ok_d], dy[ok_d] / dist[ok_d]
                    pts_ok = pts[ok_d]
                    cell_cnt: Dict[Tuple[int, int], int] = {}
                    for sd in (0.0, 0.025):
                        ix, iy, ok_h = occ._to_idx(pts_ok[:, 0] + sd * ux, pts_ok[:, 1] + sd * uy)
                        for cx_i, cy_i in zip(ix[ok_h], iy[ok_h]):
                            k = (int(cx_i), int(cy_i))
                            cell_cnt[k] = cell_cnt.get(k, 0) + 1
                    if cell_cnt:
                        max_pileup = max(cell_cnt.values())

            cam_key = round(float(cap), 6) if cap is not None else -1.0
            if cam_key not in cam_index_by_cap:
                cam_index_by_cap[cam_key] = len(cameras_b64)
                cameras_b64.append(base64.b64encode(_png_bytes(obs["rgb"])).decode("ascii"))
            cam_idx = cam_index_by_cap[cam_key]

            ipm = ev.estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if ir.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
            }
            roi = compute_goal_corridor_roi(occ, goal_xy, now=now_val)
            shared = extract_shared_base_state(obs, occ, roi, vo, ipm, ir)
            hist.update(cap, bool(ir.camera_healthy), np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None, conv_13 if last_cap is not None else None, float(ir.imu_gyro_z), float(occ.speed))
            sv = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)[mode] if mode is not None else None

            p_trace: dict = {}
            captured_cands: List[dict] = []

            def _prof(frame, event, arg):
                if event == "return" and frame.f_code is BioCrossingPlanner.step.__code__:
                    locs = frame.f_locals
                    sc_list = locs.get("scored") or []
                    lmap = locs.get("learned_map") or {}
                    for j_tot, nm, _ex, res, _voi, _scost, _isv in sc_list[:6]:
                        lp = lmap.get(nm) or {}
                        captured_cands.append({
                            "name": nm,
                            "a0": _ex[0] if _ex else "brake",
                            "j": round(float(j_tot), 3),
                            "x_term": round(float(res["terminal_x_m"]), 3),
                            "y_term": round(float(res["terminal_y_m"]), 3),
                            "clr": round(float(res["min_clearance_m"]), 3),
                            "p_risk": round(float(lp["p_risk"]), 3) if "p_risk" in lp else None,
                            "util": round(float(lp["pred_util"]), 3) if "pred_util" in lp else None,
                        })

            prev_prof = sys.getprofile()
            sys.setprofile(_prof)
            try:
                act, reason = planner.step(
                    obs, occ, bs, ir, vo, goal_xy, prev_action=prev, ipm_out=ipm, state_vec=sv, deadline_ms=float("inf"), trace_out=p_trace
                )
            finally:
                sys.setprofile(prev_prof)

            # Evaluator-only ground truth (strictly separated in UI toggle)
            eval_truth = ev.offline_eval_crossing_state(sim, spec)
            (rx, ry, _), ryaw = sim.pose()
            actor_box = None
            if sim._dynamic_objs:
                alo, ahi = pb.getAABB(sim._dynamic_objs[0].body_id, physicsClientId=sim.client)
                actor_box = [round(float(alo[0]), 3), round(float(lo_v := alo[1]), 3), round(float(ahi[0]), 3), round(float(ahi[1]), 3)]
                del lo_v
                past_actor_trail.append([round(0.5 * (float(alo[0]) + float(ahi[0])), 3), round(0.5 * (float(alo[1]) + float(ahi[1])), 3)])

            # Quantize log-odds [-4.0, 4.5] -> uint8 [0..200] (lo * 20 + 80) for heatmap visualization
            lo_q = np.clip(np.rint(occ.log_odds * 20.0 + 80.0), 0, 200).astype(np.uint8)
            st_u8 = occ.cell_states(now_val).astype(np.uint8)

            sim.step(act)
            ev_s = sim.evaluator()
            tick_contacts = int(ev_s["body_contact_events"])
            total_contacts += tick_contacts
            dist_g = math.hypot(goal_xy[0] - float(ev_s["x_m"]), goal_xy[1] - float(ev_s["y_m"]))

            frames.append({
                "t": t,
                "time_s": round(now_val, 2),
                "cam_idx": cam_idx,
                "col_codes": col_codes.tolist(),
                "n_clip": n_clip,
                "n_hit": n_hit,
                "n_free": n_free,
                "cam_applied": cam_applied,
                "max_pileup": max_pileup,
                "action": act,
                "plan_name": planner.base.plan_name,
                "reason": reason,
                "replanned": bool(p_trace.get("replanned", False)),
                "replan_why": p_trace.get("replan_why") or p_trace.get("protection_reason"),
                "sensor_pose": [round(float(v), 4) for v in occ.pose],
                "occ_pitch_rad": round(float(occ.pitch_rad), 4),
                "det_pitch_rad": 0.0 if use_p01 else round(float(occ.pitch_rad), 4),
                "imu_gyro_y": round(float(ir.imu_gyro_y), 4),
                "speed": round(float(occ.speed), 3),
                "learned_calls": int(planner.learned_head_calls),
                "cands": captured_cands,
                "occ_rle": _rle_encode_bytes(st_u8),
                "lo_rle": _rle_encode_bytes(lo_q),
                "eval_pose": [round(float(rx), 4), round(float(ry), 4), round(float(ryaw), 4)],
                "actor_box": actor_box,
                "corridor_occ": bool(eval_truth["corridor_occupied_eval"]),
                "contact": tick_contacts,
                "dist_goal": round(dist_g, 3),
            })
            prev = act
            if dist_g <= goal_tol and tick_contacts == 0:
                goal_reached = True
                break

    return {
        "id": episode_id,
        "title": title,
        "highlight": highlight,
        "arm": arm,
        "p01": use_p01,
        "goal_xy": [round(goal_xy[0], 3), round(goal_xy[1], 3)],
        "grid": {"nx": int(occ.nx), "ny": int(occ.ny), "x_min": -0.45, "x_max": 2.05, "y_min": -1.15, "y_max": 1.15, "res": 0.03},
        "static_boxes": static_boxes,
        "summary": {
            "goal": goal_reached,
            "contacts": total_contacts,
            "ticks": len(frames),
            "final_dist_m": frames[-1]["dist_goal"] if frames else None,
        },
        "cameras_b64": cameras_b64,
        "frames": frames,
    }


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VIGIL-ROVER X · Crossing Write-Provenance &amp; P0-1 Observability Studio</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0b131b;color:#e6f0f5;font:14px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:1360px;margin:auto;padding:18px}
a{color:#5eead4;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.55rem;margin:.25em 0 .15em}
h2{font-size:1.02rem;margin:0 0 8px;color:#dbeafe}
h3{font-size:.9rem;margin:10px 0 5px;color:#93c5fd}
.sub{color:#94a3b8;font-size:.86rem;margin-bottom:10px}
section{background:#121f2b;border:1px solid #263b4e;border-radius:10px;padding:14px;margin:12px 0}
.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;padding:6px 11px;background:#1e3244;color:#f1f5f9;border:1px solid #3c5970;border-radius:6px;cursor:pointer}
button.pri{background:#0284c7;border-color:#38bdf8}
button.active{background:#0f766e;border-color:#2dd4bf}
input[type=range]{width:100%;accent-color:#38bdf8;margin:8px 0}
.cols{display:grid;grid-template-columns:360px 1fr;gap:14px}
.camWrap{position:relative;width:320px;height:240px;border:1px solid #3c5464;border-radius:6px;overflow:hidden;background:#000}
.camWrap img{width:320px;height:240px;image-rendering:pixelated;display:block}
.camWrap canvas{position:absolute;left:0;bottom:0;width:320px;height:24px;pointer-events:none}
#mapCanvas{width:100%;background:#070d13;border:1px solid #30495d;border-radius:8px;display:block}
table{width:100%;border-collapse:collapse;font-size:.82rem}
th,td{padding:5px 7px;border-bottom:1px solid #223546;text-align:left}
th{color:#93c5fd;font-weight:600}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.81rem;color:#a5c2d4}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.75rem;font-weight:600}
.b-ok{background:#065f46;color:#a7f3d0}.b-bad{background:#7f1d1d;color:#fecaca}.b-warn{background:#78350f;color:#fde68a}.b-info{background:#1e3a8a;color:#bfdbfe}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin-top:8px}
.kv>div{background:#0d1721;border:1px solid #1f3243;border-radius:6px;padding:7px 9px}
.kv .k{font-size:.73rem;color:#7da0b5;text-transform:uppercase}.kv .v{font-size:.95rem;font-weight:600;color:#f8fafc}
@media(max-width:940px){.cols{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<div class="bar" style="justify-content:space-between">
  <a href="index.html">&larr; Research Studio Overview</a>
  <span class="mono">Honest Recorded PyBullet Rollouts &middot; Baseline vs Experiment P0-1 vs BIO-1</span>
</div>
<h1>VIGIL-ROVER X &middot; Occupancy Write-Provenance &amp; Experiment P0-1 Live Studio</h1>
<div class="sub">Inspect onboard RGB + column classifier, real 2D Bayesian grid (discrete state or log-odds heatmap), write pileups, phantom pitch offset, and separated ground-truth overlays.</div>

<section>
  <div class="bar">
    <label>Episode: <select id="epSel"></select></label>
    <button id="prevBtn">Step -1</button>
    <button id="playBtn" class="pri">Play</button>
    <button id="nextBtn">Step +1</button>
    <select id="speedSel">
      <option value="180">0.5x</option>
      <option value="90" selected>1x</option>
      <option value="40">2x</option>
    </select>
    <select id="jumpSel"><option value="">Jump to event&hellip;</option></select>
    <button id="modeBtn">View: Discrete States</button>
    <label style="margin-left:auto"><input type="checkbox" id="evalToggle" checked/> Show Evaluator-Only Ground Truth</label>
  </div>
  <input id="slider" type="range" min="0" value="0"/>
  <div id="epHighlight" class="mono" style="margin-bottom:6px;color:#fde68a"></div>
  <div id="statusBar" class="mono"></div>
</section>

<div class="cols">
  <section>
    <h2>Onboard Camera (96&times;128) &amp; Column Detector</h2>
    <div class="camWrap">
      <img id="camImg" alt="Rover RGB"/>
      <canvas id="colCanvas" width="128" height="12"></canvas>
    </div>
    <div class="mono" style="margin-top:5px">
      Bottom strip: <span style="color:#ef4444">&#9632; hit</span> &middot;
      <span style="color:#f59e0b">&#9632; clipped (n_clip)</span> &middot;
      <span style="color:#22c55e">&#9632; free</span> &middot;
      <span style="color:#64748b">&#9632; other</span>
    </div>
    <div class="kv" id="sensorKvs"></div>
    <h3>Evaluator-Only Reference (Separated)</h3>
    <div id="evalBox" class="mono" style="background:#0d1721;border:1px solid #263b4e;border-radius:6px;padding:8px"></div>
  </section>

  <section>
    <h2>2D Metric Occupancy Map &amp; Top Candidates</h2>
    <canvas id="mapCanvas" width="840" height="440"></canvas>
    <div class="mono" style="margin-top:6px">
      Map: <span style="color:#2d6a5a">&#9632; Free</span> &middot;
      <span style="color:#e16b48">&#9632; Occupied</span> &middot;
      <span style="color:#16222f">&#9632; Unknown</span> &middot;
      <span style="color:#38bdf8">&mdash; Odom Trail</span> &middot;
      <span style="color:#f472b6">&#9633; Moving Actor (Eval)</span> &middot;
      <span style="color:#fbbf24">&#9633; Static Walls (Eval)</span> &middot;
      <span style="color:#2dd4bf">&#9679; Goal</span>
    </div>
    <h3>Top Scored Candidates at Decision Tick</h3>
    <table><thead><tr><th>Candidate</th><th>a<sub>0</sub></th><th>J Total</th><th>Term (x, y)</th><th>Min Clear</th><th>p<sub>risk</sub> (BIO-1)</th><th>u<sub>util</sub> (BIO-1)</th></tr></thead>
    <tbody id="candTbl"></tbody></table>
  </section>
</div>

<section>
  <h2>Raw Unfiltered Experimental Metrics (Zero Tuning / Zero Omitted Failures)</h2>
  <table>
    <thead><tr><th>Experiment / Split</th><th>Arm / Variant</th><th>Goals (CF)</th><th>Contact Eps (Total Events)</th><th>Avg Delay After Clear (t)</th><th>Needless Stops (t)</th><th>Notes / Key Finding</th></tr></thead>
    <tbody id="benchTbl"></tbody>
  </table>
</section>
</main>
<script id="studio-data" type="application/json">__STUDIO_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('studio-data').textContent);
const el = id => document.getElementById(id);
let stepIdx = 0, timer = null, heatmap = false;

DATA.episodes.forEach((ep, i) => {
  el('epSel').add(new Option(ep.title, String(i)));
});

const benchBody = el('benchTbl');
(DATA.benchmarks || []).forEach(b => {
  const tr = benchBody.insertRow();
  tr.innerHTML = `<td><b>${b.exp}</b></td><td class="mono">${b.arm}</td><td>${b.goals}</td><td>${b.contacts}</td><td>${b.delay}</td><td>${b.stops}</td><td>${b.note}</td>`;
});

function curEp() { return DATA.episodes[Number(el('epSel').value || 0)]; }

function decodeRle(rle, totalLen) {
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (let i = 0; i < rle.length; i += 2) {
    const val = rle[i], cnt = rle[i + 1];
    out.fill(val, pos, pos + cnt);
    pos += cnt;
  }
  return out;
}

function populateJumps() {
  const ep = curEp();
  const js = el('jumpSel');
  js.replaceChildren(new Option('Jump to notable tick…', ''));
  ep.frames.forEach((f, idx) => {
    if (f.contact > 0) js.add(new Option(`t=${f.t}: BODY CONTACT (${f.contact})`, idx));
    else if (Math.abs(f.occ_pitch_rad) >= 0.05 && f.cam_applied) js.add(new Option(`t=${f.t}: High occ_pitch=${f.occ_pitch_rad} rad (cam)`, idx));
    else if (f.n_clip >= 35 && f.cam_applied) js.add(new Option(`t=${f.t}: n_clip=${f.n_clip} >= 35 (free rays OFF)`, idx));
    else if (f.max_pileup >= 5) js.add(new Option(`t=${f.t}: Raw hit pileup max=${f.max_pileup}x`, idx));
    else if (f.replanned) js.add(new Option(`t=${f.t}: Replan (${f.replan_why}) -> ${f.action}`, idx));
  });
}

function drawCols(f) {
  const c = el('colCanvas'), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, 128, 12);
  const colors = ['#64748b', '#22c55e', '#ef4444', '#f59e0b'];
  f.col_codes.forEach((code, u) => {
    ctx.fillStyle = colors[code] || '#64748b';
    ctx.fillRect(u, 0, 1, 12);
  });
}

function heatColor(loVal) {
  // loVal in [-4.0, +4.5]
  if (loVal >= 0.40) {
    const t = Math.min(1.0, (loVal - 0.40) / 4.1);
    const r = Math.round(180 + 75 * t), g = Math.round(95 - 50 * t), b = Math.round(55 - 35 * t);
    return `rgb(${r},${g},${b})`;
  } else if (loVal <= -0.62) {
    const t = Math.min(1.0, (-0.62 - loVal) / 3.38);
    return `rgb(${Math.round(45 - 20 * t)},${Math.round(105 + 45 * t)},${Math.round(92 + 30 * t)})`;
  }
  return '#172330';
}

function drawMap(ep, f) {
  const c = el('mapCanvas'), ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const g = ep.grid;
  const px = x => (x - g.x_min) / (g.x_max - g.x_min) * W;
  const py = y => H - (y - g.y_min) / (g.y_max - g.y_min) * H;
  const cw = g.res / (g.x_max - g.x_min) * W + 0.6;
  const ch = g.res / (g.y_max - g.y_min) * H + 0.6;

  const total = g.nx * g.ny;
  const vals = decodeRle(heatmap ? f.lo_rle : f.occ_rle, total);
  for (let i = 0; i < g.nx; i++) {
    const gx = g.x_min + i * g.res;
    const base = i * g.ny;
    for (let j = 0; j < g.ny; j++) {
      const v = vals[base + j];
      if (!heatmap) {
        ctx.fillStyle = v === 0 ? '#16222f' : (v === 1 ? '#286455' : '#e06743');
      } else {
        ctx.fillStyle = heatColor((v - 80) / 20.0);
      }
      ctx.fillRect(px(gx), py(g.y_min + (j + 1) * g.res), cw, ch);
    }
  }

  // Goal tolerance circle
  const [gx_m, gy_m] = ep.goal_xy;
  ctx.strokeStyle = '#2dd4bf'; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.ellipse(px(gx_m), py(gy_m), 0.22 / (g.x_max - g.x_min) * W, 0.22 / (g.y_max - g.y_min) * H, 0, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#2dd4bf'; ctx.beginPath(); ctx.arc(px(gx_m), py(gy_m), 4, 0, Math.PI * 2); ctx.fill();

  // Odom trail
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2; ctx.beginPath();
  for (let k = 0; k <= stepIdx; k++) {
    const [ox, oy] = ep.frames[k].sensor_pose;
    if (k === 0) ctx.moveTo(px(ox), py(oy)); else ctx.lineTo(px(ox), py(oy));
  }
  ctx.stroke();

  // Sensor rover pose
  const [sx, sy, syaw] = f.sensor_pose;
  ctx.save(); ctx.translate(px(sx), py(sy)); ctx.rotate(-syaw);
  ctx.fillStyle = '#38bdf8'; ctx.fillRect(-10, -8, 20, 16);
  ctx.fillStyle = '#fef08a'; ctx.fillRect(6, -3, 6, 6);
  ctx.restore();

  // Evaluator-Only Ground Truth overlay
  if (el('evalToggle').checked) {
    ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.6;
    (ep.static_boxes || []).forEach(([x0, y0, x1, y1]) => {
      const sx0 = px(x0), sx1 = px(x1), sy0 = py(y1), sy1 = py(y0);
      ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      ctx.fillStyle = 'rgba(251,191,36,0.16)'; ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    });
    // Past actor swept trail
    ctx.strokeStyle = 'rgba(244,114,182,0.55)'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.beginPath();
    let started = false;
    for (let k = 0; k <= stepIdx; k++) {
      const ab = ep.frames[k].actor_box;
      if (ab) {
        const ax = 0.5 * (ab[0] + ab[2]), ay = 0.5 * (ab[1] + ab[3]);
        if (!started) { ctx.moveTo(px(ax), py(ay)); started = true; } else ctx.lineTo(px(ax), py(ay));
      }
    }
    ctx.stroke(); ctx.setLineDash([]);
    if (f.actor_box) {
      const [ax0, ay0, ax1, ay1] = f.actor_box;
      const sx0 = px(ax0), sx1 = px(ax1), sy0 = py(ay1), sy1 = py(ay0);
      ctx.strokeStyle = '#f472b6'; ctx.lineWidth = 2.2; ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      ctx.fillStyle = 'rgba(244,114,182,0.28)'; ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    }
    // True rover pose
    const [ex, ey, eyaw] = f.eval_pose;
    ctx.fillStyle = f.contact > 0 ? '#ef4444' : '#facc15';
    ctx.beginPath(); ctx.arc(px(ex), py(ey), 5, 0, Math.PI * 2); ctx.fill();
  }
}

function render() {
  const ep = curEp(), f = ep.frames[stepIdx];
  el('slider').max = Math.max(0, ep.frames.length - 1);
  el('slider').value = stepIdx;
  el('epHighlight').textContent = `${ep.highlight} | Outcome: Goal=${ep.summary.goal}, Total Contacts=${ep.summary.contacts}, Final Dist=${ep.summary.final_dist_m}m`;
  const pill = ep.summary.goal && ep.summary.contacts === 0 ? '<span class="badge b-ok">CF GOAL</span>' : (ep.summary.contacts > 0 ? '<span class="badge b-bad">CONTACT</span>' : '<span class="badge b-warn">FAIL / STALL</span>');
  el('statusBar').innerHTML = `${pill} t=${f.t} (${f.time_s.toFixed(2)}s) | Act: <b>${f.action.toUpperCase()}</b> | Plan: ${f.plan_name} | ${f.reason}`;
  el('camImg').src = 'data:image/png;base64,' + ep.cameras_b64[f.cam_idx];
  drawCols(f);

  const pitchFlag = Math.abs(f.det_pitch_rad) >= 0.05 ? ' style="color:#f87171"' : '';
  const clipFlag = f.n_clip >= 35 ? ' style="color:#fbbf24"' : '';
  el('sensorKvs').innerHTML =
    `<div><div class="k">Occ Pitch / Det Pitch</div><div class="v"${pitchFlag}>${f.occ_pitch_rad} / ${f.det_pitch_rad}</div></div>` +
    `<div><div class="k">Clipped / Hit / Free</div><div class="v"${clipFlag}>${f.n_clip} / ${f.n_hit} / ${f.n_free}</div></div>` +
    `<div><div class="k">Max 1-Cap Cell Pileup</div><div class="v">${f.max_pileup}x ${f.cam_applied ? '(cam)' : '(hold)'}</div></div>` +
    `<div><div class="k">IMU gyro_y / Speed</div><div class="v">${f.imu_gyro_y} / ${f.speed} m/s</div></div>`;

  if (el('evalToggle').checked) {
    el('evalBox').innerHTML = `Eval Pose: (${f.eval_pose[0].toFixed(3)}, ${f.eval_pose[1].toFixed(3)}, ${(f.eval_pose[2]*57.3).toFixed(1)}&deg;) | Dist Goal: ${f.dist_goal}m<br/>Corridor Occupied (Eval): <b>${f.corridor_occ}</b> | Body Contact Tick: <b style="color:${f.contact>0?'#f87171':'#a7f3d0'}">${f.contact}</b>`;
  } else {
    el('evalBox').textContent = 'Hidden — toggle Show Evaluator-Only Ground Truth above.';
  }

  const cb = el('candTbl'); cb.replaceChildren();
  (f.cands || []).forEach(c => {
    const tr = cb.insertRow();
    tr.innerHTML = `<td class="mono">${c.name}</td><td>${c.a0}</td><td><b>${c.j}</b></td><td>(${c.x_term}, ${c.y_term})</td><td>${c.clr}m</td><td>${c.p_risk ?? '—'}</td><td>${c.util ?? '—'}</td>`;
  });
  drawMap(ep, f);
}

function stopPlay() { if (timer) { clearInterval(timer); timer = null; el('playBtn').textContent = 'Play'; } }
el('playBtn').onclick = () => {
  if (timer) { stopPlay(); return; }
  const ep = curEp();
  if (stepIdx >= ep.frames.length - 1) stepIdx = 0;
  el('playBtn').textContent = 'Pause';
  timer = setInterval(() => {
    const cur = curEp();
    if (stepIdx < cur.frames.length - 1) { stepIdx++; render(); } else { stopPlay(); }
  }, Number(el('speedSel').value));
};
el('speedSel').onchange = () => { if (timer) { stopPlay(); el('playBtn').click(); } };
el('prevBtn').onclick = () => { stopPlay(); stepIdx = Math.max(0, stepIdx - 1); render(); };
el('nextBtn').onclick = () => { stopPlay(); stepIdx = Math.min(curEp().frames.length - 1, stepIdx + 1); render(); };
el('slider').oninput = e => { stopPlay(); stepIdx = Number(e.target.value); render(); };
el('epSel').onchange = () => { stopPlay(); stepIdx = 0; populateJumps(); render(); };
el('jumpSel').onchange = e => { if (e.target.value !== '') { stopPlay(); stepIdx = Number(e.target.value); render(); } };
el('modeBtn').onclick = () => {
  heatmap = !heatmap;
  el('modeBtn').textContent = heatmap ? 'View: Log-Odds Heatmap' : 'View: Discrete States';
  el('modeBtn').classList.toggle('active', heatmap);
  render();
};
el('evalToggle').onchange = render;

populateJumps();
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p01-run", type=Path, default=P01_DEFAULT)
    args = parser.parse_args()

    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    all_specs = {s["name"]: s for s in manifest["val"] + manifest["controls"] + manifest["test"]}

    # Representative episodes covering verified wins, phantom pitch veto, n_clip cutout, BIO-1 failure & static regression
    specs_to_record = [
        (
            "va_funnel_cross__depart_clear__high_vis_red__mL",
            "Full_T4T5",
            False,
            "depart_clear_base",
            "1. Funnel depart_clear (Baseline Full_T4T5): phantom pitch wall [31,48]",
            "At t=20 occ_pitch_rad=+0.1145 shifts red static wall 11.6cm into open corridor [31,48], triggering veto_t=24.",
        ),
        (
            "va_funnel_cross__depart_clear__high_vis_red__mL",
            "Full_T4T5",
            True,
            "depart_clear_p01",
            "2. Funnel depart_clear (Exp P0-1 Flat Cam Pitch): [31,48] cleared!",
            "Setting det pitch_rad=0.0 eliminates [31,48] corridor wall (occ_hits 69->0 at t=24); moving actor still hits later cleanly exposed!",
        ),
        (
            "va_funnel_cross__approach_mid__gray__mL",
            "Full_T4T5",
            False,
            "mL_base",
            "3. Funnel approach_mid mL (Baseline): [36,50] corridor wall + [40,28] outside_fov",
            "Phantom pitch puts wall into [36,50], clipped_refresh boosts it at t=50,52; veto fires at t=39.",
        ),
        (
            "va_funnel_cross__approach_mid__gray__mR",
            "Full_T4T5",
            False,
            "mR_base",
            "4. Funnel approach_mid mR (Baseline): [41,49] pileup + n_clip>=35 clearing cutout",
            "11 writes (+19.8 unclamped) saturate [41,49], clears t=51..60, then n_clip>=35 freezes free rays t=62..72 right through veto_t=68.",
        ),
        (
            "va_alcove_ped__approach_conflict__slate_blue__mL",
            "Planner_Only",
            False,
            "alc_base",
            "5. Alcove ped conflict (Planner_Only Baseline): 3 contacts / fail",
            "Baseline P0 failed with 3 moving contacts on alcove pedestrian.",
        ),
        (
            "va_alcove_ped__approach_conflict__slate_blue__mL",
            "Planner_Only",
            True,
            "alc_p01",
            "6. Alcove ped conflict (Planner_Only Exp P0-1): 0 contacts / GOAL!",
            "With camera-true pitch_rad=0.0, Planner_Only eliminates the contacts and completes collision-free goal.",
        ),
        (
            "te_blind_bay_cross__approach_mid__gray__mL",
            "Full_T4T5",
            False,
            "bio_test_fail",
            "7. BIO-1 Held-Out Test blind_bay_cross (Full_T4T5_rep0): ghost stall & contact",
            "Held-out BIO-1 Full_T4T5_rep0 selects negative-J turns/brakes on persistent occupancy before contact at t=143.",
        ),
        (
            "ctrl_ego_rot_1__mL",
            "Full_T4T5",
            True,
            "ctrl_p01_reg",
            "8. Static Control ctrl_ego_rot_1__mL (Full_T4T5 P0-1): honest static contact",
            "Exposed honest P0-1 regression on trained Full_T4T5 checkpoint (weights trained on old biased map): 1 static contact.",
        ),
    ]

    recorded = [
        _record_episode(all_specs[nm], arm, p01, eid, title, hi)
        for nm, arm, p01, eid, title, hi in specs_to_record
    ]

    p01_sum = json.loads((args.p01_run / "results.json").read_text(encoding="utf-8"))["summary"]
    bio_sum = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))["by_arm"]

    v = p01_sum["funnel_veto_replay_16"]
    sc = p01_sum["static_chicane_holdout16_80t"]
    bv = p01_sum["bio_val32_and_controls12"]

    benchmarks = [
        {
            "exp": "BIO-1 Held-Out Test (N=48/144)",
            "arm": "Planner_Only vs Full_T4T5",
            "goals": f"2/48 (4.2%) vs {bio_sum['Full_T4T5']['held_out_test_all']['cf_goals']}/144 (0.7%)",
            "contacts": f"29 ep (42 ev) vs {bio_sum['Full_T4T5']['held_out_test_all']['contact_episodes']} ep ({bio_sum['Full_T4T5']['held_out_test_all']['total_contacts']} ev)",
            "delay": f"{bio_sum['Planner_Only']['held_out_test_all']['mean_delay_after_clearance_ticks']} vs {bio_sum['Full_T4T5']['held_out_test_all']['mean_delay_after_clearance_ticks']}",
            "stops": f"{bio_sum['Planner_Only']['held_out_test_all']['mean_needless_stops']} vs {bio_sum['Full_T4T5']['held_out_test_all']['mean_needless_stops']}",
            "note": "Null result: Dir_Ablated AP 0.6616 >= Full_T4T5 0.6567; 50ms misses 29..68.",
        },
        {
            "exp": "P0 Funnel Vetoes (16 cases)",
            "arm": "Baseline -> Exp P0-1",
            "goals": f"cleared={v['vetoes_cleared']}/16",
            "contacts": f"newly_unsafe={v['newly_unsafe_approvals']}",
            "delay": "—",
            "stops": f"hit_delta={v['mean_occupied_hit_delta']}",
            "note": "Cleared [31,48] & [36,50] corridor-wall vetoes; 12/16 remain (pileup + n_clip>=35).",
        },
        {
            "exp": "Static Chicanes (hold16, 80t)",
            "arm": "Baseline -> Exp P0-1",
            "goals": f"{sc['Baseline']['cf_goals']}/16 -> {sc['P0_1']['cf_goals']}/16",
            "contacts": f"{sc['Baseline']['contacts']} -> {sc['P0_1']['contacts']}",
            "delay": f"B2: {sc['Baseline']['b2_clear']}/16 -> {sc['P0_1']['b2_clear']}/16",
            "stops": f"stalls: {sc['Baseline']['stalls']} -> {sc['P0_1']['stalls']}",
            "note": "Real static walls fully preserved (wall[36,52]=(2->2)).",
        },
        {
            "exp": "Val36 (32 cross + 4 static)",
            "arm": "Planner_Only Base -> P0-1",
            "goals": f"{bv['Planner_Only']['val32_Baseline']['cf_goals']}/36 -> {bv['Planner_Only']['val32_P0_1']['cf_goals']}/36",
            "contacts": f"{bv['Planner_Only']['val32_Baseline']['contact_episodes']} ({bv['Planner_Only']['val32_Baseline']['total_contacts']}) -> {bv['Planner_Only']['val32_P0_1']['contact_episodes']} ({bv['Planner_Only']['val32_P0_1']['total_contacts']})",
            "delay": f"{bv['Planner_Only']['val32_Baseline']['mean_delay_after_clear_t']} -> {bv['Planner_Only']['val32_P0_1']['mean_delay_after_clear_t']}",
            "stops": f"{bv['Planner_Only']['val32_Baseline']['mean_needless_stops']} -> {bv['Planner_Only']['val32_P0_1']['mean_needless_stops']}",
            "note": "+3 alcove crossing goals, -10 total contacts; controls12 steady at 9/12, 0 contacts.",
        },
        {
            "exp": "Val36 + Controls12 (Frozen Weights)",
            "arm": "Full_T4T5_rep0 Base -> P0-1",
            "goals": f"val {bv['Full_T4T5_rep0']['val32_Baseline']['cf_goals']}/36 -> {bv['Full_T4T5_rep0']['val32_P0_1']['cf_goals']}/36 | ctrl 7/12 -> 7/12",
            "contacts": f"val {bv['Full_T4T5_rep0']['val32_Baseline']['contact_episodes']} ({bv['Full_T4T5_rep0']['val32_Baseline']['total_contacts']}) -> {bv['Full_T4T5_rep0']['val32_P0_1']['contact_episodes']} ({bv['Full_T4T5_rep0']['val32_P0_1']['total_contacts']}) | ctrl 0->1",
            "delay": f"{bv['Full_T4T5_rep0']['val32_Baseline']['mean_delay_after_clear_t']} -> {bv['Full_T4T5_rep0']['val32_P0_1']['mean_delay_after_clear_t']}",
            "stops": f"{bv['Full_T4T5_rep0']['val32_Baseline']['mean_needless_stops']} -> {bv['Full_T4T5_rep0']['val32_P0_1']['mean_needless_stops']}",
            "note": "Honest result: checkpoint trained on old biased map gains ctrl_ego_rot_1 static contact without retraining.",
        },
    ]

    payload = {"episodes": recorded, "benchmarks": benchmarks}
    out_html = ev.ROOT / "runs" / "research-studio" / "crossing-observability.html"
    out_html.write_text(_HTML_TEMPLATE.replace("__STUDIO_DATA__", json.dumps(payload)), encoding="utf-8")
    print(f"Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
