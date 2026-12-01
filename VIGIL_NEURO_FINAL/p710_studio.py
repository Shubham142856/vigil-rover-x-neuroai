"""Task 9: Generate Interactive Autonomous Chicane & Sensor-Lattice Research Studio HTML.

Builds `runs/research-studio/chicane-autonomous.html` visualizing onboard RGB frames,
metric 2D sensor occupancy (free / occupied / unknown), candidate lattice trajectories,
maneuver persistence/replanning decisions, controller latency, and an explicitly
separated evaluator-only ground-truth toggle. Also updates `index.html` and `manifest.json`.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from p700_threat_loop_trial import _layout_factory, chicane_layout
from p710_audit_observability import GRAY_DARK
from p710_generalization_eval import UNSEEN_CHICANES, _unseen_world_factory
from p710_matched_eval import run_matched_episode
from research_studio import _png_bytes


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VIGIL-ROVER X · Autonomous Sensor-Lattice Studio</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0e171f;color:#e6eeee;font:15px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:20px}
a{color:#7ee0d2;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.75rem;margin:.3em 0 .2em}h2{font-size:1.05rem;margin:0 0 8px}h3{font-size:.92rem;margin:10px 0 4px;color:#b8d4dc}
section{background:#15222d;border:1px solid #2d4252;border-radius:10px;padding:15px;margin:12px 0}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;padding:6px 11px;background:#213545;color:#fff;border:1px solid #486878;border-radius:6px;cursor:pointer}
button.pri{background:#0e7490;border-color:#22d3ee}
input[type=range]{width:100%;accent-color:#5eead4;margin:8px 0}
.cols{display:grid;grid-template-columns:340px 1fr;gap:14px}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
img.cam{width:288px;height:216px;image-rendering:pixelated;border:1px solid #3c5464;border-radius:6px;background:#000;display:block}
canvas{width:100%;background:#091017;border:1px solid #32495a;border-radius:8px;display:block}
table{width:100%;border-collapse:collapse;font-size:.86rem}
th,td{padding:5px 7px;border-bottom:1px solid #293e4e;text-align:left}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.83rem;color:#9cc2cf}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.78rem;font-weight:600}
.ok{background:#065f46;color:#a7f3d0}.warn{background:#78350f;color:#fde68a}
@media(max-width:860px){.cols,.cols2{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<a href="index.html">&larr; Back to Research Studio Overview</a>
<h1>Autonomous Sensor-Only Chicane Navigation Studio</h1>
<p class="mono">Metric 2D Bayesian occupancy + persistent motion lattice + real-time deadline tracking &middot; zero simulator oracle inputs to controller.</p>

<section>
  <div class="bar">
    <label>Episode: <select id="epSel"></select></label>
    <button id="prev">Prev</button>
    <button id="play" class="pri">Play</button>
    <button id="next">Next</button>
    <select id="jumpSel"><option value="">Jump to event&hellip;</option></select>
    <label style="margin-left:auto"><input type="checkbox" id="evalToggle"/> Show Evaluator-Only Ground Truth</label>
  </div>
  <input id="slider" type="range" min="0" value="0"/>
  <div id="statusBar" class="mono"></div>
</section>

<div class="cols">
  <section>
    <h2>Onboard Camera (96&times;128 @ 10 Hz)</h2>
    <img id="camImg" class="cam" alt="Rover onboard RGB frame"/>
    <h3>Sensor &amp; Odometry State</h3>
    <div id="sensorBox" class="mono"></div>
    <h3>Evaluator-Only Reference (Separated)</h3>
    <div id="evalBox" class="mono">Hidden &mdash; toggle checkbox above to overlay ground-truth pose &amp; obstacles.</div>
  </section>

  <section>
    <h2>2D Metric Sensor Occupancy Map &amp; Lattice Candidates</h2>
    <canvas id="mapCanvas" width="760" height="360"></canvas>
    <div class="mono" style="margin-top:6px">
      Map (sensor-only): <span style="color:#3b9e82">&#9632; Observed Free</span> &middot;
      <span style="color:#eb8c71">&#9632; Occupied</span> &middot;
      <span style="color:#2c3b49">&#9632; Unknown</span> &middot;
      <span style="color:#51e2c6">&mdash; Selected Trajectory</span> &middot;
      <span style="color:#fbbf24">&#9633; Evaluator Barriers (when toggled)</span>
    </div>
    <h3>Top Lattice Candidates (Last Replan)</h3>
    <table><thead><tr><th>Trajectory</th><th>Action<sub>0</sub></th><th>Safe</th><th>J Score</th><th>&Delta;x (m)</th><th>End y (m)</th><th>Min Clear (m)</th><th>New Info</th></tr></thead>
    <tbody id="candTbl"></tbody></table>
  </section>
</div>

<section>
  <h2>Matched Benchmark Comparison (P7.0 Baseline vs Sensor-Lattice vs Bio Variants)</h2>
  <table><thead><tr><th>Controller Mode</th><th>Horizon</th><th>Orig 18 Goals (Col)</th><th>Forklift 4</th><th>Chicane 4</th><th>Holdout 16 Goals (Col / Stall)</th><th>B1 / B2 Clear</th><th>Holdout p95 (ms)</th></tr></thead>
  <tbody id="benchTbl"></tbody></table>
</section>
</main>
<script id="studio-data" type="application/json">__STUDIO_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('studio-data').textContent);
const el = id => document.getElementById(id);
let stepIdx = 0, timer = null;

Object.entries(DATA.episodes).forEach(([k, ep]) => {
  el('epSel').add(new Option(ep.title, k));
});

const benchBody = el('benchTbl');
(DATA.benchmarks || []).forEach(b => {
  const tr = benchBody.insertRow();
  tr.innerHTML = `<td><b>${b.mode}</b></td><td>${b.horizon}</td><td>${b.orig18}</td><td>${b.fork4}</td><td>${b.chic4}</td><td>${b.hold16}</td><td>${b.b1b2}</td><td>${b.p95_ms}</td>`;
});

function curEp() { return DATA.episodes[el('epSel').value]; }

function populateJumps() {
  const ep = curEp();
  const js = el('jumpSel');
  js.replaceChildren(new Option('Jump to event…', ''));
  ep.frames.forEach((f, idx) => {
    if (f.plan_trace && f.plan_trace.replanned) {
      js.add(new Option(`Step ${idx} · Replan (${f.plan_trace.replan_reason}) -> ${f.action}`, idx));
    }
  });
}

function drawMap() {
  const ep = curEp(), f = ep.frames[stepIdx];
  const c = el('mapCanvas'), ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  // Map bounds: x in [-0.45, 1.95], y in [-0.95, 0.95] matching SensorLocalOccupancyMap
  const XMIN = -0.45, XMAX = 1.95, YMIN = -0.95, YMAX = 0.95, RES = 0.03;
  const px = x => (x - XMIN) / (XMAX - XMIN) * W;
  const py = y => H - (y - YMIN) / (YMAX - YMIN) * H;
  const cw = RES / (XMAX - XMIN) * W + 0.6;
  const ch = RES / (YMAX - YMIN) * H + 0.6;

  // Grid cells
  const st = f.occ_states;
  if (st) {
    for (let i = 0; i < st.length; i++) {
      const gx = XMIN + i * RES;
      const col = st[i];
      for (let j = 0; j < col.length; j++) {
        const v = col[j];
        if (v === 0) {
          ctx.fillStyle = '#182430';
        } else if (v === 1) {
          ctx.fillStyle = '#2d6a5a';
        } else {
          ctx.fillStyle = '#d97757';
        }
        ctx.fillRect(px(gx), py(YMIN + (j + 1) * RES), cw, ch);
      }
    }
  }

  // Goal line x = 0.60
  ctx.strokeStyle = 'rgba(126, 224, 210, 0.4)';
  ctx.setLineDash([5, 5]);
  ctx.beginPath(); ctx.moveTo(px(0.60), 0); ctx.lineTo(px(0.60), H); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(126,224,210,0.8)';
  ctx.font = '12px monospace';
  ctx.fillText('goal x=0.60m', px(0.60) + 4, 16);

  // Odometry trail
  ctx.strokeStyle = '#93c5fd'; ctx.lineWidth = 2; ctx.beginPath();
  for (let k = 0; k <= stepIdx; k++) {
    const [ox, oy] = ep.frames[k].sensor_pose;
    if (k === 0) ctx.moveTo(px(ox), py(oy)); else ctx.lineTo(px(ox), py(oy));
  }
  ctx.stroke();

  // Simulated candidate rollout arc approximation from last replan pose & terminal (x, y)
  let rpFrame = null;
  for (let k = stepIdx; k >= 0; k--) {
    if (ep.frames[k].plan_trace && ep.frames[k].plan_trace.top_candidates) { rpFrame = ep.frames[k]; break; }
  }
  if (rpFrame && rpFrame.plan_trace.top_candidates) {
    const [rx, ry] = rpFrame.sensor_pose;
    rpFrame.plan_trace.top_candidates.slice(0, 5).forEach((cand, ci) => {
      ctx.strokeStyle = ci === 0 ? '#51e2c6' : 'rgba(203,213,225,0.35)';
      ctx.lineWidth = ci === 0 ? 3 : 1.2;
      ctx.beginPath();
      ctx.moveTo(px(rx), py(ry));
      ctx.quadraticCurveTo(px(rx + cand.x_gain * 0.45), py(cand.y_end), px(rx + cand.x_gain), py(cand.y_end));
      ctx.stroke();
    });
  }

  // Sensor rover pose
  const [sx, sy, syaw] = f.sensor_pose;
  ctx.save(); ctx.translate(px(sx), py(sy)); ctx.rotate(-syaw);
  ctx.fillStyle = '#38bdf8'; ctx.fillRect(-10, -8, 20, 16);
  ctx.fillStyle = '#fef08a'; ctx.fillRect(6, -3, 6, 6);
  ctx.restore();

  // Evaluator Ground Truth overlay (ONLY if explicitly toggled ON)
  if (el('evalToggle').checked) {
    ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 2;
    (ep.barriers || []).forEach(b => {
      const [bx, by, bw] = b;
      const x0 = px(bx - 0.025), x1 = px(bx + 0.025);
      const y0 = py(by + bw), y1 = py(by - bw);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = 'rgba(251, 191, 36, 0.22)';
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    });
    ctx.strokeStyle = '#fef08a'; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.beginPath();
    for (let k = 0; k <= stepIdx; k++) {
      const [gx, gy] = ep.frames[k].eval_pose;
      if (k === 0) ctx.moveTo(px(gx), py(gy)); else ctx.lineTo(px(gx), py(gy));
    }
    ctx.stroke(); ctx.setLineDash([]);
    const [ex, ey] = f.eval_pose;
    ctx.fillStyle = f.body_contact ? '#ef4444' : '#facc15';
    ctx.beginPath(); ctx.arc(px(ex), py(ey), 5, 0, Math.PI * 2); ctx.fill();
  }
}

function render() {
  const ep = curEp(), f = ep.frames[stepIdx];
  el('slider').max = ep.frames.length - 1;
  el('slider').value = stepIdx;
  el('statusBar').textContent = `Step ${f.step} / ${ep.frames.length - 1} (${f.time_s.toFixed(2)}s) | Action: ${f.action.toUpperCase()} | Compute: ${f.ctrl_ms} ms | Reason: ${f.reason}`;
  el('camImg').src = 'data:image/png;base64,' + ep.cameras_b64[f.cam_idx];
  el('sensorBox').innerHTML =
    `Odom Pose: x=${f.sensor_pose[0].toFixed(3)}m, y=${f.sensor_pose[1].toFixed(3)}m, yaw=${(f.sensor_pose[2]*180/Math.PI).toFixed(1)}&deg;<br/>` +
    `Heading Unc: ${(f.heading_unc*180/Math.PI).toFixed(1)}&deg; | Goal Achieved: ${ep.summary.goal} | Body Contacts: ${ep.summary.body_collisions}`;
  if (el('evalToggle').checked) {
    el('evalBox').innerHTML =
      `<span class="pill ok">EVALUATOR</span> True Pose: x=${f.eval_pose[0].toFixed(3)}m, y=${f.eval_pose[1].toFixed(3)}m, yaw=${(f.eval_pose[2]*180/Math.PI).toFixed(1)}&deg;<br/>` +
      `Contact This Tick: ${f.body_contact} | Final Rear x: ${ep.summary.rear_x}m | Cleared B1=${ep.summary.cleared_b1}, B2=${ep.summary.cleared_b2}`;
  } else {
    el('evalBox').textContent = 'Hidden — toggle checkbox above to inspect ground-truth pose & barrier geometry.';
  }

  let rpFrame = null;
  for (let k = stepIdx; k >= 0; k--) {
    if (ep.frames[k].plan_trace && ep.frames[k].plan_trace.top_candidates) { rpFrame = ep.frames[k]; break; }
  }
  const cb = el('candTbl'); cb.replaceChildren();
  if (rpFrame) {
    rpFrame.plan_trace.top_candidates.forEach(c => {
      const tr = cb.insertRow();
      tr.innerHTML = `<td class="mono">${c.name}</td><td>${c.a0}</td><td>${c.safe}</td><td>${c.j ?? 'VETO'}</td><td>${c.x_gain}</td><td>${c.y_end}</td><td>${c.min_clear}</td><td>${c.info_cells}</td>`;
    });
  }
  drawMap();
}

function stop() { clearInterval(timer); timer = null; el('play').textContent = 'Play'; }
el('prev').onclick = () => { stop(); stepIdx = Math.max(0, stepIdx - 1); render(); };
el('next').onclick = () => { stop(); stepIdx = Math.min(curEp().frames.length - 1, stepIdx + 1); render(); };
el('slider').oninput = e => { stop(); stepIdx = Number(e.target.value); render(); };
el('epSel').onchange = () => { stop(); stepIdx = 0; populateJumps(); render(); };
el('jumpSel').onchange = e => { if (e.target.value !== '') { stop(); stepIdx = Number(e.target.value); render(); } };
el('evalToggle').onchange = render;
el('play').onclick = () => {
  if (timer) return stop();
  if (stepIdx >= curEp().frames.length - 1) stepIdx = 0;
  el('play').textContent = 'Pause';
  timer = setInterval(() => {
    if (stepIdx < curEp().frames.length - 1) { stepIdx++; render(); } else stop();
  }, 85);
};
populateJumps(); render();
</script>
</body>
</html>
"""


def _compact_episode(rec: dict, title: str, barriers: List[list]) -> dict:
    cameras_b64: List[str] = []
    compact_frames: List[dict] = []
    for idx, f in enumerate(rec["frames"]):
        cameras_b64.append(base64.b64encode(_png_bytes(f["rgb"])).decode("ascii"))
        compact_frames.append({
            "step": f["step"],
            "time_s": round(float(f["time_s"]), 3),
            "cam_idx": idx,
            "action": f["action"],
            "reason": f["reason"],
            "ctrl_ms": f["ctrl_ms"],
            "heading_unc": f["heading_unc"],
            "sensor_pose": f["sensor_pose"],
            "eval_pose": f["eval_pose"],
            "body_contact": f["body_contact"],
            "occ_states": f["occ_states"],
            "plan_trace": f["plan_trace"],
        })
    return {
        "title": title,
        "barriers": barriers,
        "cameras_b64": cameras_b64,
        "frames": compact_frames,
        "summary": {
            "goal": rec["collision_free_goal_completion"],
            "x_m": round(rec["x_m"], 4),
            "rear_x": rec["rear_x"],
            "body_collisions": rec["body_collisions"],
            "cleared_b1": rec.get("cleared_b1"),
            "cleared_b2": rec.get("cleared_b2"),
        },
    }


def build_autonomous_studio(
    out_dir: Path = Path("runs/research-studio"),
    weights_path: Path = Path("runs/p700-threat-loop/gpu/p700_weights.npz"),
    eval_specs: Sequence[tuple] = (
        ("80t (4.0s)", "P7.0 frozen", Path("runs/p710-nav/matched_eval_final_80t.json"), ("p700_baseline", "lattice_sensor_only")),
        ("80t (4.0s)", "P7.0 frozen bio", Path("runs/p710-nav/matched_eval_all_80t.json"), ("lattice_bio_raw_veto", "lattice_bio_terminal", "lattice_bounded_obs")),
        ("80t (4.0s)", "P7.1 Kaggle-GPU", Path("runs/p710-nav/matched_eval_gpu_retrained_80t.json"), ("lattice_bio_raw_veto", "lattice_bio_terminal", "lattice_bounded_obs")),
        ("120t (6.0s)", "P7.0 frozen", Path("runs/p710-nav/matched_eval_all_120t.json"), ("p700_baseline",)),
        ("120t (6.0s)", "P7.1 sensor / GPU", Path("runs/p710-nav/matched_eval_final_120t.json"), ("lattice_sensor_only", "lattice_bio_raw_veto", "lattice_bio_terminal")),
    ),
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes: Dict[str, dict] = {}

    l3 = chicane_layout(3)
    r3 = run_matched_episode("chicane_slalom", "lattice_sensor_only", 77003, weights_path, "untouched", "studio", max_steps=80, layout=l3, record_frames=True)
    episodes["chicane_layout3"] = _compact_episode(r3, "Held-out Chicane #3 (Sensor Lattice · 80t)", [l3["b1"], l3["b2"]])

    l0 = chicane_layout(0)
    r0 = run_matched_episode("chicane_slalom", "lattice_sensor_only", 77000, weights_path, "untouched", "studio", max_steps=80, layout=l0, record_frames=True)
    episodes["chicane_layout0"] = _compact_episode(r0, "Held-out Chicane #0 (Sensor Lattice · 80t)", [l0["b1"], l0["b2"]])

    gray_spec = UNSEEN_CHICANES[0]
    r_gray = run_matched_episode(
        "chicane_slalom",
        "lattice_sensor_only",
        78100,
        weights_path,
        "untouched",
        "studio",
        max_steps=80,
        layout={"index": "gray_chicane_left", "b1": gray_spec["barriers"][0], "b2": gray_spec["barriers"][1]},
        world_factory=_unseen_world_factory(gray_spec),
        record_frames=True,
    )
    episodes["chicane_gray_unseen"] = _compact_episode(r_gray, "Unseen Dark-Gray Chicane (Achromatic · 80t)", gray_spec["barriers"])

    r_fork = run_matched_episode("warehouse_forklift_cross", "lattice_sensor_only", 75000, weights_path, "real_world", "studio", max_steps=80, record_frames=True)
    episodes["forklift_75000"] = _compact_episode(r_fork, "RealWorld Warehouse Forklift Cross #75000", [])

    benchmarks = []
    for hz_label, tag_label, ef, wanted_modes in eval_specs:
        if ef.exists():
            d = json.loads(ef.read_text(encoding="utf-8"))
            for m in wanted_modes:
                mv = d.get("modes", {}).get(m)
                if not mv:
                    continue
                o18, ff4, fc4, h16 = mv["original_18"], mv["fresh_forklift_4"], mv["fresh_chicane_4"], mv["holdout_16"]
                benchmarks.append({
                    "mode": f"{m} [{tag_label}]",
                    "horizon": hz_label,
                    "orig18": f"{o18['collision_free_goals']}/18 (c={o18['body_collisions']})",
                    "fork4": f"{ff4['collision_free_goals']}/4",
                    "chic4": f"{fc4['collision_free_goals']}/4",
                    "hold16": f"{h16['collision_free_goals']}/16 (c={h16['body_collisions']}/s={h16['permanent_stalls']})",
                    "b1b2": f"{h16['cleared_b1']} / {h16['cleared_b2']}",
                    "p95_ms": h16["ctrl_p95_ms_max"],
                })

    payload = {"episodes": episodes, "benchmarks": benchmarks}
    html = _TEMPLATE.replace("__STUDIO_DATA__", json.dumps(payload, allow_nan=False).replace("<", "\\u003c"))
    out_html = out_dir / "chicane-autonomous.html"
    out_html.write_text(html, encoding="utf-8")

    idx_path = out_dir / "index.html"
    if idx_path.exists():
        idx_txt = idx_path.read_text(encoding="utf-8")
        link_tag = '<a style="color:#51e2c6" href="chicane-autonomous.html">Inspect Autonomous Sensor-Lattice Studio (P7.1)</a>'
        if "chicane-autonomous.html" not in idx_txt:
            idx_txt = idx_txt.replace("</h1>", f"</h1><p>{link_tag}</p>", 1)
            idx_path.write_text(idx_txt, encoding="utf-8")

    man_path = out_dir / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["chicane_autonomous_case"] = {
            "file": "chicane-autonomous.html",
            "episodes": {k: v["summary"] for k, v in episodes.items()},
        }
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return out_html


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/research-studio"))
    p.add_argument("--weights", type=Path, default=Path("runs/p700-threat-loop/gpu/p700_weights.npz"))
    a = p.parse_args()
    out_html = build_autonomous_studio(a.out, a.weights)
    print("Generated", out_html)


if __name__ == "__main__":
    main()
