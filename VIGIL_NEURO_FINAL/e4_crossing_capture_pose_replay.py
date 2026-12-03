"""Capture-Time Pose Replay Experiment for the 16 Recorded Funnel Vetoes.

Reproduces the 16 baseline funnel vetoes (77 blocking cell occurrences, 52 actor-
attributed hits) from runs/clearance-replay-20261203-180753-817063/veto_pixels.json,
replays each delivered frame using the rover's estimated pose at camera capture
time, measures placement shift and error against capture-time actor AABBs (deduped
once per distinct capture and source pixel), checks whether any forward veto clears,
and conditionally evaluates the full 32 validation + static control suite only if
a verified false veto clears.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pybullet as pb

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e4_bio_crossing_eval as ev
from e4_bio_crossing_worlds import SEALED_SEEDS, build_crossing_env
from e4_crossing_clearance_replay import SCORED, SOURCE, mask_box, physical_rollout
from e4_crossing_veto_cells import diagnose, trace_pixels
from e4_g41_evidence import archive_source
from ground_range_estimator import CAM_OFFSET_X_M
from p710_audit_observability import detect_column_ground_points
from real_world_env import RealWorldEnv
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX

BASELINE_RUN = ev.ROOT / "runs" / "clearance-replay-20261203-180753-817063"
CKPT_PATH = SOURCE / "checkpoints" / "weights_Full_T4T5_rep0.npz"


def _aabb_distance_2d(px: float, py: float, aabb: Tuple[Tuple[float, ...], Tuple[float, ...]]) -> float:
    """Shortest 2D Euclidean distance from point (px, py) to simulator AABB (0 if inside)."""
    lo, hi = aabb
    dx = max(float(lo[0]) - px, 0.0, px - float(hi[0]))
    dy = max(float(lo[1]) - py, 0.0, py - float(hi[1]))
    return float(math.hypot(dx, dy))


def _odom_to_world_at_pose(
    ox_pt: float,
    oy_pt: float,
    est_pose: Tuple[float, float, float],
    true_pose: Tuple[float, float, float],
) -> Tuple[float, float]:
    """Map an odometric grid/ray coordinate into simulator world XY at the matched instant."""
    ex, ey, eyaw = est_pose
    rx, ry, ryaw = true_pose
    c = math.cos(ryaw - eyaw)
    s = math.sin(ryaw - eyaw)
    dx = ox_pt - ex
    dy = oy_pt - ey
    return float(rx + c * dx - s * dy), float(ry + s * dx + c * dy)


class CapturePoseOccupancyMap(SensorLocalOccupancyMap):
    """Exact SensorLocalOccupancyMap variant projecting camera detections at capture-time pose."""

    def __init__(self, *args, use_capture_pose: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_capture_pose = bool(use_capture_pose)
        self.est_pose_by_time: Dict[float, Tuple[float, float, float, float]] = {}
        self.hit_events_by_cap: Dict[float, dict] = {}
        self._last_pose_log_tick_time: Optional[float] = None

    def update(self, obs: dict, prev_action: str, belief_snap: dict, integrity, compute_metrics: bool = True) -> dict:
        now = float(obs["time_s"])
        now_key = round(now, 6)
        dt = 0.05 if self.last_time_s is None else max(0.0, now - self.last_time_s)
        self.last_time_s = now

        # Exact copy of baseline odometry, decay, and tactile injection (sensor_occupancy_map.py:187-249)
        spd_cmd = {"forward": 0.35, "slow": 0.12}.get(prev_action, 0.0)
        yaw_cmd = {"left": 1.0, "right": -1.0}.get(prev_action, 0.0)
        if self.was_touching:
            spd_cmd = yaw_cmd = 0.0
        w_left = bool(obs.get("whisker_left"))
        w_right = bool(obs.get("whisker_right"))
        self.was_touching = bool(w_left or w_right)

        old_speed = self.speed
        measured = obs.get("encoder_speed_m_s")
        if measured is not None and np.isfinite(measured):
            self.speed = float(measured)
        else:
            self.speed = float(old_speed + np.clip(spd_cmd - old_speed, -0.8 * dt, 0.8 * dt))

        old_yaw = float(self.pose[2])
        snap_yaw = belief_snap.get("yaw_est_rad")
        if snap_yaw is not None and np.isfinite(snap_yaw):
            new_yaw = float(_wrap(float(snap_yaw)))
        else:
            gz = getattr(integrity, "imu_gyro_z", None)
            dyaw = float(gz) * dt if (getattr(integrity, "imu_available", False) and gz is not None) else yaw_cmd * dt
            new_yaw = float(_wrap(old_yaw + dyaw))
        mid_yaw = old_yaw + 0.5 * _wrap(new_yaw - old_yaw)
        step_dist = 0.5 * (old_speed + self.speed) * dt
        self.pose[0] += step_dist * math.cos(mid_yaw)
        self.pose[1] += step_dist * math.sin(mid_yaw)
        self.pose[2] = new_yaw
        self.heading_unc_rad = float(belief_snap.get("heading_uncertainty_rad", 0.03))

        if getattr(integrity, "imu_available", False):
            gy = float(getattr(integrity, "imu_gyro_y", 0.0))
            self.pitch_rad = float(np.clip(0.90 * self.pitch_rad + gy * dt, -0.18, 0.18))
        else:
            self.pitch_rad *= math.exp(-dt / 0.5)

        self.est_pose_by_time[now_key] = (
            float(self.pose[0]),
            float(self.pose[1]),
            float(self.pose[2]),
            float(self.pitch_rad),
        )

        if dt > 0.0:
            self.log_odds *= float(math.exp(-dt / self.decay_tau_s))

        cy, sy = math.cos(new_yaw), math.sin(new_yaw)
        for is_hit, lat_off in ((w_left, +0.07), (w_right, -0.07)):
            if is_hit:
                for rx_off in (0.125, 0.165):
                    wx = self.pose[0] + rx_off * cy - lat_off * sy
                    wy = self.pose[1] + rx_off * sy + lat_off * cy
                    ix, iy, ok = self._to_idx(np.array([wx]), np.array([wy]))
                    if ok[0]:
                        self.log_odds[ix[0], iy[0]] = min(5.0, self.log_odds[ix[0], iy[0]] + 3.0)
                        self.last_obs_s[ix[0], iy[0]] = now

        cap_val = obs.get("capture_s")
        cam_ok = bool(
            getattr(integrity, "camera_healthy", False)
            and cap_val is not None
            and abs(float(cap_val) - now) <= 0.055
            and cap_val != self.last_capture_s
            and abs(float(getattr(integrity, "imu_gyro_y", 0.0))) <= 0.25
        )
        self.camera_healthy = bool(getattr(integrity, "camera_healthy", False))
        if not cam_ok:
            return self.representation_metrics(now) if compute_metrics else {}

        self.last_capture_s = float(cap_val)
        cap_key = round(self.last_capture_s, 6)
        proc_pose = (float(self.pose[0]), float(self.pose[1]), float(new_yaw), float(self.pitch_rad))
        cap_pose = self.est_pose_by_time.get(cap_key, proc_pose)
        proj_x, proj_y, proj_yaw, proj_pitch = cap_pose if self.use_capture_pose else proc_pose

        py_c, py_s = math.cos(proj_yaw), math.sin(proj_yaw)
        det = detect_column_ground_points(obs, pose_xyy=(proj_x, proj_y, proj_yaw), pitch_rad=proj_pitch)

        cam_x = proj_x + CAM_OFFSET_X_M * py_c
        cam_y = proj_y + CAM_OFFSET_X_M * py_s

        free_cols = det["free_cols"]
        hit_cols = det["hit_cols"]
        clipped_cols = det.get("clipped_cols")
        n_clip = 0 if clipped_cols is None else len(clipped_cols)
        if len(free_cols) and n_clip < 35:
            blocked_cols = np.zeros(128, dtype=bool)
            for c_arr in (hit_cols, clipped_cols):
                if c_arr is not None and len(c_arr):
                    for col_idx in c_arr:
                        blocked_cols[max(0, int(col_idx) - 3) : min(128, int(col_idx) + 4)] = True
            fc_safe = [u for u in free_cols[::3] if not blocked_cols[int(u)]]
            if fc_safe:
                fc = np.asarray(fc_safe, dtype=np.float64)
                angs = proj_yaw - np.arctan((fc - DEFAULT_CX) / DEFAULT_FX)
                self._mark_rays_free_batch(cam_x, cam_y, cam_x + 1.05 * np.cos(angs), cam_y + 1.05 * np.sin(angs), now, log_delta=-0.50)

        pts = det["points_xy"]
        depths = det["hit_depth_m"]
        if len(pts):
            dx = pts[:, 0] - cam_x
            dy = pts[:, 1] - cam_y
            dist = np.hypot(dx, dy)
            ok_d = dist > 0.06
            if np.any(ok_d):
                ux = dx[ok_d] / dist[ok_d]
                uy = dy[ok_d] / dist[ok_d]
                free_end = np.maximum(0.0, dist[ok_d] - 0.10)
                has_free = free_end > 0.03
                if np.any(has_free):
                    self._mark_rays_free_batch(
                        cam_x,
                        cam_y,
                        cam_x + free_end[has_free] * ux[has_free],
                        cam_y + free_end[has_free] * uy[has_free],
                        now,
                        log_delta=-0.45,
                    )
                pts_ok = pts[ok_d]
                d_ok = depths[ok_d]
                w_hit = np.where(d_ok <= 0.90, 1.8, 1.1).astype(np.float32)
                for step_d in (0.0, 0.025):
                    hx = pts_ok[:, 0] + step_d * ux
                    hy = pts_ok[:, 1] + step_d * uy
                    ix, iy, ok_h = self._to_idx(hx, hy)
                    if np.any(ok_h):
                        ix_h, iy_h, wh = ix[ok_h], iy[ok_h], w_hit[ok_h]
                        np.add.at(self.log_odds, (ix_h, iy_h), wh)
                        np.clip(self.log_odds, -4.0, 4.5, out=self.log_odds)
                        self.last_obs_s[ix_h, iy_h] = now

        if clipped_cols is not None and len(clipped_cols):
            cc = np.asarray(clipped_cols, dtype=np.float64)[::2]
            if len(cc):
                angs_c = proj_yaw - np.arctan((cc - DEFAULT_CX) / DEFAULT_FX)
                r_steps = np.array([0.12, 0.18, 0.24, 0.30], dtype=np.float64)
                cx_r = cam_x + np.cos(angs_c)[:, None] * r_steps[None, :]
                cy_r = cam_y + np.sin(angs_c)[:, None] * r_steps[None, :]
                ix_c, iy_c, ok_c = self._to_idx(cx_r.ravel(), cy_r.ravel())
                if np.any(ok_c):
                    ix_c, iy_c = ix_c[ok_c], iy_c[ok_c]
                    already_occ = self.log_odds[ix_c, iy_c] >= 0.40
                    if np.any(already_occ):
                        uo_x, uo_y = ix_c[already_occ], iy_c[already_occ]
                        self.log_odds[uo_x, uo_y] = np.minimum(4.5, self.log_odds[uo_x, uo_y] + 0.35)
                        self.last_obs_s[uo_x, uo_y] = now

        if not self.was_touching:
            fx = self.pose[0] + self._fp_x * cy - self._fp_y * sy
            fy = self.pose[1] + self._fp_x * sy + self._fp_y * cy
            ix, iy, ok = self._to_idx(fx, fy)
            if np.any(ok):
                ix, iy = ix[ok], iy[ok]
                non_obs = self.log_odds[ix, iy] < 0.25
                self.log_odds[ix[non_obs], iy[non_obs]] = np.maximum(
                    -4.0, self.log_odds[ix[non_obs], iy[non_obs]] - 0.45
                )
                self.last_obs_s[ix[non_obs], iy[non_obs]] = now

        return self.representation_metrics(now) if compute_metrics else {}


def _verify_archived_baseline(veto_pixels: List[dict], reports_by_name: Dict[str, dict]) -> dict:
    """Reproduce baseline diagnose + trace_pixels and verify exact 16 vetoes, 77 cells, 52 actor hits."""
    jobs = [(reports_by_name[r["name"]], {tuple(c["index"]) for c in r["cells"]}) for r in veto_pixels]
    with ProcessPoolExecutor(max_workers=4) as pool:
        reproduced = list(pool.map(trace_pixels, jobs))

    assert len(reproduced) == 16, f"Expected 16 vetoes, got {len(reproduced)}"
    total_cells = 0
    actor_cells = 0
    for arch, rep in zip(veto_pixels, reproduced, strict=True):
        assert arch["name"] == rep["name"]
        assert int(arch["tick"]) == int(rep["tick"])
        assert len(arch["cells"]) == len(rep["cells"])
        for ca, cr in zip(arch["cells"], rep["cells"], strict=True):
            total_cells += 1
            assert ca["index"] == cr["index"]
            assert ca["samples"] == cr["samples"]
            la = ca.get("last_direct_hit") or {}
            lr = cr.get("last_direct_hit") or {}
            assert la.get("t") == lr.get("t")
            assert la.get("kind") == lr.get("kind")
            assert la.get("pixel") == lr.get("pixel")
            if lr.get("kind") == "actor":
                actor_cells += 1
    assert total_cells == 77, f"Expected 77 blocking cell occurrences, got {total_cells}"
    assert actor_cells == 52, f"Expected 52 actor-attributed hits, got {actor_cells}"
    return {"veto_count": len(reproduced), "total_blocking_cells": total_cells, "actor_attributed_hits": actor_cells}


def _evaluate_one_case_capture_pose(args: Tuple[dict, dict]) -> dict:
    """Replay one of the 16 funnel veto episodes under capture-pose projection up to baseline target tick."""
    report, veto_rec = args
    spec = report["spec"]
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed must never enter capture-pose experiment")
    baseline = report["baseline"]
    target_tick = int(baseline["target"])

    # Verify CapturePoseOccupancyMap(use_capture_pose=False) matches SensorLocalOccupancyMap bit-for-bit first
    occ_ref = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    occ_ctl = CapturePoseOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03, use_capture_pose=False)
    occ_cap = CapturePoseOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03, use_capture_pose=True)

    # First run exact reference replay recording capture-time ground truth rover pose & actor AABB + exact obs sequence
    sb_ref = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon_ref = ev.ObservationIntegrityMonitor()
    sb_ctl = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon_ctl = ev.ObservationIntegrityMonitor()
    sb_cap = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon_cap = ev.ObservationIntegrityMonitor()

    est_pose_by_cap: Dict[float, Tuple[float, float, float, float]] = {}
    est_pose_at_proc: Dict[int, Tuple[float, float, float, float]] = {}
    true_pose_by_tick: Dict[float, Tuple[float, float, float]] = {}
    actor_aabb_by_tick: Dict[float, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {}
    cap_time_by_proc_tick: Dict[int, float] = {}
    obs_by_proc_tick: Dict[int, dict] = {}
    cam_applied_ticks: set = set()

    render_orig = RealWorldEnv.render

    def stamped_render(sim):
        (rx, ry, _), ryaw = sim.pose()
        t_key = round(sim._tick / sim.CTRL_HZ, 6)
        true_pose_by_tick[t_key] = (float(rx), float(ry), float(ryaw))
        if sim._dynamic_objs:
            actor_aabb_by_tick[t_key] = pb.getAABB(sim._dynamic_objs[0].body_id, physicsClientId=sim.client)
        return render_orig(sim)

    prev = "brake"
    with patch.object(RealWorldEnv, "render", stamped_render), build_crossing_env(spec) as sim:
        for t in range(target_tick + 1):
            obs = sim.observe()
            obs_by_proc_tick[t] = {"time_s": obs["time_s"], "capture_s": obs.get("capture_s"), "rgb": obs["rgb"]}
            ir_ref = mon_ref.step(obs, imu_enabled=True)
            bs_ref = sb_ref.update(obs, delta_yaw_rad=ir_ref.delta_yaw_rad, heading_unc_delta_rad=ir_ref.heading_uncertainty_delta_rad, action_cmd=prev)
            last_cap_before = occ_ref.last_capture_s
            occ_ref.update(obs, prev, bs_ref, ir_ref, compute_metrics=False)
            now_key = round(float(obs["time_s"]), 6)
            est_pose_by_cap[now_key] = (float(occ_ref.pose[0]), float(occ_ref.pose[1]), float(occ_ref.pose[2]), float(occ_ref.pitch_rad))
            est_pose_at_proc[t] = (float(occ_ref.pose[0]), float(occ_ref.pose[1]), float(occ_ref.pose[2]), float(occ_ref.pitch_rad))
            if occ_ref.last_capture_s != last_cap_before:
                cap_time_by_proc_tick[t] = round(float(obs["capture_s"]), 6)
                cam_applied_ticks.add(t)

            ir_ctl = mon_ctl.step(obs, imu_enabled=True)
            bs_ctl = sb_ctl.update(obs, delta_yaw_rad=ir_ctl.delta_yaw_rad, heading_unc_delta_rad=ir_ctl.heading_uncertainty_delta_rad, action_cmd=prev)
            occ_ctl.update(obs, prev, bs_ctl, ir_ctl, compute_metrics=False)

            ir_cap = mon_cap.step(obs, imu_enabled=True)
            bs_cap = sb_cap.update(obs, delta_yaw_rad=ir_cap.delta_yaw_rad, heading_unc_delta_rad=ir_cap.heading_uncertainty_delta_rad, action_cmd=prev)
            occ_cap.update(obs, prev, bs_cap, ir_cap, compute_metrics=False)

            if t < target_tick:
                prev = baseline["decisions"][t]["action"]
                sim.step(prev)

        assert np.allclose(occ_ref.log_odds, occ_ctl.log_odds, atol=1e-7), "Control replay mismatch vs SensorLocalOccupancyMap"
        assert np.allclose(occ_ref.pose, occ_ctl.pose, atol=1e-9)

        now_target = float(obs_by_proc_tick[target_tick]["time_s"])
        res_ref = occ_ref.evaluate_batch([("fwd_8", SCORED)], now=now_target)[0][2]
        res_cap = occ_cap.evaluate_batch([("fwd_8", SCORED)], now=now_target)[0][2]
        cleared_fwd8_eval = (not res_ref["safe"]) and bool(res_cap["safe"])

        # Recompute per-cell and per-(capture, pixel) placement metrics for all actor-attributed hits
        hit_records = []
        for cell in veto_rec["cells"]:
            ldh = cell.get("last_direct_hit")
            if not ldh or ldh.get("kind") != "actor":
                continue
            proc_t = int(ldh["t"])
            cap_key = cap_time_by_proc_tick[proc_t]
            proc_pose = est_pose_at_proc[proc_t]
            cap_pose = est_pose_by_cap.get(cap_key, proc_pose)
            obs_at_t = obs_by_proc_tick[proc_t]
            u_px, v_row = int(ldh["pixel"][0]), int(ldh["pixel"][1])

            # Single-column ground projection under processing pose vs capture-time pose
            det_proc = detect_column_ground_points(obs_at_t, pose_xyy=proc_pose[:3], pitch_rad=proc_pose[3])
            det_cap = detect_column_ground_points(obs_at_t, pose_xyy=cap_pose[:3], pitch_rad=cap_pose[3])

            idx_p = int(np.searchsorted(det_proc["hit_cols"], u_px))
            assert idx_p < len(det_proc["hit_cols"]) and int(det_proc["hit_cols"][idx_p]) == u_px
            pt_proc = det_proc["points_xy"][idx_p]

            if len(det_cap["hit_cols"]) and u_px in det_cap["hit_cols"]:
                idx_c = int(np.searchsorted(det_cap["hit_cols"], u_px))
                pt_cap = det_cap["points_xy"][idx_c]
            else:
                # Re-project same local optical forward/lateral offset around capture-time pose if depth mask shifted at edge
                ex_p, ey_p, eyaw_p = proc_pose[:3]
                dx_loc = float(pt_proc[0]) - ex_p
                dy_loc = float(pt_proc[1]) - ey_p
                fwd_m = math.cos(eyaw_p) * dx_loc + math.sin(eyaw_p) * dy_loc
                lat_m = -math.sin(eyaw_p) * dx_loc + math.cos(eyaw_p) * dy_loc
                pt_cap = np.array([
                    cap_pose[0] + math.cos(cap_pose[2]) * fwd_m - math.sin(cap_pose[2]) * lat_m,
                    cap_pose[1] + math.sin(cap_pose[2]) * fwd_m + math.cos(cap_pose[2]) * lat_m,
                ])

            ix_p, iy_p, ok_p = occ_ref._to_idx(np.array([pt_proc[0]]), np.array([pt_proc[1]]))
            ix_c, iy_c, ok_c = occ_cap._to_idx(np.array([pt_cap[0]]), np.array([pt_cap[1]]))
            cell_orig_from_pt = [int(ix_p[0]), int(iy_p[0])] if ok_p[0] else None
            cell_cap_from_pt = [int(ix_c[0]), int(iy_c[0])] if ok_c[0] else None

            # Simulator truth only for capture-time actor surface distance evaluation
            true_cap = true_pose_by_tick[cap_key]
            aabb_cap = actor_aabb_by_tick[cap_key]
            wx_orig, wy_orig = _odom_to_world_at_pose(float(pt_proc[0]), float(pt_proc[1]), proc_pose[:3], true_cap)
            wx_cap, wy_cap = _odom_to_world_at_pose(float(pt_cap[0]), float(pt_cap[1]), cap_pose[:3], true_cap)
            dist_orig_pt = _aabb_distance_2d(wx_orig, wy_orig, aabb_cap)
            dist_cap_pt = _aabb_distance_2d(wx_cap, wy_cap, aabb_cap)

            # Cell center distances against actor surface at capture time
            cx_o, cy_o = float(occ_ref.xs[cell["index"][0]]), float(occ_ref.ys[cell["index"][1]])
            wx_co, wy_co = _odom_to_world_at_pose(cx_o, cy_o, cap_pose[:3], true_cap)
            dist_co = _aabb_distance_2d(wx_co, wy_co, aabb_cap)
            if cell_cap_from_pt is not None:
                cx_n, cy_n = float(occ_cap.xs[cell_cap_from_pt[0]]), float(occ_cap.ys[cell_cap_from_pt[1]])
                wx_cn, wy_cn = _odom_to_world_at_pose(cx_n, cy_n, cap_pose[:3], true_cap)
                dist_cn = _aabb_distance_2d(wx_cn, wy_cn, aabb_cap)
            else:
                dist_cn = dist_co

            trans_m = math.hypot(proc_pose[0] - cap_pose[0], proc_pose[1] - cap_pose[1])
            rot_rad = abs(_wrap(proc_pose[2] - cap_pose[2]))
            moved_diff_cell = (cell_orig_from_pt != cell_cap_from_pt)
            moved_closer_pt = (dist_cap_pt < dist_orig_pt - 1e-9)

            hit_records.append({
                "name": spec["name"],
                "veto_tick": target_tick,
                "proc_tick": proc_t,
                "proc_time_s": round(float(obs_at_t["time_s"]), 6),
                "capture_time_s": cap_key,
                "delivery_delay_s": round(float(obs_at_t["time_s"]) - cap_key, 6),
                "pixel": [u_px, v_row],
                "original_cell_index": list(cell["index"]),
                "point_orig_cell": cell_orig_from_pt,
                "point_capture_cell": cell_cap_from_pt,
                "rover_translation_m": round(trans_m, 6),
                "rover_rotation_rad": round(rot_rad, 6),
                "moved_to_different_cell": bool(moved_diff_cell),
                "orig_point_dist_to_actor_surface_m": round(dist_orig_pt, 6),
                "capture_point_dist_to_actor_surface_m": round(dist_cap_pt, 6),
                "orig_cell_dist_to_actor_surface_m": round(dist_co, 6),
                "capture_cell_dist_to_actor_surface_m": round(dist_cn, 6),
                "moved_closer_to_actor_surface": bool(moved_closer_pt),
            })

    # Also test full closed-loop CapturePose replay vs Baseline up to target_tick (planner & weights unchanged!)
    def _cap_map_factory(*args, **kwargs):
        return CapturePoseOccupancyMap(*args, use_capture_pose=True, **kwargs)

    with patch.object(ev, "SensorLocalOccupancyMap", _cap_map_factory):
        cap_ep = ev.run_bio_crossing_episode(
            spec,
            "Full_T4T5",
            "Full_T4T5",
            CKPT_PATH,
            deadline_ms=float("inf"),
        )
    # Check whether closed-loop replay also diverges cleanly at or before target_tick
    base_acts = [d["action"] for d in baseline["decisions"]]
    first_act_div = next(
        (i for i, (a, b) in enumerate(zip(base_acts, cap_ep["actions"])) if a != b),
        None if len(base_acts) == len(cap_ep["actions"]) else min(len(base_acts), len(cap_ep["actions"])),
    )

    return {
        "name": spec["name"],
        "target_tick": target_tick,
        "ref_fwd8_safe": bool(res_ref["safe"]),
        "cap_fwd8_safe": bool(res_cap["safe"]),
        "veto_cleared": bool(cleared_fwd8_eval),
        "ref_occupied_hits": int(res_ref["occupied_hits"]),
        "cap_occupied_hits": int(res_cap["occupied_hits"]),
        "max_abs_log_odds_diff": round(float(np.max(np.abs(occ_ref.log_odds - occ_cap.log_odds))), 6),
        "cap_episode_goal": bool(cap_ep["goal_reached"]),
        "cap_episode_contacts": int(cap_ep["contacts"]),
        "first_action_divergence_tick": first_act_div,
        "actor_hit_records": hit_records,
    }


def _deduplicate_hits(all_hits: List[dict]) -> List[dict]:
    """Deduplicate placement error strictly once per distinct (case_name, capture_time_s, pixel)."""
    seen = set()
    unique = []
    for h in all_hits:
        key = (h["name"], h["capture_time_s"], tuple(h["pixel"]))
        if key not in seen:
            seen.add(key)
            unique.append(h)
    return unique


def _eval_worker_conditional(job):
    sp, arm_lbl, ckpt_str, use_cap = job
    if use_cap:
        with patch.object(ev, "SensorLocalOccupancyMap", CapturePoseOccupancyMap):
            return ev.run_bio_crossing_episode(sp, arm_lbl, "Full_T4T5", Path(ckpt_str), replicate_idx=0)
    return ev.run_bio_crossing_episode(sp, arm_lbl, "Full_T4T5", Path(ckpt_str), replicate_idx=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out = ev.ROOT / "runs" / ("capture-pose-replay-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=True)
    archive_source(out)
    cmd_str = " ".join(shlex.quote(a) for a in sys.argv)
    (out / "command.txt").write_text(f"Set-Location D:\\rover\n.\\rover-python.ps1 {cmd_str}\n", encoding="utf-8")

    veto_pixels = json.loads((BASELINE_RUN / "veto_pixels.json").read_text(encoding="utf-8"))
    reports = {
        json.loads(p.read_text(encoding="utf-8"))["spec"]["name"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(BASELINE_RUN.glob("va*.json"))
    }
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    for split_rows in manifest.values():
        for sp in split_rows:
            if int(sp["seed"]) in SEALED_SEEDS:
                raise RuntimeError("Sealed seed leakage detected")

    # Step 1: Reproduce baseline (16 vetoes, 77 cells, 52 actor hits)
    baseline_check = _verify_archived_baseline(veto_pixels, reports)

    # Step 2 & 3: Replay each case with estimated capture-time pose
    jobs = [(reports[r["name"]], r) for r in veto_pixels]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        case_outcomes = list(pool.map(_evaluate_one_case_capture_pose, jobs))

    all_hit_records = [h for c in case_outcomes for h in c.pop("actor_hit_records")]
    unique_hits = _deduplicate_hits(all_hit_records)

    cleared_cases = [c["name"] for c in case_outcomes if c["veto_cleared"]]
    moved_cells_all = sum(1 for h in all_hit_records if h["moved_to_different_cell"])
    moved_closer_all = sum(1 for h in all_hit_records if h["moved_closer_to_actor_surface"])
    moved_cells_unique = sum(1 for h in unique_hits if h["moved_to_different_cell"])
    moved_closer_unique = sum(1 for h in unique_hits if h["moved_closer_to_actor_surface"])
    max_trans_m = max((h["rover_translation_m"] for h in all_hit_records), default=0.0)
    max_rot_rad = max((h["rover_rotation_rad"] for h in all_hit_records), default=0.0)
    max_delay_s = max((h["delivery_delay_s"] for h in all_hit_records), default=0.0)
    max_log_odds_diff = max((c["max_abs_log_odds_diff"] for c in case_outcomes), default=0.0)

    (out / "per_hit_records.json").write_text(
        json.dumps({"all_52_actor_cells": all_hit_records, "distinct_capture_pixel_hits": unique_hits}, indent=2),
        encoding="utf-8",
    )
    (out / "per_case_outcomes.json").write_text(json.dumps(case_outcomes, indent=2), encoding="utf-8")

    summary_lines = [
        f"run_dir={out.relative_to(ev.ROOT).as_posix()}",
        f"baseline_verified: vetoes={baseline_check['veto_count']}/16 blocking_cells={baseline_check['total_blocking_cells']}/77 actor_hits={baseline_check['actor_attributed_hits']}/52",
        f"unique_distinct_capture_pixel_pairs={len(unique_hits)} (from {len(all_hit_records)} actor-attributed cell entries)",
        f"max_delivery_delay_s={max_delay_s}",
        f"max_rover_translation_m={max_trans_m}",
        f"max_rover_rotation_rad={max_rot_rad}",
        f"max_abs_log_odds_diff_at_target={max_log_odds_diff}",
        f"hits_moved_to_different_cell_unique={moved_cells_unique}/{len(unique_hits)} (all_entries={moved_cells_all}/{len(all_hit_records)})",
        f"hits_moved_closer_to_surface_unique={moved_closer_unique}/{len(unique_hits)} (all_entries={moved_closer_all}/{len(all_hit_records)})",
        f"vetoes_cleared={len(cleared_cases)}/16",
    ]

    # Step 4: Conditional full 32 val + static controls ONLY if any false veto clears
    if cleared_cases:
        val_specs = [s for s in manifest["val"] if s.get("dynamic") or not s.get("custom_layout", True)]
        ctrl_specs = manifest["controls"] + [s for s in manifest["val"] if not s.get("dynamic")]
        all_eval_specs = val_specs + ctrl_specs
        base_jobs = [(sp, "Baseline", str(CKPT_PATH), False) for sp in all_eval_specs]
        cap_jobs = [(sp, "CapturePose", str(CKPT_PATH), True) for sp in all_eval_specs]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            base_rows = list(pool.map(_eval_worker_conditional, base_jobs))
            cap_rows = list(pool.map(_eval_worker_conditional, cap_jobs))
        base_map = {r["name"]: r for r in base_rows}
        cap_map = {r["name"]: r for r in cap_rows}
        newly_unsafe_fwd = [
            nm for nm in base_map
            if cap_map[nm]["contacts"] > base_map[nm]["contacts"]
            and any(a in ("forward", "slow") for a, b in zip(cap_map[nm]["actions"], base_map[nm]["actions"]) if a != b)
        ]
        (out / "conditional_suite_results.json").write_text(
            json.dumps({"baseline": base_rows, "capture_pose": cap_rows, "newly_unsafe_forward_cases": newly_unsafe_fwd}, indent=2),
            encoding="utf-8",
        )
        base_g = sum(1 for r in base_rows if r["goal_reached"])
        cap_g = sum(1 for r in cap_rows if r["goal_reached"])
        base_c = sum(int(r["contacts"]) for r in base_rows)
        cap_c = sum(int(r["contacts"]) for r in cap_rows)
        summary_lines.append(
            f"conditional_val_and_controls: baseline_goals={base_g}/{len(base_rows)} cap_goals={cap_g}/{len(cap_rows)} "
            f"baseline_contacts={base_c} cap_contacts={cap_c} newly_unsafe_fwd={len(newly_unsafe_fwd)}"
        )
    else:
        summary_lines.append("conditional_sweep_skipped=True (0/16 false vetoes cleared; experiment halted per Step 4 rule)")

    (out / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    hashes = {p.relative_to(ev.ROOT).as_posix(): ev._sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(str(out))


if __name__ == "__main__":
    main()
