"""Three-Case First Map Divergence Diagnostic Trace.

Traces the exact first occupancy-map divergence and subsequent free-ray visibility
across the three action-changing cases from runs/capture-pose-replay-20261203-183927-481640:
  - va_funnel_cross__approach_mid__gray__mL
  - va_funnel_cross__approach_mid__gray__mR
  - va_funnel_cross__depart_clear__high_vis_red__mL
"""
from __future__ import annotations

import argparse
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
from e4_bio_crossing_features import (
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    assemble_state_by_mode,
    extract_shared_base_state,
)
from e4_bio_crossing_planner import BioCrossingPlanner
from e4_bio_crossing_train import PortableBioCrossingPredictor
from e4_bio_crossing_worlds import SEALED_SEEDS, build_crossing_env
from e4_crossing_capture_pose_replay import CKPT_PATH, CapturePoseOccupancyMap, _aabb_distance_2d, _odom_to_world_at_pose
from e4_crossing_clearance_replay import SOURCE, mask_box
from e4_g41_evidence import archive_source
from ground_range_estimator import CAM_OFFSET_X_M
from p710_audit_observability import detect_column_ground_points
from p712_phase_e3_geometry import compute_goal_corridor_roi
from real_world_env import RealWorldEnv
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX

CAP_REPLAY_RUN = ev.ROOT / "runs" / "capture-pose-replay-20261203-183927-481640"


def _detect_with_vbot(obs: dict, pose_xyy: Tuple[float, float, float], pitch_rad: float) -> dict:
    """Run detect_column_ground_points and capture internal v_bot_arr via sys.settrace."""
    captured: Dict[str, np.ndarray] = {}
    target_code = detect_column_ground_points.__code__
    prev_trace = sys.gettrace()

    def _tracer(frame, event, arg):
        if event == "return" and frame.f_code is target_code:
            arr = frame.f_locals.get("v_bot_arr", frame.f_locals.get("v_bot"))
            if arr is not None:
                captured["v_bot_arr"] = np.array(arr, dtype=np.int32, copy=True)
        return _tracer

    sys.settrace(_tracer)
    try:
        det = detect_column_ground_points(obs, pose_xyy=pose_xyy, pitch_rad=pitch_rad)
    finally:
        sys.settrace(prev_trace)
    if "v_bot_arr" not in captured or len(captured["v_bot_arr"]) != 128:
        raise RuntimeError("Failed to capture v_bot_arr from detect_column_ground_points")
    det = dict(det)
    det["v_bot_arr"] = captured["v_bot_arr"]
    return det


def _seg_kind_at_col(
    u_col: int,
    v_bot_arr: np.ndarray,
    rendered_cam: Optional[dict],
    model_sensor,
    dyn_ids: set,
    static_ids: set,
) -> Tuple[str, Optional[int], int]:
    """Resolve PyBullet segmentation body kind at the column's actual ground-contact row v_bot."""
    row_bot = max(0, min(95, int(v_bot_arr[u_col])))
    if rendered_cam is None or model_sensor is None:
        return "unknown", None, row_bot
    shift = round(model_sensor.cam.shutter_px_per_rad_s * rendered_cam["yaw_rate"] * row_bot / 96)
    sy, sx = model_sensor._distortion_map[row_bot, (int(u_col) - shift) % 128]
    rr, cc = int(round(float(sy))), int(round(float(sx)))
    body = int(rendered_cam["seg"][rr, cc])
    kind = "actor" if body in dyn_ids else ("static" if body in static_ids else "other")
    return kind, body, row_bot


def _substep_deltas_and_writers(
    lo_before: np.ndarray,
    target_cells: List[Tuple[int, int]],
    obs: dict,
    est_pose: Tuple[float, float, float, float],
    det: dict,
    now_val: float,
    dt: float,
    proc_pose: Tuple[float, float, float, float],
    was_touching_before: bool,
    rendered_cam: Optional[dict],
    model_sensor,
    dyn_ids: set,
    static_ids: set,
) -> dict:
    """Replay each SensorLocalOccupancyMap update substep on a scratch map to attribute exact writers."""
    probe = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    probe.log_odds = lo_before.copy()
    if dt > 0.0:
        probe.log_odds *= float(math.exp(-dt / probe.decay_tau_s))
    lo_decay = probe.log_odds.copy()

    # Whisker tactile writes at proc_pose
    cy_p, sy_p = math.cos(proc_pose[2]), math.sin(proc_pose[2])
    w_left = bool(obs.get("whisker_left"))
    w_right = bool(obs.get("whisker_right"))
    for is_hit, lat_off in ((w_left, +0.07), (w_right, -0.07)):
        if is_hit:
            for rx_off in (0.125, 0.165):
                wx = proc_pose[0] + rx_off * cy_p - lat_off * sy_p
                wy = proc_pose[1] + rx_off * sy_p + lat_off * cy_p
                ix, iy, ok = probe._to_idx(np.array([wx]), np.array([wy]))
                if ok[0]:
                    probe.log_odds[ix[0], iy[0]] = min(5.0, probe.log_odds[ix[0], iy[0]] + 3.0)
    lo_whisker = probe.log_odds.copy()

    proj_x, proj_y, proj_yaw, _proj_pitch = est_pose
    py_c, py_s = math.cos(proj_yaw), math.sin(proj_yaw)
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
            probe._mark_rays_free_batch(cam_x, cam_y, cam_x + 1.05 * np.cos(angs), cam_y + 1.05 * np.sin(angs), now_val, log_delta=-0.50)
    lo_free_cols = probe.log_odds.copy()

    pts = det["points_xy"]
    depths = det["hit_depth_m"]
    target_set = set(target_cells)
    hit_writers: Dict[Tuple[int, int], List[dict]] = {c: [] for c in target_cells}
    lo_prefix_free = lo_free_cols.copy()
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
                probe._mark_rays_free_batch(
                    cam_x,
                    cam_y,
                    cam_x + free_end[has_free] * ux[has_free],
                    cam_y + free_end[has_free] * uy[has_free],
                    now_val,
                    log_delta=-0.45,
                )
            lo_prefix_free = probe.log_odds.copy()

            pts_ok = pts[ok_d]
            d_ok = depths[ok_d]
            cols_ok = hit_cols[ok_d]
            w_hit = np.where(d_ok <= 0.90, 1.8, 1.1).astype(np.float32)
            for step_d in (0.0, 0.025):
                hx = pts_ok[:, 0] + step_d * ux
                hy = pts_ok[:, 1] + step_d * uy
                ix, iy, ok_h = probe._to_idx(hx, hy)
                if np.any(ok_h):
                    ix_h, iy_h, wh = ix[ok_h], iy[ok_h], w_hit[ok_h]
                    np.add.at(probe.log_odds, (ix_h, iy_h), wh)
                    np.clip(probe.log_odds, -4.0, 4.5, out=probe.log_odds)
                    # Record exact source columns landing in any traced cell
                    c_h = cols_ok[ok_h]
                    d_h = d_ok[ok_h]
                    for ci_v, cj_v, u_v, d_v, w_v in zip(ix_h, iy_h, c_h, d_h, wh):
                        key = (int(ci_v), int(cj_v))
                        if key in target_set:
                            skind, sbody, v_row = _seg_kind_at_col(int(u_v), det["v_bot_arr"], rendered_cam, model_sensor, dyn_ids, static_ids)
                            hit_writers[key].append({
                                "u": int(u_v),
                                "v_bot_row": int(v_row),
                                "hit_depth_m": round(float(d_v), 4),
                                "step_d": float(step_d),
                                "w_hit": round(float(w_v), 3),
                                "seg_kind": skind,
                                "body_id": sbody,
                            })
    lo_hits = probe.log_odds.copy()

    if clipped_cols is not None and len(clipped_cols):
        cc = np.asarray(clipped_cols, dtype=np.float64)[::2]
        if len(cc):
            angs_c = proj_yaw - np.arctan((cc - DEFAULT_CX) / DEFAULT_FX)
            r_steps = np.array([0.12, 0.18, 0.24, 0.30], dtype=np.float64)
            cx_r = cam_x + np.cos(angs_c)[:, None] * r_steps[None, :]
            cy_r = cam_y + np.sin(angs_c)[:, None] * r_steps[None, :]
            ix_c, iy_c, ok_c = probe._to_idx(cx_r.ravel(), cy_r.ravel())
            if np.any(ok_c):
                ix_c, iy_c = ix_c[ok_c], iy_c[ok_c]
                already_occ = probe.log_odds[ix_c, iy_c] >= 0.40
                if np.any(already_occ):
                    uo_x, uo_y = ix_c[already_occ], iy_c[already_occ]
                    probe.log_odds[uo_x, uo_y] = np.minimum(4.5, probe.log_odds[uo_x, uo_y] + 0.35)
    lo_clipped = probe.log_odds.copy()

    if not was_touching_before:
        fx = proc_pose[0] + probe._fp_x * cy_p - probe._fp_y * sy_p
        fy = proc_pose[1] + probe._fp_x * sy_p + probe._fp_y * cy_p
        ix, iy, ok = probe._to_idx(fx, fy)
        if np.any(ok):
            ix, iy = ix[ok], iy[ok]
            non_obs = probe.log_odds[ix, iy] < 0.25
            probe.log_odds[ix[non_obs], iy[non_obs]] = np.maximum(-4.0, probe.log_odds[ix[non_obs], iy[non_obs]] - 0.45)
    lo_final = probe.log_odds.copy()

    per_cell = {}
    for ci, cj in target_cells:
        per_cell[(ci, cj)] = {
            "substep_deltas": {
                "decay": round(float(lo_decay[ci, cj] - lo_before[ci, cj]), 5),
                "whisker": round(float(lo_whisker[ci, cj] - lo_decay[ci, cj]), 5),
                "free_cols": round(float(lo_free_cols[ci, cj] - lo_whisker[ci, cj]), 5),
                "hit_prefix_free": round(float(lo_prefix_free[ci, cj] - lo_free_cols[ci, cj]), 5),
                "hit_writes": round(float(lo_hits[ci, cj] - lo_prefix_free[ci, cj]), 5),
                "clipped_refresh": round(float(lo_clipped[ci, cj] - lo_hits[ci, cj]), 5),
                "footprint_clear": round(float(lo_final[ci, cj] - lo_clipped[ci, cj]), 5),
            },
            "direct_hit_writers": hit_writers[(ci, cj)],
        }
    return {"final_log_odds": lo_final, "per_cell": per_cell}


def _cell_camera_visibility(
    cell_i: int,
    cell_j: int,
    occ_map: SensorLocalOccupancyMap,
    obs: dict,
    est_pose: Tuple[float, float, float, float],
    det: dict,
    rendered_cam: Optional[dict],
    yaw_rate: float,
    model_sensor,
    dyn_ids: set,
    static_ids: set,
    actor_aabb: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]],
    true_pose: Tuple[float, float, float],
) -> dict:
    """Determine how a camera frame treats cell (i, j): sightline column, actor occupancy, free/hit ray."""
    cx_m = float(occ_map.xs[cell_i])
    cy_m = float(occ_map.ys[cell_j])
    rx_e, ry_e, ryaw_e, _pitch = est_pose
    dx_e, dy_e = cx_m - rx_e, cy_m - ry_e
    c, s = math.cos(ryaw_e), math.sin(ryaw_e)
    loc_x = c * dx_e + s * dy_e
    loc_y = -s * dx_e + c * dy_e

    wx, wy = _odom_to_world_at_pose(cx_m, cy_m, est_pose[:3], true_pose)
    actor_in_cell = bool(actor_aabb is not None and _aabb_distance_2d(wx, wy, actor_aabb) <= 0.5 * occ_map.res_m)

    # Check camera horizontal frustum and project cell center onto image column u
    rel_ang = math.atan2(loc_y, loc_x) if loc_x > 0.05 else None
    u_proj = None
    in_fov = False
    if loc_x > 0.08 and abs(rel_ang) <= 0.5 * occ_map.cam_hfov_rad:
        u_f = DEFAULT_CX - DEFAULT_FX * math.tan(rel_ang)
        u_int = int(round(u_f))
        if 0 <= u_int < 128:
            u_proj = u_int
            in_fov = True

    free_cols = set(int(u) for u in det["free_cols"])
    hit_cols = det["hit_cols"]
    clipped_cols = set(int(u) for u in det["clipped_cols"])

    col_class = "outside_fov"
    hit_depth_m = None
    seg_kind = None
    v_bot_px = None
    body_id = None
    if u_proj is not None:
        if u_proj in clipped_cols:
            col_class = "clipped_close"
        elif len(hit_cols) and u_proj in set(int(u) for u in hit_cols):
            idx = int(np.searchsorted(hit_cols, u_proj))
            hit_depth_m = float(det["hit_depth_m"][idx])
            col_class = "obstacle_hit"
        elif u_proj in free_cols:
            col_class = "free_column"
        else:
            col_class = "unclassified_gap"

        # Inspect ground-truth segmentation body at actual projected column bottom row v_bot
        if rendered_cam is not None and model_sensor is not None:
            seg_kind, body_id, v_bot_px = _seg_kind_at_col(u_proj, det["v_bot_arr"], rendered_cam, model_sensor, dyn_ids, static_ids)

    # Determine whether SensorLocalOccupancyMap free-ray logic actually treats (i, j) as observed free
    cell_range_m = math.hypot(dx_e, dy_e)
    blocked_adj = False
    if u_proj is not None:
        all_occ_c = set(int(u) for u in hit_cols) | clipped_cols
        blocked_adj = any(abs(u_proj - c_o) <= 3 for c_o in all_occ_c)

    free_ray_reaches_cell = bool(
        in_fov
        and (
            (col_class == "free_column" and not blocked_adj and cell_range_m <= 1.15)
            or (col_class == "obstacle_hit" and hit_depth_m is not None and cell_range_m < hit_depth_m - 0.12)
        )
    )

    return {
        "cell": [int(cell_i), int(cell_j)],
        "actor_overlaps_cell": actor_in_cell,
        "cell_range_from_cam_m": round(cell_range_m, 4),
        "in_fov": in_fov,
        "u_proj": u_proj,
        "v_bot_px": v_bot_px,
        "col_class": col_class,
        "blocked_within_3px_of_hit": blocked_adj,
        "hit_depth_m": round(hit_depth_m, 4) if hit_depth_m is not None else None,
        "seg_kind_in_column": seg_kind,
        "body_id_in_column": body_id,
        "camera_shows_cell_free": free_ray_reaches_cell,
    }


def _trace_single_case(spec: dict, expected_div_tick: Optional[int]) -> dict:
    """Run Baseline and CapturePose in parallel locks up to action divergence, then continue CapturePose."""
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")

    w = np.load(CKPT_PATH, allow_pickle=False)
    w_dict = {k: w[k] for k in w.files}

    vis_ref = ev.DualPathwayT4T5Vision()
    conv_ref = ConvOpticalFlowEstimator()
    sb_ref = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon_ref = ev.ObservationIntegrityMonitor()
    occ_ref = CapturePoseOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03, use_capture_pose=False)
    occ_ref.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    hist_ref = MotionHistoryBuffer()
    pl_ref = BioCrossingPlanner(
        predictor=PortableBioCrossingPredictor(w_dict, mode="Full_T4T5"),
        mode_name="Full_T4T5_ref",
        total_budget_ms=48.0,
    )

    vis_cap = ev.DualPathwayT4T5Vision()
    conv_cap = ConvOpticalFlowEstimator()
    sb_cap = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon_cap = ev.ObservationIntegrityMonitor()
    occ_cap = CapturePoseOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03, use_capture_pose=True)
    occ_cap.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    hist_cap = MotionHistoryBuffer()
    pl_cap = BioCrossingPlanner(
        predictor=PortableBioCrossingPredictor(w_dict, mode="Full_T4T5"),
        mode_name="Full_T4T5_cap",
        total_budget_ms=48.0,
    )

    rendered_by_cap: Dict[float, dict] = {}
    true_pose_by_t: Dict[int, Tuple[float, float, float]] = {}
    actor_aabb_by_t: Dict[int, Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]]] = {}
    imu_gyro_y_by_t: Dict[int, float] = {}
    last_time_cap: Optional[float] = None

    render_orig = RealWorldEnv.render
    get_cam_orig = pb.getCameraImage
    cur_meta: dict = {}

    def cap_hook(*args, **kwargs):
        res = get_cam_orig(*args, **kwargs)
        rendered_by_cap[cur_meta["t_s"]] = {
            "seg": np.asarray(res[4]),
            "depth": np.asarray(res[3]),
            "yaw_rate": cur_meta["yaw_rate"],
        }
        return res

    def render_wrap(sim):
        cur_meta["t_s"] = round(sim._tick / sim.CTRL_HZ, 6)
        cur_meta["yaw_rate"] = sim._angular_velocity()
        with patch.object(pb, "getCameraImage", cap_hook):
            return render_orig(sim)

    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    horizon = int(spec["horizon"])

    first_map_div: Optional[dict] = None
    first_occ_div: Optional[dict] = None
    first_action_div: Optional[dict] = None
    tracked_cells: List[Tuple[int, int]] = []
    tracked_cell_source: Dict[Tuple[int, int], dict] = {}
    later_frame_records: List[dict] = []

    # Run coupled phase until first action divergence, then continue CapturePose environment independently
    with patch.object(RealWorldEnv, "render", render_wrap), build_crossing_env(spec) as sim:
        dyn_ids = {o.body_id for o in sim._dynamic_objs}
        static_ids = set(sim.solids) - dyn_ids

        prev_ref = "brake"
        prev_cap = "brake"
        last_cap_r = None
        last_cap_c = None
        vo_r = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
        vo_c = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
        conv_r = np.zeros(13, dtype=np.float32)
        conv_c = np.zeros(13, dtype=np.float32)

        for t in range(horizon):
            obs = sim.observe()
            (rx, ry, _), ryaw = sim.pose()
            true_pose_by_t[t] = (float(rx), float(ry), float(ryaw))
            actor_aabb_by_t[t] = pb.getAABB(sim._dynamic_objs[0].body_id, physicsClientId=sim.client) if sim._dynamic_objs else None

            # Before first action divergence, BOTH controllers receive the identical simulated observation
            if first_action_div is None:
                ir_r = mon_ref.step(obs, imu_enabled=True)
                cap = obs.get("capture_s")
                fresh_r = bool(ir_r.camera_healthy and cap is not None and cap != last_cap_r)
                if fresh_r:
                    vo_r = vis_ref.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir_r.imu_gyro_z, gyro_y_rad_s=ir_r.imu_gyro_y)
                    conv_r = conv_ref.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir_r.imu_gyro_z, gyro_y_rad_s=ir_r.imu_gyro_y)
                    last_cap_r = cap
                bs_r = sb_ref.update(obs, delta_yaw_rad=ir_r.delta_yaw_rad, heading_unc_delta_rad=ir_r.heading_uncertainty_delta_rad, action_cmd=prev_ref)

                lo_ref_before = occ_ref.log_odds.copy()
                ref_touch_before = bool(occ_ref.was_touching)
                occ_ref.update(obs, prev_ref, bs_r, ir_r, compute_metrics=False)
                lo_ref_after = occ_ref.log_odds.copy()

            # CapturePose controller update on every tick (identical simulation state up to first_action_div, then own rollout)
            ir_c = mon_cap.step(obs, imu_enabled=True)
            imu_gyro_y_by_t[t] = float(ir_c.imu_gyro_y)
            cap = obs.get("capture_s")
            fresh_c = bool(ir_c.camera_healthy and cap is not None and cap != last_cap_c)
            if fresh_c:
                vo_c = vis_cap.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir_c.imu_gyro_z, gyro_y_rad_s=ir_c.imu_gyro_y)
                conv_c = conv_cap.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir_c.imu_gyro_z, gyro_y_rad_s=ir_c.imu_gyro_y)
                last_cap_c = cap
            bs_c = sb_cap.update(obs, delta_yaw_rad=ir_c.delta_yaw_rad, heading_unc_delta_rad=ir_c.heading_uncertainty_delta_rad, action_cmd=prev_cap)

            now_val = float(obs["time_s"])
            dt_tick = 0.05 if last_time_cap is None else max(0.0, now_val - last_time_cap)
            last_time_cap = now_val

            lo_cap_before = occ_cap.log_odds.copy()
            cap_touch_before = bool(occ_cap.was_touching)
            occ_cap_applied_before = occ_cap.last_capture_s
            occ_cap.update(obs, prev_cap, bs_c, ir_c, compute_metrics=False)
            lo_cap_after = occ_cap.log_odds.copy()
            occ_cap_applied_this_tick = (occ_cap.last_capture_s != occ_cap_applied_before)

            def _build_div_record(mask_bool: np.ndarray, kind_label: str) -> dict:
                cap_s_val = float(cap)
                cap_key = round(cap_s_val, 6)
                proc_key = round(now_val, 6)
                est_cap = occ_cap.est_pose_by_time.get(cap_key, (0.0, 0.0, 0.0, 0.0))
                est_proc = occ_cap.est_pose_by_time[proc_key]
                trans_m = math.hypot(est_proc[0] - est_cap[0], est_proc[1] - est_cap[1])
                rot_rad = abs(_wrap(est_proc[2] - est_cap[2]))

                det_r = _detect_with_vbot(obs, pose_xyy=est_proc[:3], pitch_rad=est_proc[3])
                det_c = _detect_with_vbot(obs, pose_xyy=est_cap[:3], pitch_rad=est_cap[3])

                cap_t_idx = int(round(cap_s_val * 20))
                cap_aabb = actor_aabb_by_t.get(cap_t_idx)
                cap_true_pose = true_pose_by_t.get(cap_t_idx, true_pose_by_t[t])
                rendered_cam = rendered_by_cap.get(cap_key)

                st_ref_mat = occ_ref.cell_states(now_val)
                st_cap_mat = occ_cap.cell_states(now_val)
                changed_idx = np.argwhere(mask_bool)
                changed_sorted = sorted(
                    [(int(i), int(j), float(abs(lo_cap_after[i, j] - lo_ref_after[i, j]))) for i, j in changed_idx],
                    key=lambda z: z[2],
                    reverse=True,
                )
                top_cells = [(ci, cj) for ci, cj, _ in changed_sorted[:20]]
                attr_r = _substep_deltas_and_writers(
                    lo_ref_before, top_cells, obs, est_proc, det_r, now_val, dt_tick, est_proc, ref_touch_before, rendered_cam, sim._sensor_model, dyn_ids, static_ids
                )
                attr_c = _substep_deltas_and_writers(
                    lo_cap_before, top_cells, obs, est_cap, det_c, now_val, dt_tick, est_proc, cap_touch_before, rendered_cam, sim._sensor_model, dyn_ids, static_ids
                )
                assert float(np.max(np.abs(attr_r["final_log_odds"] - lo_ref_after))) < 1e-5, f"{kind_label} ref probe mismatch"
                assert float(np.max(np.abs(attr_c["final_log_odds"] - lo_cap_after))) < 1e-5, f"{kind_label} cap probe mismatch"

                cell_details = []
                for ci, cj, cd in changed_sorted[:20]:
                    cx_m, cy_m = float(occ_cap.xs[ci]), float(occ_cap.ys[cj])
                    wx_cap, wy_cap = _odom_to_world_at_pose(cx_m, cy_m, est_cap[:3], cap_true_pose)
                    dist_cap_aabb = _aabb_distance_2d(wx_cap, wy_cap, cap_aabb) if cap_aabb is not None else None
                    vis_r = _cell_camera_visibility(ci, cj, occ_ref, obs, est_proc, det_r, rendered_cam, 0.0, sim._sensor_model, dyn_ids, static_ids, cap_aabb, cap_true_pose)
                    vis_c = _cell_camera_visibility(ci, cj, occ_cap, obs, est_cap, det_c, rendered_cam, 0.0, sim._sensor_model, dyn_ids, static_ids, cap_aabb, cap_true_pose)
                    cell_details.append({
                        "index": [ci, cj],
                        "world_xy_at_cap_frame": [round(wx_cap, 4), round(wy_cap, 4)],
                        "dist_to_actor_aabb_at_capture_m": round(dist_cap_aabb, 4) if dist_cap_aabb is not None else None,
                        "log_odds_ref_before": round(float(lo_ref_before[ci, cj]), 5),
                        "log_odds_cap_before": round(float(lo_cap_before[ci, cj]), 5),
                        "log_odds_ref_after": round(float(lo_ref_after[ci, cj]), 5),
                        "log_odds_cap_after": round(float(lo_cap_after[ci, cj]), 5),
                        "delta_ref": round(float(lo_ref_after[ci, cj] - lo_ref_before[ci, cj]), 5),
                        "delta_cap": round(float(lo_cap_after[ci, cj] - lo_cap_before[ci, cj]), 5),
                        "abs_diff": round(cd, 5),
                        "state_ref_after": int(st_ref_mat[ci, cj]),
                        "state_cap_after": int(st_cap_mat[ci, cj]),
                        "ref_substeps": attr_r["per_cell"][(ci, cj)]["substep_deltas"],
                        "cap_substeps": attr_c["per_cell"][(ci, cj)]["substep_deltas"],
                        "ref_direct_hit_writers": attr_r["per_cell"][(ci, cj)]["direct_hit_writers"],
                        "cap_direct_hit_writers": attr_c["per_cell"][(ci, cj)]["direct_hit_writers"],
                        "ref_visibility": vis_r,
                        "cap_visibility": vis_c,
                    })

                cap_gy = imu_gyro_y_by_t.get(cap_t_idx)
                return {
                    "tick": int(t),
                    "proc_time_s": round(now_val, 6),
                    "capture_time_s": cap_key,
                    "capture_tick": int(cap_t_idx),
                    "delivery_delay_s": round(now_val - cap_key, 6),
                    "why_deferred": (
                        f"cap_tick={cap_t_idx} deferred because abs(imu_gyro_y)={round(abs(cap_gy), 4)} > 0.25 at cap_tick "
                        f"(at proc_tick={t}, abs(imu_gyro_y)={round(abs(float(ir_c.imu_gyro_y)), 4)})"
                        if (now_val > cap_key + 1e-6 and cap_gy is not None) else (
                            f"cap_tick={cap_t_idx} deferred (proc imu_gyro_y={round(float(ir_c.imu_gyro_y), 4)})"
                            if now_val > cap_key + 1e-6 else "same_tick"
                        )
                    ),
                    "est_pose_at_capture": [round(v, 5) for v in est_cap],
                    "est_pose_at_proc": [round(v, 5) for v in est_proc],
                    "translation_between_cap_and_proc_m": round(trans_m, 6),
                    "rotation_between_cap_and_proc_rad": round(rot_rad, 6),
                    "num_changed_cells": len(changed_sorted),
                    "changed_cells_top20": cell_details,
                }

            # Detect first map divergence (any log_odds diff) and first occupied state==2 divergence while coupled
            if first_action_div is None:
                diff = np.abs(lo_cap_after - lo_ref_after)
                if first_map_div is None and float(np.max(diff)) > 1e-7:
                    first_map_div = _build_div_record(diff > 1e-7, "first_map_div")
                    first_map_div["first_map_div_tick"] = first_map_div["tick"]
                    for d in first_map_div["changed_cells_top20"]:
                        c_tup = tuple(d["index"])
                        if (d["state_ref_after"] == 2 or d["state_cap_after"] == 2 or d["abs_diff"] >= 0.4) and len(tracked_cells) < 12:
                            tracked_cells.append(c_tup)
                            tracked_cell_source[c_tup] = {
                                "first_div_kind": "first_map_div",
                                "first_div_tick": int(t),
                                "state_ref_at_div": d["state_ref_after"],
                                "state_cap_at_div": d["state_cap_after"],
                                "cap_hit_writers_at_div": d["cap_direct_hit_writers"],
                                "ref_hit_writers_at_div": d["ref_direct_hit_writers"],
                                "cap_seg_kind_at_div": d["cap_visibility"]["seg_kind_in_column"],
                                "ref_seg_kind_at_div": d["ref_visibility"]["seg_kind_in_column"],
                            }
                    if not tracked_cells and first_map_div["changed_cells_top20"]:
                        d0 = first_map_div["changed_cells_top20"][0]
                        c_tup = tuple(d0["index"])
                        tracked_cells.append(c_tup)
                        tracked_cell_source[c_tup] = {
                            "first_div_kind": "first_map_div",
                            "first_div_tick": int(t),
                            "state_ref_at_div": d0["state_ref_after"],
                            "state_cap_at_div": d0["state_cap_after"],
                            "cap_hit_writers_at_div": d0["cap_direct_hit_writers"],
                            "ref_hit_writers_at_div": d0["ref_direct_hit_writers"],
                            "cap_seg_kind_at_div": d0["cap_visibility"]["seg_kind_in_column"],
                            "ref_seg_kind_at_div": d0["ref_visibility"]["seg_kind_in_column"],
                        }

                st_r_occ = (occ_ref.cell_states(now_val) == 2)
                st_c_occ = (occ_cap.cell_states(now_val) == 2)
                occ_diff_mask = (st_r_occ != st_c_occ)
                if first_occ_div is None and np.any(occ_diff_mask):
                    first_occ_div = _build_div_record(occ_diff_mask, "first_occ_div")
                    for d in first_occ_div["changed_cells_top20"]:
                        c_tup = tuple(d["index"])
                        if c_tup not in tracked_cell_source and len(tracked_cells) < 16:
                            tracked_cells.append(c_tup)
                            tracked_cell_source[c_tup] = {
                                "first_div_kind": "first_occ_div",
                                "first_div_tick": int(t),
                                "state_ref_at_div": d["state_ref_after"],
                                "state_cap_at_div": d["state_cap_after"],
                                "cap_hit_writers_at_div": d["cap_direct_hit_writers"],
                                "ref_hit_writers_at_div": d["ref_direct_hit_writers"],
                                "cap_seg_kind_at_div": d["cap_visibility"]["seg_kind_in_column"],
                                "ref_seg_kind_at_div": d["ref_visibility"]["seg_kind_in_column"],
                            }

            # Record every applied camera frame after first_map_div so tracked cells from both first_map_div and first_occ_div can be evaluated
            if first_map_div is not None and occ_cap_applied_this_tick:
                cap_s_val = float(cap)
                cap_key = round(cap_s_val, 6)
                cap_t_idx = int(round(cap_s_val * 20))
                est_c_now = occ_cap.est_pose_by_time.get(cap_key, occ_cap.est_pose_by_time[round(now_val, 6)])
                det_c_now = _detect_with_vbot(obs, pose_xyy=est_c_now[:3], pitch_rad=est_c_now[3])
                later_frame_records.append({
                    "proc_tick": int(t),
                    "proc_time_s": round(now_val, 6),
                    "capture_time_s": cap_key,
                    "obs": obs,
                    "est_c_now": est_c_now,
                    "det_c_now": det_c_now,
                    "rendered_now": rendered_by_cap.get(cap_key),
                    "cap_aabb_now": actor_aabb_by_t.get(cap_t_idx, actor_aabb_by_t[t]),
                    "cap_true_now": true_pose_by_t.get(cap_t_idx, true_pose_by_t[t]),
                    "st_now": occ_cap.cell_states(now_val).copy(),
                    "lo_after": lo_cap_after.copy(),
                    "lo_delta": (lo_cap_after - lo_cap_before).copy(),
                })

            # Step planners
            ipm_c = ev.estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ_cap.pitch_rad) if ir_c.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
            }
            roi_c = compute_goal_corridor_roi(occ_cap, goal_xy, now=now_val)
            shared_c = extract_shared_base_state(obs, occ_cap, roi_c, vo_c, ipm_c, ir_c)
            hist_cap.update(cap, bool(ir_c.camera_healthy), np.asarray(vo_c["spatial_bio_13"], dtype=np.float32) if last_cap_c is not None else None, conv_c if last_cap_c is not None else None, float(ir_c.imu_gyro_z), float(occ_cap.speed))
            sv_c = assemble_state_by_mode(shared_c, hist_cap, is_fresh_now=fresh_c)["Full_T4T5"]
            act_c, rsn_c = pl_cap.step(obs, occ_cap, bs_c, ir_c, vo_c, goal_xy, prev_action=prev_cap, ipm_out=ipm_c, state_vec=sv_c, deadline_ms=float("inf"))

            if first_action_div is None:
                ipm_r = ev.estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ_ref.pitch_rad) if ir_r.camera_healthy else {
                    "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
                }
                roi_r = compute_goal_corridor_roi(occ_ref, goal_xy, now=now_val)
                shared_r = extract_shared_base_state(obs, occ_ref, roi_r, vo_r, ipm_r, ir_r)
                hist_ref.update(cap, bool(ir_r.camera_healthy), np.asarray(vo_r["spatial_bio_13"], dtype=np.float32) if last_cap_r is not None else None, conv_r if last_cap_r is not None else None, float(ir_r.imu_gyro_z), float(occ_ref.speed))
                sv_r = assemble_state_by_mode(shared_r, hist_ref, is_fresh_now=fresh_r)["Full_T4T5"]
                act_r, rsn_r = pl_ref.step(obs, occ_ref, bs_r, ir_r, vo_r, goal_xy, prev_action=prev_ref, ipm_out=ipm_r, state_vec=sv_r, deadline_ms=float("inf"))

                if act_c != act_r:
                    first_action_div = {
                        "tick": int(t),
                        "expected_div_tick": expected_div_tick,
                        "action_ref": act_r,
                        "action_cap": act_c,
                        "reason_ref": rsn_r,
                        "reason_cap": rsn_c,
                    }
                prev_ref = act_r

            sim.step(act_c)
            prev_cap = act_c
            ev_s = sim.evaluator()
            if math.hypot(goal_xy[0] - float(ev_s["x_m"]), goal_xy[1] - float(ev_s["y_m"])) <= float(spec["goal_tol_m"]) and int(ev_s["body_contact_events"]) == 0:
                break

        # Evaluate tracked cells using frames strictly after each cell's first_div_tick inside build_crossing_env context
        later_frame_history: List[dict] = []
        for rec in later_frame_records:
            per_cell_later = []
            for ci, cj in tracked_cells:
                vis_l = _cell_camera_visibility(
                    ci, cj, occ_cap, rec["obs"], rec["est_c_now"], rec["det_c_now"],
                    rec["rendered_now"], 0.0, sim._sensor_model, dyn_ids, static_ids,
                    rec["cap_aabb_now"], rec["cap_true_now"],
                )
                vis_l["log_odds_cap_after"] = round(float(rec["lo_after"][ci, cj]), 5)
                vis_l["delta_cap"] = round(float(rec["lo_delta"][ci, cj]), 5)
                vis_l["cell_state_after"] = int(rec["st_now"][ci, cj])
                per_cell_later.append(vis_l)
            later_frame_history.append({
                "proc_tick": rec["proc_tick"],
                "proc_time_s": rec["proc_time_s"],
                "capture_time_s": rec["capture_time_s"],
                "cells": per_cell_later,
            })

    # Summarize per-tracked-cell post-divergence free visibility after actor departure
    cell_departure_summary = []
    for idx_pos, (ci, cj) in enumerate(tracked_cells):
        src = tracked_cell_source[(ci, cj)]
        div_t = src["first_div_tick"]
        saw_free_after_depart = False
        first_free_tick = None
        cleared_to_non_occ = False
        first_cleared_tick = None
        final_state = None
        final_log_odds = None
        max_state_seen = max(src["state_ref_at_div"], src["state_cap_at_div"])
        later_checked = 0
        for frame in later_frame_history:
            if frame["proc_tick"] <= div_t:
                continue
            later_checked += 1
            ce = frame["cells"][idx_pos]
            st_v = ce["cell_state_after"]
            max_state_seen = max(max_state_seen, st_v)
            final_state = st_v
            final_log_odds = ce["log_odds_cap_after"]
            if (not ce["actor_overlaps_cell"]) and ce["camera_shows_cell_free"]:
                saw_free_after_depart = True
                if first_free_tick is None:
                    first_free_tick = frame["proc_tick"]
            if max_state_seen == 2 and saw_free_after_depart and st_v != 2 and first_cleared_tick is None:
                cleared_to_non_occ = True
                first_cleared_tick = frame["proc_tick"]
        cell_departure_summary.append({
            "cell": [ci, cj],
            "source_meta": src,
            "later_frames_checked": later_checked,
            "ever_occupied_state2": max_state_seen == 2,
            "later_frame_showed_free_after_actor_departed": saw_free_after_depart,
            "first_free_after_depart_tick": first_free_tick,
            "cleared_from_occupied_state2": cleared_to_non_occ,
            "first_cleared_tick": first_cleared_tick,
            "final_state_after_horizon": final_state,
            "final_log_odds_after_horizon": final_log_odds,
        })

    return {
        "name": spec["name"],
        "first_map_divergence": first_map_div,
        "first_occupied_divergence": first_occ_div,
        "first_action_divergence": first_action_div,
        "tracked_cells_after_departure": cell_departure_summary,
        "later_frames_sample": later_frame_history[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    cap_outcomes = json.loads((CAP_REPLAY_RUN / "per_case_outcomes.json").read_text(encoding="utf-8"))
    target_cases = [c for c in cap_outcomes if c["first_action_divergence_tick"] is not None]
    assert len(target_cases) == 3, f"Expected 3 action-changing cases, got {len(target_cases)}"

    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in manifest["val"]}

    out = ev.ROOT / "runs" / ("map-divergence-trace-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=True)
    archive_source(out)
    (out / "command.txt").write_text("Set-Location D:\\rover\n.\\rover-python.ps1 VIGIL_NEURO_FINAL\\e4_crossing_map_divergence_trace.py\n", encoding="utf-8")

    traces = []
    summary_lines = [f"run_dir={out.relative_to(ev.ROOT).as_posix()}"]
    for c in target_cases:
        spec = by_name[c["name"]]
        res = _trace_single_case(spec, c["first_action_divergence_tick"])
        traces.append(res)
        md = res["first_map_divergence"]
        od = res["first_occupied_divergence"]
        ad = res["first_action_divergence"]
        dep = res["tracked_cells_after_departure"]
        n_free = sum(1 for d in dep if d["later_frame_showed_free_after_actor_departed"])
        n_occ = sum(1 for d in dep if d["ever_occupied_state2"])
        n_clr = sum(1 for d in dep if d["cleared_from_occupied_state2"])
        top_c = md["changed_cells_top20"][0] if md else {}
        occ_info = f"first_occ_div_t={od['tick']}" if od else "first_occ_div_t=None"
        summary_lines.append(
            f"{spec['name']}: first_map_div_t={md['first_map_div_tick']} cap_s={md['capture_time_s']} proc_s={md['proc_time_s']} "
            f"delay_s={md['delivery_delay_s']} trans_m={md['translation_between_cap_and_proc_m']} rot_rad={md['rotation_between_cap_and_proc_rad']} "
            f"changed_cells={md['num_changed_cells']} top_cell={top_c.get('index')} lo_ref={top_c.get('log_odds_ref_after')} lo_cap={top_c.get('log_odds_cap_after')} "
            f"seg={top_c.get('cap_visibility', {}).get('seg_kind_in_column')} {occ_info} "
            f"first_action_div_t={ad['tick'] if ad else None} (exp={c['first_action_divergence_tick']}, {ad['action_ref']}->{ad['action_cap'] if ad else None}) "
            f"tracked_occ={n_occ}/{len(dep)} later_free_after_depart={n_free}/{len(dep)} cleared={n_clr}/{n_occ}"
        )

    (out / "per_case_divergence.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    hashes = {p.relative_to(ev.ROOT).as_posix(): ev._sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(str(out))
    for ln in summary_lines:
        print(ln)


if __name__ == "__main__":
    main()
