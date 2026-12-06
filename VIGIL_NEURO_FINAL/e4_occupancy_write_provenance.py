"""P0 Occupancy-Write Provenance Diagnostic for Three Map-Divergent Crossing Cases.

Reconstructs exact per-tick production log-odds writes (hit insertion across
neighboring columns & radial steps, clipped-edge reinforcement, strided free rays,
hit-prefix free rays, tactile whiskers, footprint clearing, passive decay, and
clamping) for both:
  1. The original frozen Baseline rollout (verified bit-exact against archived
     clearance-replay action decisions & veto checks), and
  2. The CapturePose rollout (isolating why CapturePose diverged at t=19/21/23).

Compares moved/persisting moving-actor cells (e.g. [38, 29]), static-wall cells
(e.g. [34, 50]), free-ray/occupied divergence cells (e.g. [36, 37], [35, 37],
[39, 37], [40, 36]), and production Baseline veto-blocking cells. Strictly read-only
with respect to frozen controllers, checkpoints, and sealed seeds.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Set, Tuple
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
from e4_crossing_capture_pose_replay import (
    CKPT_PATH,
    CapturePoseOccupancyMap,
    _aabb_distance_2d,
    _odom_to_world_at_pose,
)
from e4_crossing_clearance_replay import SOURCE, SCORED
from e4_crossing_map_divergence_trace import _detect_with_vbot, _seg_kind_at_col
from e4_g41_evidence import archive_source
from ground_range_estimator import CAM_OFFSET_X_M
from p712_phase_e3_geometry import compute_goal_corridor_roi
from real_world_env import RealWorldEnv
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX

CLR_RUN = ev.ROOT / "runs" / "clearance-replay-20261203-180753-817063"
DIV_RUN = ev.ROOT / "runs" / "map-divergence-trace-20261203-185336-961942"

NAMED_CELLS_BY_CASE: Dict[str, List[Tuple[int, int]]] = {
    "va_funnel_cross__approach_mid__gray__mL": [(38, 29), (38, 30), (39, 31), (39, 34), (40, 28)],
    "va_funnel_cross__approach_mid__gray__mR": [(36, 37), (35, 37), (39, 37), (40, 36), (27, 51)],
    "va_funnel_cross__depart_clear__high_vis_red__mL": [(34, 50), (35, 50), (37, 50)],
}


def _rasterized_ray_hitters(
    probe: SensorLocalOccupancyMap,
    x0: float,
    y0: float,
    x1s: np.ndarray,
    y1s: np.ndarray,
    ray_ids: List[int],
    target_set: Set[Tuple[int, int]],
) -> Dict[Tuple[int, int], List[int]]:
    """Mirror _mark_rays_free_batch sampling to identify which exact ray indices wrote each cell."""
    out: Dict[Tuple[int, int], List[int]] = {c: [] for c in target_set}
    if len(x1s) == 0:
        return out
    dists = np.hypot(x1s - x0, y1s - y0)
    max_steps = max(2, int(math.ceil(float(np.max(dists)) / (0.65 * probe.res_m))))
    ts = np.linspace(0.0, 1.0, max_steps, endpoint=False)[None, :]
    rx = x0 + (x1s - x0)[:, None] * ts
    ry = y0 + (y1s - y0)[:, None] * ts
    ix = np.floor((rx - probe.x_min) / probe.res_m).astype(np.int32)
    iy = np.floor((ry - probe.y_min) / probe.res_m).astype(np.int32)
    ok = (ix >= 0) & (ix < probe.nx) & (iy >= 0) & (iy < probe.ny)
    for ci, cj in target_set:
        mask = ok & (ix == ci) & (iy == cj)
        hit_r = np.nonzero(np.any(mask, axis=1))[0]
        if len(hit_r):
            out[(ci, cj)] = [int(ray_ids[r]) for r in hit_r]
    return out


def _shadow_update_with_provenance(
    shadow: SensorLocalOccupancyMap,
    lo_before: np.ndarray,
    obs: dict,
    prev_action: str,
    proc_pose: Tuple[float, float, float, float],
    proj_pose: Tuple[float, float, float, float],
    was_touching_before: bool,
    cam_ok: bool,
    dt: float,
    now_val: float,
    det: Optional[dict],
    rendered_cam: Optional[dict],
    model_sensor,
    dyn_ids: set,
    static_ids: set,
    tracked_set: Set[Tuple[int, int]],
    live_lo_after: np.ndarray,
    ir_gyro_y: float,
    cap_gyro_y: Optional[float],
    actor_aabb_proc: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]],
    true_pose_proc: Tuple[float, float, float],
    actor_aabb_cap: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]],
    true_pose_cap: Tuple[float, float, float],
    static_aabbs: List[Tuple[Tuple[float, ...], Tuple[float, ...]]],
) -> Dict[Tuple[int, int], dict]:
    """Replay every production substep of SensorLocalOccupancyMap.update with bit-exact parity check."""
    shadow.log_odds = lo_before.copy()
    shadow.last_obs_s = np.where(np.isfinite(shadow.last_obs_s), shadow.last_obs_s, -np.inf)

    # Substep 1: Exponential passive decay
    if dt > 0.0:
        shadow.log_odds *= float(math.exp(-dt / shadow.decay_tau_s))
    lo_decay = shadow.log_odds.copy()

    # Substep 2: Whisker tactile injection at proc_pose
    cy_p, sy_p = math.cos(proc_pose[2]), math.sin(proc_pose[2])
    w_left = bool(obs.get("whisker_left"))
    w_right = bool(obs.get("whisker_right"))
    whisker_writes: Dict[Tuple[int, int], int] = {c: 0 for c in tracked_set}
    for is_hit, lat_off in ((w_left, +0.07), (w_right, -0.07)):
        if is_hit:
            for rx_off in (0.125, 0.165):
                wx = proc_pose[0] + rx_off * cy_p - lat_off * sy_p
                wy = proc_pose[1] + rx_off * sy_p + lat_off * cy_p
                ix, iy, ok = shadow._to_idx(np.array([wx]), np.array([wy]))
                if ok[0]:
                    key = (int(ix[0]), int(iy[0]))
                    shadow.log_odds[ix[0], iy[0]] = min(5.0, shadow.log_odds[ix[0], iy[0]] + 3.0)
                    if key in whisker_writes:
                        whisker_writes[key] += 1
    lo_whisker = shadow.log_odds.copy()

    free_col_hitters: Dict[Tuple[int, int], List[int]] = {c: [] for c in tracked_set}
    prefix_free_hitters: Dict[Tuple[int, int], List[int]] = {c: [] for c in tracked_set}
    step0_writers: Dict[Tuple[int, int], List[dict]] = {c: [] for c in tracked_set}
    step025_writers: Dict[Tuple[int, int], List[dict]] = {c: [] for c in tracked_set}
    step0_unclamped: Dict[Tuple[int, int], float] = {c: 0.0 for c in tracked_set}
    step025_unclamped: Dict[Tuple[int, int], float] = {c: 0.0 for c in tracked_set}
    clipped_writers: Dict[Tuple[int, int], List[dict]] = {c: [] for c in tracked_set}

    lo_free_cols = lo_whisker.copy()
    lo_prefix_free = lo_whisker.copy()
    lo_after_step0 = lo_whisker.copy()
    lo_after_step025 = lo_whisker.copy()
    lo_clipped = lo_whisker.copy()

    n_clip = 0
    blocked_cols = np.zeros(128, dtype=bool)
    free_set: Set[int] = set()
    hit_set: Set[int] = set()
    clip_set: Set[int] = set()
    fc_safe: List[int] = []

    if cam_ok and det is not None:
        proj_x, proj_y, proj_yaw, _proj_pitch = proj_pose
        py_c, py_s = math.cos(proj_yaw), math.sin(proj_yaw)
        cam_x = proj_x + CAM_OFFSET_X_M * py_c
        cam_y = proj_y + CAM_OFFSET_X_M * py_s

        free_cols = det["free_cols"]
        hit_cols = det["hit_cols"]
        clipped_cols = det.get("clipped_cols")
        n_clip = 0 if clipped_cols is None else len(clipped_cols)
        free_set = set(int(u) for u in free_cols)
        hit_set = set(int(u) for u in hit_cols)
        clip_set = set(int(u) for u in clipped_cols) if clipped_cols is not None else set()

        for c_arr in (hit_cols, clipped_cols):
            if c_arr is not None and len(c_arr):
                for col_idx in c_arr:
                    blocked_cols[max(0, int(col_idx) - 3) : min(128, int(col_idx) + 4)] = True

        # Substep 3: Strided free_cols[::3] clear (line 275)
        if len(free_cols) and n_clip < 35:
            fc_safe = [int(u) for u in free_cols[::3] if not blocked_cols[int(u)]]
            if fc_safe:
                fc = np.asarray(fc_safe, dtype=np.float64)
                angs = proj_yaw - np.arctan((fc - DEFAULT_CX) / DEFAULT_FX)
                x1s = cam_x + 1.05 * np.cos(angs)
                y1s = cam_y + 1.05 * np.sin(angs)
                free_col_hitters = _rasterized_ray_hitters(shadow, cam_x, cam_y, x1s, y1s, fc_safe, tracked_set)
                shadow._mark_rays_free_batch(cam_x, cam_y, x1s, y1s, now_val, log_delta=-0.50)
        lo_free_cols = shadow.log_odds.copy()

        # Substep 4 & 5: Hit-prefix free (line 297) and np.add.at hit writes at step_d=(0.0, 0.025) (lines 308-309)
        pts = det["points_xy"]
        depths = det["hit_depth_m"]
        lo_prefix_free = lo_free_cols.copy()
        lo_after_step0 = lo_free_cols.copy()
        lo_after_step025 = lo_free_cols.copy()
        if len(pts):
            dx = pts[:, 0] - cam_x
            dy = pts[:, 1] - cam_y
            dist = np.hypot(dx, dy)
            ok_d = dist > 0.06
            if np.any(ok_d):
                ux = dx[ok_d] / dist[ok_d]
                uy = dy[ok_d] / dist[ok_d]
                cols_ok = hit_cols[ok_d]
                free_end = np.maximum(0.0, dist[ok_d] - 0.10)
                has_free = free_end > 0.03
                if np.any(has_free):
                    px1 = cam_x + free_end[has_free] * ux[has_free]
                    py1 = cam_y + free_end[has_free] * uy[has_free]
                    pcols = [int(u) for u in cols_ok[has_free]]
                    prefix_free_hitters = _rasterized_ray_hitters(shadow, cam_x, cam_y, px1, py1, pcols, tracked_set)
                    shadow._mark_rays_free_batch(cam_x, cam_y, px1, py1, now_val, log_delta=-0.45)
                lo_prefix_free = shadow.log_odds.copy()

                pts_ok = pts[ok_d]
                d_ok = depths[ok_d]
                w_hit = np.where(d_ok <= 0.90, 1.8, 1.1).astype(np.float32)

                for step_idx, step_d in enumerate((0.0, 0.025)):
                    hx = pts_ok[:, 0] + step_d * ux
                    hy = pts_ok[:, 1] + step_d * uy
                    ix, iy, ok_h = shadow._to_idx(hx, hy)
                    if np.any(ok_h):
                        ix_h, iy_h, wh = ix[ok_h], iy[ok_h], w_hit[ok_h]
                        c_h, d_h = cols_ok[ok_h], d_ok[ok_h]
                        for ci_v, cj_v, u_v, d_v, w_v in zip(ix_h, iy_h, c_h, d_h, wh):
                            key = (int(ci_v), int(cj_v))
                            if key in tracked_set:
                                skind, sbody, v_row = _seg_kind_at_col(
                                    int(u_v), det["v_bot_arr"], rendered_cam, model_sensor, dyn_ids, static_ids
                                )
                                opt_depth = None
                                if rendered_cam is not None and model_sensor is not None:
                                    shift = round(model_sensor.cam.shutter_px_per_rad_s * rendered_cam["yaw_rate"] * v_row / 96)
                                    sy_m, sx_m = model_sensor._distortion_map[v_row, (int(u_v) - shift) % 128]
                                    rr, cc_px = int(round(float(sy_m))), int(round(float(sx_m)))
                                    z_buf = float(rendered_cam["depth"][rr, cc_px])
                                    opt_depth = round(8.0 * 0.015 / (8.0 - (8.0 - 0.015) * z_buf), 4)
                                rec_w = {
                                    "u": int(u_v),
                                    "v_bot_row": int(v_row),
                                    "est_depth_m": round(float(d_v), 4),
                                    "optical_depth_m": opt_depth,
                                    "w_hit": round(float(w_v), 3),
                                    "seg_kind": skind,
                                    "body_id": sbody,
                                }
                                if step_idx == 0:
                                    step0_writers[key].append(rec_w)
                                    step0_unclamped[key] += float(w_v)
                                else:
                                    step025_writers[key].append(rec_w)
                                    step025_unclamped[key] += float(w_v)
                        np.add.at(shadow.log_odds, (ix_h, iy_h), wh)
                        np.clip(shadow.log_odds, -4.0, 4.5, out=shadow.log_odds)
                    if step_idx == 0:
                        lo_after_step0 = shadow.log_odds.copy()
                    else:
                        lo_after_step025 = shadow.log_odds.copy()

        # Substep 6: Clipped-edge reinforcement (line 327)
        lo_clipped = lo_after_step025.copy()
        if clipped_cols is not None and len(clipped_cols):
            cc = np.asarray(clipped_cols, dtype=np.float64)[::2]
            if len(cc):
                angs_c = proj_yaw - np.arctan((cc - DEFAULT_CX) / DEFAULT_FX)
                r_steps = np.array([0.12, 0.18, 0.24, 0.30], dtype=np.float64)
                cx_r = cam_x + np.cos(angs_c)[:, None] * r_steps[None, :]
                cy_r = cam_y + np.sin(angs_c)[:, None] * r_steps[None, :]
                cc_grid = np.broadcast_to(cc[:, None], cx_r.shape).ravel()
                rs_grid = np.broadcast_to(r_steps[None, :], cx_r.shape).ravel()
                ix_c, iy_c, ok_c = shadow._to_idx(cx_r.ravel(), cy_r.ravel())
                if np.any(ok_c):
                    ix_ok, iy_ok = ix_c[ok_c], iy_c[ok_c]
                    cc_ok, rs_ok = cc_grid[ok_c], rs_grid[ok_c]
                    already_occ = shadow.log_odds[ix_ok, iy_ok] >= 0.40
                    if np.any(already_occ):
                        uo_x, uo_y = ix_ok[already_occ], iy_ok[already_occ]
                        uo_c, uo_r = cc_ok[already_occ], rs_ok[already_occ]
                        for ci_v, cj_v, col_c, r_v in zip(uo_x, uo_y, uo_c, uo_r):
                            key = (int(ci_v), int(cj_v))
                            if key in tracked_set:
                                skind, sbody, v_row = _seg_kind_at_col(
                                    int(col_c), det["v_bot_arr"], rendered_cam, model_sensor, dyn_ids, static_ids
                                )
                                clipped_writers[key].append({
                                    "cc": int(col_c),
                                    "r_step_m": float(r_v),
                                    "v_bot_row": int(v_row),
                                    "seg_kind": skind,
                                    "body_id": sbody,
                                })
                        shadow.log_odds[uo_x, uo_y] = np.minimum(4.5, shadow.log_odds[uo_x, uo_y] + 0.35)
                lo_clipped = shadow.log_odds.copy()

        # Substep 7: Chassis footprint clear (line 338) checks updated self.was_touching = bool(w_left or w_right)
        if not (w_left or w_right):
            fx = proc_pose[0] + shadow._fp_x * cy_p - shadow._fp_y * sy_p
            fy = proc_pose[1] + shadow._fp_x * sy_p + shadow._fp_y * cy_p
            ix, iy, ok = shadow._to_idx(fx, fy)
            if np.any(ok):
                ix, iy = ix[ok], iy[ok]
                non_obs = shadow.log_odds[ix, iy] < 0.25
                shadow.log_odds[ix[non_obs], iy[non_obs]] = np.maximum(
                    -4.0, shadow.log_odds[ix[non_obs], iy[non_obs]] - 0.45
                )

    lo_final = shadow.log_odds.copy()
    max_err = float(np.max(np.abs(lo_final - live_lo_after)))
    if max_err > 1e-5:
        raise RuntimeError(f"Write-provenance parity mismatch at t={now_val}: max_err={max_err}")

    # Build per-tracked-cell exact record (actual writes + why free clearing ran or did not run)
    per_cell: Dict[Tuple[int, int], dict] = {}
    px_proj, py_proj, pyaw_proj, _ = proj_pose
    c_proj, s_proj = math.cos(pyaw_proj), math.sin(pyaw_proj)

    for key in tracked_set:
        ci, cj = key
        cx_m, cy_m = float(shadow.xs[ci]), float(shadow.ys[cj])
        wx_cap, wy_cap = _odom_to_world_at_pose(cx_m, cy_m, proj_pose[:3], true_pose_cap)
        wx_proc, wy_proc = _odom_to_world_at_pose(cx_m, cy_m, proc_pose[:3], true_pose_proc)
        dist_actor_cap = _aabb_distance_2d(wx_cap, wy_cap, actor_aabb_cap) if actor_aabb_cap is not None else None
        dist_actor_proc = _aabb_distance_2d(wx_proc, wy_proc, actor_aabb_proc) if actor_aabb_proc is not None else None
        dist_static = min(_aabb_distance_2d(wx_cap, wy_cap, sb) for sb in static_aabbs) if static_aabbs else None
        actor_in_cap = bool(dist_actor_cap is not None and dist_actor_cap <= 0.5 * shadow.res_m)
        actor_in_proc = bool(dist_actor_proc is not None and dist_actor_proc <= 0.5 * shadow.res_m)
        static_in_cell = bool(dist_static is not None and dist_static <= shadow.res_m)

        dx_e, dy_e = cx_m - px_proj, cy_m - py_proj
        loc_x = c_proj * dx_e + s_proj * dy_e
        loc_y = -s_proj * dx_e + c_proj * dy_e
        u_proj = None
        in_fov = False
        if loc_x > 0.08:
            rel_ang = math.atan2(loc_y, loc_x)
            if abs(rel_ang) <= 0.5 * shadow.cam_hfov_rad:
                u_i = int(round(DEFAULT_CX - DEFAULT_FX * math.tan(rel_ang)))
                if 0 <= u_i < 128:
                    u_proj = u_i
                    in_fov = True
        cell_range_cam_m = math.hypot(
            cx_m - (px_proj + CAM_OFFSET_X_M * c_proj),
            cy_m - (py_proj + CAM_OFFSET_X_M * s_proj),
        )
        proj_seg_kind = None
        if cam_ok and det is not None and u_proj is not None and rendered_cam is not None and model_sensor is not None:
            proj_seg_kind, _, _ = _seg_kind_at_col(u_proj, det["v_bot_arr"], rendered_cam, model_sensor, dyn_ids, static_ids)

        free_d = float(lo_free_cols[ci, cj] - lo_whisker[ci, cj])
        pref_d = float(lo_prefix_free[ci, cj] - lo_free_cols[ci, cj])
        step0_d = float(lo_after_step0[ci, cj] - lo_prefix_free[ci, cj])
        step025_d = float(lo_after_step025[ci, cj] - lo_after_step0[ci, cj])
        clip_d = float(lo_clipped[ci, cj] - lo_after_step025[ci, cj])
        fp_d = float(lo_final[ci, cj] - lo_clipped[ci, cj])

        # Diagnose exact production gating reason whenever strided free_cols did NOT write to this cell
        if not cam_ok:
            if not bool(obs.get("camera_healthy", True)):
                free_reason = "cam_not_healthy"
            elif obs.get("capture_s") is None:
                free_reason = "no_capture"
            elif abs(ir_gyro_y) > 0.25:
                free_reason = f"skipped_high_pitch_rate(|gyro_y|={round(abs(ir_gyro_y),4)}>0.25)"
            elif abs(float(obs.get("capture_s")) - now_val) > 0.055:
                free_reason = "stale_capture"
            else:
                free_reason = "no_new_capture_this_tick"
        elif free_col_hitters[key]:
            free_reason = "wrote_free_col_ray"
        elif not in_fov:
            free_reason = "outside_camera_fov"
        elif n_clip >= 35:
            free_reason = f"free_cols_suppressed_n_clip={n_clip}>=35"
        elif cell_range_cam_m > 1.05:
            free_reason = f"beyond_free_ray_range_1.05m(r={round(cell_range_cam_m,3)}m)"
        elif u_proj in hit_set or u_proj in clip_set:
            free_reason = "projected_col_is_hit_or_clipped"
        elif u_proj is not None and blocked_cols[u_proj]:
            free_reason = "projected_col_blocked_within_3px_of_hit_or_clipped"
        elif u_proj is not None and u_proj in free_set and u_proj not in fc_safe:
            free_reason = "projected_col_free_but_skipped_by_stride_3"
        elif abs(float(lo_whisker[ci, cj]) + 4.0) < 1e-4:
            free_reason = "raster_hit_at_minus4_clamp"
        else:
            free_reason = "between_strided_free_rays"

        per_cell[key] = {
            "lo_before": round(float(lo_before[ci, cj]), 5),
            "lo_after": round(float(lo_final[ci, cj]), 5),
            "decay_delta": round(float(lo_decay[ci, cj] - lo_before[ci, cj]), 5),
            "whisker_delta": round(float(lo_whisker[ci, cj] - lo_decay[ci, cj]), 5),
            "whisker_writes": whisker_writes[key],
            "free_cols_delta": round(free_d, 5),
            "free_cols_wrote": bool(len(free_col_hitters[key]) > 0),
            "free_cols_raster_cols": free_col_hitters[key],
            "free_cols_reason": free_reason,
            "hit_prefix_free_delta": round(pref_d, 5),
            "hit_prefix_free_wrote": bool(len(prefix_free_hitters[key]) > 0),
            "hit_prefix_free_cols": prefix_free_hitters[key],
            "hit_step0_raw_writes": len(step0_writers[key]),
            "hit_step0_distinct_cols": len({w["u"] for w in step0_writers[key]}),
            "hit_step0_unclamped_sum": round(step0_unclamped[key], 4),
            "hit_step0_post_clamp_delta": round(step0_d, 5),
            "hit_step0_writers": step0_writers[key],
            "hit_step025_raw_writes": len(step025_writers[key]),
            "hit_step025_distinct_cols": len({w["u"] for w in step025_writers[key]}),
            "hit_step025_unclamped_sum": round(step025_unclamped[key], 4),
            "hit_step025_post_clamp_delta": round(step025_d, 5),
            "hit_step025_writers": step025_writers[key],
            "clipped_refresh_raw_hits": len(clipped_writers[key]),
            "clipped_refresh_delta": round(clip_d, 5),
            "clipped_refresh_writers": clipped_writers[key],
            "footprint_clear_delta": round(fp_d, 5),
            "cam_ok": cam_ok,
            "in_fov": in_fov,
            "u_proj": u_proj,
            "proj_seg_kind": proj_seg_kind,
            "cell_range_from_cam_m": round(cell_range_cam_m, 4),
            "actor_in_cell_at_cap": actor_in_cap,
            "actor_in_cell_at_proc": actor_in_proc,
            "static_solid_in_cell": static_in_cell,
            "dist_actor_cap_m": round(dist_actor_cap, 4) if dist_actor_cap is not None else None,
            "dist_actor_proc_m": round(dist_actor_proc, 4) if dist_actor_proc is not None else None,
            "dist_static_solid_m": round(dist_static, 4) if dist_static is not None else None,
            "cap_imu_gyro_y": round(cap_gyro_y, 4) if cap_gyro_y is not None else None,
            "proc_imu_gyro_y": round(ir_gyro_y, 4),
        }
    return per_cell


def _run_full_rollout_provenance(
    spec: dict,
    use_capture_pose: bool,
    tracked_cells: List[Tuple[int, int]],
    archived_report: Optional[dict],
) -> dict:
    """Run one complete closed-loop episode and record full per-tick write provenance."""
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")

    w = np.load(CKPT_PATH, allow_pickle=False)
    w_dict = {k: w[k] for k in w.files}

    vis = ev.DualPathwayT4T5Vision()
    conv = ConvOpticalFlowEstimator()
    sb = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon = ev.ObservationIntegrityMonitor()
    occ = CapturePoseOccupancyMap(
        x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03, use_capture_pose=use_capture_pose
    )
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    shadow = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    hist = MotionHistoryBuffer()
    planner = BioCrossingPlanner(
        predictor=PortableBioCrossingPredictor(w_dict, mode="Full_T4T5"),
        mode_name="Full_T4T5",
        total_budget_ms=48.0,
    )

    rendered_by_cap: Dict[float, dict] = {}
    true_pose_by_t: Dict[int, Tuple[float, float, float]] = {}
    actor_aabb_by_t: Dict[int, Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]]] = {}
    imu_gyro_y_by_t: Dict[int, float] = {}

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
    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
    conv_13 = np.zeros(13, dtype=np.float32)

    actions: List[str] = []
    contacts = 0
    goal_reached = False
    last_time_s: Optional[float] = None
    tracked_set = set(tracked_cells)
    tick_records: Dict[Tuple[int, int], List[dict]] = {c: [] for c in tracked_cells}

    with patch.object(RealWorldEnv, "render", render_wrap), build_crossing_env(spec) as sim:
        dyn_ids = {o.body_id for o in sim._dynamic_objs}
        static_ids = set(sim.solids) - dyn_ids
        static_aabbs = [pb.getAABB(b, physicsClientId=sim.client) for b in static_ids]

        for t in range(horizon):
            obs = sim.observe()
            (rx, ry, _), ryaw = sim.pose()
            true_pose_by_t[t] = (float(rx), float(ry), float(ryaw))
            actor_aabb_by_t[t] = pb.getAABB(sim._dynamic_objs[0].body_id, physicsClientId=sim.client) if sim._dynamic_objs else None

            ir = mon.step(obs, imu_enabled=True)
            imu_gyro_y_by_t[t] = float(ir.imu_gyro_y)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                conv_13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                last_cap = cap
            bs = sb.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)

            now_val = float(obs["time_s"])
            dt = 0.05 if last_time_s is None else max(0.0, now_val - last_time_s)
            last_time_s = now_val

            lo_before = occ.log_odds.copy()
            touch_before = bool(occ.was_touching)
            cap_before = occ.last_capture_s
            occ.update(obs, prev, bs, ir, compute_metrics=False)
            lo_after = occ.log_odds.copy()
            cam_ok = (occ.last_capture_s != cap_before)

            proc_key = round(now_val, 6)
            proc_pose = occ.est_pose_by_time[proc_key]
            if cam_ok:
                cap_s_val = float(cap)
                cap_key = round(cap_s_val, 6)
                cap_t_idx = int(round(cap_s_val * 20))
                proj_pose = occ.est_pose_by_time.get(cap_key, proc_pose) if use_capture_pose else proc_pose
                det = _detect_with_vbot(obs, pose_xyy=proj_pose[:3], pitch_rad=proj_pose[3])
                rendered_cam = rendered_by_cap.get(cap_key)
                cap_aabb = actor_aabb_by_t.get(cap_t_idx, actor_aabb_by_t[t])
                cap_true = true_pose_by_t.get(cap_t_idx, true_pose_by_t[t])
                cap_gy = imu_gyro_y_by_t.get(cap_t_idx)
            else:
                cap_key = round(float(cap), 6) if cap is not None else None
                cap_t_idx = int(round(float(cap) * 20)) if cap is not None else None
                proj_pose = proc_pose
                det = None
                rendered_cam = rendered_by_cap.get(cap_key) if cap_key is not None else None
                cap_aabb = actor_aabb_by_t.get(cap_t_idx, actor_aabb_by_t[t]) if cap_t_idx is not None else actor_aabb_by_t[t]
                cap_true = true_pose_by_t.get(cap_t_idx, true_pose_by_t[t]) if cap_t_idx is not None else true_pose_by_t[t]
                cap_gy = imu_gyro_y_by_t.get(cap_t_idx) if cap_t_idx is not None else None

            cell_prov = _shadow_update_with_provenance(
                shadow=shadow,
                lo_before=lo_before,
                obs=obs,
                prev_action=prev,
                proc_pose=proc_pose,
                proj_pose=proj_pose,
                was_touching_before=touch_before,
                cam_ok=cam_ok,
                dt=dt,
                now_val=now_val,
                det=det,
                rendered_cam=rendered_cam,
                model_sensor=sim._sensor_model,
                dyn_ids=dyn_ids,
                static_ids=static_ids,
                tracked_set=tracked_set,
                live_lo_after=lo_after,
                ir_gyro_y=float(ir.imu_gyro_y),
                cap_gyro_y=cap_gy,
                actor_aabb_proc=actor_aabb_by_t[t],
                true_pose_proc=true_pose_by_t[t],
                actor_aabb_cap=cap_aabb,
                true_pose_cap=cap_true,
                static_aabbs=static_aabbs,
            )
            st_mat = occ.cell_states(now_val)
            for key in tracked_cells:
                rec = cell_prov[key]
                rec["tick"] = t
                rec["time_s"] = round(now_val, 6)
                rec["capture_time_s"] = cap_key
                rec["capture_tick"] = cap_t_idx
                rec["state_after"] = int(st_mat[key[0], key[1]])
                lo_obs_val = float(occ.last_obs_s[key[0], key[1]])
                rec["age_s"] = round(now_val - lo_obs_val, 4) if math.isfinite(lo_obs_val) else None
                tick_records[key].append(rec)

            ipm = ev.estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if ir.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
            }
            roi = compute_goal_corridor_roi(occ, goal_xy, now=now_val)
            shared = extract_shared_base_state(obs, occ, roi, vo, ipm, ir)
            hist.update(cap, bool(ir.camera_healthy), np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None, conv_13 if last_cap is not None else None, float(ir.imu_gyro_z), float(occ.speed))
            sv = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)["Full_T4T5"]
            act, _rsn = planner.step(obs, occ, bs, ir, vo, goal_xy, prev_action=prev, ipm_out=ipm, state_vec=sv, deadline_ms=float("inf"))

            actions.append(act)
            sim.step(act)
            prev = act
            ev_s = sim.evaluator()
            contacts += int(ev_s["body_contact_events"])
            if math.hypot(goal_xy[0] - float(ev_s["x_m"]), goal_xy[1] - float(ev_s["y_m"])) <= float(spec["goal_tol_m"]) and int(ev_s["body_contact_events"]) == 0:
                goal_reached = True
                break

    if (not use_capture_pose) and archived_report is not None:
        exp_acts = [d["action"] for d in archived_report["baseline"]["decisions"]]
        if actions != exp_acts:
            raise RuntimeError(f"Baseline action parity mismatch on {spec['name']}: len {len(actions)} vs {len(exp_acts)}")

    # Summarize write provenance and root causes per tracked cell
    cell_summaries = {}
    for key in tracked_cells:
        rows = tick_records[key]
        k_str = f"[{key[0]},{key[1]}]"
        first_occ_t = next((r["tick"] for r in rows if r["state_after"] == 2), None)
        last_occ_t = max((r["tick"] for r in rows if r["state_after"] == 2), default=None)
        max_lo = max(r["lo_after"] for r in rows)
        hit_ticks = [r["tick"] for r in rows if r["hit_step0_raw_writes"] > 0 or r["hit_step025_raw_writes"] > 0]
        max_raw_writes_single_frame = max((r["hit_step0_raw_writes"] + r["hit_step025_raw_writes"]) for r in rows)
        max_distinct_cols_single_frame = max(len({w["u"] for w in (r["hit_step0_writers"] + r["hit_step025_writers"])}) for r in rows)
        total_raw_hit_writes = sum(r["hit_step0_raw_writes"] + r["hit_step025_raw_writes"] for r in rows)
        total_unclamped_hit_sum = sum(r["hit_step0_unclamped_sum"] + r["hit_step025_unclamped_sum"] for r in rows)
        total_clip_refreshes = sum(1 for r in rows if r["clipped_refresh_delta"] > 0.0)
        total_clip_delta = sum(r["clipped_refresh_delta"] for r in rows)
        total_free_col_writes = sum(1 for r in rows if r["free_cols_wrote"])
        total_prefix_free_writes = sum(1 for r in rows if r["hit_prefix_free_wrote"])
        total_fp_clears = sum(1 for r in rows if r["footprint_clear_delta"] < 0.0)
        writer_kinds = Counter(w["seg_kind"] for r in rows for w in (r["hit_step0_writers"] + r["hit_step025_writers"]))
        occ_no_actor_ticks = [
            r["tick"] for r in rows
            if r["state_after"] == 2 and (not r["actor_in_cell_at_cap"]) and (not r["static_solid_in_cell"])
        ]
        # Free-col skip reasons strictly while cell was state==2 and not overlapping current actor/static solid
        skip_reasons_while_occ = Counter(
            r["free_cols_reason"] for r in rows
            if r["state_after"] == 2 and r["cam_ok"] and (not r["free_cols_wrote"])
        )
        # Check whether cell was seen FREE *without* actor overlap on an applied camera frame after first_occ_t
        actual_free_writes_after_first_occ = [
            r["tick"] for r in rows
            if first_occ_t is not None and r["tick"] > first_occ_t and r["cam_ok"]
            and (r["free_cols_wrote"] or r["hit_prefix_free_wrote"]) and (not r["actor_in_cell_at_cap"])
        ]
        in_fov_cam_ticks_after_first_occ = [
            r["tick"] for r in rows
            if first_occ_t is not None and r["tick"] > first_occ_t and r["cam_ok"] and r["in_fov"]
        ]
        out_of_fov_cam_ticks_after_first_occ = [
            r["tick"] for r in rows
            if first_occ_t is not None and r["tick"] > first_occ_t and r["cam_ok"] and (not r["in_fov"])
        ]
        ever_actor_in_cell = any(r["actor_in_cell_at_cap"] or r["actor_in_cell_at_proc"] for r in rows)
        ever_static_in_cell = any(r["static_solid_in_cell"] for r in rows)
        cell_summaries[k_str] = {
            "cell": [key[0], key[1]],
            "ever_occupied_state2": first_occ_t is not None,
            "first_occ_tick": first_occ_t,
            "last_occ_tick": last_occ_t,
            "final_state": rows[-1]["state_after"],
            "final_lo": rows[-1]["lo_after"],
            "max_lo": round(max_lo, 5),
            "ever_actor_overlapped_cell": ever_actor_in_cell,
            "ever_static_solid_overlapped_cell": ever_static_in_cell,
            "hit_insertion_ticks": hit_ticks,
            "writer_seg_kinds": dict(writer_kinds),
            "max_raw_hit_writes_one_capture": max_raw_writes_single_frame,
            "max_distinct_cols_one_capture": max_distinct_cols_single_frame,
            "total_raw_hit_writes": total_raw_hit_writes,
            "total_unclamped_hit_sum": round(total_unclamped_hit_sum, 4),
            "total_clipped_refresh_ticks": total_clip_refreshes,
            "total_clipped_refresh_delta": round(total_clip_delta, 5),
            "total_actual_free_col_writes": total_free_col_writes,
            "total_actual_prefix_free_writes": total_prefix_free_writes,
            "total_actual_footprint_clears": total_fp_clears,
            "occupied_ticks_without_actor_or_static": len(occ_no_actor_ticks),
            "actual_free_writes_after_first_occ_no_actor": actual_free_writes_after_first_occ,
            "in_fov_cam_ticks_after_first_occ": len(in_fov_cam_ticks_after_first_occ),
            "out_of_fov_cam_ticks_after_first_occ": len(out_of_fov_cam_ticks_after_first_occ),
            "cam_free_skip_reasons_while_occ": dict(skip_reasons_while_occ),
            "ticks": rows,
        }

    return {
        "mode": "CapturePose" if use_capture_pose else "Baseline",
        "baseline_parity_verified": (not use_capture_pose) and (archived_report is not None),
        "ticks_run": len(actions),
        "goal_reached": goal_reached,
        "contacts": contacts,
        "cells": cell_summaries,
    }


def _classify_cause(csum: dict, div_tick: int) -> dict:
    """Classify verified mechanisms from write provenance without hardcoding."""
    if not csum["ever_occupied_state2"]:
        return {
            "categories": ["never_occupied_state2"],
            "note": "Cell remained free/unknown (lo diverged via free_cols or remained below 0.40).",
        }
    rows = csum["ticks"]
    first_t = csum["first_occ_tick"]
    r_first = rows[first_t]
    causes = []
    # 1. Incorrect fresh hit placement
    if r_first["hit_step0_raw_writes"] + r_first["hit_step025_raw_writes"] > 0:
        if (not r_first["actor_in_cell_at_cap"]) and (not r_first["static_solid_in_cell"]):
            causes.append("1_incorrect_fresh_hit_placement")
    # 2. Repeated evidence reinforcement
    if csum["max_raw_hit_writes_one_capture"] > 1 or csum["total_clipped_refresh_ticks"] > 0:
        causes.append("2_repeated_evidence_reinforcement")
    # 3. Insufficient legitimate clearing
    if csum["total_actual_free_col_writes"] + csum["total_actual_prefix_free_writes"] > 0 or any(
        k in csum["cam_free_skip_reasons_while_occ"]
        for k in (
            "projected_col_blocked_within_3px_of_hit_or_clipped",
            "projected_col_free_but_skipped_by_stride_3",
            "between_strided_free_rays",
        )
    ) or any("beyond_free_ray_range" in k for k in csum["cam_free_skip_reasons_while_occ"]):
        causes.append("3_insufficient_legitimate_clearing")
    # 4. Loss of observability
    if csum["out_of_fov_cam_ticks_after_first_occ"] > 0:
        causes.append("4_loss_of_observability_outside_fov")
    # 5. Correct static occupancy
    w_kinds = csum["writer_seg_kinds"]
    if w_kinds.get("static", 0) > 0 or csum["ever_static_solid_overlapped_cell"]:
        causes.append("5_correct_static_occupancy_or_static_wall")
    if len(causes) > 1:
        causes.append("6_multiple_interacting_mechanisms")
    return {"categories": causes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    vp_rows = {r["name"]: r for r in json.loads((CLR_RUN / "veto_pixels.json").read_text(encoding="utf-8"))}
    div_cases = json.loads((DIV_RUN / "per_case_divergence.json").read_text(encoding="utf-8"))
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in manifest["val"]}

    out = ev.ROOT / "runs" / ("write-provenance-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=True)
    archive_source(out)
    (out / "command.txt").write_text("Set-Location D:\\rover\n.\\rover-python.ps1 VIGIL_NEURO_FINAL\\e4_occupancy_write_provenance.py\n", encoding="utf-8")

    case_reports = []
    summary_lines = [f"run_dir={out.relative_to(ev.ROOT).as_posix()}"]

    for d_case in div_cases:
        name = d_case["name"]
        spec = by_name[name]
        archived = json.loads((CLR_RUN / f"{name}.json").read_text(encoding="utf-8"))
        veto_cells = [tuple(c["index"]) for c in vp_rows[name]["cells"]]
        tracked = []
        for c in NAMED_CELLS_BY_CASE[name] + veto_cells:
            if c not in tracked:
                tracked.append(c)

        base_res = _run_full_rollout_provenance(spec, use_capture_pose=False, tracked_cells=tracked, archived_report=archived)
        cap_res = _run_full_rollout_provenance(spec, use_capture_pose=True, tracked_cells=tracked, archived_report=None)

        div_t = d_case["first_map_divergence"]["first_map_div_tick"]
        classifications = {
            "Baseline": {k: _classify_cause(v, div_t) for k, v in base_res["cells"].items()},
            "CapturePose": {k: _classify_cause(v, div_t) for k, v in cap_res["cells"].items()},
        }
        case_reports.append({
            "name": name,
            "veto_tick_baseline": archived["baseline"]["target"],
            "first_map_div_tick": div_t,
            "first_action_div_tick": d_case["first_action_divergence"]["tick"],
            "tracked_cells": [list(c) for c in tracked],
            "veto_cells_baseline": [list(c) for c in veto_cells],
            "Baseline": base_res,
            "CapturePose": cap_res,
            "classifications": classifications,
        })

        # Append concise cell summaries to summary.txt
        summary_lines.append(
            f"=== {name} (base_parity={base_res['baseline_parity_verified']}, veto_t={archived['baseline']['target']}, "
            f"base_G={base_res['goal_reached']}, base_col={base_res['contacts']}, cap_G={cap_res['goal_reached']}, cap_col={cap_res['contacts']}) ==="
        )
        for mode_lbl, m_res in (("Baseline", base_res), ("CapturePose", cap_res)):
            for c_str, cs in m_res["cells"].items():
                cls = classifications[mode_lbl][c_str]["categories"]
                summary_lines.append(
                    f"  [{mode_lbl}] cell={c_str} occ2={cs['ever_occupied_state2']} first_occ_t={cs['first_occ_tick']} "
                    f"last_occ_t={cs['last_occ_tick']} fin=({cs['final_state']},{cs['final_lo']}) max_lo={cs['max_lo']} "
                    f"hits_t={cs['hit_insertion_ticks']} kinds={cs['writer_seg_kinds']} "
                    f"max_1cap_writes={cs['max_raw_hit_writes_one_capture']}(cols={cs['max_distinct_cols_one_capture']}) "
                    f"clip_ref={cs['total_clipped_refresh_ticks']}(+{cs['total_clipped_refresh_delta']}) "
                    f"free_col_writes={cs['total_actual_free_col_writes']} pref_free={cs['total_actual_prefix_free_writes']} "
                    f"out_fov_cam_t={cs['out_of_fov_cam_ticks_after_first_occ']} causes={cls}"
                )

    (out / "write_provenance.json").write_text(json.dumps(case_reports, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    hashes = {p.relative_to(ev.ROOT).as_posix(): ev._sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(str(out))
    for ln in summary_lines:
        print(ln)


if __name__ == "__main__":
    main()
