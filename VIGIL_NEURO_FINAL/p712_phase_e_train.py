"""Phase E Task 5: Counterfactual recoverability dataset collection and shared-encoder CUDA training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))


def _check_hidden_probe_visible(sim, cam_poses: np.ndarray, cam_ok: bool) -> np.ndarray:
    """Training-label-only PyBullet ground-truth ray check to hidden corridor probes behind blocker.

    Never exposed to runtime features; strictly used to compute counterfactual recoverability targets.
    """
    import pybullet as pb

    n_cands, n_samp, _ = cam_poses.shape
    out = np.zeros(n_cands, dtype=np.float32)
    if not cam_ok or not hasattr(sim, "solids"):
        return out
    probes = [(0.72, 0.12, 0.10), (0.72, -0.12, 0.10), (0.76, 0.0, 0.10)]
    tan_half = 64.0 / 73.914

    starts = []
    ends = []
    map_cand = []
    for c_idx in range(n_cands):
        for s_idx in range(n_samp):
            cx, cy, yaw = float(cam_poses[c_idx, s_idx, 0]), float(cam_poses[c_idx, s_idx, 1]), float(cam_poses[c_idx, s_idx, 2])
            co, si = math.cos(yaw), math.sin(yaw)
            for px, py, pz in probes:
                dx, dy = px - cx, py - cy
                fwd = dx * co + dy * si
                lat = abs(-dx * si + dy * co)
                if 0.08 < fwd < 1.10 and lat <= tan_half * fwd:
                    starts.append([cx, cy, 0.12])
                    # Stop ray slightly inside target so foreground occluder at x=0.55 intercepts before target x=0.72
                    ends.append([cx + 0.92 * dx, cy + 0.92 * dy, pz])
                    map_cand.append((c_idx, probes.index((px, py, pz))))
    if not starts:
        return out
    rays = pb.rayTestBatch(starts, ends, physicsClientId=sim.client)
    seen_per_cand = [set() for _ in range(n_cands)]
    for (c_idx, p_idx), r in zip(map_cand, rays):
        hit_uid = r[0]
        if hit_uid not in sim.solids:
            seen_per_cand[c_idx].add(p_idx)
    for c_idx, s in enumerate(seen_per_cand):
        out[c_idx] = float(len(s)) / float(len(probes))
    return out


def collect_phase_e_dataset(out_npz: Path, meta_json: Path) -> dict:
    """Collect pair_id-disjoint train_e and val_e counterfactual rollout targets from Phase E worlds."""
    from p712_phase_d_belief import (
        DualPathwayT4T5Vision,
        FactorizedSpatialBelief,
        ObservationIntegrityMonitor,
        ProbabilisticDynamicTracker,
        SectorBelief,
        SensorLocalOccupancyMap,
        estimate_ground_contact_clearance,
        extract_features_v3,
    )
    from p712_phase_d_eval import PortableManeuverEnsemble, encode_maneuver_batch
    from p712_phase_e_causal import compute_fixed_roi, evaluate_causal_candidates, propagate_viewpoints
    from p712_phase_e_collect import build_phase_e_sensing_lattice, make_phase_e_world
    from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner

    weights_path = ROOT / "runs" / "p712-phase-d" / "weights_cond_D.npz"
    arr_d = dict(np.load(weights_path))
    ens = PortableManeuverEnsemble(arr_d, arch_prefix="BioManeuverC", seeds=(7, 17, 27))

    # Strict seed separation: train_e 890100..890115, val_e 891000..891007 (confirm_e uses 892000+)
    specs = []
    for s in range(890100, 890106):
        specs.append(("train_e", f"pair-rbo-{s}", "recoverable_blindspot_obs", "hazard" if s % 2 else "clear", s))
    for s in range(890106, 890110):
        specs.append(("train_e", f"pair-rmb-{s}", "recoverable_moving_blindspot", "hazard" if s % 2 else "clear", s))
    for s in (890110, 890111):
        specs.append(("train_e", f"pair-irr-{s}", "irrecoverable_occlusion", "hazard", s))
        specs.append(("train_e", f"pair-frz-{s}", "camera_freeze", "hazard", s))
        specs.append(("train_e", f"pair-blk-{s}", "persistent_blackout", "hazard", s))
        specs.append(("train_e", f"pair-opn-{s}", "known_free_open", "clear", s))
        specs.append(("train_e", f"pair-uhd-{s}", "uncertain_heading", "hazard", s))

    for s in range(891000, 891004):
        specs.append(("val_e", f"pair-val-rbo-{s}", "recoverable_blindspot_obs", "hazard" if s % 2 else "clear", s))
    for s in (891004, 891005):
        specs.append(("val_e", f"pair-val-rmb-{s}", "recoverable_moving_blindspot", "clear" if s % 2 else "hazard", s))
        specs.append(("val_e", f"pair-val-irr-{s}", "irrecoverable_occlusion", "hazard", s))
        specs.append(("val_e", f"pair-val-frz-{s}", "camera_freeze", "hazard", s))
        specs.append(("val_e", f"pair-val-opn-{s}", "known_free_open", "clear", s))

    splits_out: Dict[str, List[np.ndarray]] = {"train_e_emb": [], "train_e_m": [], "train_e_sc": [], "train_e_yrec": [], "train_e_ydu": [],
                                               "val_e_emb": [], "val_e_m": [], "val_e_sc": [], "val_e_yrec": [], "val_e_ydu": []}
    pair_splits: Dict[str, set] = {}

    for split_name, pair_id, regime, variant, seed in specs:
        pair_splits.setdefault(pair_id, set()).add(split_name)
        side = 1 if seed % 2 else -1
        imu_enabled = regime != "uncertain_heading"
        with make_phase_e_world(regime, variant=variant, seed=seed, hidden_side=side) as sim:
            vis = DualPathwayT4T5Vision()
            sb1 = SectorBelief(max_age_s=0.6)
            sb2 = FactorizedSpatialBelief(max_age_s=0.6)
            mon = ObservationIntegrityMonitor()
            occ = SensorLocalOccupancyMap()
            tracker = ProbabilisticDynamicTracker()
            planner = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))

            seq_buf = np.zeros((24, 53), dtype=np.float32)
            prev = "brake"
            last_cap = None
            vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
            lstate = None

            for t in range(44):
                obs = sim.observe()
                irep = mon.step(obs, imu_enabled=imu_enabled)
                cap = obs.get("capture_s")
                if irep.camera_healthy and cap is not None and cap != last_cap:
                    vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                    last_cap = cap
                s1 = sb1.update(obs)
                s2 = sb2.update(
                    obs,
                    delta_yaw_rad=irep.delta_yaw_rad,
                    heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                    res_motion_cols=vo.get("col_flow"),
                    action_cmd=prev,
                )
                occ.update(obs, prev, s2, irep, compute_metrics=False)
                ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {
                    "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
                }
                f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
                sp13 = np.asarray(vo.get("spatial_bio_13", np.zeros(13)), dtype=np.float32)
                tk16 = tracker.step(obs, occ, irep, 0.05)
                feat53 = np.concatenate([np.asarray(f24, dtype=np.float32), sp13, np.asarray(tk16, dtype=np.float32)], axis=0)
                seq_buf = np.roll(seq_buf, shift=-1, axis=0)
                seq_buf[-1] = feat53

                if t in (2, 6, 12, 20, 30):
                    lat = build_phase_e_sensing_lattice(float(occ.pose[2]))
                    ev = occ.evaluate_batch(lat, now=float(obs["time_s"]))
                    causal_gt = evaluate_causal_candidates(ev, occ, s2, irep, mode="causal_voi")
                    roi = compute_fixed_roi(occ, float(obs["time_s"]))

                    # Compute shared 340-dim Phase D embedding once per replan
                    embs = ens.encode_once(seq_buf)
                    emb_mean = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                    m_vecs = encode_maneuver_batch([sq for _nm, sq, _r in ev]).astype(np.float32)

                    seqs = [sq for _nm, sq, _r in ev]
                    true_pos, true_yaw = sim.pose()
                    cand_cams = propagate_viewpoints((true_pos[0], true_pos[1], true_yaw), sim.speed, seqs, sample_fracs=(0.45, 0.75, 1.0))
                    brake_cam = propagate_viewpoints((true_pos[0], true_pos[1], true_yaw), sim.speed, [("brake",) * 4], sample_fracs=(1.0,))
                    cam_ok = bool(irep.camera_healthy)
                    probe_vis = _check_hidden_probe_visible(sim, cand_cams, cam_ok)
                    brake_probe = _check_hidden_probe_visible(sim, brake_cam, cam_ok)[0]
                    true_reveal = np.maximum(0.0, probe_vis - brake_probe)

                    sc_rows = np.empty((len(ev), 6), dtype=np.float32)
                    y_rec = np.zeros(len(ev), dtype=np.float32)
                    y_du = np.zeros(len(ev), dtype=np.float32)
                    for i, (nm, sq, res) in enumerate(ev):
                        safe_f = 1.0 if res["safe"] else 0.0
                        sc_rows[i] = [
                            safe_f,
                            float(res["progress_x_m"]),
                            float(res["terminal_y_m"]),
                            min(0.30, float(res["min_clearance_m"])),
                            1.0 if cam_ok else 0.0,
                            1.0 if roi["forward_blocked"] else 0.0,
                        ]
                        cg = causal_gt[nm]
                        # Ground-truth counterfactual label combines PyBullet behind-baffle ray reveal & safe sensor G_t
                        du_comb = float(np.clip(0.55 * float(cg["g_t"]) + 0.45 * float(true_reveal[i]), 0.0, 1.0)) if (safe_f > 0.5 and cam_ok) else 0.0
                        if regime in ("camera_freeze", "persistent_blackout", "irrecoverable_occlusion", "known_free_open"):
                            du_comb = 0.0
                        y_du[i] = du_comb
                        y_rec[i] = 1.0 if (safe_f > 0.5 and cam_ok and du_comb >= 0.14 and float(cg["voi"]) >= 0.08) else 0.0

                    splits_out[f"{split_name}_emb"].append(emb_mean[None, :].repeat(len(ev), axis=0))
                    splits_out[f"{split_name}_m"].append(m_vecs)
                    splits_out[f"{split_name}_sc"].append(sc_rows)
                    splits_out[f"{split_name}_yrec"].append(y_rec)
                    splits_out[f"{split_name}_ydu"].append(y_du)

                act, _ = planner.step(
                    obs,
                    occ,
                    s2,
                    irep,
                    vo,
                    prev_action=prev,
                    extra_candidates=build_phase_e_sensing_lattice(float(occ.pose[2])),
                    causal_scorer=lambda e, o, b, ir, _v, _m: evaluate_causal_candidates(e, o, b, ir, mode="causal_voi"),
                )
                mon.record_action(act, not irep.camera_healthy)
                sim.step(act)
                prev = act

    if any(len(s) != 1 for s in pair_splits.values()):
        raise AssertionError("Pair split leakage detected!")

    packed = {
        "train_emb": np.concatenate(splits_out["train_e_emb"], axis=0),
        "train_m": np.concatenate(splits_out["train_e_m"], axis=0),
        "train_sc": np.concatenate(splits_out["train_e_sc"], axis=0),
        "train_yrec": np.concatenate(splits_out["train_e_yrec"], axis=0),
        "train_ydu": np.concatenate(splits_out["train_e_ydu"], axis=0),
        "val_emb": np.concatenate(splits_out["val_e_emb"], axis=0),
        "val_m": np.concatenate(splits_out["val_e_m"], axis=0),
        "val_sc": np.concatenate(splits_out["val_e_sc"], axis=0),
        "val_yrec": np.concatenate(splits_out["val_e_yrec"], axis=0),
        "val_ydu": np.concatenate(splits_out["val_e_ydu"], axis=0),
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **packed)
    summary = {
        "train_rows": int(packed["train_yrec"].shape[0]),
        "train_pos_rec": int(np.sum(packed["train_yrec"] > 0.5)),
        "val_rows": int(packed["val_yrec"].shape[0]),
        "val_pos_rec": int(np.sum(packed["val_yrec"] > 0.5)),
        "pair_ids": len(pair_splits),
        "pair_split_leakage": 0,
        "npz_sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
    }
    meta_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_recoverability_head_cuda(data_npz: Path, weights_out: Path, summary_json: Path, epochs: int = 35) -> dict:
    """Train compact shared-encoder recoverability & delta_u MLP on RTX 4050 CUDA."""
    import torch
    import torch.nn as nn

    d = np.load(data_npz)
    x_tr = np.concatenate([d["train_emb"], d["train_m"], d["train_sc"]], axis=1).astype(np.float32)
    yrec_tr = d["train_yrec"].astype(np.float32)
    ydu_tr = d["train_ydu"].astype(np.float32)

    x_va = np.concatenate([d["val_emb"], d["val_m"], d["val_sc"]], axis=1).astype(np.float32)
    yrec_va = d["val_yrec"].astype(np.float32)
    ydu_va = d["val_ydu"].astype(np.float32)

    mean = x_tr.mean(axis=0)
    std = np.maximum(x_tr.std(axis=0), 1e-4)
    x_tr_n = (x_tr - mean[None, :]) / std[None, :]
    x_va_n = (x_va - mean[None, :]) / std[None, :]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    in_dim = x_tr.shape[1]
    hidden = 96
    net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 2),
    ).to(device)

    pos_rate = max(float(np.mean(yrec_tr)), 1e-3)
    pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device).clamp(max=6.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    mse = nn.SmoothL1Loss()
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)

    tx = torch.from_numpy(x_tr_n).to(device)
    tyr = torch.from_numpy(yrec_tr).to(device)
    tyd = torch.from_numpy(ydu_tr).to(device)
    vx = torch.from_numpy(x_va_n).to(device)

    best_loss = 1e9
    best_state = None
    batch_sz = 256
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(tx.shape[0], device=device)
        for i in range(0, tx.shape[0], batch_sz):
            idx = perm[i : i + batch_sz]
            out = net(tx[idx])
            loss = bce(out[:, 0], tyr[idx]) + 2.5 * mse(torch.sigmoid(out[:, 1]), tyd[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            vo = net(vx)
            v_rec = torch.sigmoid(vo[:, 0]).cpu().numpy()
            v_du = torch.sigmoid(vo[:, 1]).cpu().numpy()
            val_loss = float(np.mean((v_du - ydu_va) ** 2)) + float(np.mean(-(yrec_va * np.log(np.clip(v_rec, 1e-6, 1)) + (1 - yrec_va) * np.log(np.clip(1 - v_rec, 1e-6, 1)))))
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}

    # Compute validation metrics without sklearn dependency
    net.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in best_state.items()})
    net.eval()
    with torch.no_grad():
        vo = net(vx)
        p_val = torch.sigmoid(vo[:, 0]).cpu().numpy()
        du_val = torch.sigmoid(vo[:, 1]).cpu().numpy()

    # Exact average precision on validation recoverability
    order = np.argsort(-p_val)
    ys = yrec_va[order]
    n_pos = max(int(np.sum(ys)), 1)
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    val_ap = float(np.sum(prec * ys) / n_pos)
    val_mae_du = float(np.mean(np.abs(du_val - ydu_va)))

    # Mask verify: when camera_healthy scalar == 0, model output is strictly suppressed downstream,
    # check raw correlation on recoverable positives too
    val_corr = float(np.corrcoef(du_val, ydu_va)[0, 1]) if np.std(du_val) > 1e-6 else 0.0

    # Export portable NumPy weights matching PortableRecoverabilityPredictor (h = relu(x @ w1 + b1) @ w2 + b2)
    np.savez_compressed(
        weights_out,
        rec_feat_mean=mean.astype(np.float32),
        rec_feat_std=std.astype(np.float32),
        rec_w1=best_state["0.weight"].T.astype(np.float32),
        rec_b1=best_state["0.bias"].astype(np.float32),
        rec_w2=best_state["2.weight"].T.astype(np.float32),
        rec_b2=best_state["2.bias"].astype(np.float32),
    )
    res = {
        "device": str(device),
        "epochs": epochs,
        "train_rows": int(x_tr.shape[0]),
        "val_rows": int(x_va.shape[0]),
        "val_rec_ap": round(val_ap, 4),
        "val_du_mae": round(val_mae_du, 4),
        "val_du_corr": round(val_corr, 4),
        "weights_sha256": hashlib.sha256(weights_out.read_bytes()).hexdigest(),
    }
    summary_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--train", action="store_true")
    args = p.parse_args()

    out_dir = ROOT / "runs" / "p712-phase-e"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_npz = out_dir / "phase_e_train_val.npz"
    meta_json = out_dir / "phase_e_collect_summary.json"
    weights_out = out_dir / "weights_phase_e_rec.npz"
    train_json = out_dir / "phase_e_train_summary.json"

    if args.collect:
        print(json.dumps(collect_phase_e_dataset(data_npz, meta_json), indent=2))
    if args.train:
        print(json.dumps(train_recoverability_head_cuda(data_npz, weights_out, train_json), indent=2))


if __name__ == "__main__":
    main()
