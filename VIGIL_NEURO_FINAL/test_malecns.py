"""Unit, Biophysical-Reference, Gradient & Interface Tests for MaleCNS & P0-1 Contract."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse as sp_sparse

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_p01_camera_geometry_audit import (
    CameraExtrinsicContract,
    STABILIZED_SIM_CONTRACT,
    ray_plane_ground_intersection,
)
from malecns_batch_learn import SparseMaleCNSRateNetwork, apply_circuit_ablation
from malecns_interface import (
    EmbodiedMotorIntentAdapter,
    FUNCTIONAL_CIRCUITS,
    SensorObservationAdapter,
    resolution_iv_fractional_factorial,
)
from malecns_lif import (
    ConnectomeLIFSimulator,
    ShiuLIFParams,
    analytic_lif_firing_rate_hz,
    build_effective_csr,
)


class TestCameraExtrinsicContract(unittest.TestCase):
    def test_contract_stabilized_vs_chassis_coupled(self):
        self.assertEqual(STABILIZED_SIM_CONTRACT.effective_pitch_rad(0.1145), 0.0)
        un_stab = CameraExtrinsicContract("chassis_bolted", stabilized_horizon=False)
        self.assertAlmostEqual(un_stab.effective_pitch_rad(0.1145), 0.1145, places=8)

    def test_ray_plane_intersection_matches_trig_to_machine_precision(self):
        z_true = 0.65
        h = STABILIZED_SIM_CONTRACT.cam_height_m
        v_px = STABILIZED_SIM_CONTRACT.cy + STABILIZED_SIM_CONTRACT.fy * np.tan(
            np.arctan2(h, z_true) - STABILIZED_SIM_CONTRACT.cam_tilt_down_rad
        )
        res = ray_plane_ground_intersection(
            STABILIZED_SIM_CONTRACT.cx, float(v_px), (0.0, 0.0, 0.0), 0.0, STABILIZED_SIM_CONTRACT
        )
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[2], z_true, places=11)
        self.assertAlmostEqual(res[1], 0.0, places=12)


class TestShiuLIFReference(unittest.TestCase):
    def test_resting_silence_and_analytic_rate_agreement(self):
        p = ShiuLIFParams(dt_ms=0.5, tau_m_ms=20.0, t_refrac_ms=2.0)
        w = sp_sparse.csr_matrix((2, 2), dtype=np.float32)
        sim = ConnectomeLIFSimulator(w, params=p, device="cpu", batch_size=2)
        for _ in range(40):
            spk, v = sim.step(None)
            self.assertEqual(float(spk.sum()), 0.0)
            self.assertTrue(np.allclose(v, p.v_rest_mv, atol=1e-5))

        # Drive neuron 0 with constant depolarizing current I_eq = 12.0 mV (above 7.0 mV threshold gap)
        i_mv = 12.0
        sim.reset(1)
        spikes = 0
        steps = 2000  # 1000 ms @ 0.5 ms
        ext = np.array([i_mv, 0.0], dtype=np.float32)
        for _ in range(steps):
            spk, _ = sim.step(ext)
            spikes += int(spk[0, 0] > 0.5)
        sim_hz = spikes / 1.0
        ana_hz = analytic_lif_firing_rate_hz(i_mv, p)
        self.assertAlmostEqual(sim_hz, ana_hz, delta=3.0)

    def test_dale_law_sign_depolarizes_vs_hyperpolarizes(self):
        # Neuron 0 (ACh +1) excites neuron 2; Neuron 1 (GABA -1) inhibits neuron 3
        indptr = np.array([0, 0, 0, 1, 2], dtype=np.int32)
        indices = np.array([0, 1], dtype=np.int32)
        counts = np.array([10.0, 10.0], dtype=np.float32)
        signs = np.array([+1.0, -1.0], dtype=np.float32)
        w_csr = build_effective_csr(4, indptr, indices, counts, signs, weight_scale=15.0)
        p = ShiuLIFParams(dt_ms=1.0, delay_steps=1, w_syn_mv=1.0)
        sim = ConnectomeLIFSimulator(w_csr, params=p, device="cpu", batch_size=1)
        # Trigger neurons 0 & 1 simultaneously at step 0
        sim.step(np.array([250.0, 250.0, 0.0, 0.0], dtype=np.float32))
        for _ in range(4):
            _, v = sim.step(None)
        self.assertGreater(float(v[0, 2]), p.v_rest_mv + 0.5)
        self.assertLess(float(v[0, 3]), p.v_rest_mv - 0.5)


class TestSparseBPTTGradientsAndInterface(unittest.TestCase):
    def test_sparse_bptt_gradients_match_central_finite_difference(self):
        rng = np.random.default_rng(19)
        n = 12
        # Connected loop 0..3 sensory -> 4..7 CX/MB -> 8..11 DN/VNC -> 4..7 AN
        rows = [4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9]
        cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 5, 6]
        adj = sp_sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n, n),
        )
        signs = rng.choice([-1.0, 1.0], size=adj.nnz).astype(np.float32)
        counts = rng.integers(3, 50, size=adj.nnz).astype(np.float32)
        net = SparseMaleCNSRateNetwork(
            n_nodes=n,
            indptr=adj.indptr,
            indices=adj.indices,
            syn_counts=counts,
            edge_signs=signs,
            sensory_idx=np.array([0, 1, 2, 3], dtype=np.int32),
            readout_idx=np.array([8, 9, 10, 11], dtype=np.int32),
            cand_mod_idx=np.array([4, 5], dtype=np.int32),
            state_dim=6,
            cand_dim=4,
            bptt_steps=3,
            device="cpu",
            seed=7,
        )
        sn = rng.normal(size=(4, 6)).astype(np.float32)
        cn = rng.normal(size=(4, 4)).astype(np.float32)
        y = np.stack([
            np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
            rng.normal(scale=0.3, size=4).astype(np.float32),
            rng.normal(scale=0.3, size=4).astype(np.float32),
        ], axis=1)

        _, grads, _ = net.forward_and_grads(sn, cn, y)
        eps = 1e-3
        for pname in ("theta", "b_in", "b_cand", "c_out", "d_cand", "bias_out", "h_bias"):
            arr = net.params[pname]
            g_ana = grads[pname]
            flat_len = arr.size
            for k in rng.choice(flat_len, size=min(4, flat_len), replace=False):
                orig = arr.ravel()[k]
                arr.ravel()[k] = orig + eps
                lp, _, _ = net.forward_and_grads(sn, cn, y)
                arr.ravel()[k] = orig - eps
                lm, _, _ = net.forward_and_grads(sn, cn, y)
                arr.ravel()[k] = orig
                g_num = (lp - lm) / (2.0 * eps)
                self.assertAlmostEqual(float(g_ana.ravel()[k]), float(g_num), delta=max(2e-4, 0.03 * abs(g_num)))

    def test_ablation_rewire_oracle_and_motor_adapter(self):
        indptr = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        indices = np.array([1, 2, 3, 0], dtype=np.int32)
        counts = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
        signs = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        groups = {"cx": np.array([False, True, False, False]), "dn": np.array([False, False, False, True])}
        _, _, _, s_abl = apply_circuit_ablation(groups, indptr, indices, signs, counts, ablate="cx")
        # Edges touching node 1 (rows=0->1 and 1->2) should be zeroed without touching canonical `signs`
        self.assertTrue(np.all(signs == 1.0))
        self.assertEqual(float(s_abl[0]), 0.0)
        self.assertEqual(float(s_abl[1]), 0.0)
        self.assertEqual(float(s_abl[3]), 1.0)

        # Differential-drive kinematic symmetry check
        mot = EmbodiedMotorIntentAdapter()
        v_fwd, w_fwd = mot.differential_drive_kinematics(5.0, 5.0)
        self.assertGreater(float(v_fwd), 0.1)
        self.assertAlmostEqual(float(w_fwd), 0.0, places=9)
        v_turn, w_turn = mot.differential_drive_kinematics(-3.0, 3.0)
        self.assertAlmostEqual(float(v_turn), 0.0, places=9)
        self.assertGreater(float(w_turn), 0.5)

        # Oracle key rejection guard
        with self.assertRaises(AssertionError):
            SensorObservationAdapter.assert_oracle_free({"time_s": 0.1, "body_contact": False, "true_x_m": 0.5})

        # Resolution-IV fractional factorial covers 16 balanced configs across 8 mechanisms
        ff = resolution_iv_fractional_factorial()
        self.assertEqual(len(ff), 16)
        self.assertTrue(all(ff[0].values()))
        for name in FUNCTIONAL_CIRCUITS:
            self.assertEqual(sum(1 for row in ff if row[name]), 8)


class TestStage6ShadowIntegration(unittest.TestCase):
    def test_shadow_executive_preserves_frozen_actions_with_mode3_cns(self):
        """Run a real PyBullet crossing episode under ShadowProtectedExecutive (zero oracle & zero override)."""
        root = PKG.parent
        cache_dir = root / "data" / "male-cns-v1.0" / "cache"
        manifest_path = root / "runs" / "e4-bio-crossing-20261203-020200" / "manifest.json"
        if not (cache_dir / "mode3_realtime_sub.npz").exists() or not manifest_path.exists():
            self.skipTest("Cached mode3_realtime_sub.npz or manifest.json absent")

        import json
        import e4_bio_crossing_eval as ev
        from e4_bio_crossing_features import (
            ConvOpticalFlowEstimator,
            MotionHistoryBuffer,
            assemble_state_by_mode,
            extract_prefix_candidate_features,
            extract_shared_base_state,
        )
        from e4_bio_crossing_planner import BioCrossingPlanner
        from e4_bio_crossing_worlds import SEALED_SEEDS, build_crossing_env
        from e4_g41_protocol import comparison_candidates
        from malecns_batch_learn import MaleCNSRateBackend
        from malecns_interface import ShadowProtectedExecutive
        from p712_phase_e3_geometry import compute_goal_corridor_roi
        from sensor_occupancy_map import SensorLocalOccupancyMap

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        spec = next(
            s for s in (manifest["val"] + manifest["controls"])
            if s["name"] == "va_alcove_ped__approach_conflict__slate_blue__mL"
        )
        self.assertNotIn(int(spec["seed"]), SEALED_SEEDS)

        backend = MaleCNSRateBackend("mode3_realtime_sub", cache_dir=cache_dir, device="cpu")

        def _run_ticks(use_shadow: bool, n_ticks: int = 25):
            vis = ev.DualPathwayT4T5Vision()
            conv = ConvOpticalFlowEstimator()
            sb = ev.FactorizedSpatialBelief(max_age_s=0.6)
            mon = ev.ObservationIntegrityMonitor()
            occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
            occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
            hist = MotionHistoryBuffer()
            pl = BioCrossingPlanner(predictor=None, mode_name="Planner_Only", total_budget_ms=48.0)
            shadow_exec = ShadowProtectedExecutive(pl, neural_backend=backend) if use_shadow else None
            goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
            prev = "brake"
            last_cap = None
            vo = {
                "raw_lplc2": 0.0,
                "residual_lplc2": 0.0,
                "residual_lc4": 0.0,
                "lateral_imbalance": 0.0,
                "spatial_bio_13": np.zeros(13, dtype=np.float32),
            }
            conv_13 = np.zeros(13, dtype=np.float32)
            out = []
            with build_crossing_env(spec) as sim:
                for _ in range(n_ticks):
                    obs = sim.observe()
                    now_val = float(obs["time_s"])
                    ir = mon.step(obs, imu_enabled=True)
                    cap = obs.get("capture_s")
                    is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
                    if is_fresh:
                        vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                        conv_13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                        last_cap = cap
                    bs = sb.update(
                        obs,
                        delta_yaw_rad=ir.delta_yaw_rad,
                        heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                        action_cmd=prev,
                    )
                    occ.update(obs, prev, bs, ir, compute_metrics=False)
                    ipm = (
                        ev.estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                        if ir.camera_healthy
                        else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
                    )
                    roi = compute_goal_corridor_roi(occ, goal_xy, now=now_val)
                    shared = extract_shared_base_state(obs, occ, roi, vo, ipm, ir)
                    hist.update(
                        cap,
                        bool(ir.camera_healthy),
                        np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                        conv_13 if last_cap is not None else None,
                        float(ir.imu_gyro_z),
                        float(occ.speed),
                    )
                    sv = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)["Full_T4T5"]
                    if shadow_exec is not None:
                        gk = roi["gk"]
                        proto_pairs = list(comparison_candidates("D", gk["yaw_r"], gk["alpha_goal"]))[:4]
                        res_list = occ.evaluate_batch([(nm, sc) for nm, _cmds, sc in proto_pairs], now=now_val)
                        c_rows = extract_prefix_candidate_features(
                            [(nm, cmds, r) for (nm, cmds, _sc), r in zip(proto_pairs, res_list)],
                            occ,
                            roi,
                        )
                        act, rsn, _ = shadow_exec.step_shadow(
                            obs, occ, bs, ir, vo, goal_xy, prev, sv, cand_matrix=c_rows, ipm_out=ipm, deadline_ms=float("inf")
                        )
                    else:
                        act, rsn = pl.step(
                            obs, occ, bs, ir, vo, goal_xy, prev_action=prev, ipm_out=ipm, state_vec=sv, deadline_ms=float("inf")
                        )
                    sim.step(act)
                    prev = act
                    out.append((act, rsn))
            return out, (shadow_exec.shadow_log if shadow_exec is not None else [])

        ref_actions, _ = _run_ticks(use_shadow=False)
        sh_actions, sh_log = _run_ticks(use_shadow=True)
        self.assertEqual(ref_actions, sh_actions)
        self.assertEqual(len(sh_log), 25)
        for entry in sh_log:
            self.assertEqual(entry["backend"], "mode3_realtime_sub")
            self.assertTrue(all(np.isfinite(entry["p_risk"])))
            self.assertTrue(np.isfinite(entry["v_intent"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
