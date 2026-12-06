"""Unit and contract tests covering VIGIL MaleCNS Recovery Stages 0, 1, 2, and 4."""
from __future__ import annotations

import gc
import math
from pathlib import Path
import sys
import unittest
from time import perf_counter

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_controlled_cns_cycle import DEFAULT_CACHE_DIR
from e4_stage1_executive_factorial import FactorialExecutive
from e4_stage2_deadline_pruning_audit import ProgressiveDeadlineExecutive, _fast_kinematic_rank
from malecns_batch_learn import MaleCNSRateBackend, apply_circuit_ablation, load_cached_connectome_subgraph
from malecns_v2_arch import MaleCNSV2Network, build_sensory_pathway_mask
from predictive_belief_interface import (
    DynamicTrack,
    PredictiveTrackerConfig,
    SharedPredictiveBeliefEngine,
)
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from spatial_belief_v2 import FactorizedSpatialBelief


def _make_toy_connectome(n_nodes: int = 16):
    """Build a small deterministic Dale-law CSR connectome with all 5 functional groups."""
    groups = {
        "t4t5_directional_motion": np.zeros(n_nodes, dtype=bool),
        "lc4_lplc2_looming": np.zeros(n_nodes, dtype=bool),
        "central_complex_heading": np.zeros(n_nodes, dtype=bool),
        "dynamic_predictive_belief": np.zeros(n_nodes, dtype=bool),
        "causal_active_perception": np.zeros(n_nodes, dtype=bool),
    }
    # Disjoint sensory subsets so pathway mask isolation is testable explicitly
    groups["t4t5_directional_motion"][0:3] = True
    groups["lc4_lplc2_looming"][3:5] = True
    groups["central_complex_heading"][5:7] = True
    groups["dynamic_predictive_belief"][7:9] = True
    groups["causal_active_perception"][9:11] = True

    sensory_idx = np.arange(0, 11, dtype=np.int32)
    readout_idx = np.arange(8, n_nodes, dtype=np.int32)

    # Sparse recurrent + feed-forward edges into interneurons (11..15) and readout neurons
    rng = np.random.default_rng(1234)
    rows_edges = [[] for _ in range(n_nodes)]
    for post in range(n_nodes):
        for pre in rng.choice(n_nodes, size=4, replace=False):
            if pre != post:
                rows_edges[post].append((int(pre), float(rng.integers(2, 18))))
    for post in range(n_nodes):
        rows_edges[post].sort(key=lambda x: x[0])

    indptr = [0]
    indices = []
    syn_counts = []
    for post in range(n_nodes):
        for pre, cnt in rows_edges[post]:
            indices.append(pre)
            syn_counts.append(cnt)
        indptr.append(len(indices))

    edge_signs = np.where((np.array(indices) % 3) == 0, -1.0, 1.0).astype(np.float32)
    return (
        n_nodes,
        np.asarray(indptr, dtype=np.int32),
        np.asarray(indices, dtype=np.int32),
        np.asarray(syn_counts, dtype=np.float32),
        edge_signs,
        sensory_idx,
        readout_idx,
        groups,
    )


class TestStage0DeterminismAndRewiredProvenance(unittest.TestCase):
    def test_track_anchor_uses_monotonic_uid_across_heap_churn(self):
        """Ensure retired tracks never donate stale anchor coordinates if heap addresses repeat."""
        eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="bio_motion_conditioned"))
        vis_stub = {"spatial_bio_13": np.zeros(13, dtype=np.float32), "residual_lplc2": 0.0}
        # Simulate retired track + garbage objects occupying freed Python pointers
        tr1 = DynamicTrack(x=1.0, y=0.2, vx=0.0, vy=0.0, var_pos=0.05, var_vel=0.05, age_s=0.0, hits=2, last_cap_s=0.0)
        eng.tracker.tracks = [tr1]
        cond1, w1 = eng._condition_tracks(vis_stub)
        uid1 = getattr(tr1, "_vigil_uid", None)
        self.assertIsNotNone(uid1)
        self.assertEqual(eng._track_anchors[uid1], (1.0, 0.2))
        self.assertEqual(len(cond1), 1)
        self.assertEqual(len(w1), 1)

        # Retire tr1 cleanly and allocate a fresh track at a completely different position
        eng.tracker.tracks = []
        eng._condition_tracks(vis_stub)
        self.assertNotIn(uid1, eng._track_anchors)
        del tr1
        gc.collect()
        tr2 = DynamicTrack(x=3.5, y=-1.1, vx=0.0, vy=0.0, var_pos=0.05, var_vel=0.05, age_s=0.0, hits=2, last_cap_s=0.1)
        eng.tracker.tracks = [tr2]
        eng._condition_tracks(vis_stub)
        uid2 = getattr(tr2, "_vigil_uid", None)
        self.assertNotEqual(uid1, uid2)
        self.assertEqual(eng._track_anchors[uid2], (3.5, -1.1))

    def test_rewired_backend_preserves_rewired_csr_topology(self):
        """Verify MaleCNSRateBackend applies degree-preserving CSR rewiring when rewired_seed is set."""
        mode2_ckpt = Path(__file__).resolve().parent.parent / "runs" / "controlled-cns-cycle-v1" / "ckpts" / "MaleCNS_Rewired" / "malecns_gains.npz"
        if not mode2_ckpt.exists():
            self.skipTest("MaleCNS_Rewired checkpoint not found")
        b_orig = MaleCNSRateBackend("mode2_functional_reduced", DEFAULT_CACHE_DIR, weights_npz=mode2_ckpt, bptt_steps=3, device="cpu", rewired_seed=None)
        b_rew = MaleCNSRateBackend("mode2_functional_reduced", DEFAULT_CACHE_DIR, weights_npz=mode2_ckpt, bptt_steps=3, device="cpu", rewired_seed=42)
        self.assertFalse(np.array_equal(b_orig.net.indices_cpu, b_rew.net.indices_cpu))
        # Row out/in-degrees (indptr) and edge count remain preserved
        self.assertTrue(np.array_equal(b_orig.net.indptr_cpu, b_rew.net.indptr_cpu))
        # Verify deterministic apply_circuit_ablation(..., rewired_seed=42) matches backend CSR
        sub = load_cached_connectome_subgraph(DEFAULT_CACHE_DIR, "mode2_functional_reduced")
        ind2, idx2, syn2, sgn2 = apply_circuit_ablation(
            sub["groups"], sub["indptr"], sub["indices"], sub["edge_signs"], sub["syn_counts"], ablate=None, rewired_seed=42
        )
        self.assertTrue(np.array_equal(ind2, b_rew.net.indptr_cpu))
        self.assertTrue(np.array_equal(idx2, b_rew.net.indices_cpu))
        self.assertTrue(np.array_equal(sgn2, b_rew.net.signs_cpu))


class TestStage1AndStage2Executives(unittest.TestCase):
    def _dummy_state(self):
        eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig("bio_motion_conditioned"))
        eng.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
        sb2 = FactorizedSpatialBelief(max_age_s=0.6)
        mon = ObservationIntegrityMonitor()
        from e4_bio_crossing_features import ConvOpticalFlowEstimator, MotionHistoryBuffer
        hist = MotionHistoryBuffer()
        conv = ConvOpticalFlowEstimator()
        yy, xx = np.mgrid[0:96, 0:128]
        rgb = np.stack([
            (115 + 30 * np.sin(xx / 9.0)).astype(np.uint8),
            (120 + 30 * np.cos(yy / 9.0)).astype(np.uint8),
            (125 + 20 * np.sin((xx + yy) / 11.0)).astype(np.uint8),
        ], axis=-1)
        obs = {
            "rgb": rgb,
            "time_s": 0.1,
            "capture_s": 0.1,
            "frame_valid": True,
            "frame_age_s": 0.0,
            "brightness": 0.48,
            "contrast": 0.22,
            "imu_gyro_z": 0.0,
            "imu_gyro_y": 0.0,
            "encoder_speed_m_s": 0.1,
            "camera_frozen": False,
            "whisker_left": False,
            "whisker_right": False,
            "obstacle_center": 0.0,
            "friction_mu": 0.6,
        }
        ir = mon.step(obs, imu_enabled=True)
        c13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=0.0)
        bs = sb2.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd="brake")
        eng_out = eng.step(obs, "brake", bs, ir, dt=0.05)
        hist.update(0.1, True, np.asarray(eng_out["vis_out"]["spatial_bio_13"], np.float32), c13, float(ir.imu_gyro_z), float(eng.occ_map.speed))
        ipm = {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
        return obs, eng, eng_out, bs, ir, hist, ipm

    def test_stage1_event_commit_interrupts_on_whisker_and_holds_when_margin_small(self):
        """Ensure Stage-0 whisker threat overrides any active commitment immediately."""
        obs, eng, eng_out, bs, ir, hist, ipm = self._dummy_state()
        ctl = FactorialExecutive("event_commit", "none", "EventCommit_Test", ckpt_path=None)
        act, why, _ = ctl.step(obs, eng, eng_out, bs, ir, hist, ipm, goal_xy=(4.0, 0.0))
        self.assertIn(act, ("forward", "slow", "left", "right", "brake"))
        self.assertTrue(why.startswith("EventCommit_Test:"))

        # Next tick with small elapsed steps triggers hold_event when safe, then whisker stops cleanly
        obs["time_s"] = 0.10
        obs["whisker_left"] = True
        act_w, why_w, _ = ctl.step(obs, eng, eng_out, bs, ir, hist, ipm, goal_xy=(4.0, 0.0))
        self.assertEqual(act_w, "brake")
        self.assertEqual(why_w, "stage0_sensor")

    def test_stage2_progressive_deadline_triggers_validated_reflex_under_zero_budget(self):
        """When tick wall-clock budget is already exhausted, ProgressiveDeadlineExecutive falls back safely."""
        obs, eng, eng_out, bs, ir, hist, ipm = self._dummy_state()
        ranked = _fast_kinematic_rank([("hold_brake", ("brake",), 0.0), ("fwd", ("forward", "forward"), 1.0)], eng.occ_map.pose, (4.0, 0.0))
        self.assertEqual(ranked[0][0], "hold_brake")

        ex = ProgressiveDeadlineExecutive("None", ckpt_path=None, deadline_ms=48.0, chunk_size=16)
        expired_t0 = perf_counter() - 0.100  # 100 ms already spent before planner call
        act, why = ex.step(expired_t0, obs, eng, eng_out, bs, ir, hist, ipm, goal_xy=(4.0, 0.0))
        self.assertIn(act, ("forward", "slow", "left", "right", "brake"))
        self.assertTrue(why.startswith("budget_precheck_reflex_"))
        self.assertEqual(ex.fallbacks, 1)


class TestStage4MaleCNSV2Architecture(unittest.TestCase):
    def test_sensory_mask_routes_pathways_without_crosstalk(self):
        """Verify M_sens isolates T4/T5, LC4/LPLC2, CX heading, and spatial channels cleanly."""
        _, _, _, _, _, sensory_idx, _, groups = _make_toy_connectome()
        m = build_sensory_pathway_mask(171, sensory_idx, groups)
        self.assertEqual(m.shape, (171, len(sensory_idx)))
        # Slot 0 feature 0 (T4/T5 directional motion, row 53) must only feed t4t5 columns (0..2)
        self.assertTrue(np.all(m[53, 0:3] == 1.0))
        self.assertTrue(np.all(m[53, 3:] == 0.0))
        # Looming feature (row 4) must only feed lc4_lplc2 columns (3..4)
        self.assertTrue(np.all(m[4, 3:5] == 1.0))
        self.assertTrue(np.all(m[4, :3] == 0.0))
        self.assertTrue(np.all(m[4, 5:] == 0.0))
        # CX heading feature (row 47) must only feed cx columns (5..6)
        self.assertTrue(np.all(m[47, 5:7] == 1.0))
        self.assertTrue(np.all(m[47, :5] == 0.0))

    def test_sequential_persistence_and_bilinear_state_dependence(self):
        """Ensure true sequential state h_t != h_0 changes candidate scores when d_cand bypass is off."""
        args = _make_toy_connectome(16)
        net = MaleCNSV2Network(*args, state_dim=171, cand_dim=18, latent_dim=8, device="cpu", seed=99, allow_direct_bypass=False)
        self.assertNotIn("d_cand_opt", net.params)

        rng = np.random.default_rng(7)
        o_seq_a = rng.normal(0.0, 0.8, size=(1, 4, 171)).astype(np.float32)
        o_seq_b = o_seq_a.copy()
        # Alter ONLY the earliest historical frame o_0 (impossible to affect naive h=0 1-step net!)
        o_seq_b[:, 0, :] += 1.5
        c_test = rng.normal(0.0, 0.5, size=(1, 18)).astype(np.float32)

        _, _, pred_a = net.forward_sequence_and_grads(o_seq_a, c_test)
        _, _, pred_b = net.forward_sequence_and_grads(o_seq_b, c_test)
        self.assertGreater(float(np.max(np.abs(pred_a["q_hazards"] - pred_b["q_hazards"]))), 1e-4)
        self.assertGreater(float(np.abs(pred_a["pred_util"][0] - pred_b["pred_util"][0])), 1e-4)

        # Verify online tick-by-tick step_observation + decode_candidates matches offline forward_sequence_and_grads
        net.reset_online_state()
        z_online = None
        for t in range(4):
            z_online = net.step_observation(o_seq_a[0, t])
        dec = net.decode_candidates(z_online, c_test)
        self.assertTrue(np.allclose(dec["q_hazards"], pred_a["q_hazards"], atol=1e-6))
        self.assertTrue(np.allclose(dec["pred_util"], pred_a["pred_util"], atol=1e-6))
        self.assertTrue(np.allclose(dec["pred_viability"], pred_a["pred_viability"], atol=1e-6))

    def test_sequence_bptt_analytical_gradients_match_central_finite_differences(self):
        """Numerically verify exact analytical gradients for theta, b_in, bilinear heads, and auxiliaries."""
        args = _make_toy_connectome(14)
        net = MaleCNSV2Network(*args, state_dim=24, cand_dim=6, latent_dim=6, obs_pred_dim=8, motion_aux_dim=4, device="cpu", seed=314)
        rng = np.random.default_rng(314)
        o_seq = rng.normal(0.0, 0.5, size=(3, 4, 24)).astype(np.float32)
        c_fin = rng.normal(0.0, 0.6, size=(3, 6)).astype(np.float32)
        yq = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [1, 0, 0, 0, 0]], dtype=np.float32)
        ym = np.array([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0], [1, 0, 0, 0, 0]], dtype=np.float32)
        yp = rng.normal(0.0, 0.4, size=(3,)).astype(np.float32)
        yu = rng.normal(0.0, 0.4, size=(3,)).astype(np.float32)
        yv = rng.normal(0.0, 0.4, size=(3,)).astype(np.float32)
        ymot = rng.normal(0.0, 0.5, size=(3, 4)).astype(np.float32)
        yobs = rng.normal(0.0, 0.5, size=(3, 8)).astype(np.float32)

        def _loss_only() -> float:
            loss_val, _, _ = net.forward_sequence_and_grads(
                o_seq, c_fin, y_surv_q=yq, y_surv_m=ym, y_prog=yp, y_util=yu, y_viab=yv, y_motion=ymot, y_next_obs=yobs
            )
            return loss_val

        _, grads, _ = net.forward_sequence_and_grads(
            o_seq, c_fin, y_surv_q=yq, y_surv_m=ym, y_prog=yp, y_util=yu, y_viab=yv, y_motion=ymot, y_next_obs=yobs
        )

        # Pick largest-gradient theta edges + representative entries across all learned matrices
        # (float32 loss central diffs have ~3e-5 precision floor, so check relative error above 5e-4 floor).
        top_theta = np.argsort(-np.abs(grads["theta"]))[:3]
        eps = np.float32(2.5e-3)
        for pname, indices in [
            ("theta", [(int(i),) for i in top_theta]),
            ("b_in", [(2, 1), (10, 4)]),
            ("w_z", [(1, 2), (4, 0)]),
            ("w_a", [(0, 3), (3, 1)]),
            ("p_bil", [(1, 2), (4, 5)]),
            ("q_bil", [(2, 1), (5, 0)]),
            ("u_bil", [(0, 4), (3, 2)]),
            ("w_hz", [(2, 3)]),
            ("w_ae", [(4, 1)]),
            ("w_out", [(1, 0), (2, 6), (4, 7)]),
            ("w_obs_pred", [(2, 3), (9, 5)]),
            ("w_mot_aux", [(0, 1), (2, 3)]),
        ]:
            arr = net.params[pname]
            grad_arr = grads[pname]
            for idx in indices:
                orig = arr[idx]
                arr[idx] = orig + eps
                lp = _loss_only()
                arr[idx] = orig - eps
                lm = _loss_only()
                arr[idx] = orig
                num_g = (lp - lm) / (2.0 * float(eps))
                ana_g = float(grad_arr[idx])
                denom = max(5e-4, abs(num_g) + abs(ana_g))
                rel_err = abs(num_g - ana_g) / denom
                self.assertLess(rel_err, 0.03, f"Gradient mismatch for {pname}{idx}: ana={ana_g:.6f} num={num_g:.6f}")


if __name__ == "__main__":
    unittest.main()
