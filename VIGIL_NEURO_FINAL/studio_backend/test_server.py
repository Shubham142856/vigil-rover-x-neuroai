"""Studio backend: P7.10 parity with/without the telemetry tap, contract shape, and live WebSocket smoke test."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as srv  # noqa: E402


class TestParity(unittest.TestCase):
    def test_tap_does_not_change_p710(self):
        for scene in ("warehouse_forklift_cross", "chicane_slalom"):
            sess = srv.Session(speed=1e6)
            sess.scene_id, sess.seed = scene, srv.SCENES[scene]["seed"]
            frames = []
            sess.publish = lambda m, f=frames: f.append(m)  # noqa: E731
            env_mode = srv.SCENES[scene]["env_mode"]
            ref = srv.pme.run_matched_episode(scene, "lattice_sensor_only", sess.seed, srv.WEIGHTS, env_mode, "parity", max_steps=60,
                                              world_factory=lambda sc, sd: sess._build_world(sc, sd))
            tap = srv.pme.run_matched_episode(scene, "lattice_sensor_only", sess.seed, srv.WEIGHTS, env_mode, "parity", max_steps=60,
                                              world_factory=sess._factory())
            self.assertEqual(ref["actions"], tap["actions"], scene)
            self.assertEqual(ref["x_m"], tap["x_m"], scene)
            self.assertEqual(ref["body_collisions"], tap["body_collisions"], scene)
            tel = [f for f in frames if f["type"] == "telemetry_frame"]
            self.assertEqual(len(tel), 61)  # initial observe + 60 steps
            self.assertEqual([f["action_command"] for f in tel[1:]], [{"f": "forward", "s": "slow", "b": "brake", "l": "left", "r": "right"}[c] for c in tap["actions"]])
            self.assertAlmostEqual(tel[-1]["rover"]["position_pb"][0], tap["x_m"], places=3)
            man = [f for f in frames if f["type"] == "environment_manifest"]
            self.assertEqual(len(man), 1)


class TestContract(unittest.TestCase):
    def test_frame_fields_and_no_fabrication(self):
        sess = srv.Session(speed=1e6)
        frames = []
        sess.publish = lambda m: frames.append(m)  # noqa: E731
        srv.pme.run_matched_episode("warehouse_forklift_cross", "lattice_sensor_only", 75000, srv.WEIGHTS, "real_world", "c", max_steps=12,
                                    world_factory=sess._factory())
        f = [m for m in frames if m["type"] == "telemetry_frame"][-1]
        for k in ("contract_version", "tick", "sim_time_s", "status", "rover", "goal_pb", "goal_distance_m", "action_command", "entities",
                  "observation", "neural", "timing", "evaluator_truth"):
            self.assertIn(k, f)
        self.assertEqual(f["contract_version"], "1.0.0")
        self.assertEqual(f["observation"]["camera_width"], 128)
        self.assertIsNone(f["action_reason"])
        self.assertIsNone(f["rover"]["wheel_angles_rad"])
        self.assertIsNone(f["neural"]["predictive_belief_threat"])
        self.assertIsNotNone(f["observation"]["rgb_jpeg_base64"])
        self.assertEqual(len(f["quaternion_pb"]) if "quaternion_pb" in f else 4, 4)


class TestOracleDemo(unittest.TestCase):
    def test_corridor_clean_through_studio(self):
        sess = srv.Session(speed=1e6)
        sess.scene_id, sess.seed, sess.controller_id = "corridor_pedestrian", 75100, "oracle_dodge_demo"
        frames = []
        sess.publish = lambda m: frames.append(m)  # noqa: E731
        sess._run_oracle()
        self.assertEqual(sess.status, "completed")
        last = [m for m in frames if m["type"] == "telemetry_frame"][-1]
        self.assertTrue(last["goal_reached"])
        self.assertEqual(last["total_contact_events"], 0)

    def test_reset_cycles_dev_seeds(self):
        base = srv.SCENES["night_mode"]["seed"]
        seeds = [(base + (k + 1) % srv.DEV_SEED_SPAN) for k in range(srv.DEV_SEED_SPAN)]
        self.assertTrue(all(base <= s < base + srv.DEV_SEED_SPAN for s in seeds))
        self.assertFalse(any(871072 <= s <= 871095 for s in seeds))


class TestWebSocket(unittest.TestCase):
    def test_handshake_and_commands(self):
        from fastapi.testclient import TestClient
        app = srv.create_app(speed=20.0)
        with TestClient(app) as client:
            self.assertTrue(client.get("/api/v1/health").json()["ok"])
            self.assertIn("warehouse_forklift_cross", client.get("/api/v1/capabilities").json()["supported_scenes"])
            with client.websocket_connect("/ws/telemetry") as ws:
                hs = ws.receive_json()
                self.assertEqual(hs["type"], "handshake")
                ws.send_json({"type": "command", "request_id": "r1", "timestamp_ms": 0, "payload": {"command": "spawn_obstacle", "kind": "cart", "position_pb": [1, 0]}})
                e = ws.receive_json()
                while e["type"] not in ("command_ack", "command_error"):
                    e = ws.receive_json()
                self.assertEqual(e["code"], "UNSUPPORTED_CAPABILITY")
                ws.send_json({"type": "command", "request_id": "r2", "timestamp_ms": 0, "payload": {"command": "start"}})
                seen = set()
                for _ in range(80):
                    m = ws.receive_json()
                    seen.add(m["type"])
                    if m["type"] == "telemetry_frame" and m["tick"] >= 5:
                        break
                self.assertIn("command_ack", seen)
                self.assertIn("environment_manifest", seen)
                self.assertIn("telemetry_frame", seen)
            app.state.sess.stop()


if __name__ == "__main__":
    unittest.main()
