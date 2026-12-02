import unittest
import json
from e4_delivery_witness import witness
from p712_phase_e3_eval import ROOT, _load_models


class ObservationDeliveryTests(unittest.TestCase):
    def test_new_captures_after_reveal_reach_monitor(self):
        directory = ROOT / "runs/p712-phase-e3"
        spec = dict(json.loads((directory / "e3_manifests.json").read_text())["confirm_e3"][0])
        spec["horizon"] = 42
        models = _load_models(directory)
        ordinary = witness(spec, models, None)
        actual = witness(spec, models, "actual")
        self.assertIsNotNone(ordinary["first_reveal"])
        self.assertGreater(ordinary["fresh_captures"], 1)
        self.assertEqual(ordinary["wrong_fresh"], 0)
        self.assertTrue(all(r["capture"] == r["native_capture"] for r in ordinary["records"]))
        self.assertEqual(ordinary["records"], actual["records"])

class InterventionTests(unittest.TestCase):
    def test_mask_sham_duplicate_and_restoration(self):
        from copy import deepcopy
        import numpy as np
        from p712_phase_e3_eval import CameraIntervention
        rgb = np.full((96,128,3),100,dtype=np.uint8)
        mask = np.zeros((96,128),bool)
        mask[40:44,60:64] = True
        bg = rgb.copy()
        bg[mask] = 80
        obs = dict(rgb=rgb,capture_s=0.0,frame_valid=True)
        for arm in ("withheld","sustained_withheld","sham"):
            edit = CameraIntervention(arm)
            edit.capture_image(obs,mask,bg,True)
            snapshot = deepcopy(edit)
            image = edit.deliver(obs)["rgb"]
            changed = (image!=rgb).any(axis=2)
            self.assertEqual(changed.sum(),mask.sum())
            self.assertEqual(bool((changed & mask).any()),arm!="sham")
            self.assertIs(edit.deliver(dict(obs,frame_valid=False))["frame_valid"],False)
            next_obs = dict(obs,capture_s=.1)
            edit.capture_image(next_obs,mask,bg,False)
            self.assertEqual(bool(np.any(edit.deliver(next_obs)["rgb"]!=rgb)),arm=="sustained_withheld")
            self.assertTrue(np.array_equal(snapshot.deliver(obs)["rgb"],image))
            snapshot.capture_image(next_obs,mask,bg,False)
            self.assertTrue(np.array_equal(snapshot.deliver(next_obs)["rgb"],edit.deliver(next_obs)["rgb"]))

    def test_freeze_blackout_delay_and_same_content(self):
        import numpy as np
        from unittest.mock import patch
        from p712_phase_e3_eval import make_phase_e3_world
        import p712_phase_e3_eval as ev
        directory = ROOT/"runs/p712-phase-e3"
        spec = dict(json.loads((directory/"e3_manifests.json").read_text())["confirm_e3"][0], horizon=36)
        models = _load_models(directory)
        for fault in ("freeze","drop","delay","constant"):
            def factory(sp):
                sim=make_phase_e3_world(sp)
                sim.fault = fault if fault!="constant" else "none"
                sim.window = (0.1, 9 if fault=="drop" else .6)
                if fault=="constant":
                    sim.render=lambda: np.full((96,128,3),110,dtype=np.uint8)
                return sim
            with patch.object(ev,"make_phase_e3_world",factory):
                result=witness(spec,models,None)
            rows=result["records"]
            self.assertTrue(all(r["native"]==r["delivered"] for r in rows))
            for r in rows:
                if r["valid"]:
                    self.assertAlmostEqual(r["age"],r["tick"]*.05-r["capture"])
            if fault=="freeze":
                self.assertEqual(rows[8]["capture"],rows[5]["capture"])
                self.assertGreater(rows[-1]["capture"],rows[8]["capture"])
            elif fault=="drop":
                self.assertFalse(rows[-1]["healthy"])
            elif fault=="delay":
                self.assertTrue(any(r["delivery"]-r["capture"]>.2 for r in rows if r["valid"]))
            else:
                self.assertGreater(len({r["capture"] for r in rows[3:]}),5)
                self.assertEqual(len({r["delivered"] for r in rows[3:]}),1)

    def test_progress_alone_cannot_credit_reveal(self):
        import p712_phase_e3_eval as ev
        directory=ROOT/"runs/p712-phase-e3"
        spec=dict(json.loads((directory/"e3_manifests.json").read_text())["confirm_e3"][0],track_reveal=False)
        result=ev._run_episode("E_learned_relational",spec,_load_models(directory),deadline_ms=float("inf"))
        self.assertTrue(result["goal"])
        self.assertFalse(result["observed_reveal"])

    def test_freeze_does_not_trigger_extra_motion_measurements(self):
        from unittest.mock import patch
        import p712_phase_e3_eval as ev
        source=ROOT/"runs/p712-phase-e3"
        spec=dict(json.loads((source/"e3_manifests.json").read_text())["confirm_e3"][0], horizon=26)
        build=ev.make_phase_e3_world
        step=ev.DualPathwayT4T5Vision.step
        calls=[]
        def freeze(sp):
            sim=build(sp,fault="freeze")
            sim.window=(.1,.65)
            return sim
        def count(instance,*args,**kwargs):
            calls.append(1)
            return step(instance,*args,**kwargs)
        with patch.object(ev,"make_phase_e3_world",freeze), patch.object(ev.DualPathwayT4T5Vision,"step",count):
            rows=witness(spec,_load_models(source),None)["records"]
        self.assertEqual(len(calls),len({r["capture"] for r in rows if r["healthy"] and r["valid"]}))
