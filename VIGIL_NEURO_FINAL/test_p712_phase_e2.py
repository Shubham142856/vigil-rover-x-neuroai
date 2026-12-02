import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pybullet as pb

import p712_phase_e1_eval as ev
from p712_phase_e1_report import build_phase_e1_report, historical_results
from p712_phase_e1_worlds import make_discriminative_gate_world
from p712_phase_e2 import Experiment, VARIANTS, obs_digest


class EvidenceTests(TestCase):
    def test_every_scored_gate_pair_shares_initial_observations(self):
        manifest = ev.discriminative_gate_manifest()
        for left, right in zip(manifest[::2],manifest[1::2]):
            self.assertEqual(left["seed"],right["seed"])
            with ev._spawn_sim(left) as a, ev._spawn_sim(right) as b:
                self.assertEqual(obs_digest(a.observe()),obs_digest(b.observe()))

    def test_no_visible_gate_cannot_receive_credit_from_forward_progress(self):
        ev._init_worker("runs/p712-phase-d/weights_cond_D.npz","runs/p712-phase-e/weights_phase_e_rec.npz")
        variant = VARIANTS[1]
        with make_discriminative_gate_world(variant,897100) as sim, make_discriminative_gate_world(variant,897100) as neutral:
            pb.removeBody(neutral.solids.pop(),physicsClientId=neutral.client)
            exp=Experiment(sim,neutral,"fixed",False)
            def no_evidence(t,obs):
                Experiment.prepare(exp,t,obs)
                exp.mask.fill(False)
                return False
            with patch.object(exp,"prepare",side_effect=no_evidence), patch.object(ev,"_fov_sees_gate_box",return_value=False):
                row=ev.run_e1_episode("Fixed_Blind_Right",dict(variant=variant,seed=897100,
                    scenario="ambiguous_flank_gate",backend="gate",horizon=200),experiment=exp)
            self.assertTrue(row["collision_free_goal_completion"])
            self.assertFalse(row["observed_reveal"])
            self.assertFalse(row["geometric_line_of_sight"])

    def test_historical_summary_counts_raw_goals(self):
        panel="factorial_confirm_e"
        name="Factorial_B_Exp_NoCausal"
        raw=json.loads(Path("runs/p712-phase-e1",panel+".json").read_text())["raw_rows"][name]
        self.assertEqual(historical_results()[panel][name]["goals"],sum(int(r["collision_free_goal_completion"]) for r in raw))

    def test_generated_report_agrees_with_ledger(self):
        with TemporaryDirectory() as temp, patch("p712_phase_e1_report.DESTINATION",Path(temp)):
            build_phase_e1_report()
            root=Path(temp)
            report=(root/"PHASE_E1_CORRECTION.md").read_text()
            ledger=json.loads((root/"historical_correction.json").read_text())
            for panel, data in ledger.items():
                section=report.split("## "+panel+"\n")[1].split("## ")[0]
                for name, r in data.items():
                    self.assertIn(f"| {name} | {r['goals']}/{r['episodes']} | {r['collision_episodes']} | {r['collision_events']} |",section)
