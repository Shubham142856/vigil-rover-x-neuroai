import unittest

from e4_g2_planner import build_extended_general_lattice
from e4_g41_protocol import HORIZON_TICKS, comparison_candidates


class TestG41Protocol(unittest.TestCase):
    def test_independent_factors(self):
        for bearing in (-0.7, 0.0, 0.7):
            arms = {k: list(comparison_candidates(k, 0.0, bearing)) for k in "ABCD"}
            frozen = build_extended_general_lattice(0.0, bearing)
            self.assertEqual(arms["A"], [(n, tuple(s), tuple(s)) for n, s in frozen])
            self.assertEqual(arms["B"][:len(frozen)], arms["A"])
            for original, common in (("A", "C"), ("B", "D")):
                self.assertEqual([r[:2] for r in arms[original]], [r[:2] for r in arms[common]])
                for _, commands, scored in arms[common]:
                    self.assertEqual(len(scored), HORIZON_TICKS)
                    self.assertEqual(scored[:len(commands)], commands[:HORIZON_TICKS])
                    self.assertEqual(scored[len(commands):], ("brake",) * max(0, HORIZON_TICKS-len(commands)))
            sequences = [seq for _, seq, _ in arms["B"]]
            for duration in {len(seq) for _, seq in frozen}:
                for action in ("forward", "slow"):
                    self.assertIn((action,) * duration, sequences)
