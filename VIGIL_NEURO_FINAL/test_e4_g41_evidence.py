import unittest

from e4_g41_evidence import bio_channels


class TestMotionEvidence(unittest.TestCase):
    def test_missing_capture_missing_output_and_measured_zero(self):
        zero = {"spatial_bio_13": [0.0] * 13}
        self.assertIsNone(bio_channels(zero, None))
        self.assertIsNone(bio_channels({}, 0.0))
        self.assertEqual(bio_channels(zero, 0.0), [0.0] * 13)
