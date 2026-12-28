import unittest
from fractions import Fraction as F

from roboheard_lab.core import (
    active_distribution,
    aec_floor,
    array_noise_variance,
    attributed_error,
    attribution_accuracy,
    audio_error,
    expected_extra_speakers,
    fov_coverage,
    fusion_census,
    fusion_error,
    fusion_gain,
    hours_per_participant,
    latency_budget_frontier,
    occlusion_breakeven,
    overlap_probability,
    overlap_with_robot,
    session_minutes,
    speech_time_overlap_share,
    streaming_error,
    streaming_latency,
    visible_probability,
)

BASE = dict(k=3, p=F(1, 4), q=F(1, 5), e0=F(1, 10), a=F(1, 5), b=F(3, 10))


class TestOverlap(unittest.TestCase):
    def test_distribution_sums_to_one(self):
        for k in range(1, 8):
            self.assertEqual(sum(active_distribution(k, F(1, 4))), 1)

    def test_overlap_grows_with_speakers(self):
        vals = [overlap_probability(k, F(1, 4)) for k in range(2, 7)]
        self.assertEqual(vals, sorted(vals))
        self.assertEqual(vals[0], F(1, 16))
        self.assertEqual(vals[-1], F(1909, 4096))

    def test_speech_time_share_exceeds_frame_share(self):
        # conditioning on speech inflates the reported overlap rate
        self.assertEqual(speech_time_overlap_share(3, F(1, 4)), F(10, 37))
        self.assertGreater(speech_time_overlap_share(3, F(1, 4)),
                           overlap_probability(3, F(1, 4)))

    def test_expected_extra(self):
        self.assertEqual(expected_extra_speakers(3, F(1, 4)), F(11, 64))
        self.assertEqual(expected_extra_speakers(1, F(1, 2)), 0)

    def test_robot_voice_adds_overlap(self):
        self.assertEqual(overlap_with_robot(3, F(1, 4), F(1, 5)), F(77, 320))
        self.assertGreater(overlap_with_robot(3, F(1, 4), F(1, 5)),
                           overlap_probability(3, F(1, 4)))
        # silent robot reduces to human-only overlap
        self.assertEqual(overlap_with_robot(3, F(1, 4), F(0)),
                         overlap_probability(3, F(1, 4)))


class TestErrorAndFusion(unittest.TestCase):
    def test_audio_error_exact(self):
        self.assertEqual(audio_error(**BASE), F(203, 925))

    def test_perfect_aec_floor(self):
        # cancelling the robot echo cannot remove human-human overlap
        self.assertEqual(aec_floor(3, F(1, 4), F(1, 5), F(1, 10),
                                   F(1, 5), F(3, 10)), F(59, 370))
        self.assertGreater(aec_floor(3, F(1, 4), F(1, 5), F(1, 10),
                                     F(1, 5), F(3, 10)), BASE["e0"])

    def test_motion_noise_adds(self):
        self.assertEqual(audio_error(f=F(1, 2), m=F(1, 10), **BASE),
                         F(997, 3700))

    def test_fusion_gain_linear_in_occlusion(self):
        g0 = fusion_gain(3, F(1, 4), F(1, 5), F(3, 4), F(0), F(1, 10))
        g1 = fusion_gain(3, F(1, 4), F(1, 5), F(3, 4), F(1), F(1, 10))
        self.assertEqual(g0, F(33, 740))
        self.assertEqual(g1, F(-1, 10))  # fully occluded: pure confusion

    def test_occlusion_breakeven(self):
        o_star = occlusion_breakeven(3, F(1, 4), F(1, 5), F(3, 4), F(1, 10))
        self.assertEqual(o_star, F(33, 107))
        self.assertEqual(
            fusion_gain(3, F(1, 4), F(1, 5), F(3, 4), o_star, F(1, 10)), 0)

    def test_fusion_error_matches_audio_minus_gain(self):
        o = F(1, 4)
        self.assertEqual(
            fusion_error(g=F(3, 4), o=o, c=F(1, 10), **BASE),
            audio_error(**BASE)
            - fusion_gain(3, F(1, 4), F(1, 5), F(3, 4), o, F(1, 10)))

    def test_no_overlap_no_fusion_value(self):
        # a single speaker: nothing for vision to disambiguate
        self.assertLessEqual(
            fusion_gain(1, F(1, 2), F(1, 5), F(3, 4), F(1, 4), F(1, 10)), 0)

    def test_fusion_census(self):
        wins, ties, losses = fusion_census(
            3, [F(1, 10), F(1, 5), F(1, 4), F(1, 3), F(1, 2)],
            [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)],
            F(1, 5), F(3, 4), F(1, 10))
        self.assertEqual((wins, ties, losses), (10, 0, 15))


class TestArrays(unittest.TestCase):
    def test_independent_noise_averages_down(self):
        self.assertEqual(array_noise_variance(6, F(0)), F(1, 6))

    def test_correlated_noise_floor(self):
        self.assertEqual(array_noise_variance(6, F(1, 5)), F(1, 3))
        self.assertEqual(array_noise_variance(6, F(1)), 1)
        # more microphones cannot beat the correlation floor rho
        self.assertGreater(array_noise_variance(600, F(1, 5)), F(1, 5))

    def test_visible_probability(self):
        self.assertEqual(visible_probability(6, F(1, 2)), F(63, 64))
        # common-mode occlusion caps visibility no matter the cameras
        self.assertEqual(visible_probability(6, F(1, 2), rho=F(1, 4)),
                         F(189, 256))
        self.assertLess(visible_probability(600, F(1, 2), rho=F(1, 4)),
                        F(3, 4))

    def test_fov_coverage(self):
        self.assertEqual(fov_coverage(6, 30), F(1, 2))
        self.assertEqual(fov_coverage(6, 60), 1)
        self.assertEqual(fov_coverage(6, 90), 1)  # capped


class TestAttribution(unittest.TestCase):
    def test_accuracy_decays_with_speakers(self):
        self.assertEqual(attribution_accuracy(2, F(1, 4)), F(4, 5))
        self.assertEqual(attribution_accuracy(6, F(1, 4)), F(4, 9))

    def test_perfect_transcript_bad_attribution(self):
        self.assertEqual(attributed_error(F(0), F(1, 2), F(1, 2)), F(1, 4))
        self.assertEqual(attributed_error(F(1, 5), F(1, 2), F(1, 2)),
                         F(9, 20))


class TestStreaming(unittest.TestCase):
    def test_lookahead_buys_accuracy_with_latency(self):
        self.assertEqual(streaming_error(F(3, 10), F(1), F(0), F(1, 5)),
                         F(1, 2))
        self.assertEqual(streaming_error(F(3, 10), F(1), F(4), F(1, 5)),
                         F(17, 50))
        self.assertEqual(streaming_latency(F(1), F(4), F(1, 5)), F(26, 5))

    def test_smaller_chunk_less_deficit_same_lookahead(self):
        self.assertLess(streaming_error(F(3, 10), F(1, 2), F(1), F(1, 5)),
                        streaming_error(F(3, 10), F(2), F(1), F(1, 5)))

    def test_latency_budget_frontier(self):
        rows = latency_budget_frontier(F(3, 10), F(1), F(1, 5), F(1, 5),
                                       [F(6, 5), F(2), F(3), F(5)])
        self.assertEqual([r[2] for r in rows],
                         [F(1, 2), F(37, 90), F(13, 35), F(41, 120)])
        errors = [r[2] for r in rows]
        self.assertEqual(errors, sorted(errors, reverse=True))


class TestDatasetScale(unittest.TestCase):
    def test_roboheard_scale(self):
        # 62.75 h, 314 sessions, 91 participants (abstract figures)
        self.assertEqual(session_minutes(F(251, 4), 314), F(3765, 314))
        self.assertEqual(hours_per_participant(F(251, 4), 91), F(251, 364))

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            overlap_probability(3, F(3, 2))


if __name__ == "__main__":
    unittest.main()
