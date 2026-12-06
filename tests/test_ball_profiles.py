import math
import unittest

import numpy as np

from robokeeper import HybridBallSegmenter
from robokeeper.balls import BALLS
from robokeeper.live import KickSession
from robokeeper.stereo3d import StereoCalibration
from robokeeper.trajectory import TrajectoryPredictor, _fly_to_plane


def drag_flight(p0, v0, k, gravity, times, step=1e-4):
    """Reference: fine Euler integration of a = -k|v|v + gravity on height."""
    p, v, t, out = np.array(p0, float), np.array(v0, float), 0.0, []
    for target in times:
        while t < target - 1e-12:
            h = min(step, target - t)
            a = -k * np.linalg.norm(v) * v + np.array([0, -gravity, 0])
            p, v, t = p + h * v, v + h * a, t + h
        out.append(p.copy())
    return out


class DragPredictionTests(unittest.TestCase):
    def predict(self, k_true, k_model, gravity, v0=(1.0, 0.0, -18.0)):
        times = np.arange(0, 0.45, 1 / 60)
        predictor = TrajectoryPredictor(min_samples=4, drag_per_m=k_model)
        for t, p in zip(times, drag_flight((0.5, 0.0, 11.0), v0, k_true, gravity, times)):
            predictor.add(t, p)
        crossing = predictor.predict()
        # Where the ball really crosses z = 0.
        fine = np.arange(0, 2, 1e-3)
        path = np.array(drag_flight((0.5, 0.0, 11.0), v0, k_true, gravity, fine))
        i = np.flatnonzero(path[:, 2] <= 0)[0]
        return crossing, fine[i], path[i]

    def test_drag_model_finds_a_dodgeball_rolling_shot(self):
        crossing, t_true, p_true = self.predict(0.04, 0.04, 0.0)
        self.assertEqual(crossing.model, "rolling")
        self.assertAlmostEqual(crossing.time_s, t_true, delta=0.01)
        self.assertAlmostEqual(crossing.x_m, p_true[0], delta=0.02)

    def test_without_drag_a_dodgeball_arrives_later_than_predicted(self):
        crossing, t_true, _ = self.predict(0.04, 0.0, 0.0)
        self.assertLess(crossing.time_s, t_true - 0.02)

    def test_drag_model_finds_a_chip(self):
        crossing, t_true, p_true = self.predict(0.04, 0.04, 9.81, v0=(0.5, 5.0, -13.0))
        self.assertEqual(crossing.model, "airborne")
        self.assertAlmostEqual(crossing.time_s, t_true, delta=0.02)
        self.assertAlmostEqual(crossing.height_m, p_true[1], delta=0.1)

    def test_fly_to_plane_matches_closed_form_for_straight_drag(self):
        k, speed, distance = 0.04, 15.0, 10.0
        t, x, height, _ = _fly_to_plane((0, 0, distance), (0, 0, -speed), 0.0, k, 0.0)
        self.assertAlmostEqual(t, (math.exp(k * distance) - 1) / (k * speed), delta=1e-3)
        self.assertEqual((x, height), (0, 0))

    def test_negative_drag_is_rejected(self):
        with self.assertRaises(ValueError):
            TrajectoryPredictor(drag_per_m=-0.01)

    def test_kick_session_passes_drag_to_its_predictor(self):
        calibration = StereoCalibration(focal_px=1000, cx=640, cy=400, baseline_m=0.3)
        self.assertEqual(KickSession(calibration, drag_per_m=0.04).predictor.drag_per_m, 0.04)
        self.assertEqual(KickSession(calibration).predictor.drag_per_m, 0.0)


class BallProfileTests(unittest.TestCase):
    def test_profiles_have_their_models(self):
        for ball in BALLS.values():
            self.assertTrue(ball.appearance_model_path.is_file(), ball.appearance_model_path)

    def test_soccer_keeps_constant_velocity_and_dodgeball_has_drag(self):
        self.assertEqual(BALLS["soccer"].drag_per_m, 0.0)
        self.assertAlmostEqual(BALLS["dodgeball"].radius_m, 8.25 * 0.0254 / 2, places=3)
        self.assertGreater(BALLS["dodgeball"].drag_per_m, 0.02)

    def test_segmenter_loads_the_requested_model(self):
        gray = (np.random.default_rng(0).random((200, 200)) * 255).astype(np.uint8)
        scores = [HybridBallSegmenter(appearance_model=ball.appearance_model_path)
                  .verifier.score(gray, 100, 100, 15) for ball in BALLS.values()]
        default = HybridBallSegmenter().verifier.score(gray, 100, 100, 15)
        self.assertEqual(default, scores[list(BALLS).index("soccer")])


if __name__ == "__main__":
    unittest.main()
