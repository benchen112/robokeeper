import unittest

import numpy as np

from robokeeper.stereo3d import StereoCalibration, fit_distance_calibration, fit_roll_calibration

FT = 0.3048
TRUE = StereoCalibration(focal_px=860, cx=668, cy=562, baseline_m=0.3, disparity_offset_px=24.3,
                         vertical_offset_px=-51, camera_height_m=0.02)
# A wrong starting calibration, like the 2026-12-05 roll fit.
START = StereoCalibration(focal_px=1263, cx=640, cy=568, baseline_m=0.3, disparity_offset_px=17.5,
                          vertical_offset_px=-48)


def spot(z_ft, x_ft=0.0, radius_m=0.105, calibration=TRUE):
    z, x = z_ft * FT, x_ft * FT
    left, right = calibration.project((x, 0.0, z))
    r = calibration.focal_px * radius_m / z
    return {"z_m": z, "x_m": x, "left": (*left, r), "right": (*right, r)}


class DistanceCalibrationTests(unittest.TestCase):
    def test_recovers_the_true_calibration_from_tape_spots(self):
        spots = [spot(d) for d in (10, 15, 20, 25)] + [spot(25, -3), spot(25, 3)]
        fitted, info = fit_distance_calibration(spots, START, baseline_m=0.3)
        for name in ("focal_px", "cx", "cy", "disparity_offset_px", "vertical_offset_px"):
            self.assertAlmostEqual(getattr(fitted, name), getattr(TRUE, name), delta=0.05, msg=name)
        self.assertAlmostEqual(fitted.camera_height_m, TRUE.camera_height_m, delta=0.002)
        self.assertAlmostEqual(info["baseline_from_sideways_spots_m"], 0.3, delta=0.001)
        self.assertEqual(fitted.method, "tape_distances")

    def test_drops_a_spot_whose_disparity_disagrees(self):
        spots = [spot(d) for d in (10, 15, 20, 25, 30)]
        bad = dict(spots[2], left=(spots[2]["left"][0] + 3, *spots[2]["left"][1:]))
        fitted, info = fit_distance_calibration(spots[:2] + [bad] + spots[3:], START, baseline_m=0.3)
        self.assertEqual([d["z_m"] for d in info["dropped_spots"]], [20 * FT])
        self.assertAlmostEqual(fitted.disparity_offset_px, 24.3, delta=0.05)

    def test_needs_a_range_of_distances(self):
        with self.assertRaises(ValueError):
            fit_distance_calibration([spot(20), spot(22), spot(24)], START)

    def test_roll_refit_can_keep_the_measured_disparity_offset(self):
        # A ball rolling in from 12 m, its fitted radius 1 px too large (as measured).
        pairs = []
        for z in np.linspace(12, 2.5, 40):
            left, right = TRUE.project((0.2, 0.0, z))
            r = TRUE.focal_px * 0.105 / z + 1.0
            pairs.append((left, r, right, r))
        kept, info = fit_roll_calibration(pairs, TRUE, ball_radius_m=0.105, keep_disparity_offset=True)
        refit, _ = fit_roll_calibration(pairs, TRUE, ball_radius_m=0.105)
        self.assertEqual(kept.disparity_offset_px, TRUE.disparity_offset_px)
        self.assertEqual(kept.method, "tape_distances_roll")  # a second roll refit keeps it too
        self.assertEqual(refit.method, "provisional_from_roll")
        self.assertGreater(abs(refit.disparity_offset_px - TRUE.disparity_offset_px), 1.5)
        self.assertAlmostEqual(info["disparity_offset_from_ball_size_px"], refit.disparity_offset_px, delta=0.1)


if __name__ == "__main__":
    unittest.main()
