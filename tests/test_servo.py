import math
import unittest

from robokeeper.servo import ServoArm, arm_angle_deg


class ArmAngleTests(unittest.TestCase):
    def test_rolling_ball_below_the_pivot(self):
        # Shaft 0.3 m up, ball center 0.11 m up: a ball crossing right under it hangs straight down.
        self.assertAlmostEqual(arm_angle_deg(0.0, -0.2, "rolling"), 0.0)
        self.assertAlmostEqual(arm_angle_deg(-0.19, 0.0, "rolling"), -45.0)

    def test_pivot_offset_and_clamp(self):
        self.assertAlmostEqual(arm_angle_deg(0.5, 0.0, "rolling", pivot_x_m=0.5), 0.0)
        # An airborne ball above the shaft is out of reach: clamp to the side.
        self.assertEqual(arm_angle_deg(0.3, 0.6, "airborne"), 90.0)
        self.assertEqual(arm_angle_deg(2.0, 0.0, "rolling", limit_deg=60), 60.0)

    def test_upright_arm_points_up_at_the_ball(self):
        up = dict(zero="up", pivot_height_m=0.1, ball_radius_m=0.1)
        self.assertAlmostEqual(arm_angle_deg(0.0, 0.5, "airborne", **up), 0.0)
        self.assertAlmostEqual(arm_angle_deg(0.5, 0.5, "airborne", **up), 45.0)
        self.assertAlmostEqual(arm_angle_deg(-0.5, 0.5, "airborne", **up), -45.0)
        self.assertAlmostEqual(arm_angle_deg(0.5, 0.0, "rolling", **up), 90.0)  # flat, to the right
        with self.assertRaises(ValueError):
            arm_angle_deg(0.5, 0.0, "rolling", zero="sideways")

    def test_flat_flying_ball_is_aimed_at_its_height(self):
        # Fitted as "rolling" (constant height) near the top of a chip's arc:
        # the run that sent +60 instead of ~26 deg (x 0.59 m, height 1.18 m).
        up = dict(zero="up", pivot_height_m=0.052, ball_radius_m=0.105, limit_deg=60)
        angle = arm_angle_deg(0.59, 1.18, "rolling", **up)
        self.assertAlmostEqual(angle, math.degrees(math.atan2(0.59, 1.18 + 0.105 - 0.052)), 6)
        self.assertAlmostEqual(angle, 25.6, delta=0.1)
        self.assertEqual(angle, arm_angle_deg(0.59, 1.18, "airborne", **up))

    def test_ball_predicted_below_ground_is_aimed_on_the_ground(self):
        # A chip whose arc crosses the plane below the floor bounced first.
        self.assertAlmostEqual(arm_angle_deg(0.3, -0.8, "airborne"),
                               arm_angle_deg(0.3, 0.0, "rolling"))

    def test_dry_run_servo_tracks_requested_angle(self):
        arm = ServoArm(dry_run=True, limit_deg=80)
        arm.move(120)
        self.assertEqual(arm.angle, 80)
        arm.center()
        self.assertEqual(arm.angle, 0)
        arm.close()


if __name__ == "__main__":
    unittest.main()
