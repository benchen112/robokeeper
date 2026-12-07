import math
import time
import unittest
from types import SimpleNamespace

from live_keeper import LiveKeeper
from robokeeper.commit import CommitPolicy, ShotCommitter, move_time_s
from robokeeper.trajectory import Crossing

STEP = 1 / 60


def crossing(time_s, x=0.5, height=0.0, model="rolling", x_std=0.02, samples=12, speed=10.0):
    return Crossing(time_s=time_s, time_to_cross_s=0.0, x_m=x, height_m=height, x_std_m=x_std,
                    velocity_mps=(0.0, 0.0, -speed), speed_mps=speed, model=model,
                    samples_used=samples)


def run(committer, predictions, start=0.0):
    """Feed one prediction per frame; returns (frame index, commit) or (None, None)."""
    for i, c in enumerate(predictions):
        commit = committer.update(start + i * STEP, c)
        if commit:
            return i, commit
    return None, None


class MoveTimeTests(unittest.TestCase):
    def test_triangle_profile(self):
        # 30 deg arm = 5.236 motor rad at 100 rad/s^2: peak sqrt(523.6) < 62.8 cap.
        self.assertAlmostEqual(move_time_s(30, 100), 2 * math.sqrt(math.radians(30) * 10 / 100), 6)

    def test_speed_cap_adds_cruise(self):
        d = math.radians(72) * 10
        cap = math.radians(360) * 10
        expected = 2 * cap / 500 + (d - cap * cap / 500) / cap
        self.assertAlmostEqual(move_time_s(72, 500), expected, 6)
        self.assertEqual(move_time_s(0), 0.0)
        self.assertAlmostEqual(move_time_s(-40, 200), move_time_s(40, 200))


class ShotCommitterTests(unittest.TestCase):
    def committer(self, **policy):
        return ShotCommitter(aim=lambda c: 20.0 if c.x_m > 0 else -20.0,
                             travel=lambda angle: 0.3, policy=CommitPolicy(**policy))

    def test_steady_prediction_commits_early_once(self):
        c = self.committer()
        i, commit = run(c, [crossing(2.0) for _ in range(60)])
        self.assertEqual(commit.reason, "settled")
        self.assertAlmostEqual(i * STEP, 0.2, delta=2 * STEP)  # after settle_s
        self.assertEqual(commit.angle_deg, 20.0)
        self.assertIsNone(c.update(1.0, crossing(2.0, x=-1.0)))  # never a second angle

    def test_drifting_prediction_waits_for_the_deadline(self):
        c = self.committer()
        drift = [crossing(1.0, x=-0.5 + 0.03 * i) for i in range(60)]  # 1.8 m/s drift
        i, commit = run(c, drift)
        self.assertEqual(commit.reason, "deadline")
        # Latest moment: 0.3 s travel + 0.12 s margin before the crossing at 1.0 s.
        self.assertAlmostEqual(commit.time_to_cross_s, 0.42, delta=STEP)
        self.assertEqual(commit.crossing, drift[i])
        self.assertEqual(commit.late_by_s, 0.0)

    def test_a_late_commit_says_by_how_much(self):
        c = self.committer()
        _, commit = run(c, [crossing(0.25, x=0.03 * i) for i in range(10)])
        self.assertAlmostEqual(commit.late_by_s, 0.3 - commit.time_to_cross_s, 6)
        self.assertGreater(commit.late_by_s, 0)

    def test_model_switch_restarts_the_settle(self):
        c = self.committer()
        frames = ([crossing(3.0) for _ in range(10)]
                  + [crossing(3.0, height=0.8, model="airborne") for _ in range(30)])
        i, commit = run(c, frames)
        self.assertEqual(commit.crossing.model, "airborne")
        self.assertGreaterEqual(i * STEP, 10 * STEP + 0.2 - 1e-9)

    def test_negative_margin_still_commits_small_angles(self):
        # 0.3 s travel - 0.5 s margin < 0: commit min_lead_s before the crossing, not never.
        c = self.committer(margin_s=-0.5)
        i, commit = run(c, [crossing(1.0, x=-0.5 + 0.03 * k) for k in range(60)])
        self.assertEqual(commit.reason, "deadline")
        self.assertTrue(0 < commit.time_to_cross_s <= 0.05)

    def test_airborne_height_must_settle_too(self):
        c = self.committer()
        rising = [crossing(1.0, height=0.1 * i, model="airborne") for i in range(40)]
        _, commit = run(c, rising)
        self.assertEqual(commit.reason, "deadline")

    def test_unsure_short_or_slow_tracks_never_commit_early(self):
        for bad in ({"x_std": 0.5}, {"samples": 5}, {"speed": 1.0}):
            c = self.committer()
            i, commit = run(c, [crossing(3.0, **bad) for _ in range(60)])
            self.assertIsNone(commit, bad)

    def test_lost_track_still_commits_at_the_deadline(self):
        c = self.committer()
        last = crossing(0.8, x=-0.5)
        frames = [crossing(0.8, x=-0.5 + 0.05 * i) for i in range(5)] + [last] * 60
        i, commit = run(c, frames)
        self.assertEqual(commit.crossing.x_m, last.x_m)
        self.assertGreater(commit.time_to_cross_s, 0.3)

    def test_a_repeated_old_prediction_is_not_new_evidence(self):
        c = self.committer()
        stale = crossing(3.0)  # track lost: the session keeps its last prediction
        _, commit = run(c, [stale] * 60)
        self.assertIsNone(commit)

    def test_no_commit_after_the_crossing(self):
        c = self.committer()
        self.assertIsNone(c.update(2.0, crossing(1.9)))


class FakePico:
    def __init__(self):
        self.sent, self.state, self.dry_run = [], "unknown", False

    def move(self, angle):
        self.sent.append(angle)


class LiveKeeperPicoTests(unittest.TestCase):
    def test_sends_one_angle_per_kick_and_waits_for_the_return(self):
        keeper = LiveKeeper.__new__(LiveKeeper)
        keeper.pico, keeper.pico_busy_until = FakePico(), 0.0
        keeper.args = SimpleNamespace(servo_x_m=0.0, servo_height_m=0.05, ball_radius_m=0.105,
                                      arm_zero="up",
                                      servo_limit_deg=72.0, pico_accel=300, pico_speed=360,
                                      commit_tolerance_ft=0.5, commit_settle_s=0.2,
                                      commit_margin_s=0.12, commit_min_samples=6)
        keeper.committer = ShotCommitter(keeper._aim, keeper._arm_travel_s, keeper.commit_policy())
        session = SimpleNamespace(start=0.0, prediction=None)
        for i in range(60):
            session.prediction = (crossing(2.0, x=0.4, height=0.8, model="airborne"), {})
            keeper._commit_shot(session, i * STEP)
        self.assertEqual(len(keeper.pico.sent), 1)
        # Arm standing up from a pivot 5 cm up, pointing at the ball 0.905 m up.
        self.assertAlmostEqual(keeper.pico.sent[0], math.degrees(math.atan2(0.4, 0.905 - 0.05)), 3)
        self.assertFalse(keeper.pico_ready())  # out, holding 3 s, then returning
        keeper.pico.state = "DONE"
        self.assertTrue(keeper.pico_ready())

    def test_aim_when_lost_swings_toward_a_ball_last_seen_in_the_air(self):
        keeper = LiveKeeper.__new__(LiveKeeper)
        keeper.pico, keeper.pico_busy_until = FakePico(), 0.0
        keeper.args = SimpleNamespace(servo_x_m=0.0, servo_height_m=0.05, ball_radius_m=0.105,
                                      arm_zero="up", servo_limit_deg=60.0, pico_accel=30,
                                      pico_speed=360, commit_tolerance_ft=0.5, commit_settle_s=0.2,
                                      commit_margin_s=-0.5, commit_min_samples=4,
                                      aim_when_lost=True, lost_after_s=0.1, lost_min_height_m=0.25)
        keeper.committer = ShotCommitter(keeper._aim, keeper._arm_travel_s, keeper.commit_policy())
        points = [{"t_s": i * STEP, "x_m": 0.4, "height_m": 0.9, "z_m": 4.0} for i in range(6)]
        session = SimpleNamespace(start=0.0, prediction=None, points=points)
        keeper._commit_shot(session, 6 * STEP)  # just lost: wait
        self.assertEqual(keeper.pico.sent, [])
        keeper._commit_shot(session, 5 * STEP + 0.12)
        self.assertEqual(keeper.committer.commit.reason, "lost")
        self.assertAlmostEqual(keeper.pico.sent[0], math.degrees(math.atan2(0.4, 1.005 - 0.05)), 3)
        for point in points:  # a ground ball is never aimed at this way
            point["height_m"] = 0.0
        keeper.committer = ShotCommitter(keeper._aim, keeper._arm_travel_s, keeper.commit_policy())
        keeper._commit_shot(session, 1.0)
        self.assertIsNone(keeper.committer.commit)


if __name__ == "__main__":
    unittest.main()
