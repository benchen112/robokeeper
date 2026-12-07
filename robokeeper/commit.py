"""Decide the one arm angle to send per shot.

The Pico (toss_motion_control_USB) takes a single angle per shot: it ignores
commands until it has held the target 3 s and returned to 0. So the keeper
commits once, trading confidence against time:

* **Settled:** commit as soon as the predicted crossing has stopped moving:
  every prediction over the last ``settle_s`` agrees with the latest one
  within ``tolerance_m`` (lateral, and height for a ball in the air), with
  the same ball model (rolling or airborne), enough track behind it, and the
  fit's own lateral uncertainty within ``tolerance_m``.
* **Deadline:** otherwise commit the latest prediction when waiting longer
  would leave the arm too little time: time to the crossing <= the arm's
  travel time to that angle (``move_time_s``, the firmware's motion profile)
  + ``margin_s`` (camera, processing and USB latency, plus slack).

Predictions from too few samples, slow balls (``min_speed_mps``) and balls
not coming toward the goal never commit.
"""

from collections import deque
from dataclasses import dataclass
import math

# toss_motion_control_USB constants.
GEAR_RATIO = 10.0
FIRMWARE_ACCEL_RAD_S2 = 25.0      # outbound motor accel at power-up ("a <rad/s^2>")
FIRMWARE_MAX_ARM_DEG_S = 360.0    # 600 RPM motor at the 10:1 arm ("v <deg/s>")
FIRMWARE_LIMIT_DEG = 65.0  # MAX_ARM_ANGLE_DEG in toss_motion_control_USB.cpp


def move_time_s(arm_deg, motor_accel_rad_s2=FIRMWARE_ACCEL_RAD_S2,
                arm_speed_deg_s=FIRMWARE_MAX_ARM_DEG_S, gear_ratio=GEAR_RATIO):
    """Time for the firmware's trapezoid move from 0 to ``arm_deg`` (seconds).

    Mirrors start_new_move(): the motor turns gear_ratio x the arm angle,
    accelerates at ``motor_accel_rad_s2`` up to the speed cap, and decelerates
    symmetrically.
    """
    distance = abs(math.radians(arm_deg)) * gear_ratio  # motor radians
    if distance == 0:
        return 0.0
    cap = math.radians(arm_speed_deg_s) * gear_ratio
    peak = min(math.sqrt(distance * motor_accel_rad_s2), cap)
    accel_time = peak / motor_accel_rad_s2
    cruise = max(0.0, distance - peak * accel_time)
    return 2 * accel_time + cruise / peak


@dataclass(frozen=True)
class CommitPolicy:
    tolerance_m: float = 0.15     # predictions must agree within this (~0.5 ft)
    settle_s: float = 0.20        # ... for at least this long
    min_predictions: int = 3      # ... over at least this many predictions
    min_samples: int = 6          # track points behind the committed prediction
    margin_s: float = 0.12        # latency + slack on top of the arm's travel time
    min_speed_mps: float = 2.0    # ignore slow or stopped balls
    # Airborne predictions outside this height band are depth noise run through
    # gravity (2026-12-07: -9.5 m and -3.0 m on lofted balls): never aim at them.
    min_height_m: float = -0.15   # below a rolling ball's center = under the floor
    max_height_m: float = 3.0

    def plausible(self, crossing):
        return (crossing.model != "airborne"
                or self.min_height_m <= crossing.height_m <= self.max_height_m)


@dataclass(frozen=True)
class Commit:
    angle_deg: float
    reason: str                   # "settled" or "deadline"
    made_at_s: float              # sample clock
    time_to_cross_s: float
    move_time_s: float
    crossing: object              # the trajectory.Crossing it was aimed at

    @property
    def late_by_s(self):
        """How long after the ball the arm reaches the angle (0 if in time)."""
        return max(0.0, self.move_time_s - self.time_to_cross_s)

    def as_json(self, start):
        c = self.crossing
        return {"angle_deg": round(self.angle_deg, 1), "reason": self.reason,
                "made_at_s": round(self.made_at_s - start, 4),
                "time_to_cross_s": round(self.time_to_cross_s, 3),
                "move_time_s": round(self.move_time_s, 3),
                "late_by_s": round(self.late_by_s, 3),
                "x_m": round(c.x_m, 3), "height_m": round(c.height_m, 3), "model": c.model,
                "x_std_m": round(c.x_std_m, 3), "samples_used": c.samples_used}


class ShotCommitter:
    """Feed every processed pair's latest prediction; returns a Commit once.

    ``aim(crossing) -> angle_deg``; ``travel(angle_deg) -> seconds``.
    """

    def __init__(self, aim, travel=move_time_s, policy=CommitPolicy()):
        self.aim = aim
        self.travel = travel
        self.policy = policy
        self.history = deque(maxlen=120)  # (time, crossing) per new prediction
        self.commit = None

    def update(self, now, crossing):
        """``crossing``: the session's latest prediction (or None). Call every pair."""
        if self.commit is not None or crossing is None:
            return None
        p = self.policy
        if not p.plausible(crossing):
            return None
        if not self.history or self.history[-1][1] is not crossing:
            self.history.append((now, crossing))
        if crossing.samples_used < p.min_samples or crossing.speed_mps < p.min_speed_mps:
            return None
        time_left = crossing.time_s - now
        if time_left <= 0:
            return None
        angle = self.aim(crossing)
        travel = self.travel(angle)
        if self._settled(now, crossing):
            reason = "settled"
        elif time_left <= travel + p.margin_s:
            reason = "deadline"
        else:
            return None
        self.commit = Commit(angle, reason, now, time_left, travel, crossing)
        return self.commit

    def _settled(self, now, latest):
        p = self.policy
        if latest.x_std_m > p.tolerance_m:
            return False
        recent = [c for t, c in self.history if t >= now - p.settle_s - 1e-9]
        older = [t for t, _ in self.history if t < now - p.settle_s + 1e-9]
        if len(recent) < p.min_predictions or not older:
            return False  # not enough predictions, or not watched for settle_s yet
        airborne = latest.model == "airborne"
        return all(c.model == latest.model and abs(c.x_m - latest.x_m) <= p.tolerance_m
                   and (not airborne or abs(c.height_m - latest.height_m) <= p.tolerance_m)
                   for c in recent)
