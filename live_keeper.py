#!/usr/bin/env python3
"""Live kick test: press Start on the web page, kick, read the predicted crossing.

The stereo camera runs continuously, but ball tracking only runs between
Start and the result, so the Pi idles cool. After Start, both eyes are
tracked, ball centers are triangulated, and the trajectory predictor keeps
updating where the ball will cross the camera plane. The ball leaves the view
before the plane, so the session ends when the camera clock passes the
predicted crossing time (or after --max-wait-s) and the last prediction is
shown on the page and saved to --runs-dir.

Positions: origin midway between the two lenses, x to the right as seen from
the camera, height up (0 = center of a ball rolling on the ground, with the
provisional calibration), z = perpendicular distance from the camera plane
(the plane through both lenses).

On the Pi (Camarray stereo HAT); exposure is calibrated at startup (see below):

    python3 live_keeper.py
    # open http://<pi-ip>:8000/ and press Start just before kicking

Every flag below can also be changed on the page (Settings): most take effect
before the next kick; the rest restart this program with the new flags.

Add --record to also save each armed kick's processed frames as a replayable
clip in --record-dir (AVI + timestamp CSV, as record_stereo.py writes), for
debugging a kick on the laptop with track_stereo.py or live_keeper.py --video.

Add --servo to aim an arm (SG90 on GPIO18 = header pin 12) at the predicted
crossing: it moves on every new prediction and returns to center afterwards.
Check its direction first with tools/servo_test.py.

Add --pico to block with the goalie arm on the Pico 2 (toss_motion_control_USB
on the Pi's USB). The firmware takes ONE angle per shot (it ignores commands
until it has held 3 s and returned to 0), so the keeper commits once per kick
(robokeeper/commit.py): as soon as the predicted crossing has held still
within --commit-tolerance-ft for --commit-settle-s, or, failing that, at the
last moment the arm can still get there (its travel time from the firmware's
motion profile at --pico-accel, plus --commit-margin-s). At startup the Pi
sets the Pico's acceleration (--pico-accel, rad/s^2) and speed cap and waits
for the Pico to confirm them, so a bad cable or wrong firmware shows up before
the camera starts. --pico-max-deg limits the arm angle (up to the firmware's
65 deg, read from its banner). The arm pivot is
--servo-x-m / --servo-height-m; with --pico, 0 deg is the arm standing straight
up (--arm-zero), and --arm-plane-z-m is how far in front of the lenses it
sweeps. Check the direction first with
tools/pico_motor_test.py (+ should swing toward the camera's right):

    python3 live_keeper.py --ball dodgeball --pico --pico-accel 300 --pico-max-deg 60 \
        --servo-height-m 0.15 --servo-x-m 0 --arm-plane-z-m 0.10
    python3 live_keeper.py --video <clip>.avi --autostart --no-serve --ball dodgeball --pico-dry-run

Headless (tracking only, for timing on the Pi): no web page, preview or
recording. Press Enter in the terminal to arm a kick (q + Enter to quit); every
new prediction prints the servo angle and crossing point, and each result
prints the per-pair processing times. Run files are still saved to --runs-dir.

Runs are saved in runs/<today>/, or runs/<today>/<n>_<test>/ with --test. After
a kick's result, type the measured crossing (feet) and Enter to label that run,
e.g. "left1 x-4.5 h2.4" -> left1_x-4.5ft_height2.4ft__kick_....json (also
stored in the file as "measured"); a plain Enter arms the next kick. This works
with the web page too (Enter = Start), so --record runs can be labelled.

Ball: --ball picks the ball's appearance model, radius and air drag
(robokeeper/balls.py). The default is the soccer ball; for the red 8.25 in
dodgeball:

    python3 live_keeper.py --headless --ball dodgeball

    python3 live_keeper.py --headless --test chips_left
    python3 live_keeper.py --headless --servo   # also move the arm

With the camera, a fan-header cooler (Pi 5 Active Cooler) runs at full speed
for as long as this runs, then goes back to temperature control (--no-fan to
leave it alone).

Exposure: without --exposure-us, a short calibration at startup picks a fixed
exposure and gain for --target-brightness, metered on the lower 60% of the
image where the ball is (--meter-rows): exposure up to --blur-limit-us
(1000), then gain up to 16, then exposure up to --max-exposure-us. The
settings are kept for the whole run.

Laptop replay of a recorded clip (arms on the first frame, prints the result):

    python3 live_keeper.py --video recordings/stereo/2026-10-06/rolls_from_known_distances/kick_7m_20261006_161256.avi \
        --autostart --no-serve
"""

import argparse
import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from camera_stream import Handler
from robokeeper.balls import BALLS
from robokeeper.trajectory import Crossing
from robokeeper.web_settings import (SettingsParser, command_line, flag_actions, parse_settings,
                                     settings_argv, settings_schema)
from robokeeper.commit import (Commit, FIRMWARE_ACCEL_RAD_S2, FIRMWARE_LIMIT_DEG,
                               FIRMWARE_MAX_ARM_DEG_S, CommitPolicy, ShotCommitter, move_time_s)
from robokeeper.cooler import FanBoost, cpu_temp_c
from robokeeper.exposure import (add_exposure_arguments, check_exposure_arguments,
                                 open_calibrated_camera)
from robokeeper.live import KickSession
from robokeeper.pico_motor import PicoMotor
from robokeeper.run_folders import labelled_path, parse_measurement, session_folder
from robokeeper.servo import ServoArm, arm_angle_deg
from robokeeper.stereo import PreviewBuffer, clip_swaps_eyes, split_stereo
from record_stereo import StereoClip
from robokeeper.stereo3d import StereoCalibration
from track_ball import annotate, load_timestamps
from track_stereo import make_tracker


# Segmenter stages timed per eye-frame (robokeeper/hybrid.py); classifier is part of checks.
STAGES = ("blur", "motion", "floor", "hough", "template", "checks", "classifier", "acquisition")


FT_PER_M = 1 / 0.3048

# Web settings panel (robokeeper/web_settings.py): page sections, in order.
# Flags not listed here still appear, under "Other".
SETTINGS_SECTIONS = (
    ("Goalie arm (Pico)", ["pico", "pico_dry_run", "pico_invert", "pico_accel", "pico_speed",
                           "pico_max_deg", "pico_port"]),
    ("When to send the angle", ["commit_tolerance_ft", "commit_settle_s", "commit_min_samples",
                                "commit_margin_s", "aim_when_lost", "lost_after_s",
                                "lost_min_height_m"]),
    ("Arm geometry", ["servo_x_m", "servo_height_m", "arm_plane_z_m", "arm_zero"]),
    ("Ball and tracking", ["ball", "ball_radius_m", "drag_per_m", "appearance_model",
                           "no_appearance_verifier", "min_ball_row", "any_height", "max_gap_s",
                           "max_wait_s"]),
    ("Runs and recording", ["test", "record", "runs_dir", "record_dir", "record_quality"]),
    ("Camera and exposure", ["calibration", "camera_num", "eye_width", "eye_height", "fps",
                             "swap_eyes", "exposure_us", "gain", "target_brightness",
                             "blur_limit_us", "max_exposure_us", "meter_rows", "auto_exposure",
                             "tuning_file"]),
    ("Hobby servo (instead of the Pico)", ["servo", "servo_dry_run", "servo_pin", "servo_min_us",
                                           "servo_max_us", "servo_invert", "servo_limit_deg",
                                           "servo_return_s"]),
    ("Page and performance", ["preview_fps", "armed_preview_fps", "opencv_threads",
                              "sequential_eyes", "no_fan"]),
    ("Replay", ["video", "timestamps", "autostart"]),
)
# Applied between kicks without a restart (LiveKeeper.apply_settings); any
# other flag restarts live_keeper.py with the new command line.
LIVE_SETTINGS = frozenset({
    "pico_invert", "pico_accel", "pico_speed", "pico_max_deg",
    "commit_tolerance_ft", "commit_settle_s", "commit_min_samples", "commit_margin_s",
    "aim_when_lost", "lost_after_s", "lost_min_height_m",
    "servo_x_m", "servo_height_m", "arm_plane_z_m", "arm_zero", "ball_radius_m",
    "ball", "drag_per_m", "appearance_model", "no_appearance_verifier", "min_ball_row",
    "any_height", "max_gap_s", "max_wait_s",
    "test", "record", "runs_dir", "record_dir", "record_quality",
    "servo_invert", "servo_limit_deg", "servo_return_s",
    "preview_fps", "armed_preview_fps", "opencv_threads", "sequential_eyes"})
TRACKER_SETTINGS = frozenset({"ball", "appearance_model", "no_appearance_verifier",
                              "min_ball_row", "any_height", "max_gap_s"})
# Not offered on the page: they would take the page itself away.
HIDDEN_SETTINGS = frozenset({"headless", "no_serve", "host", "port"})
# Set on a restart from the page: the flags to go back to if the new ones fail
# at startup, and a message for the page.
FALLBACK_ENV = "ROBOKEEPER_FALLBACK_ARGV"
NOTICE_ENV = "ROBOKEEPER_NOTICE"


def m_ft(value, signed=True):
    """'+1.52 m (+4.99 ft)': meters with feet alongside."""
    return f"{value:+.2f} m ({value * FT_PER_M:+.2f} ft)" if signed else \
        f"{value:.2f} m ({value * FT_PER_M:.2f} ft)"


class ReplaySource:
    """A recorded packed stereo clip, read as fast as it is processed."""

    def __init__(self, path, timestamps_path=None):
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise RuntimeError(f"Cannot open video {path}")
        count = round(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        csv = Path(timestamps_path) if timestamps_path else Path(path).with_suffix(".csv")
        fps = self.video.get(cv2.CAP_PROP_FPS) or 60
        self.timestamps = load_timestamps(csv, count) if csv.exists() else [i / fps for i in range(count)]
        self.index = 0
        self.running = True
        self.error = None

    def read(self, previous_sequence):
        ok, frame = self.video.read()
        if not ok or self.index >= len(self.timestamps):
            self.running = False
            return None
        self.index += 1
        timestamp = self.timestamps[self.index - 1]
        # Exposure and gain are unknown in replay; 0 marks them as such.
        return self.index, frame, timestamp, None, {
            "timestamp_source": "recorded", "sensor_timestamp_ns": round(timestamp * 1e9),
            "exposure_us": 0, "analogue_gain": 0.0}

    def close(self):
        self.video.release()


class LiveKeeper:
    def __init__(self, source, calibration, args, servo=None, pico=None):
        self.source = source
        self.servo = servo
        self.pico = pico  # one committed angle per kick (robokeeper/commit.py)
        self.committer = None
        self.pico_busy_until = 0.0  # monotonic time the arm should be back at 0
        self.servo_timer = None
        self.servo_moves = []  # (seconds since Start, angle, predicted seconds to cross)
        self.aimed = None  # the crossing the servo was last pointed at
        self.calibration = calibration
        self.args = args
        self.trackers = self._make_trackers(args)
        # Two threads track the eyes side by side; on the laptop the GIL made that
        # slower than one eye after the other (--sequential-eyes), so compare both.
        self.pool = ThreadPoolExecutor(1 if args.sequential_eyes else 2)
        logging.info("Eyes tracked %s", "one after the other" if args.sequential_eyes else "in 2 threads")
        self.lock = threading.Lock()
        self.session = None
        self.history = deque(maxlen=10)
        self.snapshot = None  # latest (views, results) for the preview thread
        self.trails = [deque(maxlen=30), deque(maxlen=30)]
        self.timings = []
        self.breakdown = []  # per processed pair: frame prep and per-eye stage ms
        self.exposures = []  # (exposure_us, analogue_gain) per processed pair
        self.clip = None
        self.last_run = None  # path of the latest saved run, for labelling it
        # Runs (and --record clips) of this session: <dir>/<today>[/<n>_<test>]/.
        self.runs_folder = session_folder(args.runs_dir, args.test) if args.runs_dir else None
        self.clips_folder = session_folder(args.record_dir, args.test)
        self.encode_pool = ThreadPoolExecutor(2) if args.record else None
        self.skipped = 0
        self.first_ts = self.last_ts = None
        self.error = None
        self.stopping = False
        # Web settings panel: the flags this run was started with, a restart
        # request (new flags), and a message for the page after a restart.
        self.argv = []
        self.restart_argv = None
        self.configuring = False
        self.notice = None
        self.boot = time.time()

    def _make_trackers(self, args):
        min_row = None if args.any_height else (
            args.min_ball_row if args.min_ball_row is not None else round(self.calibration.cy - 100))
        options = SimpleNamespace(detector="hybrid", min_radius=3, max_radius=None,
                                  no_auto_floor=False,
                                  no_appearance_verifier=args.no_appearance_verifier,
                                  appearance_model=args.appearance_model,
                                  moving_camera=False, min_ball_row=min_row,
                                  max_gap_s=args.max_gap_s)
        logging.info("New balls must be centered below row %s; track kept over gaps up to %.2f s",
                     min_row, args.max_gap_s)
        return [make_tracker(options)[0] for _ in range(2)]

    # --- controls (web threads) ---
    def start_kick(self):
        with self.lock:
            if self.session and not self.session.finished:
                return False, "A kick is already armed"
            if self.configuring or self.restart_argv is not None:
                return False, "Settings are being applied"
            for tracker in self.trackers:
                tracker.reset()
            for trail in self.trails:
                trail.clear()
            self.timings, self.exposures, self.breakdown = [], [], []
            self.skipped, self.first_ts, self.last_ts = 0, None, None
            self.session = KickSession(self.calibration, max_wait_s=self.args.max_wait_s,
                                       aim=self._aim, drag_per_m=self.args.drag_per_m,
                                       plane_z=self.args.arm_plane_z_m)
            if self.pico and not self.pico_ready():
                return False, (f"The arm is still out or returning (about "
                               f"{self.pico_busy_until - time.monotonic():.0f} s more)")
            self.servo_moves, self.aimed = [], None
            self.notice = None  # the restart message has been seen by now
            if self.pico:
                self.committer = ShotCommitter(self._aim, self._arm_travel_s, self.commit_policy())
            if self.servo:
                if self.servo_timer:
                    self.servo_timer.cancel()
                self.servo.center()
            if self.args.record:
                self.clips_folder.mkdir(parents=True, exist_ok=True)
                self.clip = StereoClip(self.clips_folder, "kick", {
                    "requested_fps": self.args.fps, "jpeg_quality": self.args.record_quality,
                    "encoder_threads": 2, "keep_mjpg": False,
                    "frames": "only the pairs the live tracker processed, in order"},
                    self.encode_pool)
            logging.info("Armed: kick when ready")
            return True, "armed"

    def _aim(self, crossing):
        return arm_angle_deg(crossing.x_m, crossing.height_m, crossing.model,
                             pivot_x_m=self.args.servo_x_m,
                             pivot_height_m=self.args.servo_height_m,
                             ball_radius_m=self.args.ball_radius_m,
                             limit_deg=self.args.servo_limit_deg, zero=self.args.arm_zero)

    def commit_policy(self):
        a = self.args
        return CommitPolicy(tolerance_m=a.commit_tolerance_ft * 0.3048, settle_s=a.commit_settle_s,
                            margin_s=a.commit_margin_s, min_samples=a.commit_min_samples)

    def _arm_travel_s(self, angle_deg):
        return move_time_s(angle_deg, self.args.pico_accel, self.args.pico_speed)

    def pico_ready(self):
        """True once the arm is back at 0 (the firmware answers Busy until then)."""
        return self.pico.state == "DONE" or time.monotonic() >= self.pico_busy_until

    def _commit_shot(self, session, timestamp):
        """Send the one angle for this kick when the committer decides. Caller holds the lock."""
        if self.committer is None or self.committer.commit is not None:
            return
        crossing = session.prediction[0] if session.prediction else None
        commit = self.committer.update(timestamp, crossing) or self._lost_ball_commit(session, timestamp)
        if commit is None:
            return
        print(f"  >>> COMMIT arm {commit.angle_deg:+6.1f} deg ({commit.reason}) at t "
              f"{timestamp - session.start:6.3f} s, {commit.time_to_cross_s:.3f} s before the crossing "
              f"(arm needs {commit.move_time_s:.3f} s): x {m_ft(commit.crossing.x_m)}, "
              f"height {m_ft(commit.crossing.height_m)}, {commit.crossing.model}", flush=True)
        if commit.late_by_s > 0:
            print(f"  >>> LATE by {commit.late_by_s:.3f} s: the arm gets there after the ball "
                  "(first usable prediction came too close to the crossing)", flush=True)
        try:
            self.pico.move(commit.angle_deg)
        except Exception:  # keep tracking; the run file still records the decision
            logging.exception("Sending the angle to the Pico failed")
        # Out, hold 3 s, back at 11.25 deg/s; plus slack for the return's ramps.
        self.pico_busy_until = (time.monotonic() + commit.move_time_s + 3.0
                                + abs(commit.angle_deg) / 11.25 + 1.0)

    def _lost_ball_commit(self, session, timestamp):
        """--aim-when-lost: a ball in the air that vanished (out of the top of the view or
        behind the arm) with no prediction: swing toward where it was last seen."""
        a = self.args
        if not getattr(a, "aim_when_lost", False) or session.prediction is not None or len(session.points) < 4:
            return None
        last = session.points[-1]
        if last["height_m"] < a.lost_min_height_m or timestamp - session.start - last["t_s"] < a.lost_after_s:
            return None
        seen = Crossing(time_s=timestamp, time_to_cross_s=0.0, x_m=last["x_m"],
                        height_m=last["height_m"], x_std_m=0.0, velocity_mps=(0.0, 0.0, 0.0),
                        speed_mps=0.0, model="last_seen", samples_used=len(session.points))
        angle = self._aim(seen)
        commit = Commit(angle, "lost", timestamp, 0.0, self._arm_travel_s(angle), seen)
        self.committer.commit = commit
        return commit

    def _point_servo(self, session, timestamp):
        """Move the arm whenever the prediction changes. Caller holds the lock."""
        if session.prediction is None or session.prediction[0] is self.aimed:
            return
        crossing, details = session.prediction
        self.aimed = crossing
        self.servo_moves.append((round(timestamp - session.start, 3), details["servo_deg"],
                                 round(crossing.time_s - timestamp, 3)))
        if self.args.headless:
            print(f"  t {timestamp - session.start:6.3f} s  servo {details['servo_deg']:+6.1f} deg  "
                  f"crossing x {m_ft(details['x_m'])} ±{m_ft(details['x_std_m'], False)}, "
                  f"height {m_ft(details['height_m'])}, in {details['time_to_cross_s']:.3f} s",
                  flush=True)
        if self.servo:
            self.servo.move(details["servo_deg"])

    def _rest_servo(self):
        if self.servo:
            self.servo.center()
            time.sleep(.6)  # let it get there before the pulses stop
            self.servo.relax()

    def apply_settings(self, new, argv):
        """Between kicks, take the LIVE_SETTINGS of ``new`` (parsed and resolved
        flags) without a restart: rebuild the trackers, folders and thread pools
        they feed, and send a new accel or speed to the Pico."""
        with self.lock:
            if self.session and not self.session.finished:
                return False, "Wait for this kick's result first"
            if self.configuring or self.restart_argv is not None:
                return False, "Settings are already being applied"
            self.configuring = True
        try:
            return self._apply_settings(new, argv)
        except (ValueError, RuntimeError, OSError) as exc:
            return False, str(exc)
        finally:
            self.configuring = False

    def _apply_settings(self, new, argv):
        old = self.args
        if self.pico:
            limit = self.pico.firmware_info["limit_deg"]
            if new.pico_max_deg is None:
                new.pico_max_deg = limit
            elif not 0 < new.pico_max_deg <= limit:
                raise ValueError(f"--pico-max-deg {new.pico_max_deg:g}: the Pico firmware allows "
                                 f"up to {limit:g}")
            new.servo_limit_deg = new.pico_max_deg
        runs_folder = session_folder(new.runs_dir, new.test) if new.runs_dir else None
        clips_folder = session_folder(new.record_dir, new.test)
        changed = sorted(k for k in LIVE_SETTINGS if getattr(new, k) != getattr(old, k))
        if self.pico and {"pico_accel", "pico_speed"} & set(changed):
            if not self.pico_ready():
                raise RuntimeError("The arm is still out or returning; apply again once it is back")
            info = self.pico.connect(accel=new.pico_accel, speed=new.pico_speed)
            new.pico_accel, new.pico_speed = info["accel"], info["speed"]
        trackers = self._make_trackers(new) if TRACKER_SETTINGS & set(changed) else None
        with self.lock:
            for key in LIVE_SETTINGS:
                setattr(old, key, getattr(new, key))
            if trackers:
                self.trackers = trackers
            self.runs_folder, self.clips_folder = runs_folder, clips_folder
            if "sequential_eyes" in changed:
                self.pool.shutdown(wait=False)
                self.pool = ThreadPoolExecutor(1 if old.sequential_eyes else 2)
            if old.record and self.encode_pool is None:
                self.encode_pool = ThreadPoolExecutor(2)
            if self.servo:
                self.servo.invert, self.servo.limit_deg = old.servo_invert, old.servo_limit_deg
            if self.pico:
                self.pico.invert, self.pico.limit_deg = old.pico_invert, old.pico_max_deg
            cv2.setNumThreads(old.opencv_threads)
            self.argv = list(argv)
        message = ("Applied: " + ", ".join("--" + k.replace("_", "-") for k in changed)
                   if changed else "Nothing changed")
        logging.info("%s (from the web page)", message)
        return True, message

    def request_restart(self, argv):
        with self.lock:
            if self.session and not self.session.finished:
                return False, "Wait for this kick's result first"
            if self.configuring or self.restart_argv is not None:
                return False, "Settings are already being applied"
            self.restart_argv = list(argv)
        logging.info("Restarting from the web page: %s", command_line("live_keeper.py", argv))
        return True, "Restarting with the new settings"

    def cancel(self):
        with self.lock:
            if not self.session or self.session.finished:
                return False, "Nothing is armed"
            self.session.finish("cancelled")
            self._complete(self.session)
            return True, "cancelled"

    def status(self):
        with self.lock:
            session = self.session
            return {
                "state": session.state if session and not session.finished else "idle",
                "servo": None if not self.servo else {"angle_deg": self.servo.angle,
                                                      "dry_run": self.servo.dry_run},
                "pico": None if not self.pico else {"state": self.pico.state,
                                                    "ready": self.pico_ready(),
                                                    "dry_run": self.pico.dry_run},
                "session": session.summary() if session else None,
                "stats": self._stats(),
                "history": list(self.history),
                "error": self.error or getattr(self.source, "error", None),
                "notice": self.notice,
                "boot": self.boot,
                "restarting": self.restart_argv is not None,
            }

    # --- worker ---
    def _stats(self):
        if not self.timings:
            return None
        span = (self.last_ts - self.first_ts) if self.timings and len(self.timings) > 1 else 0
        exposure, gain = np.array(self.exposures, float).T if self.exposures else ([0], [0])
        return {"pairs_processed": len(self.timings),
                "exposure_us_median": round(float(np.median(exposure))),
                "exposure_us_range": [round(float(np.min(exposure))), round(float(np.max(exposure)))],
                "analogue_gain_median": round(float(np.median(gain)), 2),
                "processed_fps": round((len(self.timings) - 1) / span, 1) if span > 0 else None,
                "pair_ms_p50": round(float(np.percentile(self.timings, 50)), 1),
                "pair_ms_p95": round(float(np.percentile(self.timings, 95)), 1),
                "pair_ms_max": round(float(np.max(self.timings)), 1),
                "camera_frames_skipped": self.skipped,
                "cpu_temp_c": cpu_temp_c()}

    def _complete(self, session):
        """Record a finished session. Caller holds the lock."""
        summary = session.summary()
        summary["stats"] = self._stats()
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        summary["servo_moves"] = list(self.servo_moves)
        commit = self.committer.commit if self.committer else None
        if self.pico:
            summary["commit"] = commit.as_json(session.start) if commit else None
        if self.committer and commit is None:
            logging.info("No angle sent: %s", "no prediction" if not summary["crossing"]
                         else "the ball was not tracked long enough")
        summary["ball"] = {"name": self.args.ball, "radius_m": self.args.ball_radius_m,
                           "drag_per_m": self.args.drag_per_m,
                           "appearance_model": (None if self.args.no_appearance_verifier
                                                else Path(self.args.appearance_model).name)}
        if self.servo and self.args.servo_return_s >= 0:
            self.servo_timer = threading.Timer(self.args.servo_return_s, self._rest_servo)
            self.servo_timer.daemon = True
            self.servo_timer.start()
        clip, self.clip = self.clip, None
        if clip is not None:
            summary["recording"] = clip.avi_path.name
            # Remuxing takes seconds; do it off the tracking and web threads.
            # Not a daemon, so Ctrl+C still waits for the clip to be written.
            threading.Thread(target=self._finish_clip, args=(clip, session.finished)).start()
        self.history.appendleft(summary)
        crossing = summary["crossing"]
        if crossing:
            logging.info("Result (%s): crosses at x %s ±%s, height %s; %d measurements, "
                         "last at z %s", session.finished, m_ft(crossing["x_m"]),
                         m_ft(crossing["x_std_m"], False), m_ft(crossing["height_m"]),
                         summary["measurements"], m_ft(summary["last_measurement"]["z_m"], False))
        else:
            logging.info("Result (%s): no crossing predicted; %d measurements",
                         session.finished, summary["measurements"])
        if summary["calibration_mismatch"]:
            logging.warning("%s", summary["calibration_mismatch"])
        stats = summary["stats"]
        if stats:
            logging.info("Processing: %d pairs at %s pairs/s, %d camera frames skipped; "
                         "per pair %.1f ms median, %.1f p95, %.1f max; CPU %s C",
                         stats["pairs_processed"], stats["processed_fps"],
                         stats["camera_frames_skipped"], stats["pair_ms_p50"],
                         stats["pair_ms_p95"], stats["pair_ms_max"], stats["cpu_temp_c"])
        stages = self._stage_summary()
        for label in ("ball_tracked", "no_ball"):
            if stages and label in stages:
                group = stages[label]
                logging.info("Stages, %s (%d eye-frames), ms mean/p95: %s", label.replace("_", " "),
                             group["eye_frames"], ", ".join(
                                 f"{k} {m:.1f}/{p:.1f}" for k, (m, p) in group["ms_mean_p95"].items()
                                 if p >= .05))
        if stages:
            logging.info("Per pair: frame prep %.1f ms, thread overhead%s %.1f ms",
                         stages["per_pair"]["frame_prep_ms_mean"],
                         "" if self.args.sequential_eyes else " + waiting for the slower eye",
                         stages["per_pair"]["threads_and_slower_eye_wait_ms_mean"])
        if self.runs_folder:
            self.runs_folder.mkdir(parents=True, exist_ok=True)
            path = self.runs_folder / f"kick_{datetime.now():%Y%m%d_%H%M%S}.json"
            # Write then rename, so Ctrl+C mid-save cannot leave an empty run file.
            partial = path.with_suffix(".json.partial")
            partial.write_text(json.dumps({**session.record(), "ball": summary["ball"],
                                           "stats": summary["stats"],
                                           "recording": summary.get("recording"),
                                           "servo_moves": summary["servo_moves"],
                                           "commit": summary.get("commit"),
                                           "arm": {"pivot_x_m": self.args.servo_x_m,
                                                   "pivot_height_m": self.args.servo_height_m,
                                                   "zero": self.args.arm_zero,
                                                   "plane_z_m": self.args.arm_plane_z_m,
                                                   "limit_deg": self.args.servo_limit_deg},
                                           "commit_policy": (vars(self.committer.policy)
                                                             if self.committer else None),
                                           "timings_ms": [round(t, 1) for t in self.timings],
                                           "stage_summary": stages,
                                           "stage_ms": self.breakdown,
                                           "exposure_us": [e for e, _ in self.exposures],
                                           "analogue_gain": [g for _, g in self.exposures]}) + "\n")
            partial.replace(path)
            self.last_run = path
            logging.info("Saved %s", path)
            if self.args.headless or (self.args.record and not self.args.video):
                print("Type the measured crossing to label this run (e.g. left1 x-4.5 h2.4, feet), "
                      "or press Enter to arm the next kick", flush=True)

    def label_last_run(self, text):
        """Rename the latest run to '<label>__kick_....json' and store the measurement in it."""
        with self.lock:
            if self.session and not self.session.finished:
                return "Wait for this kick's result before labelling it"
            path = self.last_run
        if path is None or not path.exists():
            return "No saved run to label yet"
        try:
            label, measured = parse_measurement(text)
        except ValueError as exc:
            return f"{exc}; use e.g. left1 x-4.5 h2.4 (feet)"
        record = json.loads(path.read_text())
        record["measured"] = measured
        target = labelled_path(path, label)
        partial = target.with_suffix(".json.partial")
        partial.write_text(json.dumps(record) + "\n")
        partial.replace(target)
        if target != path:
            path.unlink()
        self.last_run = target
        return f"Labelled {target}"

    @staticmethod
    def _finish_clip(clip, reason):
        try:
            clip.finish(reason)
        except Exception:
            logging.exception("Saving the recording failed; partial files are in %s",
                              clip.avi_path.parent)

    def _track(self, pair):
        tracker, view, timestamp = pair
        tracked = tracker._position is not None  # a ball was being followed coming in
        start = time.perf_counter()
        result = tracker.process(view, timestamp)
        eye = {"ms": round((time.perf_counter() - start) * 1000, 2), "tracked": tracked}
        eye.update((k, round(v, 2)) for k, v in getattr(tracker.segmenter, "stage_ms", {}).items())
        return result, eye

    def _stage_summary(self):
        """Mean and p95 ms per stage, for eye-frames with and without a tracked ball."""
        if not self.breakdown:
            return None
        summary = {}
        eyes = [eye for pair in self.breakdown for eye in pair["eyes"]]
        for label, tracked in (("ball_tracked", True), ("no_ball", False)):
            group = [eye for eye in eyes if eye["tracked"] == tracked]
            if not group:
                continue
            stages = {}
            for stage in STAGES:
                values = np.array([eye.get(stage, 0.) for eye in group])
                stages[stage] = [round(float(values.mean()), 2), round(float(np.percentile(values, 95)), 2)]
            other = np.array([eye["ms"] - sum(eye.get(k, 0.) for k in STAGES if k != "classifier")
                              for eye in group])
            stages["other"] = [round(float(other.mean()), 2), round(float(np.percentile(other, 95)), 2)]
            summary[label] = {"eye_frames": len(group), "ms_mean_p95": stages}
        prep = np.array([pair["prep"] for pair in self.breakdown])
        # Pair time beyond the eyes' own work: the slower eye in 2 threads, both in sequence.
        combine = sum if self.args.sequential_eyes else max
        wait = np.array([pair["pair"] - combine(eye["ms"] for eye in pair["eyes"]) for pair in self.breakdown])
        summary["per_pair"] = {"frame_prep_ms_mean": round(float(prep.mean()), 2),
                               "threads_and_slower_eye_wait_ms_mean": round(float(wait.mean()), 2),
                               "sequential_eyes": bool(self.args.sequential_eyes)}
        return summary

    def run(self):
        sequence = 0
        try:
            while not self.stopping:
                sample = self.source.read(sequence)
                if sample is None:
                    if not self.source.running:
                        break
                    self.error = "No new stereo frame within 2 seconds"
                    continue
                previous = sequence
                sequence, frame, timestamp, _, metadata = sample
                self.error = None
                prep_start = time.perf_counter()
                gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                views = split_stereo(gray, (self.args.eye_width, self.args.eye_height),
                                     self.args.swap_eyes)
                prep_ms = (time.perf_counter() - prep_start) * 1000
                with self.lock:
                    session = self.session if self.session and not self.session.finished else None
                if session is None:
                    self.snapshot = (views, None)
                    continue
                start = time.monotonic()
                tracked = list(self.pool.map(self._track, [(t, v, timestamp)
                                                           for t, v in zip(self.trackers, views)]))
                elapsed_ms = (time.monotonic() - start) * 1000
                results = [result for result, _ in tracked]
                with self.lock:
                    if session is not self.session or session.finished:
                        continue  # cancelled or restarted while processing
                    if self.timings:
                        self.skipped += max(0, sequence - previous - 1)
                    self.first_ts = self.first_ts if self.first_ts is not None else timestamp
                    self.last_ts = timestamp
                    self.timings.append(elapsed_ms)
                    self.breakdown.append({"pair": round(elapsed_ms, 2), "prep": round(prep_ms, 2),
                                           "eyes": [eye for _, eye in tracked]})
                    self.exposures.append((metadata.get("exposure_us") or 0,
                                           metadata.get("analogue_gain") or 0))
                    if self.clip is not None:
                        self.clip.add(sequence, gray, metadata)
                    for trail, result in zip(self.trails, results):
                        if result.observed and result.filtered_center is not None:
                            trail.append(tuple(round(v) for v in result.filtered_center))
                    self.snapshot = (views, results)
                    done = session.update(timestamp, *results)
                    self._point_servo(session, timestamp)
                    self._commit_shot(session, timestamp)
                    if done:
                        self._complete(session)
        except Exception as exc:  # keep the page up to report it
            logging.exception("Tracking stopped")
            self.error = f"Tracking stopped: {exc}"
        finally:
            with self.lock:
                if self.session and not self.session.finished:
                    self.session.finish("video ended" if not self.source.running else "stopped")
                    self._complete(self.session)

    def preview_loop(self, preview):
        while not self.stopping:
            with self.lock:
                armed = self.session is not None and not self.session.finished
                trails = [tuple(t) for t in self.trails]
            fps = self.args.armed_preview_fps if armed else self.args.preview_fps
            if fps <= 0 or self.snapshot is None:
                time.sleep(.2)
                continue
            views, results = self.snapshot
            images = []
            for i, view in enumerate(views):
                image = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
                if results is not None:
                    annotate(image, results[i], trail=trails[i])
                cv2.putText(image, ("LEFT", "RIGHT")[i], (12, 95), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (255, 255, 255), 2)
                images.append(image)
            shown = np.hstack(images)
            preview.publish(cv2.resize(shown, (1280, round(shown.shape[0] * 1280 / shown.shape[1]))))
            time.sleep(1 / fps)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robokeeper live</title>
<style>
 body{margin:0 auto;max-width:1100px;padding:16px;background:#10151b;color:#e4ecf4;font:16px/1.45 system-ui,sans-serif}
 h1{font-size:22px;margin:0 0 10px} h2{font-size:17px;margin:18px 0 6px}
 img{width:100%;background:#000;border-radius:8px}
 button{font:inherit;font-size:20px;padding:12px 28px;margin:10px 10px 10px 0;border-radius:8px;border:1px solid #536475;background:#273340;color:inherit;cursor:pointer}
 #start{background:#1d7a3d;border-color:#4fd17d} button:disabled{opacity:.4;cursor:default}
 .state{font-size:20px;font-weight:600} .big{font-size:30px;font-weight:700}
 table{border-collapse:collapse;font-size:15px;width:100%} td,th{border-bottom:1px solid #2c3a48;padding:5px 10px 5px 0;text-align:left}
 .muted{color:#9fb0c0;font-size:14px} .err{color:#ff8a80} .notice{color:#ffd479}
 details.box{margin:14px 0;border:1px solid #2c3a48;border-radius:8px;padding:6px 14px 12px}
 details.box>summary{cursor:pointer;font-size:17px;font-weight:600;padding:6px 0}
 fieldset{border:1px solid #2c3a48;border-radius:8px;margin:12px 0 0;padding:6px 12px 12px}
 legend{color:#9fb0c0;font-weight:600;padding:0 6px}
 .fields{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px 20px}
 .field label{display:flex;gap:8px;align-items:center;font:14px ui-monospace,monospace;flex-wrap:wrap}
 .field input[type=text],.field input[type=number],.field select{width:100%;box-sizing:border-box;margin-top:3px;font:15px system-ui,sans-serif;padding:5px 7px;border-radius:6px;border:1px solid #536475;background:#0b1015;color:inherit}
 .field input[type=checkbox]{width:18px;height:18px}
 .field .help{color:#9fb0c0;font-size:13px;margin-top:3px} .field .now{color:#ffd479;font-size:13px}
 .field.changed input,.field.changed select{border-color:#ffd479;outline:1px solid #ffd479}
 .field.changed label{color:#ffd479}
 .tag{font:11px system-ui,sans-serif;border:1px solid #536475;border-radius:4px;padding:0 5px;color:#9fb0c0}
 #apply{background:#1d5a7a;border-color:#4fa8d1} #apply.restart{background:#7a5a1d;border-color:#d1a84f}
 code{font:13px ui-monospace,monospace;word-break:break-all;color:#cfe3f5}
</style></head><body>
<h1>Robokeeper live kick test</h1>
<img src="/stream.mjpg" alt="Live stereo view">
<div><button id="start">Start</button><button id="cancel">Cancel</button>
<span class="state" id="state">…</span> <span class="err" id="error"></span></div>
<div class="notice" id="notice"></div>
<div id="live" class="muted"></div>
<details class="box" id="settings-box"><summary>Settings</summary>
<p class="muted">Every command-line flag. Changes apply between kicks; fields tagged
<span class="tag">restart</span> restart live_keeper.py instead (the camera recalibrates its
exposure and the Pico reconnects, a few seconds), and if the new settings fail to start it comes
back with the previous ones. Empty fields use the automatic value shown in grey.</p>
<div id="settings">Loading…</div>
<div><button id="apply" disabled>Apply</button><button id="undo" disabled>Undo changes</button>
<span id="apply-msg"></span></div>
<p class="muted">Same as running: <code id="command"></code></p>
</details>
<h2>Result</h2><div id="result" class="muted">No kick yet.</div>
<h2>Previous kicks</h2>
<table><thead><tr><th>Finished</th><th>Reason</th><th>Crossing x</th><th>Height</th><th>±</th><th>Measurements (z range)</th><th>First prediction</th><th>Processing</th></tr></thead><tbody id="history"></tbody></table>
<p class="muted">Positions are in metres from the midpoint between the two lenses: x is to the right as seen from the camera (negative = left), height is up, with 0 at the centre of a ball rolling on the ground (provisional calibration; a checkerboard calibration will make it relative to the cameras), and z is the perpendicular distance from the camera plane through both lenses. "Range" is the straight-line distance from that midpoint. The crossing is predicted: the ball leaves the view before it reaches the plane.</p>
<script>
const $ = id => document.getElementById(id);
const m = v => v == null ? '–' : (v >= 0 ? '+' : '') + v.toFixed(2) + ' m (' + (v >= 0 ? '+' : '') + (v / 0.3048).toFixed(2) + ' ft)';
const d = v => v.toFixed(2) + ' m (' + (v / 0.3048).toFixed(2) + ' ft)';
function crossingText(c) {
  if (!c) return 'No crossing predicted.';
  return `<div class="big">x ${m(c.x_m)} (${c.x_m >= 0 ? 'right' : 'left'}), height ${m(c.height_m)}</div>
   ±${d(c.x_std_m)} lateral · ${c.speed_mps.toFixed(1)} m/s · ${c.model} · servo ${c.servo_deg}° ·
   from ${c.samples_used} samples, last at z ${d(c.made_at.z_m)} (range ${d(c.made_at.range_m)}),
   ${c.time_to_cross_s.toFixed(2)} s before the predicted crossing`;
}
function stats(s) {
  return s ? `${s.pairs_processed} pairs · ${s.processed_fps ?? '–'} pairs/s · median ${s.pair_ms_p50} ms · p95 ${s.pair_ms_p95} ms · ${s.camera_frames_skipped} camera frames skipped` : '';
}
async function post(path) {
  const r = await fetch(path, {method: 'POST'});
  const body = await r.json();
  if (!body.ok) $('error').textContent = body.message;
  poll();
}
$('start').onclick = () => post('/start');
$('cancel').onclick = () => post('/cancel');
async function poll() {
  let s;
  try { s = await (await fetch('/status')).json(); } catch (e) { $('state').textContent = restarting ? 'Restarting…' : 'Disconnected'; return; }
  if (boot === null) boot = s.boot;
  else if (s.boot !== boot) { location.reload(); return; }
  if (s.restarting) restarting = true;
  idle = s.state === 'idle';
  $('notice').textContent = s.notice || '';
  updateApply();
  $('state').textContent = {idle: 'Idle – press Start, then kick', armed: 'Armed – waiting for the ball', tracking: 'Tracking'}[s.state];
  $('start').disabled = s.state !== 'idle' || restarting;
  $('cancel').disabled = s.state === 'idle';
  $('error').textContent = s.error || '';
  const sess = s.session;
  if (sess && s.state !== 'idle') {
    const p = sess.last_measurement;
    $('live').innerHTML = (p ? `Latest ball position: x ${m(p.x_m)}, height ${m(p.height_m)}, z ${d(p.z_m)} (range ${d(p.range_m)}) · ${sess.measurements} measurements` : 'No 3D measurement yet') +
      '<br>' + stats(s.stats) + (sess.crossing ? '<br>Current prediction: ' + crossingText(sess.crossing) : '');
  } else $('live').textContent = '';
  const last = s.history[0];
  const moves = last && last.servo_moves && last.servo_moves.length ? `<br>Servo moved ${last.servo_moves.length}× · first at ${last.servo_moves[0][1]}°, ${last.servo_moves[0][2].toFixed(2)} s before the predicted crossing · final ${last.servo_moves.at(-1)[1]}°` : '';
  const late = c => c.late_by_s > 0 ? ` · <b style="color:#c00">LATE by ${c.late_by_s.toFixed(2)} s</b>` : ' · in time';
  const sent = last && last.commit ? `<br><b>Arm sent to ${last.commit.angle_deg}°</b> (${last.commit.reason}) ${last.commit.time_to_cross_s.toFixed(2)} s before the crossing; it needed ${last.commit.move_time_s.toFixed(2)} s` + late(last.commit) : (last && 'commit' in last ? '<br><b>No angle sent</b>' : '');
  if (last) $('result').innerHTML = `<b>${last.reason}</b> · ${last.finished_at}<br>` + crossingText(last.crossing) + sent + moves +
     '<br><span class="muted">' + stats(last.stats) + '</span>';
  $('history').innerHTML = s.history.map(h => `<tr><td>${h.finished_at.slice(11)}</td><td>${h.reason}</td>
    <td>${h.crossing ? m(h.crossing.x_m) : '–'}</td><td>${h.crossing ? m(h.crossing.height_m) : '–'}</td>
    <td>${h.crossing ? h.crossing.x_std_m.toFixed(2) : '–'}</td>
    <td>${h.measurements}${h.first_measurement ? ` (${h.first_measurement.z_m.toFixed(1)} → ${h.last_measurement.z_m.toFixed(1)} m)` : ''}</td>
    <td>${h.first_prediction ? `at z ${h.first_prediction.made_at.z_m.toFixed(1)} m, ${h.first_prediction.time_to_cross_s.toFixed(2)} s ahead, x ${m(h.first_prediction.x_m)}` : '–'}</td>
    <td>${h.stats ? `${h.stats.processed_fps ?? '–'} pairs/s` : '–'}</td></tr>`).join('');
}
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[c]);
let settings = null, boot = null, restarting = false, idle = false;
const fields = () => settings ? settings.sections.flatMap(sec => sec.fields) : [];
const inputOf = f => $('f_' + f.dest);
const valueOf = f => f.kind === 'switch' ? inputOf(f).checked : inputOf(f).value.trim();
const changed = () => fields().filter(f => valueOf(f) !== (f.kind === 'switch' ? !!f.value : f.value));
function fieldHtml(f) {
  const id = 'f_' + f.dest;
  const tag = f.live ? '' : ' <span class="tag">restart</span>';
  let input, now = '';
  if (f.kind === 'switch') {
    input = `<input type="checkbox" id="${id}"${f.value ? ' checked' : ''}>`;
    if (f.effective !== null) now = `<div class="now">running: ${f.effective ? 'on' : 'off'}</div>`;
  } else {
    const auto = f.value === '' ? (f.effective ?? '') : '';
    if (f.value !== '' && f.effective !== null) now = `<div class="now">running: ${esc(f.effective)}</div>`;
    if (f.kind === 'choice') {
      const options = (f.default === '' ? [''] : []).concat(f.choices);
      input = `<select id="${id}">` + options.map(c => `<option value="${esc(c)}"${c === f.value ? ' selected' : ''}>${c === '' ? 'auto' + (auto ? ': ' + esc(auto) : '') : esc(c)}</option>`).join('') + '</select>';
    } else {
      input = `<input type="${f.kind === 'number' ? 'number' : 'text'}" step="${f.step}" id="${id}" value="${esc(f.value)}" placeholder="${esc(auto ? 'auto: ' + auto : 'not set')}">`;
    }
  }
  const head = f.kind === 'switch' ? `<label for="${id}">${input} ${esc(f.flag)}${tag}</label>` : `<label for="${id}">${esc(f.flag)}${tag}</label>${input}`;
  return `<div class="field" id="w_${f.dest}">${head}${now}<div class="help">${esc(f.help)}</div></div>`;
}
function renderSettings() {
  $('settings').innerHTML = settings.sections.map(sec => `<fieldset><legend>${esc(sec.title)}</legend><div class="fields">` + sec.fields.map(fieldHtml).join('') + '</div></fieldset>').join('');
  for (const f of fields()) for (const ev of ['input', 'change']) inputOf(f).addEventListener(ev, updateApply);
  $('command').textContent = settings.command;
  updateApply();
}
function updateApply() {
  if (!settings) return;
  const diff = changed(), names = new Set(diff.map(f => f.dest));
  for (const f of fields()) $('w_' + f.dest).classList.toggle('changed', names.has(f.dest));
  const restart = diff.some(f => !f.live);
  $('apply').textContent = restart ? 'Apply and restart' : 'Apply';
  $('apply').classList.toggle('restart', restart);
  $('apply').disabled = !diff.length || !idle || restarting;
  $('undo').disabled = !diff.length || restarting;
}
async function loadSettings() {
  try { settings = await (await fetch('/settings')).json(); renderSettings(); }
  catch (e) { $('settings').textContent = 'Could not load the settings: ' + e; }
}
$('undo').onclick = () => { renderSettings(); $('apply-msg').textContent = ''; };
$('apply').onclick = async () => {
  const diff = changed();
  if (diff.some(f => !f.live) && !confirm('Restart live_keeper with these settings? The camera recalibrates and the Pico reconnects (a few seconds).')) return;
  const values = Object.fromEntries(fields().map(f => [f.dest, valueOf(f)]));
  $('apply').disabled = true;
  $('apply-msg').className = 'muted'; $('apply-msg').textContent = 'Applying…';
  try {
    const body = await (await fetch('/settings', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({values})})).json();
    $('apply-msg').className = body.ok ? 'notice' : 'err';
    $('apply-msg').textContent = body.message;
    if (body.restart) { restarting = true; $('apply-msg').textContent = 'Restarting… the page reloads when it is back'; }
    else if (body.ok) await loadSettings();
  } catch (e) { $('apply-msg').className = 'err'; $('apply-msg').textContent = 'Failed: ' + e; }
  updateApply();
};
$('settings-box').open = localStorage.getItem('settingsOpen') === '1';
$('settings-box').addEventListener('toggle', () => localStorage.setItem('settingsOpen', $('settings-box').open ? '1' : '0'));
setInterval(poll, 300); poll(); loadSettings();
</script></body></html>
"""


def arm_from_terminal(keeper, quit_on_eof=True):
    """Terminal control: Enter arms a kick, q + Enter quits, any other text
    labels the last saved run with its measured crossing (e.g. left1 x-4.5 h2.4).
    With the web page up, stdin may be closed (e.g. run in the background):
    ``quit_on_eof=False`` then leaves the page running."""
    print("Press Enter to arm a kick (q + Enter to quit)", flush=True)
    for line in sys.stdin:
        text = line.strip()
        if text.lower() in ("q", "quit", "exit"):
            break
        if text:
            print(keeper.label_last_run(text), flush=True)
            continue
        ok, message = keeper.start_kick()
        if not ok:
            print(message, flush=True)
    else:
        if not quit_on_eof:
            return
    keeper.stopping = True


class KeeperHandler(Handler):
    keeper = None

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            self._json(self.keeper.status())
        elif self.path == "/settings":
            self._json(self.settings())
        else:
            super().do_GET()

    def settings(self):
        keeper = self.keeper
        parser = build_parser()
        return {"sections": settings_schema(parser, parse_settings(parser, keeper.argv),
                                            keeper.args, SETTINGS_SECTIONS, LIVE_SETTINGS,
                                            HIDDEN_SETTINGS),
                "command": command_line("live_keeper.py", keeper.argv)}

    def do_POST(self):
        if self.path == "/settings":
            self._post_settings()
            return
        actions = {"/start": self.keeper.start_kick, "/cancel": self.keeper.cancel}
        if self.path not in actions:
            self.send_error(404)
            return
        ok, message = actions[self.path]()
        self._json({"ok": ok, "message": message})

    def _post_settings(self):
        """Apply the form: between kicks if only LIVE_SETTINGS changed, else restart."""
        keeper = self.keeper
        try:
            length = int(self.headers.get("Content-Length") or 0)
            values = json.loads(self.rfile.read(length) or b"{}").get("values", {})
            parser = build_parser()
            current = parse_settings(parser, keeper.argv)
            argv = settings_argv(parser, values, current)
            requested = parse_settings(parser, argv)
            new = resolve_args(parser, parse_settings(parser, argv))
        except (ValueError, TypeError, AttributeError) as exc:
            self._json({"ok": False, "message": f"Not applied: {exc}"})
            return
        restart = sorted(a.dest for a in flag_actions(parser)
                         if a.dest not in LIVE_SETTINGS
                         and getattr(requested, a.dest) != getattr(current, a.dest))
        if restart:
            ok, message = keeper.request_restart(argv)
            self._json({"ok": ok, "message": message, "restart": ok,
                        "command": command_line("live_keeper.py", argv)})
            if ok:
                keeper.stopping = True  # after the reply: main() restarts the program
            return
        ok, message = keeper.apply_settings(new, argv)
        self._json({"ok": ok, "message": message, "restart": False,
                    "command": command_line("live_keeper.py", keeper.argv)})

    def log_message(self, *args):
        pass  # status polling would flood the terminal


def connect_pico(args):
    """Open the Pico, set accel and speed, check it answers; before the camera starts."""
    pico = PicoMotor(args.pico_port, invert=args.pico_invert, dry_run=not args.pico,
                     on_reply=lambda text: logging.info("Pico: %s", text))
    atexit.register(pico.close)
    if not pico.dry_run:
        logging.info("Pico on %s", pico.port)
    info = pico.connect(accel=args.pico_accel, speed=args.pico_speed)
    firmware_limit = info["limit_deg"]
    if args.pico_max_deg is None:
        args.pico_max_deg = firmware_limit
    elif not 0 < args.pico_max_deg <= firmware_limit:
        raise ValueError(f"--pico-max-deg {args.pico_max_deg:g}: the Pico firmware allows up to "
                         f"{firmware_limit:g} (MAX_ARM_ANGLE_DEG in toss_motion_control_USB.cpp; "
                         "raise it there and reflash to go further)")
    pico.limit_deg = args.servo_limit_deg = args.pico_max_deg
    # Travel times use what the Pico confirmed.
    args.pico_accel, args.pico_speed = info["accel"], info["speed"]
    logging.info("Pico arm%s ready: max +/-%.0f deg, motor accel %g rad/s^2 (arm %g), speed cap "
                 "%g deg/s; a 30 deg move takes %.2f s, %.0f deg %.2f s. Pivot %.2f m up, %+.2f m "
                 "sideways, 0 deg = arm %s, sweeping %.2f m in front of the lenses. One angle per kick: early once predictions hold within %.2f ft for "
                 "%.2f s, else %.2f s before the arm's deadline", " (dry run)" if pico.dry_run else "",
                 args.pico_max_deg, args.pico_accel, args.pico_accel / 10, args.pico_speed,
                 move_time_s(30, args.pico_accel, args.pico_speed), args.pico_max_deg,
                 move_time_s(args.pico_max_deg, args.pico_accel, args.pico_speed),
                 args.servo_height_m, args.servo_x_m, args.arm_zero, args.arm_plane_z_m,
                 args.commit_tolerance_ft,
                 args.commit_settle_s, args.commit_margin_s)
    if args.pico_accel < 100:
        logging.warning("Motor accel %g rad/s^2 is slow: the arm must be sent early, so aims are "
                        "rougher. Try --pico-accel 300 if the arm can take it", args.pico_accel)
    return pico


def build_parser():
    parser = SettingsParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, help="Replay a packed stereo clip instead of the camera")
    parser.add_argument("--timestamps", type=Path, help="Replay timestamp CSV (default: same name)")
    parser.add_argument("--autostart", action="store_true", help="Arm on the first frame")
    parser.add_argument("--no-serve", action="store_true", help="No web page (replay testing)")
    parser.add_argument("--headless", action="store_true",
                        help="Tracking only: no web page, preview or recording; arm with Enter")
    parser.add_argument("--calibration", type=Path, default=Path("calibration/stereo.json"))
    parser.add_argument("--camera-num", type=int, default=0)
    parser.add_argument("--eye-width", type=int, default=1280)
    parser.add_argument("--eye-height", type=int, default=800)
    parser.add_argument("--fps", type=float, default=60)
    add_exposure_arguments(parser)
    parser.add_argument("--tuning-file", help="Optional Picamera2 tuning JSON")
    parser.add_argument("--swap-eyes", action="store_true", help="Label the right half as left")
    parser.add_argument("--min-ball-row", type=int,
                        help="Ignore new balls centered above this pixel row, such as heads "
                             "(default: 100 px above the calibration's horizon row)")
    parser.add_argument("--any-height", action="store_true",
                        help="Acquire balls anywhere in the image (no --min-ball-row)")
    parser.add_argument("--ball", choices=sorted(BALLS), default="soccer",
                        help="Ball to track: picks its appearance model, radius and air drag "
                             "(robokeeper/balls.py)")
    parser.add_argument("--drag-per-m", type=float,
                        help="Air drag k (deceleration k * speed^2) for the prediction; default "
                             "from --ball (dodgeball 0.06, soccer 0 = constant velocity)")
    parser.add_argument("--appearance-model", type=Path,
                        help="Appearance classifier file (default: the --ball's, in robokeeper/models)")
    parser.add_argument("--no-appearance-verifier", action="store_true",
                        help="Skip the appearance classifier (expect more false detections)")
    parser.add_argument("--max-gap-s", type=float, default=0.4,
                        help="Keep a track across processing gaps up to this long")
    parser.add_argument("--max-wait-s", type=float, default=8.0,
                        help="End an armed kick with no predicted crossing after this long")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="Save each kick as JSON here, in runs/YYYY-MM-DD/[<n>_<test>/]")
    parser.add_argument("--test",
                        help="Name of this test (e.g. chips_left): runs go in runs/<today>/<n>_<test>/")
    parser.add_argument("--record", action="store_true",
                        help="Save each armed kick's processed frames as a replayable clip")
    parser.add_argument("--record-dir", type=Path, default=Path("recordings/live"))
    parser.add_argument("--record-quality", type=int, default=95, help="JPEG quality 1-100")
    servo = parser.add_argument_group("servo (arm in the goal plane; 0 deg = straight down)")
    servo.add_argument("--servo", action="store_true", help="Drive the servo on --servo-pin")
    servo.add_argument("--servo-dry-run", action="store_true",
                       help="Compute and log servo angles without GPIO (laptop testing)")
    servo.add_argument("--servo-pin", type=int, default=18, help="BCM GPIO number (18 = pin 12)")
    servo.add_argument("--servo-min-us", type=int, default=500, help="Pulse width at -90 deg")
    servo.add_argument("--servo-max-us", type=int, default=2500, help="Pulse width at +90 deg")
    servo.add_argument("--servo-invert", action="store_true",
                       help="Flip direction (see tools/servo_test.py)")
    servo.add_argument("--servo-limit-deg", type=float, default=90.0)
    servo.add_argument("--servo-x-m", type=float, default=0.0,
                       help="Servo shaft sideways from the camera midpoint (+ = camera's right)")
    servo.add_argument("--servo-height-m", type=float, default=0.30,
                       help="Servo shaft height above the ground")
    servo.add_argument("--ball-radius-m", type=float,
                       help="Ball radius (default from --ball: soccer 0.11 m, dodgeball 0.105 m)")
    servo.add_argument("--arm-zero", choices=("up", "down"),
                       help="Arm direction at 0 deg: up (standing on its pivot) or down "
                            "(hanging). Default: up with --pico, down with --servo")
    servo.add_argument("--arm-plane-z-m", type=float, default=0.0,
                       help="How far in front of the camera lenses (toward the kicker) the arm "
                            "sweeps, meters; crossings are predicted in that plane")
    servo.add_argument("--servo-return-s", type=float, default=3.0,
                       help="Return to center this long after a result (-1 = stay)")
    pico = parser.add_argument_group(
        "pico (goalie arm on toss_motion_control_USB; pivot from --servo-x-m/--servo-height-m)")
    pico.add_argument("--pico", action="store_true",
                      help="Send one committed arm angle per kick to the Pico over USB")
    pico.add_argument("--pico-dry-run", action="store_true",
                      help="Decide and log the committed angle without a Pico (laptop/replay)")
    pico.add_argument("--pico-port", help="Serial port (default: the Pico's USB port)")
    pico.add_argument("--pico-invert", action="store_true",
                      help="Flip the direction (see tools/pico_motor_test.py)")
    pico.add_argument("--pico-accel", type=float, default=FIRMWARE_ACCEL_RAD_S2,
                      help="Motor acceleration, rad/s^2 (1-500), set on the Pico at startup; the "
                           "arm gets 1/10 of it through the gearbox. Also sets the arm travel "
                           "time behind the commit deadline. Default: the firmware's power-up "
                           f"{FIRMWARE_ACCEL_RAD_S2:g}, which is slow (30 deg takes 0.9 s)")
    pico.add_argument("--pico-speed", type=float, default=FIRMWARE_MAX_ARM_DEG_S,
                      help="Arm speed cap, deg/s (5-360), set on the Pico at startup")
    pico.add_argument("--pico-max-deg", type=float,
                      help="Largest arm angle to send either way, degrees (default and maximum: "
                           f"the firmware's limit, {FIRMWARE_LIMIT_DEG:g} in "
                           "toss_motion_control_USB.cpp MAX_ARM_ANGLE_DEG)")
    pico.add_argument("--commit-tolerance-ft", type=float, default=0.5,
                      help="Commit early once predictions agree within this (lateral, and height "
                           "in the air)")
    pico.add_argument("--commit-settle-s", type=float, default=CommitPolicy.settle_s,
                      help="... for this long")
    pico.add_argument("--commit-min-samples", type=int, default=CommitPolicy.min_samples,
                      help="Ball positions needed before an angle may be sent; fewer sends "
                           "sooner but rougher (4 is the least the predictor uses)")
    pico.add_argument("--aim-when-lost", action="store_true",
                      help="If a ball in the air is lost with no prediction (out of the top of "
                           "the view or behind the arm), swing toward where it was last seen")
    pico.add_argument("--lost-after-s", type=float, default=0.1,
                      help="With --aim-when-lost: seconds without the ball that count as lost")
    pico.add_argument("--lost-min-height-m", type=float, default=0.25,
                      help="With --aim-when-lost: only for balls last seen at least this high")
    pico.add_argument("--commit-margin-s", type=float, default=CommitPolicy.margin_s,
                      help="Latest commit = arm travel time + this before the crossing")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preview-fps", type=float, default=8, help="Preview rate while idle")
    parser.add_argument("--armed-preview-fps", type=float, default=3,
                        help="Preview rate while tracking (0 = off, frees CPU for tracking)")
    parser.add_argument("--opencv-threads", type=int, default=2)
    parser.add_argument("--sequential-eyes", action="store_true",
                        help="Track the two eyes one after the other instead of in 2 threads")
    parser.add_argument("--no-fan", action="store_true",
                        help="Leave the cooler under the kernel's temperature control")
    return parser


def resolve_args(parser, args):
    """Check the flags and fill in the defaults that depend on others (ball, arm)."""
    if args.headless and args.record:
        parser.error("--headless measures tracking alone; drop --record")
    if args.no_serve and not args.headless and not (args.video and args.autostart):
        parser.error("--no-serve is for replay with --video --autostart")
    args.no_serve = args.no_serve or args.headless
    if (args.pico or args.pico_dry_run) and (args.servo or args.servo_dry_run):
        parser.error("use either --pico or --servo for the arm, not both")
    if args.arm_zero is None:
        args.arm_zero = "up" if args.pico or args.pico_dry_run else "down"
    ball = BALLS[args.ball]
    if args.ball_radius_m is None:
        args.ball_radius_m = ball.radius_m
    if args.drag_per_m is None:
        args.drag_per_m = ball.drag_per_m
    if args.drag_per_m < 0:
        parser.error("--drag-per-m cannot be negative")
    args.appearance_model = args.appearance_model or ball.appearance_model_path
    args.autostart = args.autostart or bool(args.headless and args.video)
    check_exposure_arguments(parser, args)
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = resolve_args(parser, parser.parse_args(argv))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s",
                        datefmt="%H:%M:%S")
    cv2.setNumThreads(args.opencv_threads)
    calibration = StereoCalibration.load(args.calibration)
    logging.info("Ball: %s, radius %.3f m, air drag %.3f/m, appearance model %s", args.ball,
                 args.ball_radius_m, args.drag_per_m,
                 "off" if args.no_appearance_verifier else Path(args.appearance_model).name)
    pico = connect_pico(args) if args.pico or args.pico_dry_run else None
    fan = None if args.video or args.no_fan else FanBoost()
    if fan and fan.start():
        atexit.register(fan.close)  # also when startup fails before the finally below
    if args.video:
        source = ReplaySource(args.video, args.timestamps)
        if clip_swaps_eyes(args.video) and not args.swap_eyes:
            args.swap_eyes = True
            logging.info("Clip is labelled swap_eyes; swapping left and right halves")
    else:
        if calibration.swap_eyes and not args.swap_eyes:
            args.swap_eyes = True
            logging.info("Calibration says the eyes arrive swapped (cabling); swapping left and right")
        source = open_calibrated_camera(args)
        if args.exposure_us is not None:
            sample = source.read(0)
            if sample is not None and args.runs_dir:
                # A look at the calibrated view, since headless runs show no image.
                args.runs_dir.mkdir(parents=True, exist_ok=True)
                check = args.runs_dir / "camera_check.jpg"
                cv2.imwrite(str(check), cv2.resize(sample[1], (1280, 400), interpolation=cv2.INTER_AREA))
                logging.info("Saved %s (calibrated view, both eyes)", check)
    arm = None
    if args.servo or args.servo_dry_run:
        arm = ServoArm(args.servo_pin, min_pulse_us=args.servo_min_us,
                       max_pulse_us=args.servo_max_us, invert=args.servo_invert,
                       limit_deg=args.servo_limit_deg, dry_run=not args.servo)
        arm.center()
        logging.info("Servo on GPIO%d%s: shaft %.2f m up, %+.2f m sideways; ball radius %.2f m",
                     args.servo_pin, " (dry run)" if arm.dry_run else "", args.servo_height_m,
                     args.servo_x_m, args.ball_radius_m)
    keeper = LiveKeeper(source, calibration, args, arm, pico)
    keeper.argv = argv
    keeper.notice = os.environ.pop(NOTICE_ENV, None)
    preview = server = None
    try:
        if not args.no_serve:
            preview = PreviewBuffer()
            handler = type("Handler", (KeeperHandler,), {"camera": preview, "keeper": keeper})
            server = ThreadingHTTPServer((args.host, args.port), handler)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            threading.Thread(target=keeper.preview_loop, args=(preview,), daemon=True).start()
            logging.info("Open http://<pi-ip>:%d/ (find the IP with hostname -I); Ctrl+C to stop",
                         args.port)
        os.environ.pop(FALLBACK_ENV, None)  # started: a later failure is not the new flags' fault
        if args.autostart:
            keeper.start_kick()
        if not args.video:
            # Headless needs the terminal; with the page up it also lets you label
            # recorded kicks (and arm with Enter instead of the Start button).
            threading.Thread(target=arm_from_terminal, args=(keeper, args.headless),
                             daemon=True).start()
        keeper.run()
        if args.video and not args.no_serve:
            logging.info("Replay finished; page stays up until Ctrl+C")
            while not keeper.stopping:
                time.sleep(.2)
    except KeyboardInterrupt:
        pass
    finally:
        keeper.stopping = True
        if server:
            server.shutdown()
            server.server_close()
        if preview:
            preview.close()
        source.close()
        keeper.pool.shutdown()
        if arm:
            if keeper.servo_timer:
                keeper.servo_timer.cancel()
            arm.close()
        if pico:
            pico.close()
        if keeper.encode_pool:
            keeper.encode_pool.shutdown()
        if fan:
            fan.close()
    if args.no_serve and not args.headless:
        print(json.dumps(keeper.status()["history"][:1], indent=1))
    if keeper.restart_argv is not None:
        restart(keeper.restart_argv, fallback=keeper.argv,
                notice="Restarted with the new settings")


def restart(argv, fallback=None, notice=None):
    """Replace this process with live_keeper.py started with ``argv``.

    Waits for clips still being written. ``fallback``: the flags to go back to
    if the new ones fail at startup; ``notice``: shown on the page afterwards.
    """
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and not thread.daemon:
            thread.join(timeout=60)  # clips still being written
    atexit._run_exitfuncs()  # exec skips them: fan back to automatic, Pico port closed
    if fallback is not None:
        os.environ[FALLBACK_ENV] = json.dumps(list(fallback))
    else:
        os.environ.pop(FALLBACK_ENV, None)
    if notice:
        os.environ[NOTICE_ENV] = notice
    sys.stdout.flush()
    sys.stderr.flush()
    script = os.path.abspath(__file__)
    os.execv(sys.executable, [sys.executable, script, *argv])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        logging.error("%s", exc)
        fallback = os.environ.pop(FALLBACK_ENV, None)
        if fallback is not None:
            # The settings from the page failed at startup: back to the ones that worked.
            logging.error("Going back to the previous settings")
            restart(json.loads(fallback),
                    notice=f"The new settings failed at startup ({exc}); back on the previous ones")
        sys.exit(1)
