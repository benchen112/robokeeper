#!/usr/bin/env python3
"""Calibrate the stereo pair for 3D ball positions.

``kicks``: provisional calibration from ``track_stereo.py --jsonl`` runs of a
ball rolled or kicked from known distances, e.g.

    python3 tools/calibrate_stereo.py kicks \
        tracking_review/2026-10-06/stereo_4m.jsonl:4 \
        tracking_review/2026-10-06/stereo_7m.jsonl:7

``checkerboard``: accurate calibration from a stereo clip (record_stereo.py)
of a printed checkerboard held at many angles and distances, e.g.

    python3 tools/calibrate_stereo.py checkerboard recordings/stereo/board_*.avi \
        --inner-corners 9x6 --square-mm 25

``roll``: after moving the cameras (height, tilt, aim, or reseated cables),
refit the eye order, the offsets between the eyes, the horizon and the cameras'
height from a ball rolled along the ground toward the cameras. Focal length and
baseline are kept. On the Pi, with the live camera (exposure is calibrated as
live_keeper.py does it); roll the ball from far away toward the cameras through
both views, 2-3 times, while it runs:

    python3 tools/calibrate_stereo.py roll

or from recorded clips, optionally with the measured crossing x (meters, x
right as seen from the camera, from the midpoint between the lenses) to check:

    python3 tools/calibrate_stereo.py roll recordings/stereo/kick_a.avi:-1.05 kick_b.avi

``distances``: the most accurate fit without a checkerboard, needed once per
camera mounting (redo it if the two cameras move relative to each other, are
refocused or re-mounted). Put the ball on the floor at tape-measured spots
straight out from the camera bar (from the point midway between the lenses)
and record ~2 s of each with record_stereo.py, named by the spot:
z<distance>ft_x0 straight ahead, z<distance>ft_xL<feet>ft / _xR<feet>ft to
the cameras' left / right. E.g. 10, 15, 20 and 25 ft ahead, plus 3 ft left
and right at 25 ft:

    python3 tools/calibrate_stereo.py distances recordings/stereo/2026-12-05/5_calib_distance \
        --ball dodgeball

Roll refits keep a distance-fitted disparity offset (the ball's size is a
biased ruler for it); pass --refit-disparity-offset to refit it anyway.

All write a StereoCalibration JSON (default calibration/stereo.json).
"""

import argparse
import json
import logging
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robokeeper.appearance import BallAppearanceVerifier  # noqa: E402
from robokeeper.balls import BALLS  # noqa: E402
from robokeeper.exposure import add_exposure_arguments, open_calibrated_camera  # noqa: E402
from robokeeper.live import KickSession  # noqa: E402
from robokeeper.stereo import split_stereo  # noqa: E402
from robokeeper.stereo3d import (StereoCalibration, fit_distance_calibration,  # noqa: E402
                                 fit_kick_calibration, fit_roll_calibration, read_stereo_track,
                                 touches_border)
from track_ball import load_timestamps  # noqa: E402


def find_board(gray, pattern):
    found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return corners.reshape(-1, 2).astype(np.float32) if found else None


def collect_board_pairs(frames, pattern, eye_size, min_move=0.05, max_pairs=40):
    """Corner pairs from packed stereo frames where both eyes see the board.

    Skips views whose board center moved less than ``min_move`` of the image
    width since the last accepted pair, so a held-still board is not counted
    many times.
    """
    left_points, right_points = [], []
    last_center = None
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        left, right = split_stereo(gray, eye_size)
        corners_left = find_board(left, pattern)
        if corners_left is None:
            continue
        center = corners_left.mean(axis=0)
        if last_center is not None and np.linalg.norm(center - last_center) < min_move * eye_size[0]:
            continue
        corners_right = find_board(right, pattern)
        if corners_right is None:
            continue
        left_points.append(corners_left)
        right_points.append(corners_right)
        last_center = center
        if len(left_points) >= max_pairs:
            break
    return left_points, right_points


def calibrate_board(left_points, right_points, pattern, square_m, eye_size):
    if len(left_points) < 8:
        raise ValueError(f"Only {len(left_points)} usable board pairs; need at least 8. "
                         "Move the board through more positions and angles.")
    columns, rows = pattern
    grid = np.zeros((columns * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_m
    objects = [grid] * len(left_points)
    # The OV9281 M12 lenses are low distortion; a free k3 overfits wildly and
    # then makes rectification zoom far in.
    flags = cv2.CALIB_FIX_K3
    rms_left, k1, d1, *_ = cv2.calibrateCamera(objects, left_points, eye_size, None, None,
                                               flags=flags)
    rms_right, k2, d2, *_ = cv2.calibrateCamera(objects, right_points, eye_size, None, None,
                                                flags=flags)
    rms, k1, d1, k2, d2, rotation, translation, *_ = cv2.stereoCalibrate(
        objects, left_points, right_points, k1, d1, k2, d2, eye_size,
        flags=cv2.CALIB_FIX_INTRINSIC)
    r1, r2, p1, p2, *_ = cv2.stereoRectify(k1, d1, k2, d2, eye_size, rotation, translation,
                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    baseline = float(-p2[0, 3] / p2[0, 0])
    if baseline <= 0:
        raise ValueError("Right eye is left of the left eye; record with --swap-eyes or check wiring")
    as_lists = lambda **arrays: {key: np.asarray(value).tolist() for key, value in arrays.items()}
    calibration = StereoCalibration(
        focal_px=float(p1[0, 0]), cx=float(p1[0, 2]), cy=float(p1[1, 2]),
        baseline_m=baseline, disparity_offset_px=float(p1[0, 2] - p2[0, 2]),
        image_size=tuple(eye_size), method="checkerboard",
        notes=f"{len(left_points)} board pairs; stereo RMS {rms:.3f} px. Heights are "
              "relative to the rectified optical axis, not the ground.",
        rectification={"left": as_lists(K=k1, D=d1, R=r1, P=p1),
                       "right": as_lists(K=k2, D=d2, R=r2, P=p2)})
    diagnostics = {
        "pairs": len(left_points), "rms_left_px": round(rms_left, 3),
        "rms_right_px": round(rms_right, 3), "stereo_rms_px": round(rms, 3),
        "baseline_m": round(baseline, 4),
        "convergence_deg": round(float(np.degrees(np.arccos(
            np.clip((np.trace(rotation) - 1) / 2, -1, 1)))), 2),
    }
    return calibration, diagnostics


def video_frames(path, every):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    try:
        index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                return
            if index % every == 0:
                yield frame
            index += 1
    finally:
        video.release()


def track_halves(frames, eye_size):
    """Track both halves as captured (no eye swap): [(timestamp, half_a, half_b)]."""
    from track_stereo import make_tracker

    # Same tracker as the live run, but new balls may be acquired at any height:
    # the old horizon row may be wrong, which is why this is being run.
    options = SimpleNamespace(detector="hybrid", min_radius=3, max_radius=None,
                              no_auto_floor=False, no_appearance_verifier=False,
                              moving_camera=False, min_ball_row=None, max_gap_s=0.4)
    trackers = [make_tracker(options)[0] for _ in range(2)]
    return [(timestamp, *(tracker.process(view, timestamp)
                          for tracker, view in zip(trackers, split_stereo(gray, eye_size))))
            for gray, timestamp in frames]


def both_eyes(results, eye_size):
    confirmed = lambda r: r.state == "confirmed" and r.observed and r.center is not None
    return [(a.center, a.radius, b.center, b.radius) for _, a, b in results
            if confirmed(a) and confirmed(b)
            and not any(touches_border(r.center, r.radius, eye_size) for r in (a, b))]


def clip_frames(path):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    timestamps = load_timestamps(Path(path).with_suffix(".csv"),
                                 round(video.get(cv2.CAP_PROP_FRAME_COUNT)))
    try:
        for timestamp in timestamps:
            ok, frame = video.read()
            if not ok:
                break
            yield (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame), timestamp
    finally:
        video.release()


def camera_frames(args, eye_size):
    args.eye_width, args.eye_height = eye_size
    camera = open_calibrated_camera(args)
    try:
        for n in (3, 2, 1):
            print(f"{n}...", flush=True)
            time.sleep(1)
        print(f"ROLL NOW: roll the ball along the ground from far away toward the cameras, "
              f"through both views, 2-3 times ({args.duration:g} s)", flush=True)
        sequence, end, report = 0, time.monotonic() + args.duration, time.monotonic() + 5
        while time.monotonic() < end:
            sample = camera.read(sequence)
            if sample is None:
                raise RuntimeError(camera.error or "No camera frames")
            sequence, frame, timestamp, _, _ = sample
            yield frame, timestamp
            if time.monotonic() > report:
                print(f"  {end - time.monotonic():.0f} s left", flush=True)
                report += 5
        print("STOP", flush=True)
    finally:
        camera.close()


def parse_roll_clip(value):
    path, sep, crossing = value.rpartition(":")
    try:
        return (Path(path), float(crossing)) if sep and path else (Path(value), None)
    except ValueError:
        return Path(value), None


def calibrate_roll(args, eye_size):
    base = StereoCalibration.load(args.calibration)
    runs = ([(path, crossing, track_halves(clip_frames(path), eye_size)) for path, crossing in args.videos]
            if args.videos else [("live camera", None, track_halves(camera_frames(args, eye_size), eye_size))])
    pairs = [pair for _, _, results in runs for pair in both_eyes(results, eye_size)]
    keep = (base.method in ("tape_distances", "tape_distances_roll")
            and not args.refit_disparity_offset)
    if keep:
        logging.info("Keeping the disparity offset measured at known distances (%.1f px)",
                     base.disparity_offset_px)
    calibration, diagnostics = fit_roll_calibration(pairs, base, args.ball_radius_m,
                                                    rolling=not args.not_rolling,
                                                    keep_disparity_offset=keep)
    checks = []
    for path, crossing, results in runs:
        if crossing is None:
            continue
        session = KickSession(calibration, max_wait_s=1e9)
        for timestamp, a, b in results:
            left, right = (b, a) if calibration.swap_eyes else (a, b)
            if session.update(timestamp, left, right):
                break
        predicted = session.summary()["crossing"]
        checks.append({"clip": Path(path).name, "measured_x_m": crossing,
                       "predicted_x_m": predicted and predicted["x_m"],
                       "error_m": predicted and round(abs(predicted["x_m"] - crossing), 3),
                       "predicted_height_m": predicted and predicted["height_m"]})
    if checks:
        diagnostics["crossing_checks"] = checks
    print(f"{'':22s} {'before':>10s} {'after':>10s}")
    for name in ("swap_eyes", "cy", "camera_height_m", "disparity_offset_px", "vertical_offset_px"):
        old, new = getattr(base, name), getattr(calibration, name)
        show = lambda v: str(v) if isinstance(v, bool) else f"{v:.3f}" if name.endswith("_m") else f"{v:.1f}"
        print(f"{name:22s} {show(old):>10s} {show(new):>10s}")
    return calibration, diagnostics


SPOT_NAME = re.compile(r"^z(\d+(?:\.\d+)?)ft_x(?:0|([LR])(\d+(?:\.\d+)?)(?:ft)?)(?:_|$)")
FT = 0.3048


def spot_of(path):
    """(z_m, x_m) from a clip name like z25ft_xL3ft_<date>_<time>, else None."""
    match = SPOT_NAME.match(Path(path).stem)
    if not match:
        return None
    x = float(match.group(3)) * FT if match.group(3) else 0.0
    return float(match.group(1)) * FT, -x if match.group(2) == "L" else x


def edge_circle(gray, cx, cy, r):
    """Sub-pixel circle from the strongest edge along rays (skips the floor contact)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2).astype(np.float32)
    magnitude = np.hypot(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1))
    points = []
    for angle in np.deg2rad(np.arange(0, 360, 2)):
        if 55 < np.rad2deg(angle) < 125:  # bottom of the ball (image y points down)
            continue
        radii = np.linspace(r * .75, r * 1.25, 80)
        xs = (cx + radii * np.cos(angle)).astype(np.float32)[None]
        ys = (cy + radii * np.sin(angle)).astype(np.float32)[None]
        values = cv2.remap(magnitude, xs, ys, cv2.INTER_LINEAR)[0]
        k = int(np.argmax(values))
        edge = radii[k]
        if 0 < k < len(values) - 1:
            curve = values[k - 1] - 2 * values[k] + values[k + 1]
            if curve < 0:
                edge += 0.5 * (values[k - 1] - values[k + 1]) / curve * (radii[1] - radii[0])
        points.append((cx + edge * np.cos(angle), cy + edge * np.sin(angle)))
    points = np.array(points)
    for _ in range(4):
        a = np.column_stack([2 * points[:, 0], 2 * points[:, 1], np.ones(len(points))])
        (fx, fy, c), *_ = np.linalg.lstsq(a, (points ** 2).sum(1), rcond=None)
        fr = np.sqrt(c + fx * fx + fy * fy)
        residual = np.abs(np.hypot(points[:, 0] - fx, points[:, 1] - fy) - fr)
        points = points[residual < max(0.8, 2.5 * np.median(residual))]
    return float(fx), float(fy), float(fr)


def best_circle(gray, verifier, u, v, r, du, dv, rtol):
    """The most ball-like Hough circle near (u, v) with radius ~r, refined; or None."""
    h, w = gray.shape
    pad = r * (1 + rtol) + 4  # the crop holds whole circles centered within du, dv
    x0, x1 = max(0, int(u - du - pad)), min(w, int(u + du + pad))
    y0, y1 = max(0, int(v - dv - pad)), min(h, int(v + dv + pad))
    if x1 - x0 < 2 * r or y1 - y0 < 2 * r:
        return None
    crop = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 1.2)
    # Narrow radius bands: one wide Hough pass lets big background arcs crowd out the ball.
    edges = np.geomspace(r * (1 - rtol), r * (1 + rtol), max(2, int(np.ceil(rtol / 0.12))) + 1)
    circles = []
    for low, high in zip(edges, edges[1:]):
        found = cv2.HoughCircles(crop, cv2.HOUGH_GRADIENT, 1, 8, param1=50, param2=10,
                                 minRadius=max(3, int(low)), maxRadius=int(high) + 1)
        if found is not None:
            circles.extend(c for c in found[0][:40]
                           if abs(c[0] + x0 - u) <= du and abs(c[1] + y0 - v) <= dv)
    if not circles:
        return None
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # The classifier decides; size and row only break near-ties.
    score, (cx, cy, cr) = max(
        ((verifier.score(blurred, c[0] + x0, c[1] + y0, c[2]) - abs(c[2] / r - 1)
          - abs(c[1] + y0 - v) / max(dv, 1), c) for c in circles),
        key=lambda item: item[0])
    return (*edge_circle(gray, cx + x0, cy + y0, cr), score)


def locate_resting_ball(path, spot, base, ball, eye_size, radius_px=None):
    """The ball's (x, y, radius) in the physical left and right eyes, from the median frame.

    radius_px: the ball's expected radius when already measured at other spots;
    otherwise it comes from ``base`` and may be far off.
    """
    frames = [frame for frame, _ in clip_frames(path)]
    if not frames:
        raise ValueError(f"{path}: no frames")
    median = np.median(np.array(frames[:120]), axis=0).astype(np.uint8)
    a, b = split_stereo(median, eye_size, False)
    left, right = (b, a) if base.swap_eyes else (a, b)
    verifier = BallAppearanceVerifier(ball.appearance_model_path)
    z, x = spot
    # The focal length may be far off before this fit: search widely, then use
    # the other eye (same size, fixed row offset) to pin the ball down.
    r = radius_px or base.focal_px * ball.radius_m / z
    found_left = best_circle(left, verifier, base.cx + base.focal_px * (x + base.baseline_m / 2) / z,
                             base.cy, r, 10 * r, 3 * r, .2 if radius_px else .5)
    if found_left is None:
        raise ValueError(f"{path.name}: ball not found in the left eye")
    lx, ly, lr, _ = found_left
    span = 1.5 * base.focal_px * base.baseline_m / z
    for rtol in (.3, .15):  # alternate eyes: each pass tightens the size and position
        found_right = best_circle(right, verifier, lx - span, ly - base.vertical_offset_px, lr,
                                  span + 4 * lr, 0.4 * lr + 8, rtol)
        if found_right is None:
            raise ValueError(f"{path.name}: ball not found in the right eye")
        rx, ry, rr, right_score = found_right
        found_left = best_circle(left, verifier, lx, ly, rr, 2 * rr, 0.4 * rr + 4, rtol)
        lx, ly, lr, left_score = found_left
        span = lx - rx
    return (lx, ly, lr), (rx, ry, rr), min(left_score, right_score)


def calibrate_distances(args, eye_size):
    base = StereoCalibration.load(args.calibration)
    ball = BALLS[args.ball]
    clips = sorted(c for item in args.clips for c in (Path(item).rglob("*.avi") if Path(item).is_dir()
                                                      else [Path(item)]))
    spots = []
    for clip in clips:
        spot = spot_of(clip)
        if spot is None:
            logging.warning("Skipping %s: name it like z25ft_x0, z25ft_xL3ft or z25ft_xR3ft", clip.name)
        else:
            spots.append((clip, spot))
    # Straight-ahead spots first: they sit where any rough calibration expects them.
    # Their fit and measured ball sizes then guide the search at the sideways spots,
    # so the result does not depend on how good the starting calibration was.
    ahead = [(clip, spot) for clip, spot in spots if abs(spot[1]) < 0.05]
    sideways = [(clip, spot) for clip, spot in spots if abs(spot[1]) >= 0.05]
    observations, guide, radius_at_1m = [], base, None
    for group in (ahead, sideways) if len(ahead) >= 3 else (spots,):
        for clip, spot in group:
            left, right, score = locate_resting_ball(
                clip, spot, guide, ball, eye_size,
                radius_at_1m / spot[0] if radius_at_1m else None)
            logging.info("%-30s %5.1f ft ahead, %+4.1f ft sideways: ball r %.1f px, disparity %.2f px%s",
                         clip.stem, spot[0] / FT, spot[1] / FT, (left[2] + right[2]) / 2,
                         left[0] - right[0], "" if score > 0 else "  (weak match: check this clip)")
            observations.append({"z_m": spot[0], "x_m": spot[1], "left": left, "right": right})
        if group is ahead and sideways:
            guide, _ = fit_distance_calibration(observations, base, args.baseline_m)
            radius_at_1m = float(np.median([o["z_m"] * (o["left"][2] + o["right"][2]) / 2
                                            for o in observations]))
    return fit_distance_calibration(observations, base,
                                    None if args.fit_baseline else args.baseline_m)


def parse_clip(value):
    path, _, distance = value.rpartition(":")
    if not path:
        raise argparse.ArgumentTypeError("Use TRACK.jsonl:START_DISTANCE_M (or :- if unknown)")
    return Path(path), None if distance == "-" else float(distance)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("calibration/stereo.json"))
    parser.add_argument("--baseline-m", type=float, default=0.30,
                        help="Lens center spacing (measured 0.30 m)")
    parser.add_argument("--eye-size", default="1280x800")
    commands = parser.add_subparsers(dest="command", required=True)
    kicks = commands.add_parser("kicks", help="Provisional fit from tracked kick clips")
    kicks.add_argument("clips", nargs="+", type=parse_clip, metavar="TRACK.jsonl:DISTANCE_M")
    board = commands.add_parser("checkerboard", help="Checkerboard calibration from a stereo clip")
    board.add_argument("video", type=Path)
    board.add_argument("--inner-corners", default="9x6",
                       help="Inner corners per row x per column, e.g. 9x6 for a 10x7-square board")
    board.add_argument("--square-mm", type=float, required=True, help="Printed square size")
    board.add_argument("--every", type=int, default=6, help="Check every Nth frame")
    roll = commands.add_parser("roll", help="Refit eye order, aim and height after moving the cameras")
    roll.add_argument("videos", nargs="*", type=parse_roll_clip, metavar="CLIP.avi[:CROSSING_X_M]",
                      help="Recorded clips (raw, as captured); none = use the live camera")
    roll.add_argument("--calibration", type=Path, default=Path("calibration/stereo.json"),
                      help="Calibration to start from (keeps its focal length and baseline)")
    roll.add_argument("--duration", type=float, default=20, help="Live camera: seconds to collect")
    roll.add_argument("--ball-radius-m", type=float, default=0.11)
    roll.add_argument("--not-rolling", action="store_true",
                      help="The ball was not on the ground: keep the horizon and camera height")
    roll.add_argument("--refit-disparity-offset", action="store_true",
                      help="Refit the disparity offset from the ball's size even if the "
                           "calibration came from known distances")
    roll.add_argument("--dry-run", action="store_true", help="Show the result without saving it")
    roll.add_argument("--camera-num", type=int, default=0)
    roll.add_argument("--tuning-file")
    roll.add_argument("--fps", type=float, default=60)
    add_exposure_arguments(roll)
    distances = commands.add_parser("distances", help="Fit from a ball resting at tape-measured spots")
    distances.add_argument("clips", nargs="+",
                           help="Clips (or folders of clips) named z<ft>ft_x0 / z<ft>ft_xL<ft>ft / _xR<ft>ft")
    distances.add_argument("--calibration", type=Path, default=Path("calibration/stereo.json"),
                           help="Previous calibration (eye order and a starting guess)")
    distances.add_argument("--ball", choices=sorted(BALLS), default="soccer")
    distances.add_argument("--fit-baseline", action="store_true",
                           help="Take the baseline from the sideways spots instead of --baseline-m")
    distances.add_argument("--dry-run", action="store_true", help="Show the result without saving it")
    args = parser.parse_args()
    eye_size = tuple(int(v) for v in args.eye_size.split("x"))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.command == "roll":
        calibration, diagnostics = calibrate_roll(args, eye_size)
        print(json.dumps(diagnostics, indent=2))
        if diagnostics.get("warning"):
            logging.warning("%s", diagnostics["warning"])
        if args.dry_run:
            logging.info("Dry run: %s not changed", args.output)
        else:
            calibration.save(args.output)
            logging.info("Saved to %s. On the Pi, commit and push it so the laptop uses it too; "
                         "git checkout %s undoes it", args.output, args.output)
        return
    if args.command == "distances":
        calibration, diagnostics = calibrate_distances(args, eye_size)
        print(json.dumps({"focal_px": round(calibration.focal_px, 1),
                          "baseline_m": round(calibration.baseline_m, 4),
                          "disparity_offset_px": round(calibration.disparity_offset_px, 2),
                          "vertical_offset_px": round(calibration.vertical_offset_px, 2),
                          "cx": round(calibration.cx, 1), "cy": round(calibration.cy, 1),
                          "camera_height_m": round(calibration.camera_height_m, 3),
                          **diagnostics}, indent=2))
        if args.dry_run:
            logging.info("Dry run: %s not changed", args.output)
        else:
            calibration.save(args.output)
            logging.info("Saved to %s", args.output)
        return
    if args.command == "kicks":
        clips = [([pair for _, _, pair in read_stereo_track(path, eye_size)], distance)
                 for path, distance in args.clips]
        calibration, diagnostics = fit_kick_calibration(clips, args.baseline_m, eye_size)
    else:
        pattern = tuple(int(v) for v in args.inner_corners.split("x"))
        left, right = collect_board_pairs(video_frames(args.video, args.every), pattern, eye_size)
        calibration, diagnostics = calibrate_board(left, right, pattern, args.square_mm / 1000, eye_size)
        if abs(diagnostics["baseline_m"] - args.baseline_m) > 0.1 * args.baseline_m:
            logging.warning("Calibrated baseline %.3f m differs from the measured %.3f m; "
                            "check --square-mm", diagnostics["baseline_m"], args.baseline_m)
    calibration.save(args.output)
    logging.info("Saved %s calibration to %s", calibration.method, args.output)
    print(json.dumps({"focal_px": round(calibration.focal_px, 1), "cx": calibration.cx,
                      "cy": round(calibration.cy, 1), "baseline_m": calibration.baseline_m,
                      "vertical_offset_px": round(calibration.vertical_offset_px, 1),
                      **diagnostics}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
