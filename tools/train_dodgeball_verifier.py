#!/usr/bin/env python3
"""Train the dodgeball appearance classifier from record_stereo.py clips.

No hand labelling: the ball is found by physics. Two steps:

``harvest`` runs the tracker's candidate finder with the appearance check off
on both eyes of every clip, pairs the candidates across the eyes, and searches
(RANSAC) for the one 3D path a kicked ball can take: approaching the cameras
at 5-35 m/s, rolling or falling under gravity. Detections on that path are
kept as ball examples if their stereo distance matches the distance implied
by their size (the kicker's shoe at the kick usually does not), plus
single-eye detections where the path projects. Every other candidate the
tracker would have had to judge (legs, shoes, heads, lights, the shot-stopper
bar) is a negative. Candidates near the ball but off the path, the ball at
rest before the kick and frames after the flight are left out. Results go to
a labels file (default training_data/dodgeball_labels.json); check them with
--sheets, which saves crops of the first and sampled ball examples per clip.

``train`` turns the labels into HOG features with augmentation, reports
clip-level cross-validation (each fold's clips never seen in training)
against the soccer model, then fits on everything and saves
robokeeper/models/dodgeball_hog_trees.xml.gz and its manifest.

    python3 tools/train_dodgeball_verifier.py harvest \\
        recordings/stereo/2026-12-05/1_dodgeball_ground recordings/stereo/2026-12-05/2_dodgeball_chip \\
        --exclude left_11m_20261205_181006 left_11m_20261205_181238 left_5m_20261205_182144 \\
                  right_5m_20261205_181944 right_5m_20261205_182024 right_5m_20261205_182111 \\
        --ball-starts fast_left_11m_20261205_175509=70 --sheets
    python3 tools/train_dodgeball_verifier.py train

Exclude clips where the harvest followed something else (check the sheets):
2026-12-05's 5 m chips leave the top of the frame within ~10 frames, so it
followed the kicker's legs. --ball-starts drops ball examples before a frame
where a shoe passed the physical checks.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robokeeper import HybridBallSegmenter  # noqa: E402
from robokeeper.appearance import BallAppearanceVerifier  # noqa: E402
from robokeeper.balls import BALLS  # noqa: E402
from robokeeper.stereo import clip_swaps_eyes, split_stereo  # noqa: E402
from robokeeper.stereo3d import StereoCalibration  # noqa: E402
from track_ball import load_timestamps  # noqa: E402

GRAVITY = 9.81
BALL = BALLS["dodgeball"]
DEFAULT_LABELS = ROOT / "training_data/dodgeball_labels.json"
HOG = dict(winSize=(32, 32), blockSize=(16, 16), blockStride=(8, 8), cellSize=(8, 8), nbins=9)


# --- harvest ---------------------------------------------------------------

def raw_candidates(clip):
    """Per frame: (index, timestamp, left and right candidates [(x, y, r)])."""
    cap = cv2.VideoCapture(str(clip))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    timestamps = load_timestamps(clip.with_suffix(".csv"), count)
    finders = [HybridBallSegmenter(verify_appearance=False, fixed_camera=True) for _ in range(2)]
    swap = clip_swaps_eyes(clip)
    frames = []
    for index, timestamp in enumerate(timestamps):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        eyes = []
        for finder, view in zip(finders, split_stereo(gray, (1280, 800), swap)):
            finder.set_frame_timestamp(timestamp)
            finder.find_candidates(view)
            eyes.append([(c.center[0], c.center[1], c.radius) for c in finder.raw_candidates])
        frames.append((index, timestamp, *eyes))
    cap.release()
    return frames


def stereo_pairs(left, right, calibration):
    """Left/right candidate pairs that can be one dodgeball: (li, ri, x, h, z, r)."""
    pairs = []
    for li, (xl, yl, rl) in enumerate(left):
        for ri, (xr, yr, rr) in enumerate(right):
            r = (rl + rr) / 2
            if not 0.6 < rl / rr < 1.65:
                continue
            if abs(yl - (yr + calibration.vertical_offset_px)) > max(6, 0.35 * r):
                continue
            point = calibration.triangulate((xl, yl), (xr, yr), radius_px=r)
            if point is None or not 0.4 < point.z_m < 16:
                continue
            if not 0.45 < point.z_m / (calibration.focal_px * BALL.radius_m / r) < 2.2:
                continue
            if -7 < point.x_m < 7 and -0.6 < point.height_m < 5:
                pairs.append((li, ri, point.x_m, point.height_m, point.z_m, r))
    return pairs


def tolerance(z):
    """Allowed |error| in x, height, z: stereo depth noise grows with z^2."""
    return np.array([0.12 + 0.012 * z, 0.12 + 0.012 * z, 0.2 + 0.006 * z * z])


def find_flight(observations, iterations=3000, seed=0):
    """RANSAC the kick: {observation index: (score, pair, t)}, quadratic fit, t0."""
    flat = [(k, t, pair) for k, (_, t, pairs) in enumerate(observations) for pair in pairs]
    if len(flat) < 6:
        return None
    rng = random.Random(seed)
    best, best_count = None, 0
    for _ in range(iterations):
        a, b = rng.sample(flat, 2)
        if a[0] == b[0]:
            continue
        a, b = sorted((a, b), key=lambda item: item[1])
        dt = b[1] - a[1]
        if not 0.03 < dt < 0.4:
            continue
        pa, pb = np.array(a[2][2:5]), np.array(b[2][2:5])
        velocity = (pb - pa) / dt
        # A kicked ball, approaching: slower things are the kicker walking.
        if not 5 < np.linalg.norm(velocity) < 35 or velocity[2] > -3:
            continue
        for gravity in (GRAVITY, 0.0):  # chip or rolling
            inliers = {}
            for k, t, pair in flat:
                dtt = t - a[1]
                predicted = pa + velocity * dtt + np.array([0, -0.5 * gravity * dtt * dtt, 0])
                score = (np.abs(np.array(pair[2:5]) - predicted) / tolerance(pair[4])).max()
                if score < 1 and (k not in inliers or score < inliers[k][0]):
                    inliers[k] = (score, pair, t)
            if len(inliers) > best_count:
                best, best_count = inliers, len(inliers)
    if best is None or best_count < 6:
        return None
    fit = t0 = None
    for _ in range(4):  # refit a free quadratic and recollect
        keys = sorted(best)
        times = np.array([best[k][2] for k in keys])
        points = np.array([best[k][1][2:5] for k in keys])
        t0 = times[0]
        design = np.stack([np.ones_like(times), times - t0, (times - t0) ** 2], 1)
        weight = 1 / np.sqrt([tolerance(p[2])[2] for p in points])
        fit = np.linalg.lstsq(design * weight[:, None], points * weight[:, None], rcond=None)[0]
        refreshed = {}
        for k, t, pair in flat:
            if not times[0] - 0.08 <= t <= times[-1] + 0.08:
                continue
            dtt = t - t0
            predicted = fit[0] + fit[1] * dtt + fit[2] * dtt * dtt
            score = (np.abs(np.array(pair[2:5]) - predicted) / tolerance(pair[4])).max()
            if score < 1 and (k not in refreshed or score < refreshed[k][0]):
                refreshed[k] = (score, pair, t)
        if len(refreshed) < 6:
            break
        best = refreshed
    return best, fit, t0


def harvest_clip(job):
    """Labelled candidates of one clip: [(frame, eye, x, y, r, label)] and a summary."""
    clip, calibration_path, ball_start = job
    clip = Path(clip)
    calibration = StereoCalibration.load(calibration_path)
    frames = raw_candidates(clip)
    observations = [(index, t, stereo_pairs(left, right, calibration))
                    for index, t, left, right in frames]
    found = find_flight(observations)
    if found is None:
        return clip, [], {"error": "no flight found"}
    inliers, fit, t0 = found
    flight = []  # (frame, t, left (x, y, r), right (x, y, r), xyz) close to the path
    for k in sorted(inliers):
        score, (li, ri, x, h, z, _), t = inliers[k]
        if score <= 0.6:
            index, _, left, right = frames[observations[k][0]]
            flight.append((index, t, left[li], right[ri], (x, h, z)))
    if len(flight) < 6:
        return clip, [], {"error": "flight too short"}

    def size_matches(point):
        _, _, left, right, xyz = point
        r = (left[2] + right[2]) / 2
        return (0.8 < xyz[2] / (calibration.focal_px * BALL.radius_m / r) < 1.25
                and 0.8 < left[2] / right[2] < 1.25)

    good = [size_matches(p) for p in flight]
    # The ball starts where three detections in a row pass (before that, the shoe).
    start = next((k for k in range(len(flight) - 2) if all(good[k:k + 3])), None)
    if start is None:
        return clip, [], {"error": "no clean stretch of flight"}
    first_ball = max(flight[start][0], ball_start or 0)
    balls = {p[0]: p for p, g in zip(flight, good) if g and p[0] >= first_ball}
    on_path = {p[0]: p for p in flight}
    t_begin, t_end, last = flight[0][1], flight[-1][1], flight[-1][0]
    first_left, first_right = flight[0][2], flight[0][3]
    labels = []
    for index, t, left, right in frames:
        if index < flight[0][0] - 90 or index > last:
            continue  # ball being placed, or gone past the cameras
        expected = None
        if t_begin - 0.02 <= t <= t_end + 0.02:
            dt = t - t0
            xyz = fit[0] + fit[1] * dt + fit[2] * dt * dt
            if xyz[2] > 0.3:
                pl, pr = calibration.project(xyz)
                radius = calibration.focal_px * BALL.radius_m / xyz[2]
                expected = {"L": (*pl, radius), "R": (*pr, radius)}
        for eye, candidates, rest in (("L", left, first_left), ("R", right, first_right)):
            slot = 2 if eye == "L" else 3
            for x, y, r in candidates:
                same = lambda p: np.hypot(x - p[slot][0], y - p[slot][1]) < 1  # noqa: E731
                if index in on_path and same(on_path[index]):
                    if index in balls:
                        labels.append((index, eye, x, y, r, 1))
                    continue  # on the path but failed the size check: unsure
                if expected:
                    if index < first_ball:
                        continue  # at the foot: unsure
                    ex, ey, er = expected[eye]
                    distance = np.hypot(x - ex, y - ey)
                    if distance < 0.35 * er + 2 and 0.75 < r / er < 1.33:
                        labels.append((index, eye, x, y, r, 1))
                        continue
                    if distance < 2.5 * er + 15:
                        continue  # near the ball: unsure
                if t < t_begin + 0.05 and np.hypot(x - rest[0], y - rest[1]) < 3 * max(r, rest[2]) + 10:
                    continue  # the ball at rest / being kicked
                labels.append((index, eye, x, y, r, -1))
    points = np.array([p[4] for p in flight])
    summary = {"flight_frames": [flight[0][0], last], "ball_from_frame": first_ball,
               "z_m": [round(float(points[:, 2].max()), 1), round(float(points[:, 2].min()), 1)],
               "max_height_m": round(float(points[:, 1].max()), 2),
               "acceleration_mps2": [round(float(2 * a), 1) for a in fit[2]],
               "ball": sum(1 for lab in labels if lab[5] == 1),
               "other": sum(1 for lab in labels if lab[5] == -1)}
    return clip, labels, summary


def crop(gray, x, y, radius, size=48):
    scale = size / (3.2 * max(radius, 6))
    matrix = np.float32([[scale, 0, size / 2 - x * scale], [0, scale, size / 2 - y * scale]])
    return cv2.warpAffine(gray, matrix, (size, size))


def save_sheet(clip, labels, path, count=14):
    """First ``count`` ball examples, then ``count`` spread over the rest (left eye)."""
    balls = sorted((lab for lab in labels if lab[5] == 1 and lab[1] == "L"), key=lambda lab: lab[0])
    if not balls:
        return
    rest = balls[count:]
    picks = balls[:count] + [rest[k] for k in np.linspace(0, len(rest) - 1, min(count, len(rest))).astype(int)] \
        if rest else balls[:count]
    wanted = {}
    for lab in picks:
        wanted.setdefault(lab[0], []).append(lab)
    tiles = {}
    cap = cv2.VideoCapture(str(clip))
    swap = clip_swaps_eyes(clip)
    for index in range(max(wanted) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        for lab in wanted.get(index, []):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            view = split_stereo(gray, (1280, 800), swap)[0]
            tile = crop(view, *lab[2:5])
            cv2.putText(tile, str(index), (1, 10), cv2.FONT_HERSHEY_SIMPLEX, .3, 255)
            tiles[id(lab)] = tile
    cap.release()
    row = [tiles[id(lab)] for lab in picks if id(lab) in tiles]
    row += [np.zeros((48, 48), np.uint8)] * (2 * count - len(row))
    cv2.imwrite(str(path), np.vstack([np.hstack(row[:count]), np.hstack(row[count:2 * count])]))


def harvest(args):
    clips = sorted(c for folder in args.folders for c in Path(folder).rglob("*.avi")
                   if c.stem not in set(args.exclude))
    starts = dict(item.split("=") for item in args.ball_starts)
    jobs = [(str(c), str(args.calibration), int(starts.get(c.stem, 0))) for c in clips]
    data = {"ball": BALL.name, "calibration": json.loads(Path(args.calibration).read_text()),
            "excluded": sorted(args.exclude), "ball_starts": starts, "clips": []}
    sheets = args.labels.parent / "sheets" if args.sheets else None
    if sheets:
        sheets.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for clip, labels, summary in pool.map(harvest_clip, jobs):
            name = clip.relative_to(ROOT).as_posix() if clip.is_relative_to(ROOT) else str(clip)
            print(f"{clip.stem:34} " + (summary["error"] if "error" in summary else
                  f"ball {summary['ball']:4d}  other {summary['other']:4d}  flight frames "
                  f"{summary['flight_frames']}  z {summary['z_m']} m  top {summary['max_height_m']} m"),
                  flush=True)
            data["clips"].append({"clip": name, **summary,
                                  "labels": [[i, e, round(x, 1), round(y, 1), round(r, 1), lab]
                                             for i, e, x, y, r, lab in labels]})
            if sheets and labels:
                save_sheet(clip, labels, sheets / f"{clip.stem}.png")
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    args.labels.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    total = [lab for c in data["clips"] for lab in c["labels"]]
    print(f"Saved {args.labels}: {sum(lab[5] == 1 for lab in total)} ball, "
          f"{sum(lab[5] == -1 for lab in total)} other examples"
          + (f"; crops in {sheets}" if sheets else ""))


# --- train -----------------------------------------------------------------

def clip_features(job):
    """HOG features of one clip's labels: the plain view first, then augmentations."""
    clip, labels, seed = job
    rng = np.random.default_rng(seed)
    hog = cv2.HOGDescriptor(HOG["winSize"], HOG["blockSize"], HOG["blockStride"],
                            HOG["cellSize"], HOG["nbins"])
    patch = BallAppearanceVerifier.patch
    by_frame = {}
    for k, label in enumerate(labels):
        by_frame.setdefault(label[0], []).append(k)
    features, classes, plain, radii = [], [], [], []
    cap = cv2.VideoCapture(str(ROOT / clip))
    swap = clip_swaps_eyes(ROOT / clip)
    for index in range(max(by_frame) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if index not in by_frame:
            continue
        # The tracker blurs 3x3 before the classifier sees a patch.
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        eyes = dict(zip("LR", split_stereo(gray, (1280, 800), swap)))
        for k in by_frame[index]:
            _, eye, x, y, r, label = labels[k]
            view = eyes[eye]
            patches = [patch(view, x, y, r)]
            if label == 1:  # jitter, rotation, low resolution, lighting
                for _ in range(12):
                    p = patch(view, x + rng.normal(0, r * .06), y + rng.normal(0, r * .06),
                              r * rng.uniform(.88, 1.12))
                    if rng.random() < .5:
                        p = cv2.warpAffine(p, cv2.getRotationMatrix2D((15.5, 15.5), rng.uniform(-25, 25), 1),
                                           (32, 32), borderMode=cv2.BORDER_REFLECT)
                    if rng.random() < .3:
                        size = int(rng.integers(10, 24))
                        p = cv2.resize(cv2.resize(p, (size, size)), (32, 32))
                    patches.append(np.clip(p * rng.uniform(.75, 1.25) + rng.uniform(-18, 18),
                                           0, 255).astype(np.uint8))
            else:
                for _ in range(2):
                    p = patch(view, x + rng.normal(0, r * .15), y + rng.normal(0, r * .15),
                              r * rng.uniform(.8, 1.25))
                    patches.append(np.clip(p * rng.uniform(.8, 1.2) + rng.uniform(-15, 15),
                                           0, 255).astype(np.uint8))
            for j, p in enumerate(patches):
                features.append(hog.compute(p).ravel())
                classes.append(label)
                plain.append(j == 0)
            radii.append(r)
    cap.release()
    return (np.asarray(features, np.float32), np.asarray(classes, np.int32),
            np.asarray(plain, bool), np.asarray(radii, np.float32))


def fit_forest(features, classes):
    cv2.setRNGSeed(512)
    forest = cv2.ml.RTrees_create()
    forest.setMaxDepth(16)
    forest.setMinSampleCount(8)
    forest.setMaxCategories(2)
    forest.setActiveVarCount(24)
    forest.setPriors(np.array([1., float((classes == -1).sum() / (classes == 1).sum())], np.float32))
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 80, 0))
    forest.train(features, cv2.ml.ROW_SAMPLE, classes)
    return forest


def margins(forest, features):
    """The verifier's score (log vote ratio) for many features at once."""
    votes = forest.getVotes(features, 0)
    column = int(np.flatnonzero(votes[0] == 1)[0])
    fraction = np.clip(votes[1:, column] / votes[1:].sum(1), .001, .999)
    return np.log(fraction / (1 - fraction))


def pass_rates(scores, classes, radii):
    """Fraction passing the tracker's thresholds, by size, ball vs other."""
    table = {}
    for low, high in ((0, 10), (10, 25), (25, 1000)):
        size = (radii >= low) & (radii < high)
        for name, label in (("ball", 1), ("other", -1)):
            values = scores[size & (classes == label)]
            if len(values):
                table[f"r{low}-{high if high < 1000 else ''}px {name}"] = {
                    "n": int(len(values)),
                    **{f">{t:g}": round(float(np.mean(values > t)), 3) for t in (-0.6, 0, 0.6)}}
    return table


def train(args):
    data = json.loads(args.labels.read_text())
    clips = [c for c in data["clips"] if c["labels"]]
    jobs = [(c["clip"], c["labels"], 512 + k) for k, c in enumerate(clips)]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(clip_features, jobs))
    group = np.concatenate([np.full(len(p[1]), k) for k, p in enumerate(parts)])
    features, classes, plain = (np.concatenate([p[i] for p in parts]) for i in range(3))
    radii = np.concatenate([p[3] for p in parts])  # of each plain (unaugmented) example
    print(f"{len(clips)} clips: {int((classes[plain] == 1).sum())} ball and "
          f"{int((classes[plain] == -1).sum())} other examples ({len(features)} with augmentation)")
    report = {}
    if args.folds > 1:
        order = np.random.default_rng(0).permutation(len(clips))
        fold = np.empty(len(clips), int)
        fold[order] = np.arange(len(clips)) % args.folds
        held_out = np.zeros(len(features))
        for k in range(args.folds):
            test = fold[group] == k
            held_out[test] = margins(fit_forest(features[~test], classes[~test]), features[test])
        soccer = cv2.ml.RTrees_load(str(BALLS["soccer"].appearance_model_path))
        report = {"folds": args.folds,
                  "dodgeball_model": pass_rates(held_out[plain], classes[plain], radii),
                  "soccer_model": pass_rates(margins(soccer, features[plain]), classes[plain], radii)}
        print(f"\nClip-level {args.folds}-fold cross-validation (scores on clips left out of training).")
        print("Fraction passing each threshold (the tracker uses -0.6 for small or tracked balls, "
              "0.6 for new balls above the floor or under 10 px):")
        for name in ("soccer_model", "dodgeball_model"):
            print(f"  {name}")
            for key, row in report[name].items():
                print(f"    {key:16} n={row['n']:5d}  " + "  ".join(f"{t} {v:6.1%}" for t, v in row.items()
                                                                    if t != "n"))
    forest = fit_forest(features, classes)
    out = BALL.appearance_model_path
    forest.save(str(out))
    manifest = {
        "model": "HOG (32x32, 16/8/8, 9 bins) + OpenCV random forest, 80 trees, depth 16",
        "model_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "opencv_version": cv2.__version__, "ball": BALL.name,
        "labels_file": args.labels.relative_to(ROOT).as_posix() if args.labels.is_relative_to(ROOT)
        else str(args.labels),
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "clips": [c["clip"] for c in clips], "excluded_clips": data.get("excluded", []),
        "ball_examples": int((classes[plain] == 1).sum()),
        "other_examples": int((classes[plain] == -1).sum()),
        "training_samples": int(len(features)),
        "labelling": "Automatic: candidates on a RANSAC-fitted physical 3D flight whose stereo "
                     "distance matches the ball's size are balls; other candidates are not "
                     "(tools/train_dodgeball_verifier.py harvest).",
        "preprocessing": "Grayscale Gaussian blur 3x3 before inference",
        "cross_validation": report,
        "limitation": "One session (2026-12-05, one room and lighting, one ball). Retrain with "
                      "clips from new places before relying on it there.",
    }
    manifest_path = out.with_name("dodgeball_training_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"\nSaved {out.relative_to(ROOT)} and {manifest_path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser("harvest", help="Find the ball in clips by physics; save labels")
    h.add_argument("folders", nargs="+", type=Path, help="Folders of record_stereo.py clips")
    h.add_argument("--calibration", type=Path, default=ROOT / "calibration/stereo.json")
    h.add_argument("--exclude", nargs="*", default=[], help="Clip names to skip")
    h.add_argument("--ball-starts", nargs="*", default=[],
                   help="clip=frame: no ball examples before this frame")
    h.add_argument("--sheets", action="store_true", help="Save ball crops per clip to check")
    t = sub.add_parser("train", help="Train and save the dodgeball model from the labels")
    t.add_argument("--folds", type=int, default=5, help="Clip-level cross-validation folds (0 = skip)")
    for p in (h, t):
        p.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
        p.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    harvest(args) if args.command == "harvest" else train(args)


if __name__ == "__main__":
    main()
