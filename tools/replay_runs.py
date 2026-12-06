#!/usr/bin/env python3
"""Replay labelled clips through live_keeper.py and score them against the tape measure.

Two kinds of input, found recursively under the given folders:

* record_stereo.py clips (every camera frame, no tracking while recording),
  labelled either by a ``labels.txt`` next to them, one clip per line in the
  live_keeper label format (feet; h only for chips)::

      chip01 x-4.0 h3.5
      ground01 x+3.0

  where ``chip01`` is the name typed when recording (the clip is
  ``chip01_<date>_<time>.avi``). When several clips share a name, give the
  full clip name instead (``left_11m_20261205_180823 x-4.0 h3.5``); a bare
  shared name means the latest take. Or label by
  a file name like ``x-1.0ft_height3.5ft__chip_L_20261106_115524.avi``.
  These replay with --calibration (default calibration/stereo.json): calibrate
  in the same camera position before recording.
* live_keeper.py --record runs: a run JSON with a "measured" crossing and a
  "recording"; the clip is looked up under --recordings and replayed with the
  calibration that run used live.

Anything after ``--`` goes to live_keeper.py, so the same shots can be scored
with different settings:

    python3 tools/replay_runs.py recordings/stereo/2026-12-06
    python3 tools/replay_runs.py recordings/stereo/2026-12-06 -- --ball dodgeball
    python3 tools/replay_runs.py recordings/stereo/2026-12-06 -- --ball dodgeball --drag-per-m 0

Replay processes every recorded frame, so it is the best case for the live
tracker (which skips frames when it falls behind). "rec fps" and "drop" are
the recorder's own average frame rate and frames it failed to save.

Per kick: the live (live_keeper runs only) and replayed final x, the replay's x (and, for chips,
height) error in feet, and the replay's first prediction (how far ahead of the
crossing, and its x error). "no track" means the replay made no prediction:
the ball was never acquired in both eyes.
"""

import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robokeeper.run_folders import parse_measurement  # noqa: E402

FT = 0.3048
CLIP_STAMP = re.compile(r"_\d{8}_\d{6}$")  # record_stereo.py: <name>_<YYYYmmdd>_<HHMMSS>
FILENAME_LABEL = re.compile(
    r"^x([+-]?\d+(?:\.\d+)?)ft(?:_height(\d+(?:\.\d+)?)ft)?__(.+)$")


def labelled_runs(folders):
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.json")):
            try:
                run = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            measured = run.get("measured")
            if isinstance(measured, dict) and "x_ft" in measured and run.get("recording"):
                yield path, run


def labelled_clips(folders):
    """(clip, measured, test) for record_stereo clips with a label."""
    seen = set()
    for folder in folders:
        for labels in sorted(Path(folder).rglob("labels.txt")):
            clips = sorted(labels.parent.glob("*.avi"))
            for number, line in enumerate(labels.read_text().splitlines(), 1):
                line = line.split("#")[0].strip()
                if not line:
                    continue
                try:
                    _, measured = parse_measurement(line)
                except ValueError as exc:
                    print(f"{labels}:{number}: {exc}", file=sys.stderr)
                    continue
                name = measured.get("name")
                if "x_ft" not in measured or not name:
                    print(f"{labels}:{number}: needs a clip name and x (e.g. chip01 x-4.0 h3.5)",
                          file=sys.stderr)
                    continue
                matches = ([c for c in clips if c.stem == name]
                           or [c for c in clips if CLIP_STAMP.sub("", c.stem) == name])
                if not matches:
                    print(f"{labels}:{number}: no clip named {name}_<date>_<time>.avi here",
                          file=sys.stderr)
                    continue
                clip = matches[-1]  # names end in a timestamp: the latest take
                if len(matches) > 1:
                    print(f"{labels}:{number}: {len(matches)} clips are named {name}; using the "
                          f"latest, {clip.name} (give the full clip name to pick another)",
                          file=sys.stderr)
                seen.add(clip.resolve())
                measured["name"] = clip.stem
                yield clip, measured, labels.parent.name
        for clip in sorted(Path(folder).rglob("*.avi")):
            match = FILENAME_LABEL.match(clip.stem)
            if match and clip.resolve() not in seen:
                measured = {"x_ft": float(match.group(1)), "name": CLIP_STAMP.sub("", match.group(3))}
                if match.group(2):
                    measured["height_ft"] = float(match.group(2))
                yield clip, measured, clip.parent.name


def recorder_health(clip):
    """(average fps, frames the recorder dropped) from record_stereo's clip JSON."""
    try:
        info = json.loads(clip.with_suffix(".json").read_text())
    except (OSError, ValueError):
        return None, None
    return info.get("average_fps"), info.get("skipped_by_recorder")


def find_clip(name, roots):
    for root in roots:
        matches = sorted(Path(root).rglob(name))
        if matches:
            return matches[0]
    return None


def replay(clip, calibration, extra_args):
    """``calibration``: a dict (as stored in a live run) or a calibration file path."""
    # Replays save a run file like live kicks do: keep those out of runs/.
    with tempfile.TemporaryDirectory() as scratch:
        if isinstance(calibration, dict):
            calibration_path = Path(scratch) / "calibration.json"
            calibration_path.write_text(json.dumps(calibration))
        else:
            calibration_path = Path(calibration).resolve()
        result = subprocess.run(
            [sys.executable, str(ROOT / "live_keeper.py"), "--video", str(clip), "--autostart",
             "--no-serve", "--calibration", str(calibration_path),
             "--runs-dir", str(Path(scratch) / "runs"), *extra_args],
            capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else
                           f"live_keeper.py exited with {result.returncode}")
    # live_keeper prints the result last, as an indented JSON list: the only
    # line that is exactly "[" (nested lists open at the end of a key line).
    out = "\n" + result.stdout
    start = out.rfind("\n[\n")
    history = json.loads(out[start:]) if start >= 0 else []
    return history[0] if history else {}


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="Run folders (searched recursively)")
    parser.add_argument("--recordings", type=Path, action="append",
                        help="Where live_keeper clips are (default: recordings/live, recordings)")
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration/stereo.json",
                        help="Calibration for record_stereo clips (live runs use their own)")
    parser.add_argument("--ball-radius-m", type=float,
                        help="Converts tracker height (0 = rolling ball center) to height above "
                             "the floor for chips (default: the replay's --ball radius)")
    parser.add_argument("--json", type=Path, help="Also save every result to this file")
    args = parser.parse_args(argv)
    roots = args.recordings or [ROOT / "recordings/live", ROOT / "recordings"]

    jobs, missing = [], []  # (clip, measured, calibration, test, live crossing, source)
    for path, run in labelled_runs(args.folders):
        clip = find_clip(run["recording"], roots)
        if clip is None:
            missing.append(run["recording"])
            continue
        jobs.append((clip, run["measured"], run.get("calibration"), path.parent.name,
                     run.get("crossing"), str(path)))
    for clip, measured, test in labelled_clips(args.folders):
        jobs.append((clip, measured, args.calibration, test, None, str(clip)))

    rows = []
    for clip, measured, calibration, test, live, source in jobs:
        try:
            result = replay(clip, calibration, extra)
        except RuntimeError as exc:
            print(f"{clip.name}: replay failed: {exc}", file=sys.stderr)
            continue
        crossing, first = result.get("crossing"), result.get("first_prediction")
        rec_fps, dropped = recorder_health(clip)
        row = {"source": source, "clip": str(clip), "name": measured.get("name", clip.stem),
               "test": test, "measured_x_ft": measured["x_ft"],
               "measured_height_ft": measured.get("height_ft"),
               "live_x_ft": live["x_m"] / FT if live else None,
               "recorder_fps": rec_fps, "recorder_dropped": dropped}
        if crossing:
            row["replay_x_ft"] = crossing["x_m"] / FT
            row["x_error_ft"] = row["replay_x_ft"] - measured["x_ft"]
            row["model"] = crossing["model"]
            if "height_ft" in measured:
                radius = args.ball_radius_m or (result.get("ball") or {}).get("radius_m", 0.11)
                row["replay_height_ft"] = (crossing["height_m"] + radius) / FT
                row["height_error_ft"] = row["replay_height_ft"] - measured["height_ft"]
            crossing_t = crossing["made_at_s"] + crossing["time_to_cross_s"]
            row["first_lead_s"] = crossing_t - first["made_at_s"]
            row["first_x_error_ft"] = first["x_m"] / FT - measured["x_ft"]
        rows.append(row)

    def fmt(value, spec):
        return format(value, spec) if value is not None else "-"

    print(f"{'test':20} {'kick':10} {'rec fps':>7} {'drop':>4} {'meas x':>6} {'live x':>6} "
          f"{'replay':>6} {'x err':>6} {'h err':>6} {'model':8} {'1st lead':>8} {'1st x err':>9}")
    for r in rows:
        head = (f"{r['test'][:20]:20} {r['name'][:10]:10} {fmt(r['recorder_fps'], '7.1f'):>7} "
                f"{fmt(r['recorder_dropped'], '4d'):>4} {r['measured_x_ft']:+6.1f} "
                f"{fmt(r['live_x_ft'], '+6.1f'):>6}")
        if "replay_x_ft" not in r:
            print(f"{head}   no track")
            continue
        print(f"{head} {r['replay_x_ft']:+6.1f} {r['x_error_ft']:+6.2f} "
              f"{fmt(r.get('height_error_ft'), '+6.2f'):>6} {r['model']:8} "
              f"{r['first_lead_s']:7.2f}s {r['first_x_error_ft']:+9.2f}")
    tracked = [r for r in rows if "replay_x_ft" in r]
    if tracked:
        x_errors = [abs(r["x_error_ft"]) for r in tracked]
        h_errors = [abs(r["height_error_ft"]) for r in tracked if "height_error_ft" in r]
        print(f"\nTracked {len(tracked)} of {len(rows)} kicks. |x error| median "
              f"{statistics.median(x_errors):.2f} ft, max {max(x_errors):.2f} ft"
              + (f"; |height error| median {statistics.median(h_errors):.2f} ft, "
                 f"max {max(h_errors):.2f} ft" if h_errors else ""))
    if missing:
        print(f"{len(missing)} labelled runs have no clip under {', '.join(map(str, roots))} "
              f"(copy recordings/live from the Pi): {', '.join(missing[:3])}"
              + (" ..." if len(missing) > 3 else ""))
    if not rows and not missing:
        print("No labelled clips found: put a labels.txt (e.g. 'chip01 x-4.0 h3.5') next to "
              "record_stereo.py clips, or label live_keeper.py --record runs")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
