#!/usr/bin/env python3
"""Timing charts for the one-shot arm: does the arm get there before the ball?

Reads every live run JSON with a "commit" (live_keeper.py --pico) under the
given folders and draws two PNGs:

  <prefix>_commits.png   per kick: time left before the crossing when the angle
                         was sent vs. the time the arm needed to get there
  <prefix>_budget.png    the arm's travel time vs. angle at several motor
                         accelerations, against the time the kicks left it

    python3 tools/timing_chart.py runs/2026-12-06 --prefix docs/images/arm_timing
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robokeeper.commit import move_time_s  # noqa: E402

# Reference palette (dataviz skill), light mode.
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
LATE_FILL = "#f6e3dc"


def load_commits(folders):
    commits = []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.json")):
            try:
                run = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            commit = run.get("commit") if isinstance(run, dict) else None
            if commit:
                commits.append(commit)
    return commits


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=12)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def title(fig, text, subtitle):
    fig.text(0.06, 0.95, text, fontsize=22, fontweight="bold", color=TEXT, va="top")
    fig.text(0.06, 0.885, subtitle, fontsize=14, color=TEXT_SECONDARY, va="top")


def commits_chart(commits, output):
    left = [c["time_to_cross_s"] for c in commits]
    need = [c["move_time_s"] for c in commits]
    in_time = sum(n <= l for l, n in zip(left, need))
    top = 1.3
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=120)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.78, bottom=0.12)
    style(ax)
    ax.fill_between([0, top], [0, top], [top, top], color=LATE_FILL, linewidth=0, zorder=0)
    ax.plot([0, top], [0, top], color=TEXT_SECONDARY, linewidth=2, zorder=1)
    ax.scatter(left, need, s=90, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.text(0.72, 1.2, "Arm arrives after the ball", fontsize=14, color=TEXT, fontweight="bold")
    ax.text(0.95, 0.12, "Arm arrives in time", fontsize=14, color=TEXT, fontweight="bold",
            ha="right")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Time left before the ball crosses, when the angle was sent (s)",
                  fontsize=13, color=TEXT_SECONDARY)
    ax.set_ylabel("Time the arm needs to reach that angle (s)", fontsize=13,
                  color=TEXT_SECONDARY)
    title(fig, "The arm is usually a few tenths of a second late",
          f"{len(commits)} live kicks with the Pico, motor accel 30-90 rad/s² · "
          f"{in_time} in time · median time left {statistics.median(left):.2f} s")
    fig.savefig(output, facecolor=SURFACE)
    plt.close(fig)


def budget_chart(commits, output, accels=(30, 50, 75)):
    left = sorted(c["time_to_cross_s"] for c in commits)
    q1, med, q3 = (statistics.quantiles(left, n=4) if len(left) >= 4 else (left[0],) * 3)
    angles = [a / 2 for a in range(0, 131)]
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=120)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.1, right=0.86, top=0.78, bottom=0.12)
    style(ax)
    ax.axhspan(q1, q3, color=GRID, linewidth=0, zorder=0)
    ax.axhline(med, color=TEXT_SECONDARY, linewidth=2, linestyle=(0, (4, 3)), zorder=1)
    ax.text(1, q3 + 0.02, "Time left when the angle was sent (middle half of kicks; dashed = median)",
            fontsize=12, color=TEXT_SECONDARY, va="bottom")
    for color, accel in zip(SERIES, accels):
        times = [move_time_s(a, accel) for a in angles]
        ax.plot(angles, times, color=color, linewidth=2.5, zorder=2)
        ax.text(66, times[-1], f"{accel} rad/s²", fontsize=13, color=TEXT, va="center")
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel("Arm angle from upright (degrees)", fontsize=13, color=TEXT_SECONDARY)
    ax.set_ylabel("Arm travel time (s)", fontsize=13, color=TEXT_SECONDARY)
    title(fig, "How long the arm takes to swing, by motor acceleration",
          "Firmware trapezoid profile, 10:1 gear · when the angle was sent, the kicks "
          f"left {q1:.2f}-{q3:.2f} s (middle half)")
    fig.savefig(output, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("docs/images/arm_timing"))
    args = parser.parse_args()
    commits = load_commits(args.folders)
    if not commits:
        sys.exit("No runs with a commit (live_keeper.py --pico) in those folders")
    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    for name, chart in (("commits", commits_chart), ("budget", budget_chart)):
        path = args.prefix.with_name(f"{args.prefix.name}_{name}.png")
        chart(commits, path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
