# Robokeeper

A robot goalkeeper. Two cameras watch the kicker, a Raspberry Pi 5 tracks the ball in 3D,
predicts where it will cross the goal, and sends **one** angle per shot to a Raspberry Pi
Pico 2, which swings the goalie arm there.

![Slow-motion replay of a recorded chip: both camera views with the tracked ball, the top-down path and the predicted crossing](docs/images/demo_chip.gif)

<sub>A chip from Dec 6, replayed at 0.25× through the live pipeline (`tools/demo_video.py`).
Top: the two camera views and the ball's tracked path; the dark bar is the goalie arm,
standing upright in front of the lenses. Bottom: the ball seen from above and the predicted
crossing on the goal face.</sub>

<!-- iPhone videos of the live arm: in the GitHub web editor, drag each .mp4 (under 10 MB)
     onto this line and GitHub turns it into an inline player. -->

## Status (December 2026)

| | |
|---|---|
| Tracking | Ball found in both cameras at 11 m and closer, about 45-58 stereo pairs/s on the Pi 5 |
| Accuracy | Median 0.35 ft between the predicted and the tape-measured crossing (16 labelled kicks, ground shots and chips) |
| Arm | Live with the Pico: one angle per shot, chosen when the predictions agree or when waiting longer would leave the arm too little time |
| Main limit | Time. The arm needs 0.5-0.8 s at 75 rad/s² motor acceleration; a hard kick from 6-8 m leaves about 0.5 s once the ball has been seen. Slower or longer shots work best |

## How it works

![Pipeline: stereo camera, ball tracker per eye, triangulation, trajectory fit, shot committer on the Pi 5, then USB to the Pico 2, motor and arm](docs/images/pipeline.svg)

1. **Cameras.** An Arducam OV9281 stereo pair (mono, global shutter) on the Camarray HAT
   delivers one 2560 × 800 frame at 60 fps, split into left and right eyes 30 cm apart.
   Exposure is fixed at startup (about 1 ms) so a fast ball isn't smeared.
2. **Ball tracking** (`robokeeper/hybrid.py`, one tracker per eye, in parallel threads).
   Motion between frames proposes candidates; circle fitting, template matching and a small
   HOG classifier trained on the ball (soccer ball or dodgeball) confirm them.
3. **Triangulation** (`robokeeper/stereo3d.py`). The ball's position in both eyes gives
   its 3D position: x across the goal, height, and distance from the cameras. The
   calibration comes from a ball resting at tape-measured spots, refit for the rig's height
   and tilt after every move by rolling a ball (`tools/calibrate_stereo.py`).
4. **Trajectory** (`robokeeper/trajectory.py`). A fit over the latest positions, either
   rolling or airborne (gravity), with air drag, predicts where and when the ball crosses
   the arm's plane. Outliers are rejected.
5. **One shot** (`robokeeper/commit.py`). The Pico takes only one angle per shot, so the
   keeper waits until the predictions agree within 0.5 ft for 0.2 s ("settled"). If waiting
   any longer would leave the arm too little time, it sends the latest prediction anyway
   ("deadline"). The terminal prints a `COMMIT` line, and a `LATE` warning when the arm
   can't make it in time.
6. **Arm** (`robokeeper/pico_motor.py` → `toss_motion_control_USB` on the Pico 2). The
   Pi sends the angle in degrees over USB serial. The Pico runs a trapezoid move through a
   10:1 gear, holds for 3 s, then returns to upright.

![Arm geometry: front view with the upright arm, the swing angle theta to the predicted crossing and the ±65° limits; side view with the arm plane 5.15 in in front of the lenses](docs/images/arm_geometry.svg)

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 5 | Runs everything in `live_keeper.py` |
| Arducam OV9281 stereo kit (Camarray HAT) | 1280 × 800 per eye at 60 fps, lenses 0.30 m apart, just above the floor |
| Raspberry Pi Pico 2 | Firmware in `toss_motion_control_USB/` (flash `build/toss_motion_control_USB.uf2`); USB-A to micro-USB to the Pi, shows up as `/dev/ttyACM0` |
| Motor + goalie arm | 10:1 gear, ±65° firmware limit, pivot 2.05 in above the floor, swinging 5.15 in in front of the lenses. **0° is wherever the arm is when the Pico powers on**: power it up with the arm upright |

## Running it

On the Pi, from this folder, after `git pull`:

```bash
ls /dev/ttyACM*                                  # the Pico is connected
python3 tools/pico_motor_test.py                 # optional: the Pico answers (q to quit)
python3 tools/calibrate_stereo.py roll           # after moving the rig: roll the soccer ball
                                                 # toward the cameras 2-3 times in 20 s
```

Dry run (tracks and prints the angle; the arm doesn't move):

```bash
python3 live_keeper.py --ball dodgeball --pico --pico-dry-run --pico-accel 75 --pico-max-deg 60 \
    --servo-height-m 0.052 --servo-x-m 0 --arm-plane-z-m 0.131 --test demo_dry --record
```

Or start it plainly (`python3 live_keeper.py`) and set everything on the page: the
**Settings** panel lists every flag below. Most apply between kicks; camera, exposure and
turning the Pico or servo on or off restart the program with the new flags (if they fail to
start, it comes back on the previous ones). The panel also shows the matching terminal command.

Live: the same command without `--pico-dry-run`. Open `http://<pi-ip>:8000/`, press **Start**,
and kick. Each kick prints its predictions, a `COMMIT` line and the result, and is saved
to `runs/<date>/<n>_<test>/kick_*.json` (plus a stereo video with `--record`). Type the
measured crossing afterwards (e.g. `left1 x-4.5 h2.4`, in feet) to label the run.

| Option | What it does |
|---|---|
| `--ball dodgeball` (default `soccer`) | Ball model: detector, radius and air drag |
| `--pico`, `--pico-dry-run` | Send the angle to the Pico (or only print it) |
| `--pico-accel 75` | Motor acceleration in rad/s² (arm = 1/10 of that). Sets the arm's speed |
| `--pico-max-deg 60` | Largest angle the Pi will send, either side (firmware limit 65) |
| `--commit-margin-s 0.12` | Slack on top of the arm's travel time before the deadline. Negative values send later and are late on purpose (for checking aim) |
| `--commit-tolerance-ft 0.5` | How closely predictions must agree to count as settled |
| `--record` | Save the stereo video of each kick to `recordings/live/` |
| `--headless` | No web page or preview; arm each kick with Enter |

## Results

### Accuracy

![Measured vs predicted crossings on the goal face for 16 kicks; median error 0.35 ft](docs/images/goal_face_accuracy.png)

Nov 8 kicks with the soccer ball from about 11 m, labelled by tape measure (`runs/2026-11-08`,
chart from `tools/goal_face_chart.py`). Ground shots were mostly within ±0.5 ft (largest error 0.86 ft). Chips
were within 0.5 ft in both x and height when both cameras saw them. In one set of 12 chips,
3 weren't seen by both cameras and got no prediction. See
[runs/README.md](runs/README.md) for every test day.

### Timing: does the arm get there first?

![Per kick: time left when the angle was sent vs the time the arm needed; most kicks fall in the late region](docs/images/arm_timing_commits.png)

On Dec 6 the arm ran live for 33 kicks at 30-90 rad/s². With hard kicks from 6-8 m,
the first reliable prediction comes about 0.5 s before the ball arrives. That's less
than the arm needs for a big swing, so 8 of the 33 arrived in time. The firmware's motion
profile sets the arm's side of this:

![Arm travel time vs angle at 30, 50 and 75 rad/s², against the time the kicks left](docs/images/arm_timing_budget.png)

At 75 rad/s² the arm reaches 30° in 0.53 s and 60° in 0.75 s. The biggest gains come
from shots that are in view for longer (kicked from farther or more slowly) and from a
faster arm. Making the Pi faster helps much less: about 20 ms per tracked position.
Charts from `tools/timing_chart.py runs/2026-12-06/[3-9]_*`.

### Known limits

- The upright arm blocks the upper middle of both camera views, so chips aimed high
  through the middle can be lost.
- High or sharply rising chips can leave the cameras' view before there are enough
  positions to predict from.
- The pivot is low (2 in), so a 1.5 ft paddle can't reach a ground ball more than
  about 2 ft to either side: the angle would have to go past the 60-65° limit.
- Something else moving in view (a person behind the kicker) can be tracked instead of
  the ball. The kick then times out after 8 s with no prediction.

## Repository

| Path | What's there |
|---|---|
| `live_keeper.py` | The live system: cameras, tracking, prediction, commit, Pico, web page |
| `robokeeper/` | Library: trackers (`hybrid.py`, `vision.py`, `appearance.py`), ball models (`balls.py`), stereo (`stereo.py`, `stereo3d.py`), `trajectory.py`, `live.py` (per-kick session), `commit.py`, `servo.py` (arm angle), `pico_motor.py`, trained ball models in `models/` |
| `tools/calibrate_stereo.py` | Stereo calibration: `distances` (tape-measured, once per mounting), `roll` (after moving the rig) |
| `tools/pico_motor_test.py` | Check the Pico link and move the arm by hand |
| `tools/demo_video.py` | Slow-motion presentation video of a recorded kick |
| `tools/goal_face_chart.py`, `tools/timing_chart.py` | The charts above, from run files |
| `tools/replay_runs.py`, `tools/predict_kicks.py`, `tools/profile_stereo.py` | Replay recordings through the pipeline: accuracy and per-stage timing |
| `tools/focus_check.py` | Focus the lenses by the numbers |
| `record_stereo.py`, `track_stereo.py` | Record stereo clips; run the trackers on the stereo feed |
| `toss_motion_control_USB/` | Pico 2 firmware (USB serial, used now); `toss_motion_control/` is the older UART version |
| `runs/` | One JSON per live kick, with a [log of every test day](runs/README.md) |
| `calibration/stereo.json` | The current stereo calibration |
| `docs/tracking_details.md` | Detailed notes on the single-camera and stereo tracking tools |

Tests: `python3 -m unittest discover -s tests`. A fake Pico (`tests/fake_pico.py`) covers
the USB link without hardware.
