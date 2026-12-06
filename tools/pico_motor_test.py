#!/usr/bin/env python3
"""Type goalie angles in degrees on the Pi 5; the Pico turns the stepper there.

Default: toss_motion_control_USB firmware on a Pico 2 plugged into the Pi 5's
USB (found automatically as /dev/ttyACM0). See robokeeper/pico_motor.py.

    python3 tools/pico_motor_test.py              # prompt for commands
    python3 tools/pico_motor_test.py 30 -30       # visit these angles in turn
    python3 tools/pico_motor_test.py --accel 50 --speed 180 45
    python3 tools/pico_motor_test.py --firmware uart   # old UART firmware
    python3 tools/pico_motor_test.py --dry-run    # laptop: just print

At the prompt, type an angle (e.g. 45), "a <rad/s^2>" for the outbound motor
acceleration (1-500, starts at 25) or "v <deg/s>" for the arm speed cap
(5-360). Each move holds 3 s at the target, then returns to 0 slowly
(11.25 deg/s, ~6 s from 65 deg); the Pico answers "Busy" until "Return
complete." Positive should turn the arm to your right standing behind the
cameras; if not, pass --invert. The firmware clamps to +/-65 deg.
"""

import argparse
import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robokeeper.pico_motor import PicoMotor  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("angles", nargs="*", type=float, help="Angles to visit (degrees)")
    parser.add_argument("--firmware", choices=("usb", "uart"), default="usb",
                        help="usb = toss_motion_control_USB (default); uart = toss_motion_control")
    parser.add_argument("--port", help="Serial port (default: Pico USB port, or /dev/ttyAMA0 for uart)")
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--limit-deg", type=float, default=65.0)
    parser.add_argument("--accel", type=float, help="Outbound motor accel, rad/s^2 (usb firmware)")
    parser.add_argument("--speed", type=float, help="Outbound arm speed cap, deg/s (usb firmware)")
    parser.add_argument("--dry-run", action="store_true", help="No serial port; only log")
    parser.add_argument("--wait-s", type=float, default=6.0,
                        help="Wait per angle when the firmware sends no replies (uart)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    motor = PicoMotor(args.port, firmware=args.firmware, invert=args.invert,
                      limit_deg=args.limit_deg, dry_run=args.dry_run,
                      on_reply=lambda text: print(f"  Pico: {text}"))
    try:
        if not args.dry_run:
            print(f"Connected to {motor.port} ({args.firmware} firmware)")
        if args.firmware == "usb":
            # Checks the Pico answers, and confirms the accel and speed if given.
            info = motor.connect(accel=args.accel, speed=args.speed)
            motor.limit_deg = min(args.limit_deg, info["limit_deg"])
            print(f"Pico ready: limit +/-{info['limit_deg']:g} deg, accel {info.get('accel')} "
                  f"rad/s^2, speed cap {info.get('speed')} deg/s")
        else:
            for value, setter in ((args.accel, motor.set_accel), (args.speed, motor.set_speed)):
                if value is not None:
                    setter(value)
                    time.sleep(0.2)
        if args.angles:
            for angle in args.angles:
                motor.state = "sent"
                print(f"-> {motor.move(angle):+.1f} deg")
                if args.dry_run:
                    continue
                if not motor.wait_for("OK", "BUSY", "ERR", timeout_s=1.0):
                    if args.firmware == "usb":
                        print("  no reply: check the USB cable and that the Pico runs "
                              "toss_motion_control_USB")
                        break
                    # toss_motion_control (UART) never replies.
                    print(f"  no reply (normal for toss_motion_control); waiting {args.wait_s:.0f} s")
                    time.sleep(args.wait_s)
                    continue
                if motor.state != "OK" or not motor.wait_for("DONE", timeout_s=30.0):
                    break
            return
        print("Angle in degrees (+ = right, 0 = center), 'a <accel>', 'v <deg/s>', q to quit.")
        while True:
            text = input("> ").strip()
            if text.lower() in ("q", "quit", "exit"):
                break
            if not text:
                continue
            if text[0] in "aAvV" and args.firmware == "usb":
                motor.send(text)
                continue
            try:
                angle = float(text)
            except ValueError:
                print("  not a number (or 'a <accel>' / 'v <deg/s>')")
                continue
            print(f"-> {motor.move(angle):+.1f} deg")
    except (KeyboardInterrupt, EOFError):
        print()
    except RuntimeError as exc:
        print(f"Error: {exc}")
    finally:
        motor.close()


if __name__ == "__main__":
    main()
