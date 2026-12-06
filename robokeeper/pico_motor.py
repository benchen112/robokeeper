"""Drive the goalie stepper through a Pico 2 from the Pi 5.

Two Pico firmwares are supported (``firmware=``):

``"usb"`` (default): toss_motion_control_USB/. Plug the Pico's USB into the
    Pi 5; it appears as /dev/ttyACM0 (found automatically). Commands are text
    lines: an arm angle in DEGREES (absolute, 0 = center), ``a <rad/s^2>`` to
    set the outbound motor acceleration, ``v <deg/s>`` to cap the arm speed.
    The firmware assumes the 10:1 gearbox, holds 3 s at the target, then
    returns to 0 slowly (11.25 deg/s) and answers "Busy" until it is back.
``"uart"``: toss_motion_control/ or pi5_UART_motor_test/, wired Pi GPIO14 TXD
    (pin 8) -> Pico GP1 (pin 2), GND -- GND, on /dev/ttyAMA0
    (``dtparam=uart0=on``). Angles are sent in RADIANS.

Both step on GP27 (Pico pin 32) and set direction on GP28 (pin 34).

With the USB firmware, ``connect(accel, speed)`` checks the link before a
session: it reads the banner (the firmware's angle limit and current
settings), sets the outbound acceleration and speed cap, and waits for the
Pico to confirm each. The firmware keeps those settings until it is unplugged,
so setting them every time keeps the Pi and the Pico in agreement.

Replies are mapped to ``state`` (SENT right after ``move``): OK (move accepted), BUSY, ERR, AT (reached
the target) and DONE (back at 0, ready). The USB firmware's text replies are
mapped to these; toss_motion_control (UART) sends none.
"""

from collections import deque
import glob
import logging
import math
import re
import threading
import time

# USB firmware text -> state. Checked in order against each reply line.
USB_REPLIES = (
    ("Moving to", "OK"),
    ("Busy", "BUSY"),
    ("Outbound done", "AT"),
    ("Return complete", "DONE"),
    ("Invalid", "ERR"),
    ("Enter an angle", "ERR"),
    ("Could not schedule", "ERR"),
)


# Banner lines of toss_motion_control_USB: the limits it was built with.
BANNER_LIMIT = re.compile(r"Move \(deg\):\s*type\s*(-?[\d.]+) to (-?[\d.]+)")
BANNER_ACCEL = re.compile(r"Accel:.*\(([\d.]+) to ([\d.]+), current: ([\d.]+)\)")
BANNER_SPEED = re.compile(r"Max speed:.*\(([\d.]+) to ([\d.]+), current: ([\d.]+)\)")
# The firmware's built-in values, for when the banner was missed.
FIRMWARE_DEFAULTS = {"limit_deg": 72.0, "accel_range": (1.0, 500.0), "speed_range": (5.0, 360.0)}


def find_pico_usb_port():
    """The Pico's USB serial port: by-id name first, else the first ttyACM."""
    for pattern in ("/dev/serial/by-id/usb-Raspberry_Pi_Pico*", "/dev/ttyACM*"):
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]
    raise RuntimeError("No Pico USB serial port found: is the Pico plugged into the Pi's USB "
                       "and flashed with toss_motion_control_USB? (ls /dev/ttyACM*)")


class PicoMotor:
    """Angle commands to the Pico. ``dry_run`` only logs, for laptops.

    ``invert`` flips the direction if positive angles turn the wrong way.
    ``on_reply`` is called with each reply line from the Pico (reader thread).
    """

    def __init__(self, port=None, *, firmware="usb", baud=115200, invert=False, limit_deg=72.0,
                 dry_run=False, on_reply=None):
        if firmware not in ("usb", "uart"):
            raise ValueError(f"firmware must be 'usb' or 'uart', not {firmware!r}")
        self.firmware = firmware
        self.invert = invert
        self.limit_deg = limit_deg
        self.dry_run = dry_run
        self.on_reply = on_reply
        self.angle = None
        self.state = "unknown"  # OK, BUSY, ERR, AT or DONE (see module docstring)
        self.lock = threading.Lock()
        self.serial = None
        self._reader = None
        self._last_command = None
        self.replies = deque(maxlen=200)  # (monotonic time, line)
        self.firmware_info = dict(FIRMWARE_DEFAULTS)  # updated from the banner
        if not dry_run:
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError("pyserial is missing: sudo apt install python3-serial") from exc
            if port is None:
                port = find_pico_usb_port() if firmware == "usb" else "/dev/ttyAMA0"
            self.port = port
            # Baud is ignored over USB. Opening asserts DTR, which makes the USB
            # firmware print its banner.
            self.serial = serial.Serial(port, baud, timeout=0.2, write_timeout=0.5)
            self.serial.reset_input_buffer()
            self._reader = threading.Thread(target=self._read_replies, daemon=True)
            self._reader.start()

    def _read_replies(self):
        while self.serial is not None:
            try:
                line = self.serial.readline()
            except Exception:  # port closed under us
                return
            text = line.decode("ascii", "replace").strip()
            # The USB firmware prints a "> " prompt and echoes typed characters.
            while text.startswith(">"):
                text = text[1:].strip()
            if not text or text == self._last_command:
                continue
            self.replies.append((time.monotonic(), text))
            self._read_banner(text)
            self.state = self._state_of(text) or self.state
            logging.debug("Pico <- %s", text)
            if self.on_reply:
                self.on_reply(text)

    def _read_banner(self, text):
        info = self.firmware_info
        if match := BANNER_LIMIT.search(text):
            info["limit_deg"] = float(match.group(2))
            info["banner"] = True
        elif match := BANNER_ACCEL.search(text):
            info["accel_range"] = (float(match.group(1)), float(match.group(2)))
            info["accel"] = float(match.group(3))
        elif match := BANNER_SPEED.search(text):
            info["speed_range"] = (float(match.group(1)), float(match.group(2)))
            info["speed"] = float(match.group(3))

    def wait_reply(self, *prefixes, since, timeout_s=1.0):
        """The first reply line after ``since`` (monotonic) starting with a prefix, or None."""
        deadline = time.monotonic() + timeout_s
        while True:
            for when, text in list(self.replies):
                if when >= since and text.startswith(prefixes):
                    return text
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def connect(self, accel=None, speed=None, timeout_s=2.0, busy_wait_s=12.0):
        """USB firmware: confirm the Pico answers and set accel (rad/s^2) and speed cap (deg/s).

        Raises RuntimeError with what to check when it does not answer. If the
        arm is still out from an earlier move, waits up to ``busy_wait_s`` for it.
        Returns ``firmware_info`` (limit_deg, accel, speed, ranges).
        """
        self._usb_only("connect")
        if self.dry_run:
            self.firmware_info.update(accel=accel, speed=speed)
            for value, setter in ((accel, self.set_accel), (speed, self.set_speed)):
                if value is not None:
                    setter(value)
            return self.firmware_info
        # The banner comes ~0.1 s after the port opens; a missed one is not fatal.
        self.wait_reply("Pauses", since=0, timeout_s=0.6)
        info = self.firmware_info
        settings = (("a", accel, "accel_range", "Outbound accel set to", "accel"),
                    ("v", speed, "speed_range", "Outbound speed cap set to", "speed"))
        for letter, value, range_key, confirm, key in settings:
            if value is None:
                continue
            low, high = info[range_key]
            if not low <= value <= high:
                raise ValueError(f"{key} {value:g} is outside the firmware's {low:g}-{high:g}")
            give_up = time.monotonic() + busy_wait_s
            while True:
                sent = time.monotonic()
                self.send(f"{letter} {value:g}")
                reply = self.wait_reply(confirm, "Busy", since=sent, timeout_s=timeout_s)
                if reply is None:
                    raise RuntimeError(
                        f"The Pico on {self.port} did not answer '{letter} {value:g}' within "
                        f"{timeout_s:g} s. Check: the micro-USB cable carries data (not "
                        "charge-only), the Pico runs toss_motion_control_USB (its banner starts "
                        "'=== Goalie Arm'), and no other program (screen, minicom, "
                        "pico_motor_test.py) has the port open.")
                if reply.startswith(confirm):
                    info[key] = float(re.findall(r"[\d.]+", reply)[0])
                    break
                if time.monotonic() > give_up:
                    raise RuntimeError("The Pico stays Busy: the arm is still out or returning. "
                                       "Wait for it to get back to 0 and start again.")
                logging.info("Pico busy (arm returning to 0); waiting")
                self.wait_reply("Return complete", since=sent, timeout_s=2.0)
        self.state = "DONE"  # idle: it accepted the settings
        return info

    def _state_of(self, text):
        if self.firmware == "uart":
            return text.split()[0]
        for prefix, state in USB_REPLIES:
            if text.startswith(prefix):
                return state
        return None

    def send(self, command):
        """Send one raw command line, e.g. "45", "a 50" or "v 180"."""
        with self.lock:
            self._last_command = command.strip()
            if self.serial is not None:
                self.serial.write(f"{command.strip()}\n".encode("ascii"))
            else:
                logging.info("Pico motor (dry run) -> %s", command.strip())

    def move(self, angle_deg):
        """Send an absolute arm angle in degrees (+ toward +X). Returns it, clamped."""
        angle = max(-self.limit_deg, min(self.limit_deg, float(angle_deg)))
        signed = -angle if self.invert else angle
        self.angle = angle
        self.state = "SENT"  # until the Pico's reply (OK, then AT and DONE)
        if self.firmware == "usb":
            self.send(f"{signed:.2f}")
        else:
            self.send(f"{math.radians(signed):.4f}")
        return angle

    def set_accel(self, motor_rad_s2):
        """Outbound motor acceleration (USB firmware: 1-500 rad/s^2, arm = /10)."""
        self._usb_only("set_accel")
        self.send(f"a {float(motor_rad_s2):g}")

    def set_speed(self, arm_deg_s):
        """Outbound arm speed cap (USB firmware: 5-360 deg/s)."""
        self._usb_only("set_speed")
        self.send(f"v {float(arm_deg_s):g}")

    def _usb_only(self, name):
        if self.firmware != "usb":
            raise RuntimeError(f"{name} needs the USB firmware (toss_motion_control_USB)")

    def center(self):
        self.move(0.0)

    def wait_for(self, *states, timeout_s=10.0):
        """Wait until the last reply is one of ``states``; True if it arrived."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.state in states:
                return True
            time.sleep(0.005)
        return False

    def relax(self):
        """No-op: the stepper driver holds position; kept for ServoArm parity."""

    def close(self):
        with self.lock:
            port, self.serial = self.serial, None
        if port is not None:
            port.close()
        if self._reader is not None:
            self._reader.join(timeout=1.0)
