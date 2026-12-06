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

Replies are mapped to ``state``: OK (move accepted), BUSY, ERR, AT (reached
the target) and DONE (back at 0, ready). The USB firmware's text replies are
mapped to these; toss_motion_control (UART) sends none.
"""

import glob
import logging
import math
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
            self.state = self._state_of(text) or self.state
            logging.debug("Pico <- %s", text)
            if self.on_reply:
                self.on_reply(text)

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
