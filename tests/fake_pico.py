"""A stand-in for a Pico running toss_motion_control_USB, on a pseudo-terminal.

It speaks the firmware's text protocol (banner, echo, "a"/"v"/angle commands,
"Busy" while the arm is out, "Outbound done", "Return complete.") so the Pi
side can be tested without hardware. Times are scaled by ``time_scale``.
"""

import os
import threading
import time
import tty


class FakePico:
    def __init__(self, limit_deg=72.0, accel=25.0, speed=360.0, time_scale=0.01, banner=True,
                 mute=False):
        self.master, slave = os.openpty()
        tty.setraw(slave)  # no line-discipline echo, like a USB CDC port
        self.port = os.ttyname(slave)
        self._slave = slave  # keep it open so writes before the Pi opens are not lost
        self.limit_deg, self.accel, self.speed = limit_deg, accel, speed
        self.time_scale = time_scale
        self.busy = False
        self.mute = mute  # reads but never answers (wrong firmware)
        self.received = []  # command lines, in order
        self.moves = []     # angles accepted
        self._stop = False
        self._lock = threading.Lock()
        if banner:  # the firmware prints it ~0.1 s after the port opens
            threading.Timer(0.15, self._banner).start()
        threading.Thread(target=self._run, daemon=True).start()

    def _banner(self):
        limit_deg, accel, speed = self.limit_deg, self.accel, self.speed
        self._write(
                "\r\n=== Goalie Arm Speed & Accel Test ===\r\n"
                f"Move (deg):  type {-limit_deg:.1f} to {limit_deg:.1f} (e.g. 45, -72)\r\n"
                f"Accel:       'a <rad/s^2>' (1 to 500, current: {accel:.1f})\r\n"
                f"Max speed:   'v <deg/s>'   (5 to 360, current: {speed:.1f})\r\n"
                "Pauses 3 s at target, then returns to 0 at 11.25 deg/s.\r\n> ")

    def _write(self, text):
        if self.mute or self._stop:
            return
        with self._lock:
            try:
                os.write(self.master, text.encode())
            except OSError:  # closed
                pass

    def _run(self):
        line = ""
        while not self._stop:
            try:
                data = os.read(self.master, 64).decode()
            except OSError:
                return
            for c in data:
                if c in "\r\n":
                    if line:
                        self._write("\r\n")
                        self._command(line.strip())
                        self._write("> ")
                    line = ""
                else:
                    line += c
                    self._write(c)  # echo, as the firmware does

    def _command(self, text):
        self.received.append(text)
        if self.busy:
            self._write("Busy - wait for move to finish.\r\n")
            return
        if text[0] in "aA":
            self.accel = min(500.0, max(1.0, float(text[1:])))
            self._write(f"Outbound accel set to {self.accel:.1f} rad/s^2 "
                        f"(arm: {self.accel / 10:.1f} rad/s^2)\r\n")
        elif text[0] in "vV":
            self.speed = min(360.0, max(5.0, float(text[1:])))
            self._write(f"Outbound speed cap set to {self.speed:.1f} deg/s\r\n")
        else:
            angle = max(-self.limit_deg, min(self.limit_deg, float(text)))
            self.moves.append(angle)
            self.busy = True
            self._write(f"Moving to {angle:.1f} deg (accel={self.accel:.1f} rad/s^2, "
                        f"vmax={self.speed:.0f} deg/s)...\r\n")
            threading.Thread(target=self._move, args=(angle,), daemon=True).start()

    def _move(self, angle):
        time.sleep(0.3 * self.time_scale)
        self._write("\r\nOutbound done: actual 0.300 s vs planned 0.300 s (peak 100.0 deg/s). "
                    "Returning in 3 s...\r\n")
        time.sleep((3.0 + abs(angle) / 11.25) * self.time_scale)
        self.busy = False
        self._write("Return complete.\r\n> ")

    def close(self):
        self._stop = True
        for fd in (self._slave, self.master):
            try:
                os.close(fd)
            except OSError:
                pass
