import time
import unittest

from fake_pico import FakePico
from robokeeper.pico_motor import PicoMotor


class PicoMotorLinkTests(unittest.TestCase):
    def setUp(self):
        self.fake = None
        self.motor = None

    def tearDown(self):
        if self.motor:
            self.motor.close()
        if self.fake:
            self.fake.close()

    def open(self, **fake):
        self.fake = FakePico(**fake)
        self.motor = PicoMotor(self.fake.port)
        return self.motor

    def test_connect_sets_and_confirms_accel_and_speed(self):
        info = self.open().connect(accel=300, speed=200)
        self.assertEqual((info["accel"], info["speed"]), (300.0, 200.0))
        self.assertEqual(self.fake.received, ["a 300", "v 200"])
        self.assertEqual(self.motor.state, "DONE")

    def test_reads_the_firmware_angle_limit_from_the_banner(self):
        info = self.open(limit_deg=90.0).connect(accel=100)
        self.assertEqual(info["limit_deg"], 90.0)

    def test_a_move_goes_out_and_comes_back(self):
        motor = self.open()
        motor.connect(accel=300)
        motor.move(31.5)
        self.assertTrue(motor.wait_for("AT", "DONE", timeout_s=2))
        self.assertTrue(motor.wait_for("DONE", timeout_s=2))
        self.assertEqual(self.fake.moves, [31.5])

    def test_max_angle_clamps_on_the_pi(self):
        motor = self.open()
        motor.connect(accel=300)
        motor.limit_deg = 45
        self.assertEqual(motor.move(-80), -45)
        self.assertTrue(motor.wait_for("DONE", timeout_s=2))
        self.assertEqual(self.fake.moves, [-45.0])

    def test_waits_while_the_arm_is_still_returning(self):
        motor = self.open(time_scale=0.1)  # back after ~0.3 + 0.6 s
        motor.connect(accel=300)
        motor.move(20)
        time.sleep(0.05)
        info = motor.connect(accel=400)
        self.assertEqual(info["accel"], 400.0)
        self.assertIn("a 400", self.fake.received)

    def test_out_of_range_accel_is_refused_before_sending(self):
        with self.assertRaises(ValueError):
            self.open().connect(accel=900)
        self.assertEqual(self.fake.received, [])

    def test_silent_port_explains_what_to_check(self):
        motor = self.open(mute=True)
        with self.assertRaises(RuntimeError) as caught:
            motor.connect(accel=300, timeout_s=0.3)
        self.assertIn("toss_motion_control_USB", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
