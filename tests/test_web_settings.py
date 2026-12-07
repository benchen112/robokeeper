import unittest

from live_keeper import (HIDDEN_SETTINGS, LIVE_SETTINGS, SETTINGS_SECTIONS, build_parser,
                         resolve_args)
from robokeeper.web_settings import (form_value, parse_settings, settings_argv,
                                     settings_schema)

DEMO = ["--ball=dodgeball", "--pico", "--pico-dry-run", "--pico-accel=75", "--pico-max-deg=60",
        "--servo-height-m=0.052", "--arm-plane-z-m=0.131", "--test=demo_dry", "--record"]


def form(parser, argv):
    """The values the page sends back for an unedited form."""
    current = parse_settings(parser, argv)
    return {a["dest"]: a["value"] for sec in settings_schema(
        parser, current, current, SETTINGS_SECTIONS, LIVE_SETTINGS, HIDDEN_SETTINGS)
        for a in sec["fields"]}


class WebSettingsTests(unittest.TestCase):
    def setUp(self):
        self.parser = build_parser()

    def test_unedited_form_gives_back_the_same_flags(self):
        values = form(self.parser, DEMO)
        argv = settings_argv(self.parser, values, parse_settings(self.parser, DEMO))
        self.assertEqual(vars(parse_settings(self.parser, argv)),
                         vars(parse_settings(self.parser, DEMO)))
        self.assertNotIn("--servo-x-m=0", argv)  # defaults left out

    def test_every_flag_is_on_the_form_except_hidden(self):
        dests = set(form(self.parser, []))
        flags = {a.dest for a in self.parser._actions if a.option_strings and a.dest != "help"}
        self.assertEqual(dests, flags - HIDDEN_SETTINGS)
        self.assertTrue(LIVE_SETTINGS <= flags)

    def test_edits_become_flags(self):
        values = form(self.parser, DEMO)
        values.update(pico_dry_run=False, commit_margin_s="-0.2", meter_rows="0,1", test="")
        argv = settings_argv(self.parser, values, parse_settings(self.parser, DEMO))
        args = parse_settings(self.parser, argv)
        self.assertFalse(args.pico_dry_run)
        self.assertEqual(args.commit_margin_s, -0.2)
        self.assertEqual(args.meter_rows, (0.0, 1.0))
        self.assertIsNone(args.test)

    def test_hidden_flags_keep_their_value(self):
        current = parse_settings(self.parser, ["--port=8080"])
        argv = settings_argv(self.parser, {"ball": "dodgeball"}, current)
        self.assertIn("--port=8080", argv)

    def test_bad_values_raise_instead_of_exiting(self):
        with self.assertRaises(ValueError):
            parse_settings(self.parser, ["--pico-accel=fast"])
        with self.assertRaises(ValueError):
            parse_settings(self.parser, ["--ball=beachball"])
        args = parse_settings(self.parser, ["--pico", "--servo"])
        self.parser.raise_errors = True
        with self.assertRaises(ValueError):
            resolve_args(self.parser, args)

    def test_effective_value_shown_when_auto(self):
        parser = self.parser
        requested = parse_settings(parser, DEMO)
        effective = resolve_args(parser, parse_settings(parser, DEMO))
        fields = {f["dest"]: f for sec in settings_schema(parser, requested, effective,
                                                          SETTINGS_SECTIONS, LIVE_SETTINGS)
                  for f in sec["fields"]}
        self.assertEqual(fields["drag_per_m"]["value"], "")
        self.assertEqual(fields["drag_per_m"]["effective"], form_value(effective.drag_per_m))
        self.assertEqual(fields["arm_zero"]["effective"], "up")
        self.assertFalse(fields["fps"]["live"])
        self.assertTrue(fields["commit_margin_s"]["live"])


if __name__ == "__main__":
    unittest.main()
