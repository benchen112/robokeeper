"""Command-line flags as a web form: live_keeper.py's settings panel.

The form is built from the argparse parser, so every flag shows up, new ones
included. The page sends back one value per flag (checkbox -> bool, anything
else -> text, empty = the flag's default); ``settings_argv`` turns that into the
argument list the program would be started with, and ``parse_settings`` checks
it with the same parser, raising ValueError instead of exiting.
"""

import argparse
import shlex


class SettingsParser(argparse.ArgumentParser):
    """ArgumentParser whose errors can raise ValueError (``raise_errors``) for the web form."""

    raise_errors = False

    def error(self, message):
        if self.raise_errors:
            raise ValueError(message)
        super().error(message)


def flag_actions(parser):
    """The parser's --flags in order (not -h)."""
    return [a for a in parser._actions
            if a.option_strings and not isinstance(a, argparse._HelpAction)]


def _flag(action):
    return max(action.option_strings, key=len)


def _is_switch(action):
    return isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction))


def form_value(value):
    """A parsed value as the form shows it ('' for unset, '0.4,1' for a pair)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, (tuple, list)):
        return ",".join(str(form_value(v)) for v in value)
    return str(value)


def parse_settings(parser, argv):
    """Parse argv with ``parser``; bad values raise ValueError (not SystemExit)."""
    parser.raise_errors = True
    try:
        return parser.parse_args(argv)
    finally:
        parser.raise_errors = False


def settings_argv(parser, values, current):
    """The argument list for the form ``values`` (dest -> bool or text).

    Flags missing from ``values`` keep their value in ``current`` (a parsed
    namespace), so fields the page does not show stay as they were. Values
    equal to the default are left out, so the command stays short.
    """
    argv = []
    for action in flag_actions(parser):
        value = values.get(action.dest, form_value(getattr(current, action.dest)))
        if _is_switch(action):
            if bool(value) != bool(action.default):
                argv.append(_flag(action))
            continue
        text = str(value).strip()
        if not text:
            continue
        try:
            convert = action.type or str
            if convert(text) == action.default:
                continue
        except (TypeError, ValueError, argparse.ArgumentTypeError):
            pass  # left in, so parse_settings reports it
        argv.append(f"{_flag(action)}={text}")
    return argv


def command_line(script, argv):
    return " ".join(["python3", script, shlex.join(argv)]).strip()


def settings_schema(parser, requested, effective, sections, live, hidden=()):
    """Form description for the page: sections of fields, each with its value.

    ``requested``: what the flags say (parsed argv); ``effective``: what the
    program runs with (defaults filled in from the ball, the Pico, the camera
    calibration...), shown where it differs. ``sections``: (title, [dest, ...])
    in page order; flags in none of them go under "Other". ``live``: dests that
    apply between kicks without a restart. ``hidden``: dests not shown.
    """
    actions = {a.dest: a for a in flag_actions(parser) if a.dest not in hidden}
    placed = {dest for _, dests in sections for dest in dests}
    rest = [dest for dest in actions if dest not in placed]
    out = []
    for title, dests in list(sections) + [("Other", rest)]:
        fields = []
        for dest in dests:
            action = actions.get(dest)
            if action is None:
                continue
            kind = ("switch" if _is_switch(action) else "choice" if action.choices
                    else "number" if action.type in (int, float) else "text")
            value = form_value(getattr(requested, dest))
            now = form_value(getattr(effective, dest, None))
            fields.append({
                "dest": dest, "flag": _flag(action), "kind": kind,
                "choices": [str(c) for c in action.choices] if action.choices else None,
                "step": "1" if action.type is int else "any",
                "help": (action.help or "").replace("%%", "%"),
                "default": form_value(action.default),
                "value": value,
                "effective": now if now != value else None,
                "live": dest in live,
            })
        if fields:
            out.append({"title": title, "fields": fields})
    return out
