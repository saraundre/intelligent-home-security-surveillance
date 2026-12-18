"""Tests for the alert rules. Run with: python -m unittest discover tests"""

import sys
import unittest
from datetime import datetime, time, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from alerts import AlertPolicy, TelegramNotifier, alert_caption, in_window, parse_hours  # noqa: E402

NOON = datetime(2026, 1, 5, 12, 0, 0)
NIGHT = datetime(2026, 1, 5, 3, 0, 0)


class ParseHours(unittest.TestCase):
    def test_whole_hours(self):
        self.assertEqual(parse_hours("10-15"), (time(10), time(15)))

    def test_minutes(self):
        self.assertEqual(parse_hours("22:30-06:00"), (time(22, 30), time(6)))

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            parse_hours("ten to three")


class InWindow(unittest.TestCase):
    def test_daytime_window(self):
        window = (time(10), time(15))
        self.assertTrue(in_window(time(12), window))
        self.assertTrue(in_window(time(10), window))
        self.assertFalse(in_window(time(15), window))
        self.assertFalse(in_window(time(3), window))

    def test_window_past_midnight(self):
        window = (time(22), time(6))
        self.assertTrue(in_window(time(23), window))
        self.assertTrue(in_window(time(3), window))
        self.assertFalse(in_window(time(12), window))


class Policy(unittest.TestCase):
    def test_fire_and_smoke_alert_at_any_hour(self):
        policy = AlertPolicy()
        self.assertTrue(policy.should_alert("fire", NIGHT))
        self.assertTrue(policy.should_alert("smoke", NIGHT))

    def test_person_only_inside_the_window(self):
        policy = AlertPolicy(person_hours=(time(10), time(15)))
        self.assertFalse(policy.should_alert("person", NIGHT))
        self.assertTrue(policy.should_alert("person", NOON))

    def test_window_uses_the_time_of_each_detection(self):
        # The 2022 notebook read the clock once at start-up, so a run started
        # at 11:00 kept raising person alerts through the night.
        policy = AlertPolicy(person_hours=(time(10), time(15)), cooldown_s=0)
        self.assertTrue(policy.should_alert("person", NOON))
        self.assertFalse(policy.should_alert("person", NOON + timedelta(hours=15)))

    def test_person_always_when_no_window(self):
        policy = AlertPolicy(person_hours=None)
        self.assertTrue(policy.should_alert("person", NIGHT))

    def test_cooldown_per_label(self):
        policy = AlertPolicy(cooldown_s=30)
        self.assertTrue(policy.should_alert("fire", NOON))
        self.assertFalse(policy.should_alert("fire", NOON + timedelta(seconds=10)))
        self.assertTrue(policy.should_alert("smoke", NOON + timedelta(seconds=10)))
        self.assertTrue(policy.should_alert("fire", NOON + timedelta(seconds=31)))

    def test_unknown_label_never_alerts(self):
        self.assertFalse(AlertPolicy().should_alert("cat", NOON))


class Telegram(unittest.TestCase):
    def test_send_photo_posts_chat_caption_and_file(self):
        notifier = TelegramNotifier("TOKEN", "123")
        snapshot = Path(__file__).resolve()
        with mock.patch("alerts.requests.post") as post:
            notifier.send_photo(str(snapshot), "caption")
        url = post.call_args.args[0]
        kwargs = post.call_args.kwargs
        self.assertEqual(url, "https://api.telegram.org/botTOKEN/sendPhoto")
        self.assertEqual(kwargs["data"], {"chat_id": "123", "caption": "caption"})
        self.assertIn("photo", kwargs["files"])
        post.return_value.raise_for_status.assert_called_once()

    def test_caption(self):
        self.assertEqual(alert_caption("smoke", NOON), "ATTENTION! Smoke detected at 2026-01-05 12:00:00")


if __name__ == "__main__":
    unittest.main()
