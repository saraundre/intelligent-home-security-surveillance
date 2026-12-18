"""Alert rules and Telegram delivery.

Kept free of PyTorch and OpenCV so the rules can be tested on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Optional

import requests

HAZARD_LABELS = frozenset({"fire", "smoke"})
PERSON_LABEL = "person"


def parse_hours(text: str) -> tuple[time, time]:
    """Turn "10-15" or "22:30-06:00" into a (start, end) pair of times."""
    try:
        start_text, end_text = text.split("-")
        return _parse_clock(start_text), _parse_clock(end_text)
    except ValueError as err:
        raise ValueError(f"expected hours like 10-15 or 22:30-06:00, got {text!r}") from err


def _parse_clock(text: str) -> time:
    text = text.strip()
    if ":" in text:
        hour, minute = text.split(":")
        return time(int(hour), int(minute))
    return time(int(text))


def in_window(moment: time, window: tuple[time, time]) -> bool:
    """True if moment falls inside the window. A window may run past midnight."""
    start, end = window
    if start <= end:
        return start <= moment < end
    return moment >= start or moment < end


@dataclass
class AlertPolicy:
    """Decides whether a detection should raise an alert.

    Fire and smoke alert at any hour. A person alerts only inside
    person_hours, for example the hours when the home should be empty.
    Each label then waits cooldown_s seconds before it can alert again,
    so one event does not produce a message for every frame.
    """

    person_hours: Optional[tuple[time, time]] = (time(10), time(15))
    cooldown_s: float = 30.0
    _last_sent: dict[str, datetime] = field(default_factory=dict, repr=False)

    def should_alert(self, label: str, now: datetime) -> bool:
        if label in HAZARD_LABELS:
            pass
        elif label == PERSON_LABEL:
            if self.person_hours is not None and not in_window(now.time(), self.person_hours):
                return False
        else:
            return False

        last = self._last_sent.get(label)
        if last is not None and (now - last).total_seconds() < self.cooldown_s:
            return False
        self._last_sent[label] = now
        return True


class TelegramNotifier:
    """Sends a photo with a caption through the Telegram Bot API."""

    API = "https://api.telegram.org/bot{token}/sendPhoto"

    def __init__(self, token: str, chat_id: str, timeout_s: float = 10.0):
        self.url = self.API.format(token=token)
        self.chat_id = chat_id
        self.timeout_s = timeout_s

    def send_photo(self, image_path: str, caption: str) -> None:
        with open(image_path, "rb") as photo:
            response = requests.post(
                self.url,
                data={"chat_id": self.chat_id, "caption": caption},
                files={"photo": photo},
                timeout=self.timeout_s,
            )
        response.raise_for_status()


def alert_caption(label: str, when: datetime) -> str:
    return f"ATTENTION! {label.capitalize()} detected at {when:%Y-%m-%d %H:%M:%S}"
