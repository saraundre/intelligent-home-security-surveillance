# 3. Deciding when to alert

A detector that alerts on every frame is useless within a minute. At a few frames per second, one person crossing a room would produce dozens of messages, and a resident making dinner would produce hundreds. The alert rules in [`src/alerts.py`](../src/alerts.py) turn detections into a small number of messages that matter.

## The rules

```python
def should_alert(self, label, now):
    if label in HAZARD_LABELS:          # fire, smoke
        pass
    elif label == PERSON_LABEL:
        if self.person_hours is not None and not in_window(now.time(), self.person_hours):
            return False
    else:
        return False
    ...cooldown check...
```

| Label | When it alerts |
|---|---|
| fire, smoke | Always. A hazard matters whatever the hour. |
| person | Only inside `person_hours`, by default 10:00 to 15:00, a working day when the home should be empty. |
| anything else | Never. |

## Time windows

The person window is passed as text such as `10-15` or `22:30-06:00` and parsed into two `datetime.time` values. A window can run past midnight, which needs its own case:

```python
def in_window(moment, window):
    start, end = window
    if start <= end:                     # 10:00 to 15:00
        return start <= moment < end
    return moment >= start or moment < end   # 22:00 to 06:00
```

The start is included and the end is not, so `10-15` covers 10:00:00 up to 14:59:59.

The clock is read **for every frame** (`now = datetime.now()` inside the loop), and the window is checked against that reading. A monitor started in the morning and left running overnight therefore applies the window correctly at every hour.

## The cooldown

After a label alerts, it cannot alert again for `cooldown_s` seconds (30 by default). Each label has its own timer, so smoke detected ten seconds after fire still gets through:

```python
last = self._last_sent.get(label)
if last is not None and (now - last).total_seconds() < self.cooldown_s:
    return False
self._last_sent[label] = now
return True
```

If an event goes on for longer than the cooldown, a new message arrives every 30 seconds, which tells the reader it is still happening.

## Sending to Telegram

Telegram bots are driven through a plain HTTPS API. Sending a photo is a single multipart `POST` to `https://api.telegram.org/bot<token>/sendPhoto`, with the chat ID, a caption and the image file:

```python
requests.post(
    self.url,
    data={"chat_id": self.chat_id, "caption": caption},
    files={"photo": photo},
    timeout=self.timeout_s,
)
```

Two values are needed:

- the **bot token**, which BotFather gives when the bot is created, and
- the **chat ID** of the conversation to send to. After sending the bot any message, it appears in the response from `https://api.telegram.org/bot<token>/getUpdates`.

Both are read from the environment variables `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` and never written in the code. A token in source code is a token anyone with the code can use, and code gets shared.

Sending is wrapped so that a network failure is logged and the monitor keeps watching. A camera that stops watching because Wi-Fi dropped is worse than one that misses a message.

## Why the rules are separate from the camera code

`alerts.py` imports nothing from PyTorch or OpenCV. The rules can be tested in milliseconds, with made-up times and labels, on a machine with no camera and no model. Chapter 4 shows the tests.
