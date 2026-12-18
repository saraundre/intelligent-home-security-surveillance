# Home Security Camera Alerts

A home monitor that watches a camera feed with a YOLOv5 object detector and sends a Telegram alert, with a snapshot of the frame, when it sees fire, smoke, or a person in the house during hours when nobody should be home. The detector is a YOLOv5s model fine-tuned on three classes (fire, smoke and person) and runs on an ordinary laptop CPU.

## How it works

```mermaid
flowchart LR
    A["Camera or<br/>video file"] -->|frame| B["YOLOv5s detector<br/>(fire, smoke, person)"]
    B -->|labels, boxes,<br/>confidences| C{"Alert rules"}
    C -->|fire or smoke,<br/>any hour| D["Snapshot<br/>saved to disk"]
    C -->|person, inside<br/>the set hours| D
    D --> E["Telegram<br/>sendPhoto"]
```

1. Frames are read from a webcam or a video file with OpenCV.
2. Each frame goes through the detector, which returns a box, a label and a confidence for every object it finds.
3. The alert rules decide what is worth a message. Fire and smoke alert at any hour. A person alerts only inside a time window (10:00 to 15:00 by default), so the people who live there do not set it off in the evening.
4. Each label then waits 30 seconds before it can alert again, so one event produces one message, not one per frame.
5. The annotated frame is saved, and sent to a Telegram chat through the Bot API with a caption such as `ATTENTION! Smoke detected at 2026-01-05 12:00:00`.

The [technical guide](docs/GUIDE.md) explains each stage in depth, and the [technical report](docs/REPORT.md) describes the system, the model and how it was tested.

## Getting started

Python 3.9 or later.

```bash
pip install -r requirements.txt
python src/monitor.py
```

The first run downloads the YOLOv5 code through `torch.hub`, which installs its own remaining dependencies. A preview window shows the feed with boxes drawn; press `q` to stop.

To receive alerts on a phone, create a bot with Telegram's [@BotFather](https://t.me/BotFather), send it a message, and set two environment variables before starting:

```bash
export TELEGRAM_BOT_TOKEN="..."   # from BotFather
export TELEGRAM_CHAT_ID="..."     # your chat with the bot
```

Without them the monitor still runs and saves every alert snapshot to `detected/`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Camera index, or a path to a video file |
| `--conf` | `0.25` | Minimum detection confidence |
| `--person-hours` | `10-15` | When a person raises an alert, e.g. `22-6` for overnight, or `always` |
| `--cooldown` | `30` | Seconds before the same label can alert again |
| `--out` | `detected/` | Folder for alert snapshots |
| `--weights` | `weights/best.pt` | Trained detector weights |
| `--no-display` | off | Run without a preview window |

## Project structure

```
src/
  monitor.py        camera loop, detection, drawing, snapshots
  alerts.py         alert rules and Telegram delivery (no PyTorch or OpenCV)
tests/
  test_alerts.py    unit tests for the alert rules
weights/
  best.pt           YOLOv5s fine-tuned on fire, smoke and person (14 MB)
docs/
  GUIDE.md          technical guide: contents and glossary
  01 to 04 *.md     guide chapters
  REPORT.md         technical report
```

## Tests

```bash
python -m unittest discover tests
```

The tests cover the alert rules (time windows, including ones that run past midnight, the cooldown and the label handling) and the request sent to Telegram. They need neither a camera nor the model.

## Tech stack

| Area | Technology |
|---|---|
| Detection | Ultralytics YOLOv5 (YOLOv5s), PyTorch |
| Video | OpenCV |
| Alerts | Telegram Bot API over HTTPS (`requests`) |
| Language | Python |

## Model and licence

`weights/best.pt` is a fine-tune of Ultralytics YOLOv5s, which Ultralytics distributes under the AGPL-3.0 licence. The training images and labels are not part of this repository.
