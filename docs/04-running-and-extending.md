# 4. Running, testing and extending

## Running

```bash
pip install -r requirements.txt
python src/monitor.py                       # webcam 0
python src/monitor.py --source hallway.mp4  # a recorded video
python src/monitor.py --person-hours 22-6 --cooldown 60 --no-display
```

On the first run `torch.hub` downloads the YOLOv5 code into its cache (usually `~/.cache/torch/hub`) and installs any of its requirements that are missing. Later runs start from the cache.

Snapshots are written to `detected/` with the time and label in the name, for example `20260105-120000-smoke.jpg`, so the folder doubles as a log of every alert.

## Testing

```bash
python -m unittest discover tests
```

The suite in [`tests/test_alerts.py`](../tests/test_alerts.py) checks the alert rules without a camera or a model:

| Test | Checks |
|---|---|
| `ParseHours` | `10-15` and `22:30-06:00` parse; nonsense is rejected |
| `InWindow` | daytime windows, windows past midnight, the start included and the end excluded |
| `Policy` | fire and smoke at any hour, person only inside the window, the window applied to the time of each detection, an independent cooldown per label, unknown labels ignored |
| `Telegram` | the request goes to the `sendPhoto` endpoint with the chat ID, caption and file; the caption format |

The Telegram test replaces `requests.post` with a mock, so it sends nothing.

To check the whole loop without the real model, the detector can be replaced in the same way. Patch `monitor.load_model` to return an object whose call returns fixed boxes, and run `monitor.main` on a short video file with `--no-display`. Every stage after detection then runs for real: drawing, rules, snapshots and the hand-off to the notifier.

## Known limits

- **A person is anyone.** The detector knows the class "person", not who the person is. The time window stands in for "someone who should not be here", so a resident who comes home early triggers an alert. Telling residents from strangers would need face or re-identification models and the consent of everyone recorded.
- **Fire and smoke are visually ambiguous.** Steam, fog, orange light and reflections can resemble them, and a small flame far from the camera may cover only a few pixels. The confidence threshold trades missed events against false alarms, and the right value depends on the room.
- **One camera per process.** Each camera runs its own copy of the monitor.

## Ideas for extension

- **Per-zone rules.** Alert on a person only inside a region of the frame, such as a doorway, by checking whether the box centre falls in a polygon.
- **Persistence.** Require a label in several consecutive frames before alerting, which removes one-frame flickers at little cost in delay.
- **Retraining.** With labelled images from the actual room, fine-tune again with YOLOv5's `train.py` and replace `weights/best.pt`.
- **A clip, not a frame.** Keep the last few seconds in a ring buffer and send a short video with the alert.
- **Other channels.** `TelegramNotifier` has a single method, `send_photo`. An email or push-notification class with the same method can replace it without changing the loop.
