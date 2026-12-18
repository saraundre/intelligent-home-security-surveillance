# 1. The problem and the pipeline

## What the monitor has to do

A home camera records hours of footage in which nothing happens. The useful part is the few seconds when something does: a pan catching fire, smoke filling a room, someone walking through the hall while the house should be empty. A person cannot watch all of it, so the monitor watches instead and sends a message only when one of those things appears.

That gives the system three jobs:

1. **See**: find fire, smoke and people in each frame, and where they are.
2. **Decide**: tell an event worth a message from one that is not. Smoke is always worth a message. A person in the kitchen at 19:00 usually is not.
3. **Tell**: get a message and a picture to a phone within seconds.

## Why detection and not classification

An image classifier answers "what is this picture of?" with one label for the whole frame. A camera frame often holds several things at once, a person and a lit stove for example, and the one that matters may fill a small corner. An object detector answers a different question: "what objects are in this picture, and where?" It returns a list, with one box, label and confidence per object. The box makes the alert useful, because the snapshot shows the reader exactly what triggered it.

## The pipeline

```mermaid
flowchart LR
    A[Read frame] --> B[Detect objects]
    B --> C[Apply alert rules]
    C -->|alert| D[Draw boxes, save snapshot]
    D --> E[Send to Telegram]
    C -->|no alert| A
    E --> A
```

Each stage lives in its own function, so it can be changed on its own:

| Stage | Code | Chapter |
|---|---|---|
| Read a frame | `cv2.VideoCapture.read` in `monitor.main` | this one |
| Detect | `monitor.detections` | [2](02-detection.md) |
| Decide | `alerts.AlertPolicy.should_alert` | [3](03-alerts.md) |
| Snapshot and send | `cv2.imwrite`, `alerts.TelegramNotifier.send_photo` | [3](03-alerts.md) |

## Reading frames

OpenCV's `VideoCapture` opens a camera by index (`0` is usually the built-in webcam) or a video file by path, and `read()` returns one frame at a time as a NumPy array of shape height × width × 3. The monitor accepts either:

```python
source = int(args.source) if args.source.isdigit() else args.source
cap = cv2.VideoCapture(source)
```

A video file is useful for testing, because it plays back the same scene every time.

One detail matters later. OpenCV stores colour channels in **BGR** order (blue, green, red), while YOLOv5 was trained on images in **RGB** order. Chapter 2 shows where the channels are swapped.

## Why it runs on the laptop

Every frame is processed where it is captured. Only the snapshots of alerts leave the machine, and only to the chat the owner chose. Footage of the inside of a home is private, and a design that never uploads the stream is easier to trust than one that does.
