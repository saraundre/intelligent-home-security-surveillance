# Technical Guide

This guide explains how the home monitor works, from the ideas behind it to the code in [`src/`](../src). Each chapter covers one part of the system: first the concepts, in plain terms, then how the code puts them to work.

No background in computer vision is assumed. Some familiarity with Python helps for the code excerpts.

## Chapters

| # | Chapter | Covers |
|---|---|---|
| 1 | [The problem and the pipeline](01-overview.md) | What a camera monitor has to do, the stages, why detection rather than classification |
| 2 | [Detecting fire, smoke and people](02-detection.md) | How YOLO works, what the weights contain, confidence and overlapping boxes |
| 3 | [Deciding when to alert](03-alerts.md) | The alert rules, time windows, the cooldown, the Telegram Bot API |
| 4 | [Running, testing and extending](04-running-and-extending.md) | Setup, the test suite, known limits, ideas for extension |

## The system in one page

```mermaid
sequenceDiagram
    participant C as Camera
    participant M as monitor.py
    participant Y as YOLOv5s
    participant P as AlertPolicy
    participant T as Telegram
    loop every frame
        C->>M: BGR frame
        M->>Y: RGB frame
        Y-->>M: boxes, labels, confidences
        M->>P: should_alert(label, now)?
        alt alert
            M->>M: draw boxes, save snapshot
            M->>T: sendPhoto(chat_id, photo, caption)
        end
    end
```

| Part | Where | Library |
|---|---|---|
| Read frames | `monitor.main` | OpenCV `VideoCapture` |
| Detect | `monitor.detections` | YOLOv5 through `torch.hub` |
| Decide | `alerts.AlertPolicy` | standard library only |
| Notify | `alerts.TelegramNotifier` | `requests` |

## Glossary

| Term | Meaning |
|---|---|
| Bounding box | The rectangle, given by two corners (x1, y1) and (x2, y2), that a detector draws around an object |
| Class | One of the kinds of object the detector knows: here fire, smoke and person |
| Confidence | The detector's score, from 0 to 1, for how likely a box is to contain an object of its class |
| Cooldown | The time a label must wait after an alert before it can alert again |
| Fine-tuning | Training a model that was already trained on a large general dataset further on a smaller, specific one |
| IoU | Intersection over union: the overlap of two boxes divided by the area they cover together |
| NMS | Non-maximum suppression: removing boxes that overlap a higher-scoring box of the same class |
| Weights | The learned numbers inside a trained network, stored here in `best.pt` |
| YOLO | "You Only Look Once", a family of detectors that find every object in an image in one pass of the network |
