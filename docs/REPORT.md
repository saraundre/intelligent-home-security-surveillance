# Technical Report: Home Security Camera Alerts

## 1. Summary

The system watches a camera feed, detects fire, smoke and people with a fine-tuned YOLOv5s model, and sends a Telegram message with an annotated snapshot when a detection meets the alert rules. Fire and smoke alert at any hour. A person alerts only inside a configurable time window. A per-label cooldown limits each event to one message every 30 seconds. Everything except the alert snapshots stays on the machine running the camera.

The first version, in 2022, was a single Jupyter notebook (in this repository's history). The current version keeps its model and its purpose. It restructures the code into a tested command-line program and corrects the defects listed in section 5.

## 2. System design

```mermaid
flowchart TB
    subgraph mon ["monitor.py"]
        A["VideoCapture"] --> B["detections"]
        B --> C["draw"]
        E["imwrite snapshot"]
    end
    subgraph alr ["alerts.py"]
        D{"AlertPolicy.should_alert"}
        F["TelegramNotifier.send_photo"]
    end
    C --> D
    D -->|yes| E
    E --> F
    F -->|HTTPS| G[("Telegram Bot API")]
```

The code is split along one line: what needs the camera and the model (`monitor.py`), and what does not (`alerts.py`). The alert rules and the Telegram client import neither PyTorch nor OpenCV, so they are unit-tested in isolation.

| Module | Responsibility |
|---|---|
| `monitor.py` | Command-line options, loading the model, the frame loop, drawing, writing snapshots |
| `alerts.py` | Parsing time windows, the alert policy and cooldown, the Telegram request, caption text |

## 3. Model

| Property | Value |
|---|---|
| Architecture | YOLOv5s (Ultralytics) |
| Classes | 0 fire, 1 smoke, 2 person |
| Layers | 213 (after fusing convolution and batch-norm layers) |
| Parameters | 7,018,216 |
| Compute | 15.8 GFLOPs per 640 × 640 image |
| Training | From the COCO-pretrained YOLOv5s checkpoint, 100 epochs |
| File | `weights/best.pt`, 14 MB, checkpoint dated 27 May 2022 |

The figures for layers, parameters and compute are the ones YOLOv5 prints when the checkpoint loads; the 2022 notebook's saved output records them. The class names and the date are stored inside the checkpoint.

The model is loaded through `torch.hub` with the `custom` entry point, which supplies YOLOv5's preprocessing (resizing and padding to the input size), non-maximum suppression and the mapping of boxes back to frame coordinates. Frames are converted from OpenCV's BGR channel order to the RGB order the model was trained on.

The training images, labels and training configuration are not included in the repository, so the model's accuracy cannot be re-measured from what is here. Section 7 describes what that would take.

## 4. Alert policy

| Label | Condition |
|---|---|
| fire, smoke | Any time |
| person | Current time inside `--person-hours` (default `10-15`; `always` disables the window) |
| other | Never |

A detection that passes its condition alerts only if the same label has not alerted in the last `--cooldown` seconds (default 30). Windows that cross midnight, such as `22-6`, are supported. The window start is inclusive and the end exclusive.

When several labels alert on the same frame, each gets its own snapshot and message, and all detections in the frame are drawn on every snapshot.

## 5. Changes from the 2022 version

| 2022 notebook | Current version |
|---|---|
| The clock was read once at start-up, so the person window was checked against the start time. A run started at 11:00 raised person alerts all night, and every caption showed the start time. | The clock is read for every frame, and the caption shows the time of the detection. |
| Only the highest-confidence detection in each frame was considered. Fire behind a more confident person box was ignored. | Every detection is drawn and every label is considered. |
| Frames went to the network in BGR order. | Frames are converted to RGB, the order the model was trained on. |
| An alert went out for every processed frame with a detection, every few seconds for as long as the event lasted. | One alert per label per cooldown period. |
| Telegram credentials and a machine-specific path were written in the code. | Credentials come from environment variables; paths are relative to the repository. |
| `telepot`, a Telegram client no longer maintained, sent the messages. | A direct HTTPS request to the Bot API, with a timeout; a failed send is logged and the monitor keeps running. |
| The YOLOv5 source tree had to be downloaded and arranged by hand, and the snapshot folder created manually. | `torch.hub` fetches YOLOv5; the snapshot folder is created on start. |
| Confidence threshold 0.10, class-agnostic suppression. | Threshold 0.25 by default and adjustable; suppression per class, YOLOv5's default. |

## 6. Testing

**Unit tests** (`tests/test_alerts.py`, 13 tests, standard-library `unittest`) cover parsing of time windows, windows inside a day and across midnight, both window boundaries, hazards at any hour, the person window applied to the time of each detection, independent cooldowns per label, unknown labels, the Telegram request (endpoint, chat ID, caption and file, with `requests.post` mocked) and the caption format. All pass.

**Loop test.** The frame loop was run end to end with the detector replaced by a stand-in that returns a fire box and a person box on every frame, over a generated five-frame video, with `--no-display` and `--person-hours always`. All five frames were processed. Exactly one fire alert and one person alert were raised, the cooldown suppressing the remaining four frames. Both snapshots were written with the expected names and handed to the notifier with the expected captions, and the program exited cleanly at the end of the video.

## 7. Limitations and further work

- **Identity.** "Person" means any person. The time window approximates "someone who should not be here". Distinguishing residents from strangers would need identity models and the consent of the people recorded.
- **Visual ambiguity.** Steam, fog, orange light and reflections can resemble smoke and fire. The confidence threshold is exposed so it can be tuned per room.
- **Re-measuring accuracy.** Measuring precision and recall again needs a labelled test set from the setting where the camera is used. A set of that kind, recorded in the target room, would also support a second round of fine-tuning with YOLOv5's `train.py`.
- **Temporal smoothing.** Requiring a label in several consecutive frames before alerting would remove single-frame false alarms at the cost of a short delay.
