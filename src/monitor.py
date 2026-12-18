"""Watch a camera feed for fire, smoke and people, and send an alert with a snapshot.

Usage:
    python src/monitor.py                      # webcam 0, alerts to Telegram if configured
    python src/monitor.py --source video.mp4   # a recorded file instead of a camera
    python src/monitor.py --person-hours 22-6  # people alert overnight instead of 10:00 to 15:00

Telegram is configured with two environment variables, TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID. Without them the monitor still runs and saves snapshots,
but sends nothing.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import torch

from alerts import AlertPolicy, TelegramNotifier, alert_caption, parse_hours

ROOT = Path(__file__).resolve().parent.parent
BOX_COLOUR = (0, 0, 255)  # red, in OpenCV's BGR order


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"), help="trained YOLOv5 weights")
    p.add_argument("--source", default="0", help="camera index or video file (default: 0)")
    p.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence (default: 0.25)")
    p.add_argument("--person-hours", default="10-15",
                   help="hours when a person raises an alert, e.g. 10-15; 'always' for any hour")
    p.add_argument("--cooldown", type=float, default=30.0,
                   help="seconds before the same label can alert again (default: 30)")
    p.add_argument("--out", default=str(ROOT / "detected"), help="folder for alert snapshots")
    p.add_argument("--no-display", action="store_true", help="run without a preview window")
    return p.parse_args(argv)


def load_model(weights: str, conf: float):
    """Load the custom weights through the YOLOv5 hub entry point."""
    model = torch.hub.load("ultralytics/yolov5", "custom", path=weights)
    model.conf = conf
    return model


def make_notifier() -> TelegramNotifier | None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if token and chat_id:
        return TelegramNotifier(token, chat_id)
    print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set: snapshots are saved but not sent.")
    return None


def detections(model, frame_bgr):
    """Yield (label, confidence, (x1, y1, x2, y2)) for every box in the frame."""
    results = model(frame_bgr[..., ::-1])  # the model expects RGB
    for *box, conf, cls in results.xyxy[0].tolist():
        yield model.names[int(cls)], conf, tuple(int(v) for v in box)


def draw(frame, label: str, conf: float, box) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOUR, 3)
    cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOUR, 2)


def main(argv=None) -> int:
    args = parse_args(argv)
    person_hours = None if args.person_hours == "always" else parse_hours(args.person_hours)
    policy = AlertPolicy(person_hours=person_hours, cooldown_s=args.cooldown)
    notifier = make_notifier()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.weights, args.conf)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source {args.source!r}.", file=sys.stderr)
        return 1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = datetime.now()
            found = list(detections(model, frame))

            annotated = frame.copy()
            for label, conf, box in found:
                draw(annotated, label, conf, box)
            cv2.putText(annotated, f"{now:%Y-%m-%d %H:%M:%S}", (10, 30),
                        cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 255), 2, cv2.LINE_AA)

            for label in sorted({label for label, _, _ in found}):
                if not policy.should_alert(label, now):
                    continue
                snapshot = out_dir / f"{now:%Y%m%d-%H%M%S}-{label}.jpg"
                cv2.imwrite(str(snapshot), annotated)
                caption = alert_caption(label, now)
                print(f"{caption} -> {snapshot.name}")
                if notifier is not None:
                    try:
                        notifier.send_photo(str(snapshot), caption)
                    except Exception as err:  # a failed send must not stop the monitor
                        print(f"Telegram send failed: {err}", file=sys.stderr)

            if not args.no_display:
                cv2.imshow("Home monitor (q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
