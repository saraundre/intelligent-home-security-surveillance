# 2. Detecting fire, smoke and people

## How YOLO finds objects

Older detectors worked in two steps: propose regions that might contain something, then classify each region. YOLO ("You Only Look Once") does both in a single pass of one network. It divides the image into a grid. For every grid cell and several preset box shapes (anchors), it predicts:

- how far to shift and stretch the anchor so it fits an object,
- how likely it is that an object is there at all, and
- which class that object belongs to.

One pass gives thousands of candidate boxes at once. That is why YOLO is fast enough to run on every frame of a live feed on a CPU.

YOLOv5 comes in sizes from `n` (nano) to `x` (extra large). This project uses **YOLOv5s**, the small model, which trades a little accuracy for speed on a laptop.

## The weights

`weights/best.pt` is a YOLOv5s model fine-tuned on three classes. The class names are stored inside the file, in this order:

| Index | Class |
|---|---|
| 0 | fire |
| 1 | smoke |
| 2 | person |

Fine-tuning starts from a model already trained on a large general dataset and continues training on images of the new classes. This model started from the YOLOv5s checkpoint Ultralytics trained on COCO, a dataset of 80 everyday classes, and was trained for 100 epochs. The early layers already respond to edges, textures and shapes, so far fewer new images are needed than when training from scratch. When loaded, the model reports 213 layers and 7,018,216 parameters, and 15.8 GFLOPs (billion floating-point operations) per 640 × 640 image.

## Loading the model

The weights alone are not a program: they need the YOLOv5 code that defines the network. `torch.hub` fetches that code from the Ultralytics repository and builds the model around the weights:

```python
model = torch.hub.load("ultralytics/yolov5", "custom", path=weights)
model.conf = conf
```

The `custom` entry point also wraps the network in YOLOv5's `AutoShape` helper. That helper accepts a plain image array, resizes and pads it to the network's input size, runs the network, and maps the boxes back to the original image coordinates.

## From frame to detections

```python
def detections(model, frame_bgr):
    results = model(frame_bgr[..., ::-1])  # the model expects RGB
    for *box, conf, cls in results.xyxy[0].tolist():
        yield model.names[int(cls)], conf, tuple(int(v) for v in box)
```

`frame_bgr[..., ::-1]` reverses the last axis, turning BGR into RGB without copying the pixels. `results.xyxy[0]` holds one row per detection for the first (and only) image: `x1, y1, x2, y2, confidence, class`.

## Confidence and overlapping boxes

Two filters turn thousands of candidates into a short list.

**Confidence threshold.** Boxes scoring below `model.conf` are dropped. The default here is 0.25, YOLOv5's own default. A lower threshold catches more real events and raises more false alarms; a higher one does the opposite. Fire and smoke are hard cases, because orange lamps, sunsets and steam look alike at low resolution, so the threshold is a command-line option (`--conf`) to tune for the room.

**Non-maximum suppression (NMS).** The network usually predicts several overlapping boxes for the same object. NMS keeps the highest-scoring box and removes any other box of the same class that overlaps it by more than a set IoU (intersection over union, the shared area divided by the combined area). YOLOv5 applies NMS inside `AutoShape`, so the list the monitor sees has one box per object.

## Drawing the result

Every detection is drawn on a copy of the frame, with its label and confidence, and a timestamp is written in the corner. The copy is what gets saved and sent, so the person reading the alert sees what the detector saw:

```python
cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOUR, 3)
cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 8, 16)), ...)
```
