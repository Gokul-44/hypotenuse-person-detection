"""Detect objects in one image with Faster R-CNN and annotate the persons.

Usage: python detect.py [--image data/input.jpg] [--out-dir outputs]

Inference runs once. Detections (every class) with score >= 0.05 are kept, capped at
torchvision's default of 100 per image (highest-scoring first), and written to
<out-dir>/predictions.json as [{"frame": 1, "detections": [{"label", "confidence"}]}],
the exact format person_report.py reads, so that file carries no boxes and no
extra keys. The boxes therefore stay in memory only and are used to draw the
persons that pass person_report.is_counted at DRAW_THRESHOLD, so the drawn
boxes and the reported count come from the same rule and the same records.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)

from person_report import ReportError, count_persons, is_counted, load_frames, summarize

MODEL_NAME = "fasterrcnn_resnet50_fpn_v2"
DRAW_THRESHOLD = 0.50
BORDERLINE_LOW = 0.25
FRAME = 1


def load_model():
    """Return (model, preprocess transform, category names), CPU and eval mode."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05)
    model.eval()
    return model, weights.transforms(), weights.meta["categories"]


def detect(model, preprocess, categories, image):
    """Run inference once; return records in the model's output order."""
    with torch.inference_mode():
        out = model([preprocess(image)])[0]
    return [
        {"label": categories[int(label)], "confidence": score.item(),
         "box": [float(v) for v in box]}
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"])
    ]


def write_predictions(records, path):
    """Write the exact predictions format (no boxes) at full float precision."""
    detections = [{"label": r["label"], "confidence": r["confidence"]} for r in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{"frame": FRAME, "detections": detections}], f, indent=2)
    return [(d["label"], d["confidence"]) for d in detections]


def verify_saved(path, expected):
    """Reload the file via person_report and check it matches what we meant to save."""
    frames = load_frames(path)
    if len(frames) != 1 or frames[0]["frame"] != FRAME:
        raise ReportError(f"{path}: expected exactly one frame numbered {FRAME}")
    saved = [(d["label"], d["confidence"]) for d in frames[0]["detections"]]
    if saved != expected:
        raise ReportError(f"{path}: reloaded detections differ from the in-memory records")
    return frames


def draw_persons(bgr, records):
    """Draw counted persons on bgr (in place); return the number of boxes drawn."""
    img_h, img_w = bgr.shape[:2]
    scale = max(img_h, img_w) / 1280
    box_thick = max(2, round(2 * scale))
    font_scale = max(0.4, 0.45 * scale)
    head_scale = max(0.6, 0.7 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    # green, magenta, cyan, orange, yellow, blue, red, white (BGR)
    palette = [(0, 200, 0), (255, 0, 255), (255, 255, 0), (0, 140, 255),
               (0, 255, 255), (255, 80, 0), (0, 0, 255), (255, 255, 255)]
    bright = {(0, 200, 0), (255, 255, 0), (0, 140, 255), (0, 255, 255), (255, 255, 255)}

    selected = [rec for rec in records if is_counted(rec, DRAW_THRESHOLD)]
    colors = [palette[i % len(palette)] for i in range(len(selected))]

    # Pass 1: all rectangles, so no later rectangle covers an earlier label.
    for rec, color in zip(selected, colors):
        x1, y1, x2, y2 = (round(v) for v in rec["box"])
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, box_thick)

    # Pass 2: score-only labels inside each box, top-left corner.
    for rec, color in zip(selected, colors):
        x1, y1, _, _ = (round(v) for v in rec["box"])
        text = f"{rec['confidence']:.2f}"
        (tw, th), base = cv2.getTextSize(text, font, font_scale, 1)
        lw, lh = tw + 4, th + base + 2
        lx = min(max(0, x1 + box_thick // 2), max(0, img_w - lw))
        ly = min(max(0, y1 + box_thick // 2 + 1), max(0, img_h - lh))
        cv2.rectangle(bgr, (lx, ly), (lx + lw, ly + lh), color, -1)
        text_color = (0, 0, 0) if color in bright else (255, 255, 255)
        cv2.putText(bgr, text, (lx + 2, ly + th + 1), font, font_scale,
                    text_color, 1, cv2.LINE_AA)

    # Header, top-left, on a dark background.
    header = f"person boxes, confidence >= {DRAW_THRESHOLD:.2f}: {len(selected)}"
    (hw, hh), hbase = cv2.getTextSize(header, font, head_scale, 2)
    cv2.rectangle(bgr, (0, 0), (hw + 12, hh + hbase + 12), (30, 30, 30), -1)
    cv2.putText(bgr, header, (6, hh + 6), font, head_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return len(selected)


def fail(message):
    print(f"Error: {message}", file=sys.stderr)
    return 1


def main(argv=None):
    """CLI entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Detect and annotate persons in an image.")
    parser.add_argument("--image", default="data/input.jpg")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args(argv)

    if not Path(args.image).is_file():
        return fail(f"image file not found: {args.image}")
    try:
        image = decode_image(args.image, mode=ImageReadMode.RGB)
    except Exception:  # torchvision raises bare RuntimeErrors with C++ paths in them
        return fail(f"cannot decode '{args.image}' as an image (unsupported or corrupt file)")
    height, width = image.shape[1:]

    model, preprocess, categories = load_model()
    records = detect(model, preprocess, categories, image)

    out_dir = Path(args.out_dir)
    json_path = out_dir / "predictions.json"
    expected = write_predictions(records, json_path)
    try:
        frames = verify_saved(json_path, expected)
    except ReportError as exc:
        return fail(str(exc))

    bgr = cv2.cvtColor(image.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
    drawn = draw_persons(bgr, records)
    expected_count = summarize(count_persons(frames, DRAW_THRESHOLD))[0]
    if drawn != expected_count:
        return fail(f"drew {drawn} boxes but the report counts {expected_count} persons")
    img_path = out_dir / f"annotated_{DRAW_THRESHOLD:.2f}.jpg"
    if not cv2.imwrite(str(img_path), bgr):
        return fail(f"could not write {img_path}")

    print(f"Model: {MODEL_NAME}")
    print(f"Image: {args.image} ({width}x{height})")
    print(f"Detections saved (all classes): {len(records)}")
    print(f"Persons with confidence >= {DRAW_THRESHOLD:.2f}: {expected_count} "
          f"(boxes drawn: {drawn}, match)")
    print(f"Borderline persons ({BORDERLINE_LOW} <= confidence < {DRAW_THRESHOLD}):")
    border = [r for r in records if r["label"] == "person"
              and BORDERLINE_LOW <= r["confidence"] < DRAW_THRESHOLD]
    for r in border:
        print(f"  {r['confidence']!r} box={[round(v) for v in r['box']]}")
    if not border:
        print("  (none)")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {img_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
