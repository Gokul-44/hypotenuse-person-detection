"""Count detected persons per frame from a detections JSON file.

Usage: python person_report.py <detections.json> [--threshold T]

A detection counts when its label is exactly "person" and its confidence is
>= the threshold (default 0.50).
"""
import argparse
import json
import math
import sys
from pathlib import Path


class ReportError(Exception):
    """Raised for unreadable or malformed input files."""


def is_counted(det, threshold):
    """The single counting rule: exact 'person' label, inclusive threshold."""
    return det["label"] == "person" and det["confidence"] >= threshold


def count_persons(frames, threshold):
    """Map frame number -> number of counted detections (zeros included)."""
    return {
        f["frame"]: sum(is_counted(d, threshold) for d in f["detections"])
        for f in frames
    }


def summarize(counts):
    """Return (total, highest_frame); ties go to the lowest frame number."""
    if not counts:
        return 0, None
    best = min(counts, key=lambda frame: (-counts[frame], frame))
    return sum(counts.values()), best


def parse_threshold(text):
    """argparse type: a finite float in [0, 1]."""
    message = f"threshold must be a number between 0 and 1, got '{text}'"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(message)
    return value


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate(data):
    """Check the structure of the parsed JSON, raising ReportError."""
    if not isinstance(data, list):
        raise ReportError("top level must be a list of frame entries")
    seen = set()
    for i, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ReportError(f"entry {i}: must be an object")
        frame = entry.get("frame")
        if not isinstance(frame, int) or isinstance(frame, bool):
            raise ReportError(f"entry {i}: 'frame' must be an integer")
        if frame in seen:
            raise ReportError(f"entry {i}: duplicate frame number {frame}")
        seen.add(frame)
        if not isinstance(entry.get("detections"), list):
            raise ReportError(f"entry {i}: 'detections' must be a list")
        for j, det in enumerate(entry["detections"]):
            where = f"entry {i}, detection {j}"
            if not isinstance(det, dict):
                raise ReportError(f"{where}: must be an object")
            if not isinstance(det.get("label"), str):
                raise ReportError(f"{where}: 'label' must be a string")
            if not _is_number(det.get("confidence")):
                raise ReportError(f"{where}: 'confidence' must be a number")


def load_frames(path):
    """Read and validate the detections file, returning the list of frames."""
    path = Path(path)
    if path.is_dir():  # checked first: Windows reports a directory as PermissionError
        raise ReportError(f"path is a directory, not a file: {path}")
    try:
        # utf-8-sig also accepts files saved with a BOM (e.g. by Windows PowerShell)
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ReportError(f"file not found: {path}") from None
    except PermissionError:
        raise ReportError(f"permission denied: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ReportError(f"cannot read {path}: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReportError(
            f"invalid JSON in {path} (line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from None
    _validate(data)
    return data


def main(argv=None):
    """CLI entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Count persons per frame.")
    parser.add_argument("detections", help="path to detections JSON file")
    parser.add_argument("--threshold", type=parse_threshold, default=0.50,
                        help="minimum confidence, 0-1 (default: 0.50)")
    args = parser.parse_args(argv)
    try:
        frames = load_frames(args.detections)
    except ReportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    counts = count_persons(frames, args.threshold)
    total, highest = summarize(counts)
    for frame in sorted(counts):
        print(f"Frame {frame}: {counts[frame]}")
    print(f"Total: {total}")
    print(f"Highest-count frame: {highest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
