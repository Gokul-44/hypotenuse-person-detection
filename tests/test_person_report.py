"""CLI-level tests for person_report.py (run through the real command line)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "person_report.py"
SAMPLE = ROOT / "data" / "sample_detections.json"

sys.path.insert(0, str(ROOT))
from person_report import is_counted  # noqa: E402


def run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True, text=True,
    )


def write_json(tmp_path, data, name="d.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def person(conf):
    return {"label": "person", "confidence": conf}


def assert_clean_error(result, *fragments):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    for fragment in fragments:
        assert fragment in result.stderr


def test_sample_default_threshold():
    r = run(SAMPLE)
    assert r.returncode == 0
    assert r.stdout == (
        "Frame 1: 1\nFrame 2: 2\nFrame 3: 0\nTotal: 3\nHighest-count frame: 2\n"
    )


def test_confidence_equal_to_threshold_is_counted(tmp_path):
    path = write_json(tmp_path, [{"frame": 1, "detections": [person(0.50)]}])
    r = run(path, "--threshold", "0.50")
    assert r.returncode == 0
    assert "Frame 1: 1\n" in r.stdout


def test_tie_prefers_lowest_frame_and_output_is_ascending(tmp_path):
    path = write_json(tmp_path, [
        {"frame": 5, "detections": [person(0.9)]},
        {"frame": 2, "detections": [person(0.9)]},
    ])
    r = run(path)
    assert r.stdout == "Frame 2: 1\nFrame 5: 1\nTotal: 2\nHighest-count frame: 2\n"


def test_empty_list(tmp_path):
    r = run(write_json(tmp_path, []))
    assert r.returncode == 0
    assert r.stdout == "Total: 0\nHighest-count frame: None\n"


def test_all_zero_counts_returns_lowest_frame(tmp_path):
    path = write_json(tmp_path, [
        {"frame": 7, "detections": []},
        {"frame": 4, "detections": [{"label": "car", "confidence": 0.99}]},
    ])
    r = run(path)
    assert r.returncode == 0
    assert r.stdout.endswith("Total: 0\nHighest-count frame: 4\n")


def test_missing_file(tmp_path):
    assert_clean_error(run(tmp_path / "nope.json"), "file not found")


def test_directory_instead_of_file(tmp_path):
    assert_clean_error(run(tmp_path), "directory")


def test_json_with_utf8_bom_is_accepted(tmp_path):
    path = tmp_path / "bom.json"
    path.write_text(json.dumps([{"frame": 1, "detections": [person(0.9)]}]),
                    encoding="utf-8-sig")
    r = run(path)
    assert r.returncode == 0
    assert "Frame 1: 1\n" in r.stdout


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[{", encoding="utf-8")
    assert_clean_error(run(path), "invalid JSON")


def test_threshold_negative(tmp_path):
    path = write_json(tmp_path, [])
    assert_clean_error(run(path, "--threshold=-0.1"), "between 0 and 1")


def test_threshold_above_one(tmp_path):
    path = write_json(tmp_path, [])
    assert_clean_error(run(path, "--threshold", "1.5"), "between 0 and 1")


def test_threshold_nan(tmp_path):
    path = write_json(tmp_path, [])
    assert_clean_error(run(path, "--threshold", "nan"), "between 0 and 1")


def test_top_level_dict_rejected(tmp_path):
    path = write_json(tmp_path, {"frame": 1})
    assert_clean_error(run(path), "Error:", "list")


def test_detection_missing_confidence(tmp_path):
    path = write_json(tmp_path, [{"frame": 1, "detections": [{"label": "person"}]}])
    assert_clean_error(run(path), "Error:", "entry 0", "confidence")


def test_duplicate_frames_rejected(tmp_path):
    path = write_json(tmp_path, [
        {"frame": 1, "detections": []}, {"frame": 1, "detections": []},
    ])
    assert_clean_error(run(path), "duplicate frame")


def test_threshold_bounds_accepted(tmp_path):
    path = write_json(tmp_path, [{"frame": 1, "detections": [person(1.0)]}])
    assert run(path, "--threshold", "0").returncode == 0
    assert run(path, "--threshold", "1").returncode == 0


def test_is_counted_ignores_non_person_labels():
    assert not is_counted({"label": "car", "confidence": 0.99}, 0.5)
    assert not is_counted({"label": "Person", "confidence": 0.99}, 0.5)
    assert is_counted({"label": "person", "confidence": 0.5}, 0.5)
