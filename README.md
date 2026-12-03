# Person detection and reporting

A pretrained **Faster R-CNN** detector (torchvision `fasterrcnn_resnet50_fpn_v2`, COCO weights) runs on CPU on one CC0 street photo. `person_report.py` counts `person` detections per frame at a confidence threshold.

I chose this model because its pretrained weights give boxes, class labels and scores out of the box, with no framework beyond PyTorch/torchvision.

| File | What it is |
|---|---|
| `detect.py` | Inference code: runs the detector, writes the predictions JSON and the annotated image |
| `person_report.py` | Reporting script (Python standard library only) |
| `data/input.jpg` | Input image (CC0, credit below) |
| `data/sample_detections.json` | The sample provided with the task |
| `outputs/predictions.json` | The model's predictions for the input image (frame 1) |
| `outputs/annotated_0.50.jpg` | Person boxes and scores accepted at threshold 0.50 |
| `outputs/report_0.25.txt`, `outputs/report_0.50.txt` | Report output at both thresholds |
| `tests/test_person_report.py` | pytest tests that run `person_report.py` through the command line |
| `answers.md` | Answers to questions 1–10 |

## 1. Quick check (no install needed)

`person_report.py` needs only Python 3, so the provided sample can be checked straight away:

```
python person_report.py data/sample_detections.json
```

Expected output (default threshold 0.50):

```
Frame 1: 1
Frame 2: 2
Frame 3: 0
Total: 3
Highest-count frame: 2
```

## 2. Setup

Tested on Windows 11, CPU only, with Python 3.14.3 and 3.15.0 (a fresh clone on 3.15.0 reproduced `outputs/predictions.json` and `outputs/annotated_0.50.jpg` byte for byte).

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate` instead. The first `detect.py` run downloads the COCO weights (about 170 MB) to the torch cache.

Run the tests (17 tests):

```
python -m pytest -q
```

## 3. Run the detector

```
python detect.py
```

This reads `data/input.jpg`, runs the model once on CPU and writes `outputs/predictions.json` and `outputs/annotated_0.50.jpg`. Output of this run:

```
Model: fasterrcnn_resnet50_fpn_v2
Image: data/input.jpg (1280x960)
Detections saved (all classes): 100
Persons with confidence >= 0.50: 21 (boxes drawn: 21, match)
Borderline persons (0.25 <= confidence < 0.5):
  0.4118550419807434 box=[509, 577, 546, 633]
  0.4117152988910675 box=[524, 624, 557, 700]
  0.3970585763454437 box=[543, 582, 564, 627]
  0.39069098234176636 box=[508, 640, 604, 808]
  0.36168691515922546 box=[526, 580, 604, 727]
  0.32353782653808594 box=[1082, 595, 1094, 608]
  0.29104578495025635 box=[810, 613, 953, 906]
  0.28946977853775024 box=[491, 591, 544, 787]
  0.27499258518218994 box=[227, 582, 260, 660]
  0.2738890051841736 box=[521, 594, 569, 691]
Wrote: outputs\predictions.json
Wrote: outputs\annotated_0.50.jpg
```

`predictions.json` uses exactly the provided format, with frame 1 for the image. It holds all classes (here 32 `person`, 21 `car`, 13 `handbag`, and others), with unrounded scores.

## 4. Run the report on the predictions

```
python person_report.py outputs/predictions.json --threshold 0.25
python person_report.py outputs/predictions.json --threshold 0.50
```

| Threshold | Output (`outputs/report_*.txt`) |
|---|---|
| 0.25 | `Frame 1: 31` · `Total: 31` · `Highest-count frame: 1` |
| 0.50 | `Frame 1: 21` · `Total: 21` · `Highest-count frame: 1` |

## 5. Results: what changed between 0.25 and 0.50

Both runs read the same saved predictions, so the threshold is the only difference. The count drops from **31 to 21**. The 10 detections lost are exactly the `person` detections with a score in **[0.25, 0.50)**, from 0.274 to 0.412 (listed in section 3).

I cropped each of the 10 and measured how much it overlaps the 21 boxes accepted at 0.50:

| # | Score | Size (px) | Max IoU with an accepted box | Share inside an accepted box | What the crop shows |
|---|---|---|---|---|---|
| 1 | 0.412 | 38×56 | 0.45 | 47% | Heads of people in the dense middle group |
| 2 | 0.412 | 33×76 | 0.46 | 99% | Part of the girl holding a phone in the middle group |
| 3 | 0.397 | 21×45 | 0.11 | 71% | A dark-haired person mostly hidden behind others |
| 4 | 0.391 | 96×168 | 0.49 | 89% | One box over the woman with the green backpack and the people beside her |
| 5 | 0.362 | 78×147 | 0.49 | 61% | One box spanning several people in the middle group |
| 6 | 0.324 | 13×13 | 0.00 | 0% | A small dark blob in the far background, too small to identify |
| 7 | 0.291 | 143×292 | 0.48 | 55% | One box over the scooter, covering the rider and the man behind |
| 8 | 0.289 | 53×196 | 0.44 | 58% | A tall box over the man in the grey T-shirt and the people next to him |
| 9 | 0.275 | 33×78 | 0.30 | 70% | A person in black partly hidden behind the woman in the mustard top |
| 10 | 0.274 | 48×97 | 0.49 | 58% | Another box over the middle group |

Here is what the extra 10 boxes at 0.25 are:

- **Mostly second boxes on people already counted at 0.50.** Seven of them (#1, #2, #4, #5, #7, #8, #10) overlap an accepted box with IoU 0.44–0.49. That is just under the 0.5 IoU at which the model's non-maximum suppression would have removed them, so they survive as second boxes on the same people, or on groups of them.
- **One tiny blob** (#6) that can't be identified as a person.
- **Possibly one or two real, partly hidden people** (#3, #9).

So for this image the 0.25 count of 31 overstates the number of people, mainly through duplicates in the crowd. The 0.50 count avoids those duplicates but may miss people who are mostly hidden. Without ground-truth labels I can't say exactly how many people are in the photo, and one image isn't enough to choose a threshold in general.

![Person boxes and scores accepted at threshold 0.50](outputs/annotated_0.50.jpg)

Each box has its own colour and is labelled with its score rounded to 2 decimals; every box is a `person`, as the header line states. `outputs/annotated_0.50.jpg` draws exactly the detections that `person_report.py` counts at 0.50 (21 boxes). Both scripts use the same function, `is_counted()` (label `person` and unrounded score ≥ threshold). `detect.py` also checks that the number of boxes it draws equals the report's count, and that the saved JSON reloads to exactly the in-memory detections.

## 6. Assumptions

- **Predictions format.** `predictions.json` follows the provided format exactly (`frame`, `detections`, `label`, `confidence`), so the boxes are not saved. `detect.py` keeps each box next to its own label and score in memory and draws from those same records.
- **What is saved.** Every class is saved, with full-precision scores; scores are rounded only on the image labels. The model's built-in score floor is 0.05, and torchvision keeps at most 100 detections per image (the highest-scoring ones). Here exactly 100 were kept and the lowest saved score is 0.149, so the cap only dropped detections below both thresholds used.
- **Counting rule.** A detection counts when its label is exactly `person` (case-sensitive) and its score is ≥ the threshold. A score equal to the threshold counts.
- **Valid thresholds.** Any number from 0 to 1, inclusive. Values outside that range, `nan`, `inf` and non-numbers are rejected.
- **Highest-count frame.** Ties go to the lowest frame number. If every frame counts zero, that is also a tie, so the lowest frame number is printed. Only an empty list (`[]`) prints `None`.
- **Output order.** Frames print in ascending frame order. Duplicate frame numbers are treated as an input error.
- **Errors.** A missing file, a directory, invalid JSON or the wrong structure print `Error: ...` to stderr and exit with code 1. An invalid threshold prints argparse's usage and message and exits with code 2. No traceback is shown.

## 7. Limitations

- **One image, no ground truth.** There are no ground-truth labels, so there are no precision or recall numbers. The descriptions above are my visual judgement of the crops.
- **Pretrained COCO weights, no fine-tuning.** In dense groups the model produces overlapping boxes. Some of these survive non-maximum suppression with scores between 0.25 and 0.50.
- **One run on CPU.** No timing benchmark was done.

## 8. Image credit

*Travelling people are walking into the entrance of Amsterdam Central Station, under the concrete construction of the bus station* by **Fons Heijnsbroek**, 17 August 2020, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Travelling_people_are_walking_into_the_entrance_of_Amsterdam_Central_Station,_under_the_concrete_construction_of_the_bus_station;_free_photo_Amsterdam_of_people_and_modern_architecture_by_Fons_Heijnsbroek,_August_2020_-_The_Netherlands.tif). Licence: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain dedication). `data/input.jpg` is the 1280×960 JPEG rendering that Commons serves for the original TIFF.
