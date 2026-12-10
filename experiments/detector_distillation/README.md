# Detector distillation

*Started 2026-12.* Can a small detector learn from a large one's output instead
of from human labels, and what does that cost? A big detector labels images; a
small one trains on those labels as if they were ground truth; both are scored
against real labels it never trained on.

|             | model (torchvision)            | params | input  | starts from                             |
|-------------|--------------------------------|-------:|--------|-----------------------------------------|
| **teacher** | Faster R-CNN v2, ResNet-50 FPN |  43.7M | ~800px | trained on COCO — never saw a VOC label |
| **student** | SSDLite320, MobileNetV3-Large  |   4.0M | 320px  | ImageNet backbone; fresh detection head |

All 20 VOC classes are COCO classes, so the teacher's output maps straight onto
VOC; its other 60 classes are dropped. The pool is VOC07+12 trainval (16,551
images); the judge is VOC2007 test (4,952 images) with its real labels.

A second part drops human labels altogether: the same teacher labels three
YouTube videos a frame a second, and a YOLO26s student trains on those labels
at full 720p, from random weights. It runs 7.6 times faster than the teacher
and scores 0.65 mAP50 against the teacher's own labels, against 0.71 for a
COCO-pretrained twin. See [Video](#video-no-human-labels-at-all).

**Try a student in the browser:** `python -m detector_distillation.export gt-s0`,
open `web/index.html` from disk, choose `runs/gt-s0/student.onnx`, then the
webcam, an image or a video. Details under [In the browser](#in-the-browser).

## Running it

After `source setup.bash` at the repo root, from any directory. Paths below are
relative to this directory.

```bash
python -m detector_distillation.voc --download          # VOC, ~2.8 GB, md5-checked
python -m detector_distillation.teacher trainval test   # ~30 min on an RTX 2080, cached in data/teacher/
python -m detector_distillation.train --labels gt       # ~45 min on an RTX 2080
python -m detector_distillation.train --labels teacher  # hard labels: teacher boxes scoring >= 0.5
python -m detector_distillation.report                  # every run, and each config over its seeds
python -m detector_distillation.rescore                 # re-score saved runs after adding an answer key

python -m unittest discover -s experiments/detector_distillation -t experiments  # 46 tests, from the repo root
```

The official VOC server can be very slow — it managed ~80 KB/s, about ten
hours for the lot, when this was set up. The same tarballs are mirrored at
`data.pjreddie.com/files/`; drop them into `data/voc/` first and `--download`
checks their md5s against torchvision's and extracts them without fetching
anything.

| path               | what it is                                                                |
|--------------------|---------------------------------------------------------------------------|
| `voc.py`           | Pascal VOC classes, splits and annotations; `--download` fetches it       |
| `metrics.py`       | mAP with the VOC matching rules, and hard-label precision/recall          |
| `teacher.py`       | runs the COCO-trained teacher over VOC, caches every detection, scores it |
| `train.py`         | trains an SSDLite student on real or teacher labels, scores it both ways  |
| `report.py`        | tabulates student runs, with each config's spread over seeds              |
| `rescore.py`       | re-scores saved students against the current answer keys                  |
| `export.py`        | exports a student to ONNX for the browser demo                            |
| `video.py`         | downloads the videos, keeps a frame a second, splits each video by time   |
| `video_label.py`   | labels every frame with the teacher; writes the YOLO dataset of 5 classes |
| `video_train.py`   | trains a YOLO26s student on the frames, from random or COCO weights       |
| `handcheck.py`     | picks test frames to check by hand, loads the checked labels              |
| `video_score.py`   | scores video students and teacher variants on the held-out frames         |
| `web/index.html`   | the browser demo: webcam, image or video, no server needed                |
| `web/handcheck.html` | the page for correcting the teacher's boxes on the hand-check frames    |
| `tests/`           | unit tests                                                                |
| `requirements.txt` | this experiment's dependencies                                            |
| `data/`, `runs/`   | VOC, videos, frames, teacher caches and student runs — all gitignored     |

### In the browser

```bash
python -m detector_distillation.export gt-s0   # -> runs/gt-s0/student.onnx (16 MB)
```

Then open `web/index.html` straight from disk, choose the `.onnx`, and pick
the webcam, an image or a video. The model runs in the page with
onnxruntime-web: on the GPU through WebGPU where the browser has it, otherwise
on the CPU through WebAssembly. Nothing is uploaded; the only network fetch is
onnxruntime-web itself, from the jsDelivr CDN. On WebGPU a frame takes about
35 ms; the first one is slower while shaders compile.

The exported graph stops at decoded boxes and per-class scores. Thresholding
and NMS (per class, IoU 0.55, as torchvision's SSD does it) are in the page,
which keeps the export simple and the score slider live. Like training, the
page squashes every frame to 320x320 without keeping the aspect ratio.

Browsers allow the webcam on `file://` pages in most cases, but some insist on
`https://` or `localhost`; if yours refuses, run `python -m http.server` in
`web/` and open `http://localhost:8000` instead.

## The teacher

With no VOC training at all, the teacher scores **mAP50 0.898** on VOC2007 test
(0.659 over IoU 0.50:0.95). That is the ceiling: a student learning only from
the teacher should not expect to beat it. Its weakest classes are the usual VOC
trouble — pottedplant 0.68, chair 0.76, diningtable 0.76.

The cache keeps every detection down to score 0.05, so a threshold is a choice
made at training time. Cut at a few thresholds, the teacher's hard labels on
trainval compare with VOC's own like this (40,058 real boxes not marked
difficult; a match is IoU ≥ 0.5, same class):

| threshold | boxes  | precision | recall |
|----------:|-------:|----------:|-------:|
|      0.30 | 94,979 |     0.423 |  0.942 |
|      0.50 | 71,552 |     0.555 |  0.920 |
|      0.70 | 56,699 |     0.683 |  0.891 |
|      0.90 | 41,547 |     0.846 |  0.816 |

**At high confidence, much of that missing precision is VOC's fault, not the
teacher's.** Even at 0.9 there are 5,931 teacher boxes that match no VOC label. 63% of them sit where
VOC has no box of any class (another 31% are the right class but disagree about
the extent — a crowd boxed as one, a truncated object boxed differently). Of a
random dozen of the first kind, inspected by eye, eleven are real objects VOC's
annotators left out: a blurred car behind a cyclist, a bottle in someone's
hand, a third animal behind two labelled ones, chairs and tables cut off at the
frame edge, more potted plants. The twelfth is a person on a TV screen. People
(2,301), chairs (775), cars (562) and bottles (310) lead the list — exactly the
background objects annotators skip. Lower thresholds were not inspected; there
the teacher's own mistakes will make up more of the gap.

It would follow that scoring against VOC penalises a teacher-trained student,
which learns to find those objects too. **It barely does.** Every student is
also scored against `gt_patched`: VOC's test labels plus each teacher box ≥ 0.9
that overlaps no VOC box of any class (1,260 boxes, in 847 of the 4,952 test
images), marked difficult so that finding one costs nothing. Real-label
students gain 0.002 mAP50 from it and teacher-label students 0.004, so the gap
between them narrows from 0.030 to 0.029: the students rank those detections
low enough that AP hardly notices. So whatever separates the students below is
not an artefact of VOC's omissions.

## Students

Two students per label source, seeds 0 and 1, the same in everything but the
labels: 60 epochs, batch 64, SGD on a cosine schedule (torchvision's SSDLite
recipe scaled to the batch), mixed precision. Each takes about 45 minutes on
the RTX 2080, 42 s an epoch. On VOC2007 test, mAP50 as mean [min, max] over the
two seeds:

| trained on                    | boxes  | vs VOC labels        | vs `gt_patched`      | vs the teacher       |
|-------------------------------|-------:|----------------------|----------------------|----------------------|
| VOC's labels                  | 47,223 | 0.685 [0.684, 0.686] | 0.687 [0.687, 0.688] | 0.482 [0.482, 0.483] |
| teacher's labels, score ≥ 0.5 | 71,552 | 0.655 [0.653, 0.656] | 0.658 [0.657, 0.660] | 0.502 [0.501, 0.503] |

**Teacher labels cost 0.030 mAP50**, ten times the spread between seeds (0.024
over IoU 0.50:0.95: 0.411 against 0.387). That is the price of replacing every
human box in VOC with the output of a model that has never seen a VOC label:
about 4% of the score.

**The loss is spread over 19 of the 20 classes, and is worst where the
teacher's labels disagree most with VOC's.** Per class, the gap correlates
+0.60 with the precision of the teacher's trainval labels against VOC's, and
+0.62 with the teacher's own test AP:

| class       |    gap | teacher label precision | teacher boxes | VOC boxes |
|-------------|-------:|------------------------:|--------------:|----------:|
| diningtable | −0.126 |                    0.28 |         2,831 |       824 |
| pottedplant | −0.065 |                    0.42 |         2,941 |     1,487 |
| cow         | −0.048 |                    0.63 |         1,418 |       847 |
| bottle      | −0.039 |                    0.50 |         3,302 |     1,764 |
| …           |        |                         |               |           |
| person      | −0.009 |                    0.57 |        24,078 |    13,256 |
| bus         | +0.006 |                    0.75 |         1,103 |       822 |

(VOC boxes here exclude difficult ones.) The teacher calls three and a half
times as many things dining tables as VOC does. Whether those are mistakes or
COCO's broader idea of a table, the student learns them and loses a sixth of
its table AP for it. Precision is not the whole story, though: person labels
are only 57% precise and cost least, and sofa (0.38) and boat (0.40) lose
less than average.

**Neither student imitates the teacher well.** Scored against the teacher's own
test detections (score ≥ 0.5), the teacher-trained student reaches 0.502, only
0.020 above the student that never saw a teacher label, and far below the 0.685
either reaches against VOC. The teacher's labels are harder to fit than VOC's:
at the student's 320×320 input, 12% of the teacher's trainval boxes are under
16 pixels a side against 4% of VOC's (27% against 17% under 32 pixels), and
small objects are what a 320-pixel SSDLite detects worst. That likely caps the
agreement more than the training does.

### Next

This comparison is the hardest case for distillation: the teacher-trained
student sees the same images as the real-label one, so better labels are all
it could gain, and it gets worse ones. Distillation pays when labels are
scarce and images are not.

- **Scarce labels.** VOC labels on a tenth of the pool (`--subset 1650`)
  against teacher labels on that tenth and on all of it. Can ten times the
  images, teacher-labelled, beat the 0.030 the teacher's labels cost?
- **Threshold.** 0.5 was a guess. The cache keeps everything down to 0.05, so
  `--threshold 0.3`, `0.7` and `0.9` need no new teacher pass.
- **An ignore band.** Treat teacher boxes between two thresholds as "don't
  care", the way VOC's difficult boxes are, instead of forcing each to be an
  object or background.
- **Longer training.** 60 epochs is a tenth of torchvision's COCO schedule; the
  gap may grow or shrink with more.

## Video: no human labels at all

On VOC, the teacher-trained student can at best match one trained on VOC's own
labels: same images, worse labels. Distillation's strength is elsewhere. A
teacher can label footage that nobody has labelled, as much of it as there is.
This part does only that. Three YouTube videos, a frame a second, every frame
labelled by the teacher, and a student trained on those labels at full 720p.
No human label trains anything here, and the main student starts from random
weights, so everything it knows came through the teacher.

| video         | what                                                      | minutes | train | val | test  |
|---------------|-----------------------------------------------------------|--------:|------:|----:|------:|
| `timessquare` | Times Square webcam, panning between several views, day   |    97.4 | 4,383 | 262 | 1,139 |
| `nycnight`    | walking around Manhattan at night                         |    34.0 | 1,530 |  72 |   378 |
| `chicagojazz` | walking through the Chicago Jazz Festival crowd, day      |    35.6 | 1,604 |  76 |   398 |
| all           |                                                           |   167.0 | 7,517 | 410 | 1,915 |

Each video is split by time, never frame by frame: the first 75% trains, the
next 5% validates (it picks the best epoch), the last 20% tests, and 30
seconds are dropped before each of the later blocks. Frames a second apart are
near-duplicates, so a random split would put a twin of every test frame in
training. The frames stay in `data/`, which is gitignored: this repo is
public, and they show identifiable people.

### The teacher

Still torchvision's Faster R-CNN v2, though a newer one was tried. On ten
Times Square frames, one every ten minutes, people found at score ≥ 0.5:

| teacher                         | input             | people | ms/frame | COCO mAP |
|---------------------------------|-------------------|-------:|---------:|---------:|
| Faster R-CNN v2 (ResNet-50 FPN) | 1333×750          |    629 |          |     46.7 |
| YOLO26x (Ultralytics, newest)   | 1280              |     67 |       76 |     57.5 |
| YOLO26x                         | 1920 (upscaled)   |    300 |      154 |          |
| YOLO11x                         | 1920 (upscaled)   |    337 |      154 |     54.7 |

The two models' scores are not on one scale, so the counts are backed by
agreement. Of Faster R-CNN's people, YOLO26x at 1920 finds 40%; of YOLO26x's,
Faster R-CNN finds 84%. Of 36 people only Faster R-CNN found, chosen at random
and inspected by eye, about four in five are real: seated, half hidden or
motion-blurred. It does make mistakes, such as a statue labelled a person. The
likely reason is resolution. These people are small (median 46 px tall, 18 px
wide, with one in twenty under 25 px), Faster R-CNN has a stride-4 feature map
(P2) where YOLO's finest is stride 8, and YOLO was trained at 640 px where
people are bigger. COCO mAP did not predict which teacher is better on this
footage.

Every frame was labelled in 14 minutes on the RTX 2080 (about 12 frames/s),
keeping all 80 COCO classes down to score 0.05, as on VOC. torchvision resizes
to 800 on the short side capped at 1333 on the long, so a 720p frame is seen
at 1333×750. `--scale` and `--hflip` give bigger and mirrored variants. They
were not compared, because judging them needs hand-checked frames (see
[Judging without labels](#judging-without-labels)), so the plain teacher
labelled everything.

### What the student learns

The five classes the teacher detects most in the training frames at score
≥ 0.5, chosen without looking at the test frames:

| class         | train boxes | per frame | test boxes |
|---------------|------------:|----------:|-----------:|
| person        |     332,963 |      44.3 |     83,682 |
| car           |      44,310 |       5.9 |      9,112 |
| truck         |       9,110 |       1.2 |      1,285 |
| handbag       |       8,012 |       1.1 |      1,486 |
| traffic light |       7,400 |       1.0 |      1,292 |

Bus was sixth. This is a people detector with a few side classes: nine boxes in
ten are people. The second round keeps only the top two, person and car (see
[Round 2](#round-2-a-stride-4-grid-two-classes)).

### The students

The first round trained Ultralytics YOLO26s, 10.0M parameters with a
five-class head, at 1280 so frames go in at full resolution (padded to
1280×736 at inference), twice:

- **scratch**: random weights, so the student owes nothing to human labels
  except what reached it through the teacher
- **coco**: Ultralytics' COCO-pretrained weights with a fresh five-class
  head, to measure what training from scratch costs

Both use Ultralytics' recipe unchanged apart from the schedule: mosaic and
scale augmentation, the MuSGD optimizer at lr 0.01 (its automatic choice), and
150 epochs with no early stopping. Batch 8 runs out of memory at 1280 on the
2080, so each step takes 4 frames, accumulated to an effective batch of 64. An
epoch is 1,880 steps and takes about 5 minutes with validation, so a run takes
about 13 hours. Each is a single seed. On VOC, seeds differed by 0.001–0.002
mAP50; nothing yet says how much these runs vary, so small gaps between them
mean little. The second round's two students are described with
[its results](#round-2-a-stride-4-grid-two-classes).

### Judging without labels

Every score in [Results](#results) is against the teacher's own labels on the
test frames, so it measures how well a student copies the teacher, not how
often it is right. A perfect copy scores 1.0, mistakes and all. A student that
is right where the teacher is wrong loses points for it, and that is most
likely for the COCO-pretrained one, which knows these classes from human
labels too.

Agreement also has a ceiling well below 1.0. Run on mirror-image test frames,
the teacher agrees with its own labels at only 0.888 mAP50 on person and car
(0.808 over the first round's five classes): boxes near the 0.5 cut-off come
and go when the frame is flipped. Labels the teacher scored 0.5–0.6, a fifth
of all people, are found only about half the time by every model, the
mirrored teacher included. That mirrored run is the yardstick in
[Results](#results). Beyond AP, `video_score` breaks each model's recall down
by box height and by the teacher's score for each label, at the model's own
best-F1 threshold.

Measuring correctness needs human labels on some test frames. The tools for
that are here but went unused, because checking 30 frames meant reviewing
1,724 boxes. `handcheck --prepare` picks 30 test frames (10 per video, spread
evenly across each test block) and pre-fills them with the teacher's boxes at
score ≥ 0.3: about 100 boxes per Times Square frame and 15–60 on the walks. The
low threshold is deliberate, because deleting a wrong box is quicker than
drawing a missed one. In `web/handcheck.html`, you delete wrong boxes, draw
missed ones, fix classes and mark each frame reviewed. Two escape hatches keep
crowds tractable:

- **Difficult** (dashed): a real but ambiguous object, such as a person on a
  billboard. Detections on it count as neither hit nor miss.
- **Region** (grey): an area not worth boxing one by one, such as a dense
  crowd. Detections mostly inside it are dropped before scoring.

Pre-filling from one teacher biases the hand labels toward its box edges. That
matters little at IoU 0.5 but more at 0.75 and above, so compare teacher
variants on mAP50.

### Running it

```bash
python -m detector_distillation.video --download --extract   # three videos (~2.3 GB), 10,022 frames
python -m detector_distillation.video_label --dataset         # ~14 min on an RTX 2080, then the person+car dataset
python -m detector_distillation.video_train                   # YOLO26s from random weights, ~7 h on an RTX 2080
python -m detector_distillation.video_train --model yolo26s-p2   # with a stride-4 grid, ~11 h
python -m detector_distillation.video_score                   # a few minutes: every student vs the teacher's labels, and speeds
python -m detector_distillation.handcheck --prepare           # optional: 30 test frames to correct by hand
```

The first round's students learned five classes, for 150 epochs at batch 4:

```bash
python -m detector_distillation.video_label --dataset --top 5
python -m detector_distillation.video_train --top 5 --epochs 150 --batch 4 --init scratch   # ~13 h
python -m detector_distillation.video_train --top 5 --epochs 150 --batch 4 --init coco      # ~13 h
```

To hand-check, copy `data/video/handcheck/` to the machine you label on, open
`web/handcheck.html` from disk, and choose that folder. Work is autosaved in
the browser. Export writes `handcheck.json`; put it in the folder and copy it
back before running `video_score`, which then also scores the teacher variants
on those frames.

### Results

On the 1,915 test frames, against the teacher's labels at score ≥ 0.5 (VOC
matching rules, up to 300 detections per frame). Speed is per frame on the RTX
2080 at batch 1 in fp16, forward pass only, with the frame already decoded.

#### Round 1: five classes

| model                       | starts from | mAP50 | mAP50:95 | ms/frame |
|-----------------------------|-------------|------:|---------:|---------:|
| teacher: Faster R-CNN v2    | COCO        |     — |        — |     43.9 |
| student: YOLO26s            | COCO        | 0.714 |    0.519 |      5.8 |
| student: YOLO26s            | random      | 0.647 |    0.461 |      5.8 |

AP50 per class, with how many teacher boxes each class had to learn from:

| class         | train boxes | COCO start | random start |
|---------------|------------:|-----------:|-------------:|
| person        |     332,963 |      0.848 |        0.825 |
| car           |      44,310 |      0.889 |        0.877 |
| truck         |       9,110 |      0.653 |        0.647 |
| handbag       |       8,012 |      0.523 |        0.364 |
| traffic light |       7,400 |      0.656 |        0.521 |

- **The students are 7.6 times faster than the teacher** at about the same
  input size (1280×736 against 1333×750): about 170 frames a second against
  23.
- **From random weights, the common classes are nearly free.** On people and
  cars, the classes with tens of thousands of boxes, the scratch student is
  within 0.025 AP50 of the COCO-started one. The gap is in the rare classes:
  handbag 0.36 against 0.52, and traffic light 0.52 against 0.66. About 8,000
  boxes each, mostly near-duplicates a second apart, are not enough to learn a
  class from nothing. The COCO student already knew what a handbag looks like.
- **Pretraining is worth more than the whole schedule.** After one epoch the
  COCO student scored 0.711 val mAP50, more than the scratch student's best
  (0.672) after 150.
- **Both overfit, and more than half of each run was wasted.** Val mAP50:95
  peaked at epoch 72 for scratch and 47 for COCO, about where val loss bottomed
  out. After that val scores sagged while training loss kept falling. `best.pt`
  is the peak epoch, so nothing was lost but time: about 7 of the scratch run's
  13 hours and 9 of the COCO run's.
  Three videos give less to learn from than 7,517 frames suggests, and more
  footage would now help more than more epochs.

#### Round 2: a stride-4 grid, two classes

Against the mirrored-teacher ceiling, the first round fell furthest short in
two places: people under 32 px tall (15% of person labels), where the
students' recall was 0.59 against the teacher's 0.67, and the rare classes.
YOLO26s's finest grid has stride 8, so a person 20 px tall spans under three
cells, where Faster R-CNN looks at stride 4. Round 2 trained two more students
from random weights, on person and car only:

- **YOLO26s**, as before
- **YOLO26s-p2**, Ultralytics' variant with an extra stride-4 output (its
  `yolo26-p2.yaml`) and four times as many grid cells, aimed at small objects

Both trained for 75 epochs, since round 1 peaked by epoch 72. Both ran at
batch 2, because the P2 model runs out of memory at batch 4 at 1280 on the
2080, and running both at 2 keeps them comparable. Val mAP50:95 peaked at
epoch 65 for both and held level after, with no sign of overfitting. The plain run took 6.7 hours,
the P2 run 11.2.

Every run is compared on the classes all of them share, person and car,
scored class by class, so a class's AP does not depend on what else a model
learned. Person recall is at each model's best-F1 threshold.

| model                       | classes | starts from | person+car mAP50 | mAP50:95 | person AP50 | person recall <32 px | ms/frame |
|-----------------------------|--------:|-------------|-----------------:|---------:|------------:|---------------------:|---------:|
| teacher, mirrored frames    |      80 | COCO        |            0.888 |    0.676 |       0.854 |                0.666 |     43.9 |
| YOLO26s, round 1            |       5 | COCO        |            0.869 |    0.659 |       0.848 |                0.590 |      5.8 |
| YOLO26s, round 1            |       5 | random      |            0.851 |    0.632 |       0.825 |                0.585 |      5.8 |
| YOLO26s-p2, round 2         |       2 | random      |            0.854 |    0.631 |       0.829 |                0.564 |      8.0 |
| YOLO26s, round 2            |       2 | random      |            0.850 |    0.628 |       0.823 |                0.593 |      5.8 |

Person recall by the label's height, with the precision and score threshold
each model's best-F1 point lands on:

| model                       | 0–32 px | 32–64 | 64–128 | 128+  | precision | threshold |
|-----------------------------|--------:|------:|-------:|------:|----------:|----------:|
| person labels               |  12,291 | 45,852 | 19,461 | 6,078 |          |           |
| teacher, mirrored frames    |   0.666 | 0.791 |  0.871 | 0.941 |     0.801 |      0.50 |
| COCO start, 5 classes       |   0.590 | 0.775 |  0.834 | 0.904 |     0.767 |      0.30 |
| random start, 5 classes     |   0.585 | 0.766 |  0.804 | 0.879 |     0.744 |      0.30 |
| P2, random start, 2 classes |   0.564 | 0.753 |  0.793 | 0.869 |     0.761 |      0.30 |
| random start, 2 classes     |   0.593 | 0.777 |  0.813 | 0.883 |     0.729 |      0.25 |

Person AP50 per video:

| model                       | timessquare | nycnight | chicagojazz |
|-----------------------------|------------:|---------:|------------:|
| teacher, mirrored frames    |       0.828 |    0.943 |       0.919 |
| COCO start, 5 classes       |       0.838 |    0.904 |       0.854 |
| random start, 5 classes     |       0.819 |    0.881 |       0.802 |
| P2, random start, 2 classes |       0.824 |    0.880 |       0.811 |
| random start, 2 classes     |       0.818 |    0.874 |       0.801 |

- **The stride-4 grid did not find more small people.** It edges the plain
  student overall (person AP50 0.829 against 0.823, person+car mAP50 0.854
  against 0.850), gaps a single seed cannot vouch for. Under 32 px its recall
  is lower, 0.564 against 0.593. Part of that is where its best-F1 point
  lands: at higher precision (0.761 against 0.729), so it trades some recall
  for fewer false alarms in every size band, not only the smallest. A
  threshold-free AP for small people alone would settle how much; this scoring
  has none. Either way, the gain on small people it was meant for did not
  show. It is also 38% slower per frame (8.0 ms against 5.8) and took 1.7
  times as long to train.
- **Dropping the rare classes changed nothing on person and car.** The
  two-class student scores 0.850, the five-class one 0.851. Learning handbags
  and traffic lights cost the people detector nothing, and dropping them gave
  nothing back. The two runs also differ in epochs (75 against 150) and batch
  (2 against 4), but the five-class run had peaked by epoch 72.
- **Pretraining is still the biggest lever.** The COCO-started student leads
  every student from random weights on every AP here, by the most on the walks
  (chicagojazz 0.854 against 0.811 at best).
- **What is left is in the walks.** On Times Square every student is within
  0.01 of the mirrored teacher, and the COCO one beats it. On the walks they
  trail it by 0.04–0.12. Times Square's test views were seen in training; the
  walks' test streets were not. More footage is likelier to close that than a
  finer grid.

These are agreement scores, so [the caveat above](#judging-without-labels)
applies. Each run is one seed.
