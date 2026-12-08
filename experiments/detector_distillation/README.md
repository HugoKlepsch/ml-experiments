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
at full 720p, from random weights. See [Video](#video-no-human-labels-at-all).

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

python -m unittest discover -s experiments/detector_distillation -t experiments  # 43 tests, from the repo root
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
at 1333×750. `--scale` and `--hflip` give bigger and mirrored variants to
compare on the hand-checked frames.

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
ten are people.

### The students

Ultralytics YOLO26s, 10.0M parameters with a five-class head, trained at 1280
so frames go in at full resolution (padded to 1280×736 at inference), twice:

- **scratch**: random weights, so the student owes nothing to human labels
  except what reached it through the teacher
- **coco**: Ultralytics' COCO-pretrained weights with a fresh five-class
  head, to measure what training from scratch costs

Both use Ultralytics' recipe unchanged apart from the schedule: mosaic and
scale augmentation, the MuSGD optimizer at lr 0.01 (its automatic choice), and
150 epochs with no early stopping. Batch 8 runs out of memory at 1280 on the
2080, so each step takes 4 frames, accumulated to an effective batch of 64. An
epoch is 1,880 steps and takes about 6 minutes with validation, so a run takes
about 15 hours. Each
is a single seed. On VOC, seeds differed by 0.001–0.002 mAP50; nothing yet
says how much these runs vary, so small gaps between them mean little.

### Judging without labels

Scoring against the teacher's test labels only measures how well a student
copies the teacher. To measure how right it is, 30 test frames (10 per video,
spread evenly across each test block) get hand-checked labels.
`handcheck --prepare` pre-fills them with the teacher's boxes at score ≥ 0.3:
1,724 boxes, about 100 per Times Square frame and 15–60 on the walks. The low
threshold is deliberate, because deleting a wrong box is quicker than drawing
a missed one. In `web/handcheck.html`, you delete wrong boxes, draw missed
ones, fix classes and mark each frame reviewed. Two escape hatches keep crowds
tractable:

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
python -m detector_distillation.video_label --dataset         # ~14 min on an RTX 2080, then the YOLO dataset
python -m detector_distillation.handcheck --prepare           # 30 test frames to correct in web/handcheck.html
python -m detector_distillation.video_train --init scratch    # ~15 h on an RTX 2080
python -m detector_distillation.video_train --init coco       # ~15 h
python -m detector_distillation.video_score                   # students vs hand-checked and teacher labels
```

To hand-check, copy `data/video/handcheck/` to the machine you label on, open
`web/handcheck.html` from disk, and choose that folder. Work is autosaved in
the browser. Export writes `handcheck.json`; put it in the folder and copy it
back before running `video_score`, which then also scores the teacher variants
on those frames.

### Results

Both students started training on 2026-12-08; this section fills in when they
finish.
