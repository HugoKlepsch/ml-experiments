"""Unlabelled video as a dataset: download it, keep a frame a second, split by time.

No human labels exist for this footage. The teacher labels every frame
(video_label.py) and the student trains on those labels (video_train.py), so
the only human judgement in the loop is a small hand-checked test set
(handcheck.py).

    timessquare   Times Square webcam that pans between several views; daylight, 97 min
    nycnight      walking around Manhattan at night, 34 min
    chicagojazz   walking through a crowded Chicago Jazz Festival by day, 36 min

Each video is split by time, never frame by frame. Frames a second apart are
near-duplicates (the same people, a step further along), so a random split
would put copies of every test frame in the training set and flatter whatever
is scored on it. Instead each video's first 75% trains, the next 5% validates
(picks the best epoch), and the last 20% tests, with 30 seconds dropped before
each of the later blocks so no test frame has a near-twin in training.

    python -m detector_distillation.video --download --extract    fetch all three (~2.3 GB) and cut frames

Needs `yt-dlp` and `ffmpeg` on PATH. Frames go to data/video/frames/<video>/,
which is gitignored like the rest of data/: the repo is public, and these
frames show identifiable people.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # this experiment's directory
DATA = ROOT / "data" / "video"

VIDEOS = {
    "timessquare": "lM3khCaiDos",
    "nycnight": "Zg97t9ZUjqs",
    "chicagojazz": "YQ4uPvQp6Qs",
}

FPS = 1  # frames kept per second of video
SPLITS = ("train", "val", "test")
TRAIN_END, VAL_END = 0.75, 0.80  # fractions of each video's length
GAP_SECONDS = 30  # dropped before val and before test


def video_path(name, data=DATA) -> Path:
    return Path(data) / f"{name}-{VIDEOS[name]}.mp4"


def frames_dir(name, data=DATA) -> Path:
    return Path(data) / "frames" / name


def download(name, data=DATA):
    """The highest-bitrate 720p video-only stream: sharper small objects than the default pick."""
    out = video_path(name, data)
    if out.exists():
        print(f"{name}: already downloaded")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    # -N 8 fetches eight fragments at once: YouTube throttles each connection, sometimes to a few KB/s.
    subprocess.run(["yt-dlp", "--no-playlist", "--no-warnings", "--newline", "-N", "8",
                    "-S", "res:720,tbr", "-f", "bv*[height<=720]", "--remux-video", "mp4", "--write-info-json",
                    "-o", str(out.with_suffix(".%(ext)s")), f"https://www.youtube.com/watch?v={VIDEOS[name]}"],
                   check=True)
    return out


def extract(name, data=DATA, fps=FPS):
    """One JPEG per 1/fps seconds, named by its index: frame k sits at k/fps seconds."""
    out = frames_dir(name, data)
    if out.exists() and any(out.glob("*.jpg")):
        print(f"{name}: frames already extracted")
        return out
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video_path(name, data)), "-vf", f"fps={fps}",
                    "-q:v", "2", "-start_number", "0", str(out / f"{name}-%05d.jpg")], check=True)
    return out


def split_of(k, n, fps=FPS) -> str | None:
    """Which split frame k of n belongs to, or None for the gap frames that are dropped."""
    gap = GAP_SECONDS * fps
    train_end, val_end = round(TRAIN_END * n), round(VAL_END * n)
    if k < train_end:
        return "train"
    if k < train_end + gap:
        return None
    if k < val_end:
        return "val"
    if k < val_end + gap:
        return None
    return "test"


def records(data=DATA, videos=None) -> list[dict]:
    """Every kept frame: {"id", "path", "video", "t" (seconds), "split"}, in video then time order."""
    out = []
    for name in videos or VIDEOS:
        paths = sorted(frames_dir(name, data).glob(f"{name}-*.jpg"))
        if not paths:
            raise FileNotFoundError(f"no frames for {name}; run `python -m detector_distillation.video "
                                    f"--download --extract`")
        for k, path in enumerate(paths):
            if int(path.stem.rsplit("-", 1)[1]) != k:
                raise ValueError(f"{path.name}: frames of {name} are not numbered 0..{len(paths) - 1}")
            split = split_of(k, len(paths))
            if split:
                out.append({"id": path.stem, "path": str(path), "video": name, "t": k / FPS, "split": split})
    return out


def load_split(split, data=DATA, videos=None) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return [r for r in records(data, videos) if r["split"] == split]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos", nargs="*", choices=sorted(VIDEOS), help="default: all")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--data", default=str(DATA))
    args = parser.parse_args(argv)

    names = args.videos or list(VIDEOS)
    for name in names:
        if args.download:
            download(name, args.data)
        if args.extract:
            extract(name, args.data)

    rows = records(args.data, names)
    print(f"{'video':12s} " + " ".join(f"{s:>6s}" for s in SPLITS) + "  minutes")
    for name in names:
        mine = [r for r in rows if r["video"] == name]
        total = len(list(frames_dir(name, args.data).glob("*.jpg")))
        print(f"{name:12s} " + " ".join(f"{sum(r['split'] == s for r in mine):6d}" for s in SPLITS)
              + f"  {total / FPS / 60:7.1f}")
    print(f"{'all':12s} " + " ".join(f"{sum(r['split'] == s for r in rows):6d}" for s in SPLITS))
    summary = {s: sum(r["split"] == s for r in rows) for s in SPLITS}
    (Path(args.data) / "frames" / "splits.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
