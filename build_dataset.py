"""Build the project's face-crop dataset from the four Kaggle zips (no unzipping needed).

What it does
  * FF++ (pre-extracted 256x256 frames): builds a PAIR-AWARE train/val/test split (about 72/14/14 % of videos,
    both identities of a swap pair always land in the same split), picks a few frames per video.
    Train/val use Deepfakes, Face2Face, FaceSwap, NeuralTextures. FaceShifter goes to TEST ONLY (unseen method).
  * MSU-MFSD: genuine ANDROID-phone frames only (the phone reference), keeps the given train/test client split.
    Fixes upside-down (180 degree) videos automatically.
  * OULU-NPU: the 343 genuine full frames (1080x1920) -> face crops (evaluation-only reference).
  * Celeb-DF: the Kaggle "Test" folder (unseen test set; the detector never trains on it).
  * EVERY image goes through the same rule: detect the face, square crop = margin x box size (default 1.4),
    resize to 256x256. This removes the crop-style differences between datasets.

Output (in --out, default C:\\dlcv_data): crops/<dataset>/..., labels.csv, preview_<dataset>.png

Usage
  quick test first (about 1-2 minutes):
    .\\.venv\\Scripts\\python.exe build_dataset.py --ff "<FF zip>" --msu "<MSU zip>" --oulu "<OULU zip>" --celeb "<Celeb zip>" --limit 60 --out C:\\dlcv_data_test
  then the real run (drop --limit, use --out C:\\dlcv_data). It can be re-run: finished images are skipped.
"""
import argparse
import collections
import csv
import io
import os
import random
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

CROP = 256
TRAIN_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FIELDS = ["out_path", "dataset", "split", "label", "kind", "method", "video_id", "subject_id",
          "phone", "session", "device", "src", "detected", "rot180", "limited", "box"]


# ----------------------------------------------------------------------------- helpers
def fnum(name):
    m = re.search(r"(\d+)\.\w+$", name)
    return int(m.group(1)) if m else 0


def even_pick(items, k):
    n = len(items)
    if n <= k:
        return list(items)
    idx = sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))
    return [items[i] for i in idx]


def load(zf, name):
    return Image.open(io.BytesIO(zf.read(name))).convert("RGB")


def safe(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")


def new_item(**kw):
    base = dict(src="", dataset="", split="", label=0, kind="", method="", video_id="", subject_id="",
                phone="", session="", device="")
    base.update(kw)
    return base


# ----------------------------------------------------------------------------- detectors
class MTCNNDetector:
    """Face detector adapter. detect(list of PIL) -> list of dict(box, prob, pts) or None."""

    def __init__(self):
        import torch
        from facenet_pytorch import MTCNN
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mtcnn = MTCNN(select_largest=True, device=dev)
        print(f"Face detector: MTCNN on {dev}")

    @staticmethod
    def _parse(boxes, probs, pts):
        res = []
        for b, p, l in zip(boxes, probs, pts):
            if b is None or len(b) == 0:
                res.append(None)
            else:
                b = np.asarray(b)
                p = np.asarray(p)
                res.append(dict(box=[float(x) for x in b[0][:4]], prob=float(p[0]),
                                pts=None if l is None else np.asarray(l[0])))
        return res

    def detect(self, imgs):
        try:  # fast path: same-size images in one batch
            boxes, probs, pts = self.mtcnn.detect(imgs, landmarks=True)
            return self._parse(boxes, probs, pts)
        except Exception:
            pass
        out = []
        for im in imgs:  # slow path: one at a time (different sizes)
            try:
                boxes, probs, pts = self.mtcnn.detect([im], landmarks=True)
                out.extend(self._parse(boxes, probs, pts))
            except Exception:
                out.append(None)
        return out


class HaarDetector:
    """Fallback detector (OpenCV Haar cascade): worse than MTCNN, but needs no extra packages."""

    def __init__(self):
        self.c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        print("Face detector: OpenCV Haar cascade (fallback)")

    def detect(self, imgs):
        out = []
        for im in imgs:
            g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
            f = self.c.detectMultiScale(g, 1.1, 5)
            if len(f) == 0:
                out.append(None)
            else:
                x, y, w, h = max(f, key=lambda r: r[2] * r[3])
                out.append(dict(box=[float(x), float(y), float(x + w), float(y + h)], prob=1.0, pts=None))
        return out


# ----------------------------------------------------------------------------- cropping
def square_crop(arr, box, margin, out=CROP):
    """Square crop of side margin x face box, centred on the face. NEVER padded: if the wanted square is
    bigger than the image it is shrunk to fit and slid inside the image (avoids smeared edge pixels).
    Returns (crop, limited) where limited=True means the margin was reduced to fit."""
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    want = margin * max(x2 - x1, y2 - y1)
    s = int(round(min(want, min(h, w))))
    if s < 8:
        return None, False
    l = int(round(min(max(cx - s / 2, 0), w - s)))
    t = int(round(min(max(cy - s / 2, 0), h - s)))
    crop = arr[t:t + s, l:l + s]
    crop = cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_CUBIC)
    return crop, want > min(h, w) + 1


def sane_box(box, h, w):
    """For already-cropped images the face must be reasonably big and near the middle."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    return max(x2 - x1, y2 - y1) >= 0.3 * min(h, w) and 0.2 <= cx <= 0.8 and 0.2 <= cy <= 0.8


def center_crop(arr, frac, out=CROP):
    h, w = arr.shape[:2]
    s = int(round(frac * min(h, w)))
    t, l = (h - s) // 2, (w - s) // 2
    crop = arr[t:t + s, l:l + s]
    return cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_CUBIC)


# ----------------------------------------------------------------------------- orientation (MSU)
def orient_score(det):
    if det is None:
        return 0.0
    pts = det.get("pts")
    if pts is not None and (pts[0][1] + pts[1][1]) / 2 >= (pts[3][1] + pts[4][1]) / 2:
        return det["prob"] * 0.2  # landmarks say eyes are below the mouth: probably upside down
    return det["prob"]


def decide_rotation(zf, vid_items, detector, n=9):
    """Majority vote over n frames: is this video stored upright (0) or upside down (180)?
    Returns (rotation, unsure) where unsure=True if the votes were split or missing."""
    votes = []
    for it in even_pick(vid_items, n):
        im = load(zf, it["src"])
        d0, d1 = detector.detect([im, im.rotate(180)])
        s0, s1 = orient_score(d0), orient_score(d1)
        if abs(s1 - s0) > 0.05:
            votes.append(180 if s1 > s0 else 0)
    if not votes:
        return 0, True
    n180 = votes.count(180)
    return (180 if n180 > len(votes) / 2 else 0), min(n180, len(votes) - n180) > 0.25 * len(votes)


# ----------------------------------------------------------------------------- item builders
def pair_aware_split(ids, pairs, seed=0, fr=(0.72, 0.14)):
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comps = collections.defaultdict(list)
    for i in parent:
        comps[find(i)].append(i)
    comp_list = sorted((sorted(c) for c in comps.values()), key=lambda c: c[0])
    random.Random(seed).shuffle(comp_list)
    n = len(parent)
    n_train, n_val = int(fr[0] * n), int(fr[1] * n)
    split, count = {}, 0
    for c in comp_list:
        s = "train" if count < n_train else "val" if count < n_train + n_val else "test"
        for i in c:
            split[i] = s
        count += len(c)
    return split


def ff_items(path, k_real, k_fake):
    zf = zipfile.ZipFile(path)
    real = collections.defaultdict(list)
    fake = collections.defaultdict(lambda: collections.defaultdict(list))
    for n in zf.namelist():
        m = re.match(r"^(?:[^/]+/)?real/([^/]+)/[^/]+\.png$", n)
        if m:
            real[m.group(1)].append(n)
            continue
        m = re.match(r"^(?:[^/]+/)?fake/([^/]+)/([^/]+)/[^/]+\.png$", n)
        if m:
            fake[m.group(1)][m.group(2)].append(n)
    pairs = {tuple(p.split("_")[:2]) for d in fake.values() for p in d}
    ids = set(real) | {x for p in pairs for x in p}
    split = pair_aware_split(ids, pairs)
    items = []
    for vid, frames in real.items():
        for f in even_pick(sorted(frames, key=fnum), k_real):
            items.append(new_item(src=f, dataset="ff", split=split[vid], label=0, kind="real", method="real",
                                  video_id=vid, subject_id=vid))
    for meth, d in fake.items():
        if meth not in TRAIN_METHODS and meth != "FaceShifter":
            continue
        for pair, frames in d.items():
            a = pair.split("_")[0]
            sp = split.get(a, "train")
            if meth == "FaceShifter" and sp != "test":
                continue
            for f in even_pick(sorted(frames, key=fnum), k_fake):
                items.append(new_item(src=f, dataset="ff", split=sp, label=1, kind="fake", method=meth,
                                      video_id=pair, subject_id=a))
    return zf, items


def msu_items(path, per_video):
    zf = zipfile.ZipFile(path)
    groups = collections.defaultdict(list)
    for n in zf.namelist():
        m = re.match(r"^(?:[^/]+/)?(?:processed/)?(train|test)/real/(real_client(\d+)_android_[^/]*)/frame_\d+\.png$", n)
        if m:
            groups[(m.group(1), m.group(2), m.group(3))].append(n)
    items = []
    for (sp, folder, client), frames in groups.items():
        for f in even_pick(sorted(frames, key=fnum), per_video):
            items.append(new_item(src=f, dataset="msu", split=sp, label=0, kind="real", method="real_phone",
                                  video_id=folder, subject_id=client, device="android"))
    return zf, items


def oulu_items(path):
    zf = zipfile.ZipFile(path)
    items = []
    for n in zf.namelist():
        m = re.match(r"^(?:[^/]+/)?true/(\d+)_(\d+)_(\d+)_\d+_\d+\.jpg$", n)
        if m:
            ph, se, us = m.groups()
            items.append(new_item(src=n, dataset="oulu", split="test", label=0, kind="real", method="real_phone",
                                  video_id=Path(n).stem, subject_id=us, phone=ph, session=se))
    return zf, items


def celeb_items(path):
    zf = zipfile.ZipFile(path)
    items = []
    for n in zf.namelist():
        m = re.match(r"^(?:[^/]+/)?Test/(fake|real)/(.+)_face_\d+\.jpg$", n)
        if m:
            kind, vid = m.groups()
            items.append(new_item(src=n, dataset="celeb", split="test", label=int(kind == "fake"), kind=kind,
                                  method="celebdf_fake" if kind == "fake" else "real", video_id=vid,
                                  subject_id=vid))
    return zf, items


# ----------------------------------------------------------------------------- main processing
def out_path_for(it):
    stem = f"{it['dataset']}_{it['split']}_{safe(it['method'])}_{safe(it['video_id'])}_{safe(Path(it['src']).stem)}"
    return f"crops/{it['dataset']}/{it['split']}/{safe(it['method'])}/{stem}.png"


def run_dataset(name, zf, items, detector, out_dir, margin, fallback_frac, fix_orient=False, batch=32, limit=None,
                sane_check=False):
    out_dir = Path(out_dir)
    csv_path = out_dir / f"labels_{name}.csv"
    existing = {}
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            existing = {r["out_path"]: r for r in csv.DictReader(f)}
    for it in items:
        it["out_path"] = out_path_for(it)
    all_items = items
    if limit and limit < len(items):
        items = random.Random(0).sample(items, limit)
    todo = [it for it in items if not (it["out_path"] in existing and (out_dir / it["out_path"]).exists())]
    print(f"[{name}] {len(items)} selected, {len(items) - len(todo)} already done, {len(todo)} to process")

    rot = {}
    if fix_orient and todo:
        full_by_vid = collections.defaultdict(list)  # vote on frames of the WHOLE video, even in --limit mode
        for it in all_items:
            full_by_vid[it["video_id"]].append(it)
        vids = sorted({it["video_id"] for it in todo})
        unsure = []
        for vid in tqdm(vids, desc=f"[{name}] checking orientation"):
            rot[vid], uns = decide_rotation(zf, full_by_vid[vid], detector)
            if uns:
                unsure.append(vid)
        flipped = sorted(v for v, r in rot.items() if r == 180)
        print(f"[{name}] videos flipped by 180 degrees: {len(flipped)} of {len(rot)}")
        if unsure:
            print(f"[{name}] orientation UNSURE for {len(unsure)} videos: {', '.join(unsure[:10])}")

    new_rows, skipped = [], 0
    for i in tqdm(range(0, len(todo), batch), desc=f"[{name}] cropping"):
        chunk = todo[i:i + batch]
        imgs = []
        for it in chunk:
            im = load(zf, it["src"])
            if rot.get(it["video_id"]) == 180:
                im = im.rotate(180)
            imgs.append(im)
        dets = detector.detect(imgs)
        for it, im, det in zip(chunk, imgs, dets):
            arr = np.asarray(im)
            crop, limited = None, False
            if det and not (sane_check and not sane_box(det["box"], *arr.shape[:2])):
                crop, limited = square_crop(arr, det["box"], margin)
            detected = crop is not None
            if crop is None and fallback_frac:
                crop = center_crop(arr, fallback_frac)
            if crop is None:
                skipped += 1
                continue
            p = out_dir / it["out_path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(p, compress_level=1)
            row = {k: it.get(k, "") for k in FIELDS}
            row.update(detected=int(detected), rot180=int(rot.get(it["video_id"]) == 180), limited=int(limited),
                       box=" ".join(f"{v:.0f}" for v in det["box"]) if det else "")
            new_rows.append(row)
    all_rows = list(existing.values()) + new_rows
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    nd = sum(1 for r in all_rows if str(r["detected"]) == "0")
    print(f"[{name}] saved {len(all_rows)} crops ({nd} used the centre-crop fallback, {skipped} skipped: no face)")
    counts = collections.Counter((r["split"], r["method"]) for r in all_rows)
    for k in sorted(counts):
        print(f"    {k[0]:5} {k[1]:16} {counts[k]:6,}")
    make_preview(all_rows, out_dir, name)
    return all_rows


def make_preview(rows, out_dir, name, cols=6, nrows=4, thumb=128):
    if not rows:
        return
    pick = random.Random(1).sample(rows, min(cols * nrows, len(rows)))
    sheet = Image.new("RGB", (cols * (thumb + 4) + 4, nrows * (thumb + 14) + 4), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(pick):
        x, y = 4 + (i % cols) * (thumb + 4), 4 + (i // cols) * (thumb + 14)
        try:
            im = Image.open(Path(out_dir) / r["out_path"]).convert("RGB").resize((thumb, thumb))
            sheet.paste(im, (x, y + 12))
            d.text((x, y), f"{r['split']}/{r['method']}"[:22], fill=(255, 255, 0))
        except Exception:
            pass
    p = Path(out_dir) / f"preview_{name}.png"
    sheet.save(p)
    print(f"[{name}] preview saved: {p}")


def merge_labels(out_dir):
    out_dir = Path(out_dir)
    rows = []
    for p in sorted(out_dir.glob("labels_*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nlabels.csv written with {len(rows):,} rows -> {out_dir / 'labels.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ff")
    ap.add_argument("--msu")
    ap.add_argument("--oulu")
    ap.add_argument("--celeb")
    ap.add_argument("--out", default=r"C:\dlcv_data" if os.name == "nt" else "dlcv_data")
    ap.add_argument("--limit", type=int, default=None, help="quick test: only process N random images per dataset")
    ap.add_argument("--margin", type=float, default=1.4, help="square crop side = margin x face box size")
    ap.add_argument("--ff-real-frames", type=int, default=8)
    ap.add_argument("--ff-fake-frames", type=int, default=2)
    ap.add_argument("--msu-frames", type=int, default=80)
    ap.add_argument("--detector", choices=["mtcnn", "haar"], default="mtcnn")
    a = ap.parse_args()

    detector = MTCNNDetector() if a.detector == "mtcnn" else HaarDetector()
    if a.ff:
        zf, items = ff_items(a.ff, a.ff_real_frames, a.ff_fake_frames)
        run_dataset("ff", zf, items, detector, a.out, a.margin, fallback_frac=0.62, limit=a.limit, sane_check=True)
    if a.msu:
        zf, items = msu_items(a.msu, a.msu_frames)
        run_dataset("msu", zf, items, detector, a.out, a.margin, fallback_frac=1.0, fix_orient=True, limit=a.limit, sane_check=True)
    if a.oulu:
        zf, items = oulu_items(a.oulu)
        run_dataset("oulu", zf, items, detector, a.out, a.margin, fallback_frac=None, limit=a.limit)
    if a.celeb:
        zf, items = celeb_items(a.celeb)
        run_dataset("celeb", zf, items, detector, a.out, a.margin, fallback_frac=0.62, limit=a.limit, sane_check=True)
    merge_labels(a.out)
    print("\nDone. Send me the text above and the preview_*.png files from the output folder.")


if __name__ == "__main__":
    sys.exit(main())