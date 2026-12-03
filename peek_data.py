"""Look inside the four dataset zips: image sizes, subjects, split checks, and two contact sheets.

Run (from your project folder, using the project's Python so Pillow/torch are found):

  .\\.venv\\Scripts\\python.exe peek_data.py --ff "C:\\...\\FaceForensics.zip" --msu "C:\\...\\MSUMSFD.zip" --oulu "C:\\...\\OULU-NPU.zip" --celeb "C:\\...\\Celeb.zip"

Any dataset flag can be left out. Reads names, sizes and about 100 sample images; nothing is extracted.
Outputs: text on screen + peek_report.txt, peek_sheet_1.png (FF++), peek_sheet_2.png (MSU, OULU, Celeb-DF).
"""
import argparse
import collections
import io
import os
import random
import re
import statistics
import sys
import zipfile

from PIL import Image, ImageDraw

lines = []
random.seed(0)


def out(s=""):
    print(s)
    lines.append(str(s))


def env_report():
    out("=== Environment ===")
    out(f"Python {sys.version.split()[0]}  ({sys.executable})")
    try:
        import PIL
        out(f"Pillow {PIL.__version__}")
    except Exception:
        pass
    try:
        import torch
        out(f"torch {torch.__version__}  CUDA available: {torch.cuda.is_available()}"
            + (f"  GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    except ImportError:
        out("torch: NOT INSTALLED in this Python (use .\\.venv\\Scripts\\python.exe)")
    for mod in ("cv2", "timm", "facenet_pytorch", "torchmetrics"):
        try:
            __import__(mod)
            out(f"{mod}: ok")
        except Exception as e:
            out(f"{mod}: MISSING ({type(e).__name__})")
    out()


def names_of(zf):
    return [i.filename for i in zf.infolist() if not i.is_dir()]


def stats_line(vals):
    return f"min {min(vals)}, median {statistics.median(vals):g}, max {max(vals)}" if vals else "none"


def sample_info(zf, members, label, k=20):
    """Image sizes for up to k random members. Returns (list of sample names)."""
    pick = random.sample(members, min(k, len(members)))
    sizes = collections.Counter()
    modes = collections.Counter()
    total_bytes = 0
    for m in pick:
        data = zf.read(m)
        total_bytes += len(data)
        try:
            im = Image.open(io.BytesIO(data))
            sizes[im.size] += 1
            modes[im.mode] += 1
        except Exception:
            sizes["unreadable"] += 1
    common = ", ".join(f"{s[0]}x{s[1]} (x{c})" if s != "unreadable" else f"unreadable (x{c})"
                       for s, c in sizes.most_common(3))
    out(f"  [{label}] image sizes in {len(pick)} samples: {common}; modes {dict(modes)}; "
        f"avg file {total_bytes / max(len(pick), 1) / 1024:.0f} KB")
    return pick


def make_sheet(path, rows, zf_by_row, thumb=160, per_row=6):
    """rows: list of (label, [member names]). zf_by_row: dict label -> ZipFile."""
    if not rows:
        return
    label_h = 16
    W = per_row * (thumb + 4) + 4
    H = len(rows) * (thumb + label_h + 6) + 4
    sheet = Image.new("RGB", (W, H), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    y = 4
    for label, members in rows:
        d.text((6, y), label, fill=(255, 255, 0))
        x = 4
        for m in members[:per_row]:
            try:
                im = Image.open(io.BytesIO(zf_by_row[label].read(m))).convert("RGB")
                im.thumbnail((thumb, thumb))
                sheet.paste(im, (x, y + label_h))
            except Exception:
                pass
            x += thumb + 4
        y += thumb + label_h + 6
    sheet.save(path)
    out(f"  saved {path} ({W}x{H})")


# ---------------------------------------------------------------- FF++
def peek_ff(path):
    out("=" * 70)
    out(f"FF++  {path}")
    zf = zipfile.ZipFile(path)
    names = names_of(zf)
    real = collections.defaultdict(list)
    fake = collections.defaultdict(lambda: collections.defaultdict(list))
    for n in names:
        m = re.match(r"^(?:[^/]+/)?real/([^/]+)/([^/]+)\.png$", n)
        if m:
            real[m.group(1)].append(n)
            continue
        m = re.match(r"^(?:[^/]+/)?fake/([^/]+)/([^/]+)/([^/]+)\.png$", n)
        if m:
            fake[m.group(1)][m.group(2)].append(n)
    out(f"real videos: {len(real)}  (ids {min(real)}..{max(real)}); frames per video: "
        f"{stats_line([len(v) for v in real.values()])}")
    for meth, d in fake.items():
        out(f"fake/{meth}: {len(d)} videos; frames per video: {stats_line([len(v) for v in d.values()])}")
    base = set(next(iter(fake.values())).keys()) if fake else set()
    same = all(set(d.keys()) == base for d in fake.values())
    out(f"all methods have the same video pairs: {same}")
    ids = set()
    for p in base:
        a, b = p.split("_")
        ids.update([a, b])
    sym = sum(1 for p in base if "_".join(reversed(p.split("_"))) in base)
    out(f"pair names: {len(base)}; reverse pair also present for {sym}; ids in pairs all in real/: {ids <= set(real)}")
    out("  (If both x_y and y_x exist, split by PAIR so an identity never lands in two splits.)")
    out("Image sizes:")
    rows = []
    zf_by_row = {}
    pick = sample_info(zf, [n for v in real.values() for n in v], "real")
    rows.append(("FF real", pick[:6])); zf_by_row["FF real"] = zf
    for meth, d in sorted(fake.items()):
        pick = sample_info(zf, [n for v in d.values() for n in v], f"fake/{meth}", k=12)
        rows.append((f"FF fake/{meth}", pick[:6])); zf_by_row[f"FF fake/{meth}"] = zf
    make_sheet("peek_sheet_1.png", rows, zf_by_row)
    return zf


# ---------------------------------------------------------------- MSU
def peek_msu(path):
    out("=" * 70)
    out(f"MSU-MFSD  {path}")
    zf = zipfile.ZipFile(path)
    names = names_of(zf)
    groups = collections.defaultdict(list)  # (split, kind, device, client) -> frames
    for n in names:
        m = re.match(r"^(?:[^/]+/)?(?:processed/)?(train|test)/(real|attack)/([^/]+)/[^/]+\.png$", n)
        if not m:
            continue
        split, kind, folder = m.groups()
        dev = "android" if "_android_" in folder else "laptop" if "_laptop_" in folder else "?"
        c = re.search(r"client(\d+)", folder)
        groups[(split, kind, dev, c.group(1) if c else "?")].append(n)
    out("Genuine (real) frames by split and device:")
    for split in ("train", "test"):
        for dev in ("android", "laptop"):
            cl = sorted({k[3] for k in groups if k[:3] == (split, "real", dev)})
            fr = sum(len(v) for k, v in groups.items() if k[:3] == (split, "real", dev))
            out(f"  {split:5} {dev:8} clients: {len(cl):2}  frames: {fr:6,}   ids: {', '.join(cl)}")
    out("Image sizes:")
    rows, zf_by_row = [], {}
    for split, dev in (("train", "android"), ("test", "android"), ("test", "laptop")):
        mem = [n for k, v in groups.items() if k[:3] == (split, "real", dev) for n in v]
        if mem:
            pick = sample_info(zf, mem, f"real {split} {dev}")
            lab = f"MSU real {split} {dev}"
            rows.append((lab, pick[:6])); zf_by_row[lab] = zf
    mem = [n for k, v in groups.items() if k[1] == "attack" for n in v]
    if mem:
        pick = sample_info(zf, mem, "attack (any)", k=6)
        rows.append(("MSU attack", pick[:6])); zf_by_row["MSU attack"] = zf
    return zf, rows, zf_by_row


# ---------------------------------------------------------------- OULU
def peek_oulu(path):
    out("=" * 70)
    out(f"OULU-NPU  {path}")
    zf = zipfile.ZipFile(path)
    names = names_of(zf)
    true_items, false_items = [], []
    for n in names:
        m = re.match(r"^(?:[^/]+/)?(true|false)/(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.jpg$", n)
        if m:
            kind = m.group(1)
            rec = tuple(int(x) for x in m.groups()[1:]) + (n,)
            (true_items if kind == "true" else false_items).append(rec)
    out(f"true: {len(true_items)} images, false: {len(false_items)} images")
    if true_items:
        users = sorted({r[2] for r in true_items})
        phones = sorted({r[0] for r in true_items})
        sess = sorted({r[1] for r in true_items})
        out(f"true: users {len(users)} (ids {users[0]}..{users[-1]}); phones {phones}; sessions {sess}; "
            f"file-id values {sorted({r[3] for r in true_items})}; last-field values {sorted({r[4] for r in true_items})}")
        out("true: images per (phone, session):")
        cnt = collections.Counter((r[0], r[1]) for r in true_items)
        for p in phones:
            out("   phone " + str(p) + ": " + ", ".join(f"S{s}={cnt[(p, s)]}" for s in sess))
        out("true: images per user (stats): " + stats_line(list(collections.Counter(r[2] for r in true_items).values())))
    out("Image sizes:")
    rows, zf_by_row = [], {}
    if true_items:
        random.shuffle(true_items)
        pick = sample_info(zf, [r[5] for r in true_items], "true")
        lab = "OULU true (genuine)"
        rows.append((lab, pick[:6])); zf_by_row[lab] = zf
    if false_items:
        pick = sample_info(zf, [r[5] for r in false_items], "false", k=6)
        rows.append(("OULU false (attack)", pick[:6])); zf_by_row["OULU false (attack)"] = zf
    return zf, rows, zf_by_row


# ---------------------------------------------------------------- Celeb-DF
def peek_celeb(path):
    out("=" * 70)
    out(f"Celeb-DF  {path}")
    zf = zipfile.ZipFile(path)
    names = names_of(zf)
    vids = collections.defaultdict(set)
    imgs = collections.defaultdict(list)
    for n in names:
        m = re.match(r"^(?:[^/]+/)?(Train|Val|Test)/(fake|real)/(.+)_face_(\d+)\.jpg$", n)
        if m:
            split, label, vid, _ = m.groups()
            vids[(split, label)].add(vid)
            imgs[(split, label)].append(n)
    for k in sorted(vids):
        per = collections.Counter(re.match(r".*/(.+)_face_\d+\.jpg$", n).group(1) for n in imgs[k])
        out(f"  {k[0]:5} {k[1]:5}: {len(imgs[k]):6,} images, {len(vids[k]):4} videos, images/video {stats_line(list(per.values()))}")
    out("Video ids shared between splits (0 means video-disjoint):")
    for label in ("real", "fake"):
        for a, b in (("Train", "Val"), ("Train", "Test"), ("Val", "Test")):
            out(f"  {label}: {a} & {b}: {len(vids[(a, label)] & vids[(b, label)])}")
    out("Image sizes:")
    rows, zf_by_row = [], {}
    for label in ("real", "fake"):
        mem = imgs[("Test", label)]
        if mem:
            pick = sample_info(zf, mem, f"Test {label}")
            lab = f"Celeb Test {label}"
            rows.append((lab, pick[:6])); zf_by_row[lab] = zf
    return zf, rows, zf_by_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff")
    ap.add_argument("--msu")
    ap.add_argument("--oulu")
    ap.add_argument("--celeb")
    a = ap.parse_args()
    env_report()
    rows2, zmap2 = [], {}
    if a.ff:
        peek_ff(a.ff)
    for fn, p in ((peek_msu, a.msu), (peek_oulu, a.oulu), (peek_celeb, a.celeb)):
        if p:
            _, rows, zmap = fn(p)
            rows2 += rows
            zmap2.update(zmap)
    if rows2:
        make_sheet("peek_sheet_2.png", rows2, zmap2)
    with open("peek_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    out("\nDone. Send me: this text (or peek_report.txt) and the PNG files peek_sheet_1.png and peek_sheet_2.png.")


if __name__ == "__main__":
    main()
