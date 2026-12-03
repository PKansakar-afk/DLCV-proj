"""Summarise downloaded datasets (folders OR .zip files) without extracting them.

Run:  python inspect_data.py "C:\\path\\FF\\FaceForensics.zip" "C:\\path\\MSU\\MSUMSFD.zip" ...
      python inspect_data.py "C:\\path\\to\\folder"          (zips inside the folder are listed too)
      add  --depth 6  to show deeper folders

Reads file names and sizes only. Small text files that look like split lists / READMEs are shown
(first lines). If OpenCV is installed, one video is probed for resolution / fps.
Writes the same text to inspect_report.txt in the current folder.
"""
import argparse
import collections
import os
import sys
import tempfile
import zipfile

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
SPECIAL = ("list_of_testing", "train.json", "val.json", "test.json", "split", "readme", "license",
           "protocol", ".csv", "metadata", ".txt")

lines = []


def out(s=""):
    print(s)
    lines.append(s)


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def summarize(label, entries, depth_limit, reader=None, extractor=None):
    """entries: list of (relative_path_with_forward_slashes, size)."""
    files = collections.Counter()
    size = collections.Counter()
    direct = collections.defaultdict(list)
    subdirs = collections.defaultdict(set)
    exts = collections.Counter()
    ext_size = collections.Counter()
    specials = []
    first_video = None
    nested_zips = []

    for path, sz in entries:
        parts = path.split("/")
        dirs, fn = parts[:-1], parts[-1]
        ext = os.path.splitext(fn)[1].lower() or "(none)"
        exts[ext] += 1
        ext_size[ext] += sz
        if ext == ".zip":
            nested_zips.append(path)
        if ext in VIDEO_EXT and first_video is None:
            first_video = path
        low = fn.lower()
        if any(k in low for k in SPECIAL) and ext in {".txt", ".json", ".csv", ".md", ".pdf"} and len(specials) < 15:
            specials.append((path, sz))
        for i in range(min(len(dirs), depth_limit) + 1):
            key = "/".join(dirs[:i])
            files[key] += 1
            size[key] += sz
        for i in range(min(len(dirs), depth_limit)):
            subdirs["/".join(dirs[:i])].add(dirs[i])
        if len(dirs) <= depth_limit:
            k = "/".join(dirs)
            if len(direct[k]) < 4:
                direct[k].append(fn)

    out("=" * 70)
    out(label)
    out(f"Total: {files['']:,} files, {human(size[''])} (uncompressed)")
    out("\nFile types (count, size):")
    for e, c in exts.most_common(8):
        kind = "video" if e in VIDEO_EXT else "image" if e in IMAGE_EXT else ""
        out(f"  {e:8} {c:>9,}  {human(ext_size[e]):>10}  {kind}")
    if nested_zips:
        out(f"\nZips inside this archive: {len(nested_zips)} (e.g. {', '.join(nested_zips[:3])})")

    out("\nFolder tree:")

    def tree(key, depth):
        name = key.split("/")[-1] or "(root)"
        out(f"{'  ' * depth}{name}/  [{files[key]:,} files, {human(size[key])}]")
        kids = sorted(subdirs.get(key, []))
        if direct.get(key):
            tag = "e.g." if not kids else "(files directly here, e.g."
            out(f"{'  ' * (depth + 1)}{tag} {', '.join(direct[key])}{'' if not kids else ')'}")
        for k in kids[:20]:
            tree(f"{key}/{k}" if key else k, depth + 1)
        if len(kids) > 20:
            out(f"{'  ' * (depth + 1)}... and {len(kids) - 20} more folders")

    tree("", 0)

    if specials:
        out("\nSplit lists / readmes / csv / txt files:")
        for p, sz in specials:
            out(f"  {p}  ({human(sz)})")
            if reader and sz < 300_000 and p.lower().endswith((".txt", ".json", ".csv", ".md")):
                try:
                    txt = reader(p).decode("utf-8", "replace").splitlines()[:3]
                    for t in txt:
                        out(f"      | {t[:150]}")
                except Exception as e:
                    out(f"      (could not read: {e})")

    out("\nProbe:")
    if first_video is None:
        out("  no video files found (frames/images only?)")
    else:
        try:
            import cv2
        except ImportError:
            out("  (OpenCV not installed yet, skipping video probe)")
            return
        tmp = None
        try:
            path = first_video
            if extractor:
                tmp = tempfile.mkdtemp()
                path = extractor(first_video, tmp)
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                out(f"  {first_video} -> {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                    f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, {cap.get(cv2.CAP_PROP_FPS):.1f} fps, "
                    f"{int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames")
            else:
                out(f"  could not open {first_video}")
            cap.release()
        except Exception as e:
            out(f"  probe failed: {e}")
        finally:
            if tmp:
                import shutil
                shutil.rmtree(tmp, ignore_errors=True)
    out()


def inspect_zip(path, depth):
    with zipfile.ZipFile(path) as zf:
        entries = [(i.filename, i.file_size) for i in zf.infolist() if not i.is_dir()]
        reader = lambda p: zf.read(p)

        def extractor(member, tmp):
            return zf.extract(member, tmp)

        summarize(f"ZIP: {path}  (zip file size {human(os.path.getsize(path))})", entries, depth, reader, extractor)


def inspect_folder(path, depth):
    entries = []
    zips = []
    root = os.path.abspath(path)
    for dirpath, _, filenames in os.walk(root, onerror=lambda e: None):
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            try:
                sz = os.path.getsize(full)
            except OSError:
                sz = 0
            entries.append((rel, sz))
            if fn.lower().endswith(".zip") and dirpath == root:
                zips.append(full)
    reader = lambda p: open(os.path.join(root, p), "rb").read()
    extractor = lambda member, tmp: os.path.join(root, member)
    summarize(f"FOLDER: {root}", entries, depth, reader, extractor)
    for z in zips:
        inspect_zip(z, depth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--depth", type=int, default=5)
    args = ap.parse_args()
    for p in args.paths:
        if os.path.isdir(p):
            inspect_folder(p, args.depth)
        elif os.path.isfile(p) and p.lower().endswith(".zip"):
            inspect_zip(p, args.depth)
        else:
            out(f"SKIPPED (not a folder or .zip): {p}")
    with open("inspect_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    out("Saved a copy to inspect_report.txt in this folder. Send me this output.")


if __name__ == "__main__":
    sys.exit(main())
