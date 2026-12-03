"""val_epoch_montage.py - choose the FastCUT checkpoint (epoch) for generator C on
TRAIN-SIDE images only (FF++ val reals), never on the test crops.

What it does
 1. Picks N fixed (seeded) FF++ real crops from the VAL split, one frame per video, and
    N MSU genuine crops from the TRAIN split as the phone reference.
 2. Copies them into C:\\dlcv_data\\cut_val (testA = FF++ val, testB = MSU train; the
    same two sets are also copied to trainA/trainB because test.py wants those folders).
 3. Runs C:\\cut\\test.py once per epoch (reads <epoch>_net_G.pth).
 4. Writes one montage: val clean / C at each epoch / real MSU train frames.

Run (project venv, from C:\\learning-to-degrade):
    .\\.venv\\Scripts\\python.exe val_epoch_montage.py
Output: C:\\dlcv_data\\cut_val_results\\val_epochs.png  (+ selection.csv, logs).
It does not touch C:\\dlcv_data\\cut, degraded\\ or labels_degraded.csv.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def resolve(p, data):
    p = Path(str(p))
    return p if p.is_absolute() else data / p


def one_per_video(df, n, seed):
    """Seeded sample of n rows, at most one per video_id when possible."""
    if "video_id" in df.columns and df["video_id"].nunique() >= n:
        df = df.groupby("video_id", group_keys=False).sample(1, random_state=seed)
    return df.sample(n, random_state=seed).reset_index(drop=True)


def show_values(df):
    for c in ["dataset", "split", "kind", "method", "label", "detected"]:
        if c in df.columns:
            print(f"  {c}: {sorted(df[c].astype(str).unique())[:25]}")


def font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def montage(rows, out, thumb):
    bar = 24
    ncol = max(len(paths) for _, paths in rows)
    W, H = ncol * thumb, len(rows) * (thumb + bar)
    canvas = Image.new("RGB", (W, H), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    f = font(15)
    for r, (label, paths) in enumerate(rows):
        y = r * (thumb + bar)
        draw.text((6, y + 3), label, fill=(255, 230, 80), font=f)
        for c, p in enumerate(paths):
            im = Image.open(p).convert("RGB").resize((thumb, thumb), Image.LANCZOS)
            canvas.paste(im, (c * thumb, y + bar))
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--cut", default=r"C:\cut")
    ap.add_argument("--name", default="ff2phone")
    ap.add_argument("--epochs", default="2,6,10,20,40")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--thumb", type=int, default=144)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    data, cut = Path(a.data), Path(a.cut)
    epochs = [int(e) for e in a.epochs.split(",")]
    val_root = data / "cut_val"
    res_root = data / "cut_val_results"

    # ---------- 1. choose the images (train-side only) ----------
    df = pd.read_csv(data / "labels.csv")
    ds = df["dataset"].astype(str).str.lower()
    sp = df["split"].astype(str).str.lower()
    lab = pd.to_numeric(df["label"], errors="coerce")
    det = pd.to_numeric(df["detected"], errors="coerce")

    ff = df[ds.str.contains("ff") & sp.isin(["val", "valid", "validation"]) & (lab == 0) & (det == 1)]
    msu = df[ds.str.contains("msu") & (sp == "train") & (det == 1)]
    print(f"FF++ val real crops available: {len(ff)}   MSU train crops available: {len(msu)}")
    if len(ff) < a.n or len(msu) < a.n:
        print("Not enough rows matched. Values in labels.csv are:")
        show_values(df)
        print("Please send me this printout.")
        sys.exit(1)

    ff = one_per_video(ff, a.n, a.seed)
    msu = one_per_video(msu, a.n, a.seed)
    print("FF++ selection: datasets", dict(ff["dataset"].value_counts()),
          "| methods", dict(ff["method"].value_counts()) if "method" in ff else "-")
    print("MSU selection: datasets", dict(msu["dataset"].value_counts()))

    # ---------- 2. build the small val-side dataroot ----------
    if val_root.exists():
        shutil.rmtree(val_root)
    for sub in ["testA", "testB", "trainA", "trainB"]:
        (val_root / sub).mkdir(parents=True)
    a_stems, a_src, b_src = [], [], []
    for i, p in enumerate(ff["out_path"]):
        src = resolve(p, data)
        if not src.exists():
            print("Missing file:", src, "- out_path may be relative to another folder; send me 3 lines of labels.csv.")
            sys.exit(1)
        stem = f"v{i:02d}_{src.stem}"
        for sub in ["testA", "trainA"]:
            shutil.copy2(src, val_root / sub / (stem + src.suffix))
        a_stems.append(stem)
        a_src.append(src)
    for i, p in enumerate(msu["out_path"]):
        src = resolve(p, data)
        if not src.exists():
            print("Missing file:", src)
            sys.exit(1)
        for sub in ["testB", "trainB"]:
            shutil.copy2(src, val_root / sub / f"m{i:02d}_{src.stem}{src.suffix}")
        b_src.append(src)
    pd.concat([ff.assign(role="ffpp_val_real_input"), msu.assign(role="msu_train_reference")]
              ).to_csv(res_root.with_name("cut_val_selection.csv"), index=False)

    # ---------- 3. run C at each epoch ----------
    if res_root.exists():
        shutil.rmtree(res_root)   # no stale outputs from an earlier run
    res_root.mkdir(parents=True)
    rows =[("clean FF++ val reals (train-side)", a_src)]
    for e in epochs:
        ckpt = cut / "checkpoints" / a.name / f"{e}_net_G.pth"
        if not ckpt.exists():
            print("Checkpoint not found:", ckpt)
            sys.exit(1)
        cmd = [sys.executable, "test.py", "--dataroot", str(val_root), "--name", a.name,
               "--CUT_mode", "FastCUT", "--phase", "test", "--preprocess", "none",
               "--num_test", "100000", "--results_dir", str(res_root), "--gpu_ids", "0",
               "--epoch", str(e)]
        log = res_root / f"log_epoch{e}.txt"
        print(f"epoch {e}: running test.py ...", flush=True)
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=str(cut), stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            print(f"test.py failed for epoch {e} (exit {rc}). Last 15 lines of {log}:")
            print("".join(log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-15:]))
            sys.exit(1)
        fake_dir = res_root / a.name / f"test_{e}" / "images" / "fake_B"
        outs = [fake_dir / (s + ".png") for s in a_stems]
        miss = [o for o in outs if not o.exists()]
        if miss:
            print(f"epoch {e}: {len(miss)} outputs missing, e.g. {miss[0]}")
            print("Folder content:", [p.name for p in list(fake_dir.glob('*'))[:5]])
            sys.exit(1)
        rows.append((f"C, epoch {e}", outs))

    rows.append(("real phone (MSU train)", b_src))
    out = res_root / "val_epochs.png"
    montage(rows, out, a.thumb)
    print("Done. Send me:", out)


if __name__ == "__main__":
    main()
