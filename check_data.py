r"""Sanity checks on the dataset built by build_dataset.py.  Usage:
    .\.venv\Scripts\python.exe check_data.py --data C:\dlcv_data
Writes check_report.txt, msu_review.png, ff_border_examples.png into the data folder."""
import argparse, io, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd


class Tee:
    def __init__(self, p):
        self.f = open(p, "w", encoding="utf-8")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s); self.f.write(s + "\n")


def read(root, rel):
    return cv2.imread(str(root / rel))


def sheet(root, rows_spec, path, per_row=8, size=96):
    """rows_spec: list of (title, [out_paths]). One row per title."""
    rows = []
    for title, paths in rows_spec:
        tiles = []
        for p in paths[:per_row]:
            im = read(root, p)
            tiles.append(cv2.resize(im, (size, size)) if im is not None else np.zeros((size, size, 3), np.uint8))
        while len(tiles) < per_row:
            tiles.append(np.zeros((size, size, 3), np.uint8))
        row = np.hstack(tiles)
        bar = np.full((18, row.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, title[:90], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, row]))
    if rows:
        cv2.imwrite(str(path), np.vstack(rows))


def black_corner_frac(im, thr=12):
    """Fraction of the 4 corner 24x24 patches that are almost pure black (alignment wedges)."""
    h, w = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    k = 24
    cs = [g[:k, :k], g[:k, -k:], g[-k:, :k], g[-k:, -k:]]
    return float(np.mean([c.mean() < thr for c in cs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--border-sample", type=int, default=600, help="crops per FF group for the border check")
    a = ap.parse_args()
    root = Path(a.data)
    out = Tee(root / "check_report.txt")
    df = pd.read_csv(root / "labels.csv")
    out(f"rows: {len(df):,}   missing files: {sum(not (root / p).exists() for p in df.out_path.sample(min(len(df), 2000), random_state=0))} of 2000 sampled")

    out("\n== counts (dataset / split / kind) ==")
    out(df.groupby(["dataset", "split", "kind"]).agg(n=("out_path", "size"), videos=("video_id", "nunique"),
                                                      fallback=("detected", lambda s: int((s == 0).sum())),
                                                      limited=("limited", "sum")).to_string())

    # ---- leakage checks
    out("\n== FF++ leakage: subject/video ids appearing in more than one split ==")
    ff = df[df.dataset == "ff"]
    for col in ["video_id", "subject_id"]:
        g = ff[ff.kind == "real"].groupby(col).split.nunique()
        out(f"  real {col}: {int((g > 1).sum())} appear in >1 split")

    # ---- MSU review
    out("\n== MSU per-video review ==")
    m = df[df.dataset == "msu"]
    v = m.groupby("video_id").agg(split=("split", "first"), n=("out_path", "size"), rot180=("rot180", "mean"),
                                  detected=("detected", "mean"), limited=("limited", "mean")).round(2)
    out(v.to_string())
    bad = v[(v.detected < 0.8) | (v.rot180 > 0)].index.tolist()
    out(f"\nvideos to eyeball (flipped, or <80% detected): {len(bad)}")
    spec = []
    for vid in bad:
        g = m[m.video_id == vid].sort_values("out_path")
        pick = g.iloc[np.linspace(0, len(g) - 1, 8).astype(int)]
        r = v.loc[vid]
        spec.append((f"{vid.replace('real_', '').replace('_android_SD_scene01', '')} rot={r.rot180:.0f} det={r.detected:.2f}", pick.out_path.tolist()))
    sheet(root, spec, root / "msu_review.png")
    out(f"saved {root / 'msu_review.png'}  (one row per flagged video, 8 frames each)")
    good = m[m.detected == 1]
    out(f"MSU crops with a real face detection: {len(good)} of {len(m)}  "
        f"(train {int((good.split == 'train').sum())}, test {int((good.split == 'test').sum())})")

    # ---- FF++ black-border shortcut
    out("\n== FF++ black alignment borders (possible shortcut): share of crops with >=1 black corner ==")
    rs = np.random.RandomState(0)
    res = {}
    ex = {}
    for method, g in ff[ff.split == "train"].groupby("method"):
        g = g.sample(min(len(g), a.border_sample), random_state=0)
        fr = []
        for p in g.out_path:
            im = read(root, p)
            fr.append(black_corner_frac(im) > 0)
        res[method] = float(np.mean(fr))
        ex[method] = [p for p, f in zip(g.out_path, fr) if f][:8]
    for k, val in res.items():
        out(f"  train {k:<16} {100 * val:5.1f}%")
    sheet(root, [(f"black corners: {k}", p) for k, p in ex.items() if p], root / "ff_border_examples.png")
    r_real, r_fake = res.get("real", 0), np.mean([x for k, x in res.items() if k != "real"])
    if abs(r_real - r_fake) > 0.05:
        out(f"  !! real {100 * r_real:.1f}% vs fake {100 * r_fake:.1f}%: borders differ, the detector could cheat on them")
    else:
        out("  borders appear about equally often in real and fake -> not a strong shortcut")

    # ---- basic image statistics per dataset/kind
    out("\n== brightness / sharpness per group (mean luminance 0-255, Laplacian variance) ==")
    rows = []
    for (ds, kind), g in df.groupby(["dataset", "kind"]):
        g = g.sample(min(len(g), 300), random_state=0)
        L, S = [], []
        for p in g.out_path:
            im = read(root, p)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            L.append(gray.mean()); S.append(cv2.Laplacian(gray, cv2.CV_64F).var())
        rows.append((ds, kind, np.mean(L), np.median(S)))
    out(pd.DataFrame(rows, columns=["dataset", "kind", "mean_lum", "median_lap_var"]).round(1).to_string(index=False))
    out("\nDone. Send me check_report.txt contents plus msu_review.png and ff_border_examples.png.")


if __name__ == "__main__":
    main()
