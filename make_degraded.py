r"""Make degraded copies (recipes A and B) of the clean TEST crops: all FF++ test frames + a fixed random subset of
Celeb-DF test. The phone references (MSU, OULU) are never degraded.
   .\.venv\Scripts\python.exe make_degraded.py --data C:\dlcv_data
Output: <data>\degraded\A|B\crops\...   <data>\degraded\labels_degraded.csv   <data>\degraded\preview.png"""
import argparse, json, zlib
from pathlib import Path
import cv2, numpy as np, pandas as pd
from tqdm import tqdm
from degrade import recipe_A, recipe_B

SEED = 1234


def lum_lap(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return g.mean(), cv2.Laplacian(g, cv2.CV_64F).var()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--celeb-n", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=None, help="quick test: only N images")
    a = ap.parse_args()
    root = Path(a.data)
    df = pd.read_csv(root / "labels.csv")
    df = df[df.detected == 1]
    ff = df[(df.dataset == "ff") & (df.split == "test")]
    ce = df[(df.dataset == "celeb") & (df.split == "test")]
    ce = ce.sample(min(a.celeb_n, len(ce)), random_state=0)
    src = pd.concat([ff, ce]).reset_index(drop=True)
    if a.limit:
        src = src.sample(min(a.limit, len(src)), random_state=0).reset_index(drop=True)
    print(f"{len(src):,} clean test crops -> recipes A and B  ({len(ff):,} FF++ test, {len(ce):,} Celeb-DF test)")

    rows = []
    for R in ["A", "B"]:
        for _, r in tqdm(src.iterrows(), total=len(src), desc=f"recipe {R}"):
            rel = Path("degraded") / R / r.out_path
            dst = root / rel
            params = ""
            if not dst.exists():
                im = cv2.imread(str(root / r.out_path), cv2.IMREAD_COLOR)
                if R == "A":
                    y, P = recipe_A(im)
                else:
                    y, P = recipe_B(im, np.random.default_rng([SEED, zlib.crc32(r.out_path.encode())]))
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), y)
                params = json.dumps(P)
            d = r.to_dict(); d.update(recipe=R, clean_path=r.out_path, out_path=str(rel).replace("\\", "/"), params=params)
            rows.append(d)
    out = pd.DataFrame(rows)
    out.to_csv(root / "degraded" / "labels_degraded.csv", index=False)
    print(f"saved {root / 'degraded' / 'labels_degraded.csv'} ({len(out):,} rows)")

    # ---- preview: same 8 real faces clean / A / B, then MSU and OULU references
    rs = np.random.RandomState(1)
    real = src[(src.dataset == "ff") & (src.label == 0)]
    pick = real.sample(min(8, len(real)), random_state=1)
    S = lambda d, n, seed: d.sample(min(n, len(d)), random_state=seed)
    refs = {k: S(df[(df.dataset == k) & (df.split == "test")], 8, 1) for k in ["msu", "oulu"]}
    def tile(p): return cv2.resize(cv2.imread(str(root / p)), (128, 128))
    rows_img = [("clean FF++ real", [tile(p) for p in pick.out_path]),
                ("recipe A", [tile(Path("degraded") / "A" / p) for p in pick.out_path]),
                ("recipe B (random per image)", [tile(Path("degraded") / "B" / p) for p in pick.out_path]),
                ("real phone: MSU android", [tile(p) for p in refs["msu"].out_path]),
                ("real phone: OULU", [tile(p) for p in refs["oulu"].out_path])]
    rows_img = [(t, tl) for t, tl in rows_img if tl]
    wmax = max(len(tl) for _, tl in rows_img)
    rows_img = [(t, tl + [np.zeros((128, 128, 3), np.uint8)] * (wmax - len(tl))) for t, tl in rows_img]
    blocks = []
    for title, tiles in rows_img:
        row = np.hstack(tiles)
        bar = np.full((20, row.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, title, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        blocks.append(np.vstack([bar, row]))
    cv2.imwrite(str(root / "degraded" / "preview.png"), np.vstack(blocks))
    print(f"saved {root / 'degraded' / 'preview.png'}")

    # ---- brightness / sharpness+noise of real faces: clean vs A vs B vs phone references
    print("\nreal faces (300 each):  mean luminance | Laplacian variance (sharpness+noise)")
    ffr = S(ff[ff.label == 0], 300, 2)
    groups = {"FF++ clean": [str(root / p) for p in ffr.out_path],
              "FF++ -> A": [str(root / "degraded" / "A" / p) for p in ffr.out_path if (root / "degraded" / "A" / p).exists()],
              "FF++ -> B": [str(root / "degraded" / "B" / p) for p in ffr.out_path if (root / "degraded" / "B" / p).exists()],
              "MSU test": [str(root / p) for p in S(df[(df.dataset == "msu") & (df.split == "test")], 300, 2).out_path],
              "OULU": [str(root / p) for p in S(df[df.dataset == "oulu"], 300, 2).out_path]}
    for k, ps in groups.items():
        v = np.array([lum_lap(cv2.imread(p)) for p in ps]) if ps else np.zeros((1, 2))
        print(f"  {k:<12} {v[:, 0].mean():6.1f} | {np.median(v[:, 1]):7.1f}")


if __name__ == "__main__":
    main()
