r"""After FastCUT's test.py has translated testA, copy the results into the same layout as A and B and add recipe C
to degraded\labels_degraded.csv, then make a contact sheet for the go/no-go check.
   .\.venv\Scripts\python.exe collect_C.py --data C:\dlcv_data --results C:\dlcv_data\cut_results\ff2phone\test_latest\images\fake_B"""
import argparse, shutil
from pathlib import Path
import cv2, numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--results", required=True, help="the fake_B folder written by test.py")
    a = ap.parse_args()
    root = Path(a.data); res = Path(a.results)
    lab = pd.read_csv(root / "degraded" / "labels_degraded.csv")
    lab = lab[lab.recipe != "C"]
    base = lab[lab.recipe == "A"].copy()  # one row per clean crop
    rows, missing = [], 0
    for _, r in base.iterrows():
        src = res / (Path(r.clean_path).stem + ".png")
        if not src.exists():
            missing += 1
            continue
        rel = Path("degraded") / "C" / r.clean_path
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        im = cv2.imread(str(src))
        if im.shape[:2] != (256, 256):
            im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(root / rel), im)
        d = r.to_dict(); d.update(recipe="C", out_path=str(rel).replace("\\", "/"), params="")
        rows.append(d)
    print(f"collected {len(rows):,} C images ({missing} clean crops had no output)")
    lab = pd.concat([lab, pd.DataFrame(rows)], ignore_index=True)
    lab.to_csv(root / "degraded" / "labels_degraded.csv", index=False)

    # ---- contact sheet: clean / C / A / B for 8 real FF++ faces, then 8 MSU test frames for reference
    c = lab[lab.recipe == "C"]
    c = c[(c.dataset == "ff") & (c.label == 0)]
    c = c.sample(min(8, len(c)), random_state=3)
    T = lambda p: cv2.resize(cv2.imread(str(root / p)), (128, 128))
    df = pd.read_csv(root / "labels.csv")
    msu = df[(df.dataset == "msu") & (df.split == "test") & (df.detected == 1)].pipe(lambda d: d.sample(min(8, len(d)), random_state=3))
    rows_img = [("clean", [T(p) for p in c.clean_path]), ("C (learned)", [T(p) for p in c.out_path]),
                ("A", [T(Path("degraded") / "A" / p) for p in c.clean_path]),
                ("B", [T(Path("degraded") / "B" / p) for p in c.clean_path]),
                ("real phone (MSU test)", [T(p) for p in msu.out_path])]
    blocks = []
    for t, tiles in rows_img:
        tiles = tiles + [np.zeros((128, 128, 3), np.uint8)] * (8 - len(tiles))
        row = np.hstack(tiles)
        bar = np.full((20, row.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, t, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        blocks.append(np.vstack([bar, row]))
    cv2.imwrite(str(root / "degraded" / "preview_C.png"), np.vstack(blocks))
    print(f"saved {root / 'degraded' / 'preview_C.png'}")


if __name__ == "__main__":
    main()
