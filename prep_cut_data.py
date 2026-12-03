r"""Lay out the data folders FastCUT expects.   .\.venv\Scripts\python.exe prep_cut_data.py --data C:\dlcv_data
   trainA = clean FF++ REAL train crops (random subset)      trainB = MSU android TRAIN crops (real faces, face detected)
   testA  = the clean test crops that A and B were made from (needs make_degraded.py to have been run)
   testB  = 8 MSU train crops (FastCUT's test script insists on a B folder; its content is not used)
Files are hard-linked (no extra disk space) or copied if linking is not possible."""
import argparse, os, shutil
from pathlib import Path
import pandas as pd


def put(root, rels, dst):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in rels:
        s, d = root / r, dst / Path(r).name
        if d.exists():
            continue
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--n-a", type=int, default=1500, help="size of the FF++ real training set for translation")
    a = ap.parse_args()
    root = Path(a.data); cut = root / "cut"
    df = pd.read_csv(root / "labels.csv"); df = df[df.detected == 1]
    A = df[(df.dataset == "ff") & (df.split == "train") & (df.label == 0)]
    A = A.sample(min(a.n_a, len(A)), random_state=0)
    B = df[(df.dataset == "msu") & (df.split == "train")]
    deg = pd.read_csv(root / "degraded" / "labels_degraded.csv")
    testA = sorted(set(deg.clean_path))
    for name, rels in [("trainA", A.out_path), ("trainB", B.out_path), ("testA", testA), ("testB", B.out_path.head(8))]:
        put(root, rels, cut / name)
        print(f"{name}: {len(list((cut / name).glob('*.png'))):,} images")
    names = [Path(p).name for p in testA]
    assert len(names) == len(set(names)), "file names are not unique, results could overwrite each other"
    print(f"\nready: {cut}   (MSU train clients used as the target look: {B.subject_id.nunique()})")


if __name__ == "__main__":
    main()
