r"""Score the degraded test sets (A, B) with the FROZEN detector and compare with the clean baseline.
   .\.venv\Scripts\python.exe eval_degraded.py
Needs runs\detector\{best.pt,detector.json,logits_clean.csv} and <data>\degraded\labels_degraded.csv."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from metrics import accuracy, auc_eer, false_alarm_rate, video_level

SEEN = ["real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def arm_stats(d, thr):
    """d: one arm (clean / A / B) with columns dataset, split, method, label, video_id, logit."""
    r = {}
    f = d[(d.dataset == "ff") & d.method.isin(SEEN)]
    r["ff_auc"], r["ff_eer"] = auc_eer(f.label, f.logit)
    r["ff_vid_auc"], _ = auc_eer(*[video_level(f)[c] for c in ["label", "logit"]])
    r["ff_acc"] = accuracy(f.label, f.logit, thr)
    r["ff_FAR"] = false_alarm_rate(f[f.label == 0].logit, thr)
    r["ff_TPR"] = float(np.mean(f[f.label == 1].logit > thr))
    fs = d[(d.dataset == "ff") & d.method.isin(["real", "FaceShifter"])]
    r["faceshifter_auc"], _ = auc_eer(fs.label, fs.logit)
    c = d[d.dataset == "celeb"]
    r["celeb_auc"], r["celeb_eer"] = auc_eer(c.label, c.logit)
    r["celeb_vid_auc"], _ = auc_eer(*[video_level(c)[x] for x in ["label", "logit"]])
    r["celeb_FAR"] = false_alarm_rate(c[c.label == 0].logit, thr)
    r["real_mean_logit"] = float(d[(d.dataset == "ff") & (d.label == 0)].logit.mean())
    r["fake_mean_logit"] = float(d[(d.dataset == "ff") & d.method.isin(SEEN[1:])].logit.mean())
    return r


def report(clean, deg, thr, log):
    arms = {"clean": clean}
    for R in sorted(deg.recipe.unique()):
        arms[R] = deg[deg.recipe == R]
    st = pd.DataFrame({k: arm_stats(v, thr) for k, v in arms.items()})
    names = {"ff_auc": "FF++ test frame AUC (seen methods)", "ff_vid_auc": "FF++ test video AUC", "ff_eer": "FF++ test EER",
             "ff_acc": "FF++ test accuracy @ frozen threshold", "ff_TPR": "FF++ fakes caught (recall)",
             "ff_FAR": "FF++ reals falsely flagged (FAR)", "faceshifter_auc": "FaceShifter AUC (unseen method)",
             "celeb_auc": "Celeb-DF frame AUC", "celeb_eer": "Celeb-DF EER", "celeb_vid_auc": "Celeb-DF video AUC", "celeb_FAR": "Celeb-DF FAR",
             "real_mean_logit": "FF++ real: mean logit", "fake_mean_logit": "FF++ fake: mean logit"}
    log(f"\nfrozen threshold = {thr:.4f}   (Celeb-DF = same random subset in every column)\n")
    log(st.rename(index=names).round(3).to_string())

    return st


def main():
    import torch
    from common import build_model, predict
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--detector", default="runs/detector")
    ap.add_argument("--out", default="runs/degraded_eval")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    det = Path(a.detector); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    thr = json.load(open(det / "detector.json"))["threshold"]
    logf = open(out / "report.txt", "w", encoding="utf-8")
    def log(s):
        print(s); logf.write(s + "\n")

    deg = pd.read_csv(Path(a.data) / "degraded" / "labels_degraded.csv")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(det / "best.pt", map_location=dev))
    deg["logit"] = predict(model, deg, a.data, workers=a.workers, desc="scoring degraded crops")
    deg.drop(columns=["box"], errors="ignore").to_csv(out / "logits_degraded.csv", index=False)

    clean_all = pd.read_csv(det / "logits_clean.csv")
    clean = clean_all[clean_all.out_path.isin(set(deg.clean_path))]  # same images, undegraded
    st = report_all(clean, clean_all, deg, thr, log)
    log(f"\nsaved {out / 'report.txt'} and logits_degraded.csv")


def report_all(clean, clean_all, deg, thr, log):
    st = report(clean, deg, thr, log)
    log("\n=== Level 2: logits of REAL faces vs real phone frames (Wasserstein-1, lower = closer) ===")
    refs = {"MSU android test": clean_all[(clean_all.dataset == "msu") & (clean_all.split == "test")].logit.values,
            "OULU": clean_all[clean_all.dataset == "oulu"].logit.values}
    arms = {"clean": clean, **{R: deg[deg.recipe == R] for R in sorted(deg.recipe.unique())}}
    rows = {}
    for arm, d in arms.items():
        real = d[(d.dataset == "ff") & (d.label == 0)].logit.values
        rows[arm] = {f"W1 vs {k}": wasserstein_distance(real, v) for k, v in refs.items()}
        rows[arm]["mean real logit"] = real.mean()
    rows["phone refs (mean logit)"] = {"W1 vs MSU android test": np.nan, "W1 vs OULU": np.nan,
                                       "mean real logit": float(np.mean([v.mean() for v in refs.values()]))}
    log(pd.DataFrame(rows).T.round(2).to_string())
    log("\nHow to read: an arm is 'phone-like' if its W1 to the phone references is SMALLER than the clean arm's.")
    return st


if __name__ == "__main__":
    main()
