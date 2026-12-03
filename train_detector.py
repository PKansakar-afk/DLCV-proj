r"""Train the frozen Xception detector on CLEAN FF++ (train split), pick the epoch by val AUC, fix the threshold on
clean FF++ val, then score every crop once and save the logits.

Quick pipeline test (~2 min):  .\.venv\Scripts\python.exe train_detector.py --smoke
Real run (~20-40 min):         .\.venv\Scripts\python.exe train_detector.py
If you get a CUDA out-of-memory error, add --bs 8.
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import TRAIN_METHODS, build_model, load_labels, make_loader, predict
from metrics import accuracy, auc_eer, best_threshold, false_alarm_rate, video_level


def ff(df, split, methods=None):
    d = df[(df.dataset == "ff") & (df.split == split)]
    keep = ["real"] + (methods or TRAIN_METHODS)
    return d[d.method.isin(keep)].reset_index(drop=True)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def report(df, thr, log):
    """df has a 'logit' column. Prints the clean-baseline table; returns nothing."""
    P = lambda *a: log(" ".join(str(x) for x in a))
    P("\n=== FF++ (seen methods) ===")
    for sp in ["val", "test"]:
        d = df[(df.dataset == "ff") & (df.split == sp) & df.method.isin(["real"] + TRAIN_METHODS)]
        a, e = auc_eer(d.label, d.logit)
        v = video_level(d); av, ev = auc_eer(v.label, v.logit)
        P(f"{sp:>4}: frame AUC {a:.4f} EER {e:.3f} acc {accuracy(d.label, d.logit, thr):.3f} | "
          f"video AUC {av:.4f} EER {ev:.3f}  ({len(d):,} frames, {len(v):,} videos)")
    P("\nper-method AUC on FF++ test (frame level, method vs the test reals):")
    t = df[(df.dataset == "ff") & (df.split == "test")]
    real = t[t.method == "real"]
    for m in TRAIN_METHODS + ["FaceShifter"]:
        d = pd.concat([real, t[t.method == m]])
        a, _ = auc_eer(d.label, d.logit)
        P(f"  {m:<16} {a:.4f}" + ("   <- UNSEEN manipulation method" if m == "FaceShifter" else ""))
    P("\n=== Celeb-DF test (unseen dataset) ===")
    d = df[df.dataset == "celeb"]
    a, e = auc_eer(d.label, d.logit)
    v = video_level(d); av, ev = auc_eer(v.label, v.logit)
    P(f"frame AUC {a:.4f} EER {e:.3f} acc {accuracy(d.label, d.logit, thr):.3f} | video AUC {av:.4f} EER {ev:.3f}")
    P(f"threshold (frozen, from clean FF++ val): {thr:.4f}")
    P("\n=== False-alarm rate on REAL faces at that threshold (share called fake) ===")
    rows = [("FF++ test real (clean baseline)", df[(df.dataset == "ff") & (df.split == "test") & (df.method == "real")]),
            ("Celeb-DF test real", df[(df.dataset == "celeb") & (df.label == 0)]),
            ("MSU android, test", df[(df.dataset == "msu") & (df.split == "test")]),
            ("MSU android, train", df[(df.dataset == "msu") & (df.split == "train")]),
            ("OULU phones", df[df.dataset == "oulu"])]
    for name, d in rows:
        if len(d):
            P(f"  {name:<34} FAR {false_alarm_rate(d.logit, thr):.3f}   mean logit {d.logit.mean():+.2f}   (n={len(d):,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--out", default="runs/detector")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=0, help="0 = load images in the main process (safest on Windows with 8 GB RAM)")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny run just to test the pipeline and measure speed")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ("smoke_log.txt" if a.smoke else "train_log.txt"), "w", encoding="utf-8")
    def log(s):
        print(s); logf.write(s + "\n"); logf.flush()

    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "  <-- no GPU, this will be slow"))
    df = load_labels(a.data)
    if a.smoke:
        a.epochs = 1
        parts = []
        for (ds, sp), g in df.groupby(["dataset", "split"]):
            parts.append(g.sample(min(len(g), 400 if (ds, sp) == ("ff", "train") else 60), random_state=0))
        df = pd.concat(parts).reset_index(drop=True)
    tr, va = ff(df, "train"), ff(df, "val")
    log(f"train: {len(tr):,} frames ({int(tr.label.sum()):,} fake)   val: {len(va):,} frames ({int(va.label.sum()):,} fake)")

    model = build_model(pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    tl = make_loader(tr, a.data, a.bs, True, a.workers)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    bce = torch.nn.BCEWithLogitsLoss()

    best, best_ep, bad = -1.0, -1, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); run = 0.0; n = 0
        bar = tqdm(tl, desc=f"epoch {ep + 1}/{a.epochs}")
        for x, y in bar:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                logit = model(x).squeeze(1)
            loss = bce(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item() * len(y); n += len(y)
            bar.set_postfix(loss=f"{run / n:.4f}")
        speed = n / (time.time() - t0)
        vl = predict(model, va, a.data, workers=a.workers, desc="val")
        vauc, _ = auc_eer(va.label, vl)
        log(f"epoch {ep + 1}: train loss {run / n:.4f}  val AUC {vauc:.4f}  ({speed:.0f} img/s train)")
        if vauc > best:
            best, best_ep, bad = vauc, ep + 1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                log("early stop"); break

    log(f"\nbest val AUC {best:.4f} at epoch {best_ep}")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    vl = predict(model, va, a.data, workers=a.workers, desc="val (best)")
    thr = best_threshold(va.label, vl)
    json.dump(dict(threshold=thr, val_auc=best, best_epoch=best_ep, input_size=256, seed=a.seed, arch="legacy_xception",
                   mean=[.5, .5, .5], std=[.5, .5, .5], train_methods=TRAIN_METHODS), open(out / "detector.json", "w"), indent=1)

    df["logit"] = predict(model, df, a.data, workers=a.workers, desc="scoring all crops")
    df.drop(columns=["box"], errors="ignore").to_csv(out / "logits_clean.csv", index=False)
    report(df, thr, log)
    log(f"\nsaved: {out / 'best.pt'}, detector.json, logits_clean.csv, {logf.name}")
    log("From now on the detector is FROZEN: no further training, no re-picking the threshold.")


if __name__ == "__main__":
    main()
