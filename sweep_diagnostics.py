r"""Diagnostic sweep with the FROZEN detector on FF++ test crops (no training, nothing tuned).

Question: WHICH kind of degradation breaks the detector, how fast, and does moving real faces "toward the phone
look" (sharper, brighter, tighter framing) move their logits toward the real phone frames?

The grid below was fixed in advance. EVERY setting is reported; nothing is selected by its result.
All transforms are applied in memory to the clean FF++ test crops (the same 2,520 frames as in eval_degraded.py;
optionally also a fixed Celeb-DF subset) and scored with the frozen detector and the frozen threshold.

Families (one change at a time): JPEG quality, downscale factor, exposure gain, Gaussian blur, Gaussian noise,
unsharp mask, centre zoom. Plus: recipe A and A with each of its three steps removed, and one fixed
"toward-phone" combination (zoom 0.8 -> gain 1.15 -> unsharp 1.0).

Run from C:\learning-to-degrade:
    .\.venv\Scripts\python.exe sweep_diagnostics.py
Writes runs\sweep\{sweep_results.csv, sweep_report.txt, sweep_dose_response.png}
"""
import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wasserstein_distance

from degrade import SIZE, jpeg, recipe_A

SEEN = ["real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
SEED = 1234
FAR_TARGET = 0.05


# ------------------------------------------------------------------ transforms (BGR uint8 256x256 -> same)
def f_gain(g):
    return lambda im, rng: np.clip(im.astype(np.float32) * g, 0, 255).astype(np.uint8)


def f_jpeg(q):
    return lambda im, rng: jpeg(im, q)


def f_down(s):
    def f(im, rng):
        n = int(round(SIZE * s))
        x = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
        return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return f


def f_blur(sig):
    return lambda im, rng: cv2.GaussianBlur(im, (0, 0), sig)


def f_noise(sig):
    return lambda im, rng: np.clip(im.astype(np.float32) + rng.normal(0, 1, im.shape).astype(np.float32) * sig,
                                   0, 255).astype(np.uint8)


def f_unsharp(amount, sigma=1.5):
    def f(im, rng):
        b = cv2.GaussianBlur(im, (0, 0), sigma)
        return np.clip(im.astype(np.float32) + amount * (im.astype(np.float32) - b.astype(np.float32)),
                       0, 255).astype(np.uint8)
    return f


def f_zoom(z):
    def f(im, rng):
        c = int(round(SIZE * z)); o = (SIZE - c) // 2
        return cv2.resize(im[o:o + c, o:o + c], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return f


def chain(*fs):
    def f(im, rng):
        for g in fs:
            im = g(im, rng)
        return im
    return f


# family name, factory, grid, position of "clean" in the plotted order, tick label of the clean anchor
FAMILIES = [
    ("JPEG quality", f_jpeg, [95, 85, 75, 50, 35, 20], 0, "clean"),
    ("Downscale factor", f_down, [0.9, 0.75, 0.6, 0.45, 0.3], 0, "1.0"),
    ("Exposure gain", f_gain, [0.6, 0.7, 0.85, 1.15, 1.3, 1.5], 3, "1.0"),
    ("Blur sigma", f_blur, [0.5, 1.0, 1.5, 2.0, 3.0], 0, "0"),
    ("Noise sigma", f_noise, [2, 5, 10, 20], 0, "0"),
    ("Unsharp amount", f_unsharp, [0.5, 1.0, 2.0], 0, "0"),
    ("Zoom (crop fraction)", f_zoom, [0.9, 0.8, 0.7], 0, "1.0"),
]


def build_variants():
    """-> list of (key, family, label, fn); plus dict family -> ordered [(tick label, key)] for the plot."""
    V = [("clean", "clean", "clean", lambda im, rng: im)]
    plot = {}
    for fam, factory, grid, cpos, clabel in FAMILIES:
        items = []
        for p in grid:
            key = f"{fam} = {p}"
            V.append((key, fam, str(p), factory(p)))
            items.append((str(p), key))
        items.insert(cpos, (clabel, "clean"))
        plot[fam] = items
    # recipe A and leave-one-step-out versions (A = darken 0.85 -> downscale 0.45 (area) -> JPEG q35 at 115 px -> bicubic up)
    def down_jpeg_up(use_jpeg):
        def f(im, rng):
            s = int(round(SIZE * 0.45))
            x = cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA)
            if use_jpeg:
                x = jpeg(x, 35)
            return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
        return f
    V += [("A (full recipe)", "A ablation", "A full", lambda im, rng: recipe_A(im)[0]),
          ("A without darken", "A ablation", "A - darken", down_jpeg_up(True)),
          ("A without downscale", "A ablation", "A - downscale", chain(f_gain(0.85), f_jpeg(35))),
          ("A without JPEG", "A ablation", "A - JPEG", chain(f_gain(0.85), down_jpeg_up(False))),
          ("toward-phone combo", "toward phone", "zoom .8 + gain 1.15 + unsharp 1", chain(f_zoom(0.8), f_gain(1.15), f_unsharp(1.0)))]
    return V, plot


# ------------------------------------------------------------------ metrics
def auc_fast(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_tpr(y, s):
    real, fake = s[y == 0], s[y == 1]
    t = np.quantile(real, 1 - FAR_TARGET)
    return auc_fast(y, s), float(np.mean(fake > t))


def lum_lap(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())


# ------------------------------------------------------------------ run
def run(a, scorer, log):
    data = Path(a.data)
    thr = json.load(open(Path(a.detector) / "detector.json"))["threshold"]
    deg = pd.read_csv(a.deg)
    clean_all = pd.read_csv(a.clean)
    A = deg[deg.recipe == "A"].drop_duplicates("clean_path")
    ff = A[A.dataset == "ff"].sort_values("clean_path")
    parts = [ff]
    if a.celeb_n > 0:
        parts.append(A[A.dataset == "celeb"].sort_values("clean_path").head(a.celeb_n))
    fr = pd.concat(parts).reset_index(drop=True)
    if a.limit:
        fr = fr.sample(min(a.limit, len(fr)), random_state=0).reset_index(drop=True)
    n = len(fr)
    log(f"frames: {n} ({(fr.dataset == 'ff').sum()} FF++ test, {(fr.dataset == 'celeb').sum()} Celeb-DF test); "
        f"frozen threshold {thr:.4f}")
    imgs = [cv2.imread(str(data / p), cv2.IMREAD_COLOR) for p in fr.clean_path]
    bad = [p for p, im in zip(fr.clean_path, imgs) if im is None]
    if bad:
        raise SystemExit(f"could not read {len(bad)} images, e.g. {bad[0]}")

    y = fr.label.to_numpy(int)
    is_ff = (fr.dataset == "ff").to_numpy()
    seen = is_ff & fr.method.isin(SEEN).to_numpy()
    fs = is_ff & fr.method.isin(["real", "FaceShifter"]).to_numpy()
    is_ce = (fr.dataset == "celeb").to_numpy()
    real_ff = np.where(is_ff & (y == 0))[0]

    # bootstrap resamples (videos of the FF++ seen-method subset), shared by all variants
    sidx = np.where(seen)[0]
    key = fr.loc[sidx, ["dataset", "method", "video_id"]].astype(str).agg("|".join, axis=1)
    codes = pd.factorize(key)[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    rng_b = np.random.default_rng(a.seed)
    boots = [np.concatenate([groups[i] for i in rng_b.integers(0, len(groups), len(groups))]) for _ in range(a.boot)]
    ys = y[sidx]

    refs = {"MSU android test": clean_all[(clean_all.dataset == "msu") & (clean_all.split == "test")].logit.to_numpy(),
            "OULU": clean_all[clean_all.dataset == "oulu"].logit.to_numpy()}
    ref_mean = float(np.mean([v.mean() for v in refs.values()]))

    V, plot = build_variants()
    rows, logits = [], {}
    real_set = set(real_ff.tolist())
    for vi, (vkey, fam, label, fn) in enumerate(V):
        out = []
        lum, lap = [], []
        for i, im in enumerate(imgs):
            rng = np.random.default_rng([SEED, zlib.crc32(fr.clean_path[i].encode())])
            z = fn(im, rng)
            out.append(z)
            if i in real_set:
                l, p = lum_lap(z); lum.append(l); lap.append(p)
        s = scorer(out).astype(np.float64)
        del out
        logits[vkey] = s
        ss = s[sidx]
        auc, tpr5 = auc_tpr(ys, ss)
        ba = np.array([auc_tpr(ys[r], ss[r]) for r in boots])
        lo_a, hi_a = np.nanpercentile(ba[:, 0], [2.5, 97.5])
        lo_t, hi_t = np.nanpercentile(ba[:, 1], [2.5, 97.5])
        real_l, fake_l = s[seen & (y == 0)], s[seen & (y == 1)]
        row = {"setting": vkey, "family": fam, "label": label,
               "AUC": auc, "AUC_lo": lo_a, "AUC_hi": hi_a,
               "TPR_at_5pct_FAR": tpr5, "TPR5_lo": lo_t, "TPR5_hi": hi_t,
               "recall_frozen": float(np.mean(fake_l > thr)), "FAR_frozen": float(np.mean(real_l > thr)),
               "real_mean_logit": float(real_l.mean()), "fake_mean_logit": float(fake_l.mean()),
               "FaceShifter_AUC": auc_fast(y[fs], s[fs]),
               "W1_vs_MSU": float(wasserstein_distance(s[real_ff], refs["MSU android test"])),
               "W1_vs_OULU": float(wasserstein_distance(s[real_ff], refs["OULU"])),
               "luminance": float(np.mean(lum)), "laplacian_var_median": float(np.median(lap))}
        if is_ce.any():
            row["Celeb_AUC"], row["Celeb_TPR_at_5pct_FAR"] = auc_tpr(y[is_ce], s[is_ce])
        rows.append(row)
        log(f"  [{vi + 1}/{len(V)}] {vkey}: AUC {auc:.3f}, TPR@5%FAR {tpr5:.3f}, real mean logit {row['real_mean_logit']:.2f}")
    res = pd.DataFrame(rows)

    # parity checks against the saved evaluation
    cl = clean_all.drop_duplicates("out_path").set_index("out_path")["logit"]
    d_clean = np.abs(logits["clean"] - cl.reindex(fr.clean_path).to_numpy())
    d_A = np.abs(logits["A (full recipe)"] - fr.logit.to_numpy())   # fr = recipe-A rows; logit = saved A logit
    log(f"\nparity vs saved logits: clean max|diff| {np.nanmax(d_clean):.4f} (mean {np.nanmean(d_clean):.4f}); "
        f"A max|diff| {np.nanmax(d_A):.4f} (mean {np.nanmean(d_A):.4f}). Small values (< ~0.05) = same pipeline; "
        "fp16 batch composition can cause tiny differences.")

    # reference rows: phone frames
    df = pd.read_csv(data / "labels.csv"); df = df[df.detected == 1]
    S = lambda d, k: d.sample(min(k, len(d)), random_state=2)
    ref_rows = []
    for name, d in [("MSU android test", df[(df.dataset == "msu") & (df.split == "test")]), ("OULU", df[df.dataset == "oulu"])]:
        vals = np.array([lum_lap(cv2.imread(str(data / p))) for p in S(d, 300).out_path])
        ref_rows.append({"setting": f"ref: {name}", "real_mean_logit": float(refs[name].mean()),
                         "luminance": vals[:, 0].mean(), "laplacian_var_median": float(np.median(vals[:, 1]))})
    return res, plot, ref_rows, ref_mean, thr


# ------------------------------------------------------------------ report + figure
COLS = ["label", "AUC", "TPR_at_5pct_FAR", "recall_frozen", "FAR_frozen", "real_mean_logit", "W1_vs_MSU",
        "FaceShifter_AUC", "luminance", "laplacian_var_median"]
HEAD = {"label": "setting", "AUC": "AUC [95% CI]", "TPR_at_5pct_FAR": "recall@5%FAR [95% CI]",
        "recall_frozen": "recall@thr", "FAR_frozen": "FAR@thr", "real_mean_logit": "real logit",
        "W1_vs_MSU": "W1 vs MSU", "FaceShifter_AUC": "FS AUC", "luminance": "lum", "laplacian_var_median": "lap var"}


def table(res, keys, ref_rows=None):
    d = res.set_index("setting").loc[keys].reset_index()
    t = pd.DataFrame({
        "setting": d.label,
        "AUC [95% CI]": [f"{r.AUC:.3f} [{r.AUC_lo:.3f}, {r.AUC_hi:.3f}]" for r in d.itertuples()],
        "recall@5%FAR [95% CI]": [f"{r.TPR_at_5pct_FAR:.3f} [{r.TPR5_lo:.3f}, {r.TPR5_hi:.3f}]" for r in d.itertuples()],
        "recall@thr": d.recall_frozen.round(3), "FAR@thr": d.FAR_frozen.round(3),
        "real logit": d.real_mean_logit.round(2), "W1 vs MSU": d.W1_vs_MSU.round(2),
        "FS AUC": d.FaceShifter_AUC.round(3), "lum": d.luminance.round(0), "lap var": d.laplacian_var_median.round(0)})
    return t.to_string(index=False)


def plot_figure(res, plot, ref_mean, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
    r = res.set_index("setting")
    fams = list(plot.keys())
    fig, axes = plt.subplots(3, len(fams), figsize=(3.0 * len(fams), 8.4), sharey="row")
    rows = [("AUC", "AUC_lo", "AUC_hi", "frame AUC (FF++ seen methods)", (0.4, 1.02), 0.5, "chance"),
            ("TPR_at_5pct_FAR", "TPR5_lo", "TPR5_hi", "fakes caught at 5% FAR", (-0.02, 1.02), FAR_TARGET, "chance"),
            ("real_mean_logit", None, None, "mean logit of real faces", None, None, None)]
    lo_l = min(r.real_mean_logit.min(), ref_mean) - 1.0
    hi_l = r.real_mean_logit.max() + 1.0
    for j, fam in enumerate(fams):
        items = plot[fam]
        xs = np.arange(len(items))
        cx = [i for i, (lab, k) in enumerate(items) if k == "clean"][0]
        for i, (col, lo, hi, ylab, ylim, ref, reflab) in enumerate(rows):
            ax = axes[i, j]
            vals = np.array([r.loc[k, col] for _, k in items])
            ax.axvline(cx, color=GRID, lw=1.2, zorder=0)
            if lo:
                ax.fill_between(xs, [r.loc[k, lo] for _, k in items], [r.loc[k, hi] for _, k in items],
                                color=BLUE, alpha=0.16, lw=0)
            ax.plot(xs, vals, color=BLUE, lw=2, marker="o", ms=6.5, mec="white", mew=1.5, zorder=3)
            if ref is not None:
                ax.axhline(ref, color=MUTED, lw=1, ls="--")
                if j == 0:
                    ax.text(len(items) - 0.6, ref + 0.012 * (1 if i == 0 else 3), reflab, color=MUTED, fontsize=8, ha="right", va="bottom")
            if i == 2:
                ax.axhline(ref_mean, color=MUTED, lw=1, ls="--")
                if j == 0:
                    ax.text(len(items) - 0.6, ref_mean + 0.25, "phone references", color=MUTED, fontsize=8, ha="right", va="bottom")
                ax.set_ylim(lo_l, hi_l)
            else:
                ax.set_ylim(*ylim)
            ax.set_xticks(xs); ax.set_xticklabels([lab for lab, _ in items], fontsize=8, color=INK)
            ax.set_xlim(-0.4, len(items) - 0.6)
            ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
            for sp in ["left", "bottom"]:
                ax.spines[sp].set_color("#bbbbbb")
            ax.tick_params(colors=MUTED, labelsize=8, length=3)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9, color=INK)
            if i == 0:
                ax.set_title(fam, fontsize=10, color=INK, pad=8)
    fig.suptitle("Frozen detector on FF++ test crops, one change at a time (grey vertical line = clean)",
                 fontsize=12, color=INK, y=1.0)
    fig.text(0.5, -0.005, "Blue band = 95% CI (bootstrap over videos). Dashed lines: chance level, and the mean logit of real phone frames "
             "(MSU, OULU). Grid fixed in advance; all settings shown.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--clean", default="runs/detector/logits_clean.csv")
    ap.add_argument("--deg", default="runs/degraded_eval/logits_degraded.csv")
    ap.add_argument("--detector", default="runs/detector")
    ap.add_argument("--out", default="runs/sweep")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--celeb-n", type=int, default=0, help="also score N Celeb-DF test frames (0 = FF++ only)")
    ap.add_argument("--limit", type=int, default=None, help="quick test: only N frames")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from common import build_model, MEAN, STD
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "sweep_report.txt", "w", encoding="utf-8")

    def log(s=""):
        print(s, flush=True); logf.write(s + "\n")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(Path(a.detector) / "best.pt", map_location=dev))
    model.eval()
    mean = torch.tensor(MEAN, device=dev)[None, :, None, None]
    std = torch.tensor(STD, device=dev)[None, :, None, None]

    @torch.no_grad()
    def scorer(images):
        res = []
        for i in range(0, len(images), a.bs):
            x = np.ascontiguousarray(np.stack(images[i:i + a.bs])[..., ::-1])           # BGR -> RGB
            x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                res.append(model(x).float().squeeze(1).cpu())
        return torch.cat(res).numpy()

    log("Sweep with the frozen detector: one change at a time on FF++ test crops. Grid fixed in advance; every setting reported.")
    res, plot, ref_rows, ref_mean, thr = run(a, scorer, log)
    res.to_csv(out / "sweep_results.csv", index=False)
    write_report(res, plot, ref_rows, ref_mean, thr, log)
    try:
        plot_figure(res, plot, ref_mean, out / "sweep_dose_response.png")
        log(f"saved {out / 'sweep_dose_response.png'}")
    except ImportError:
        log("matplotlib not installed: skipped the figure (pip install matplotlib, then re-run with the same command)")
    log(f"saved {out / 'sweep_report.txt'} and sweep_results.csv")


def write_report(res, plot, ref_rows, ref_mean, thr, log):
    log("\n" + "=" * 110)
    log(f"Columns: AUC and recall@5%FAR (threshold from that variant's own reals) with 95% CI (bootstrap over videos, "
        f"FF++ seen methods); recall@thr / FAR@thr at the frozen threshold {thr:.2f}; real logit = mean logit of real FF++ "
        f"faces (phone references: {ref_mean:.1f}); W1 vs MSU = Wasserstein-1 of real logits to MSU test (clean 6.76 in eval_degraded.py); "
        "FS AUC = FaceShifter AUC; lum / lap var = mean luminance / median Laplacian variance of real faces.")
    log("=" * 110)
    log("\n--- clean and the toward-phone combination ---")
    log(table(res, ["clean", "toward-phone combo"]))
    for fam, items in plot.items():
        log(f"\n--- {fam} ---")
        log(table(res, [k for _, k in items]))
    log("\n--- Recipe A and leave-one-step-out (A = darken 0.85 -> downscale 0.45 -> JPEG q35 -> bicubic up) ---")
    log(table(res, ["clean", "A (full recipe)", "A without darken", "A without downscale", "A without JPEG"]))
    log("\n--- Phone reference frames (real) ---")
    for r in ref_rows:
        log(f"{r['setting']:<22} real logit {r['real_mean_logit']:.2f}   lum {r['luminance']:.0f}   lap var {r['laplacian_var_median']:.0f}")
    log("\nCaution: one run, one seed, frame level. Noise uses a fixed per-image seed. JPEG-only is applied at 256 px "
        "(in recipe A the JPEG step is applied at 115 px). The zoom arm crops the centre of the 256 px crop and resizes back "
        "(MSU framing is tighter than FF++). These are diagnostics on the frozen detector, not new generators.")


if __name__ == "__main__":
    main()
