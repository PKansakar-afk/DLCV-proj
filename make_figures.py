r"""Report/deck figures from the SAVED results (CPU only, no model, no images needed).

Run from C:\learning-to-degrade (needs matplotlib: pip install matplotlib if missing):
    .\.venv\Scripts\python.exe make_figures.py
Reads : runs\detector\{logits_clean.csv,detector.json}, runs\degraded_eval\{logits_degraded.csv,stats_ci.csv},
        runs\kid\kid_summary.csv
Writes: runs\figures\fig1_real_logits.png, fig2_roc.png, fig3_kid.png, fig4_main_results.png
(The sweep figure runs\sweep\sweep_dose_response.png comes from sweep_diagnostics.py.)

Colours follow a fixed order: clean = blue, A = orange, B = aqua, C = yellow with dashed / hatched / hollow marks
because C failed its go/no-go and is shown only as a negative result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

SEEN = ["real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
COL = {"clean": "#257de0", "A": "#f47230", "B": "#00b894", "C": "#f2a600"}
NAME = {"clean": "clean", "A": "A (fixed recipe)", "B": "B (randomised)", "C": "C (learned, failed)"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bbbbbb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "legend.frameon": False})


def style(ax, grid="y"):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def load(a):
    clean = pd.read_csv(a.clean)
    deg = pd.read_csv(a.deg)
    arms = ["clean"] + sorted(deg.recipe.unique())
    base = deg[deg.recipe == arms[1]].drop_duplicates("clean_path")[["clean_path", "dataset", "label", "method"]]
    cl = clean.drop_duplicates("out_path").set_index("out_path")["logit"]
    tab = base.set_index("clean_path")
    tab["clean"] = cl.reindex(tab.index)
    for R in arms[1:]:
        d = deg[deg.recipe == R].drop_duplicates("clean_path").set_index("clean_path")["logit"]
        tab[R] = d.reindex(tab.index)
    return clean, tab.dropna(subset=arms).reset_index(), arms


def fig1(clean, tab, arms, thr, out):
    real = tab[(tab.dataset == "ff") & (tab.label == 0)]
    msu = clean[(clean.dataset == "msu") & (clean.split == "test")].logit.to_numpy()
    oul = clean[clean.dataset == "oulu"].logit.to_numpy()
    lo = min(real[arms].min().min(), msu.min(), oul.min()) - 1
    hi = max(real[arms].max().max(), msu.max(), oul.max()) + 1
    bins = np.linspace(max(lo, -30), min(hi, 20), 61)
    fig, axes = plt.subplots(1, len(arms), figsize=(3.6 * len(arms), 3.3), sharey=True, sharex=True)
    for ax, arm in zip(np.atleast_1d(axes), arms):
        ax.hist(real[arm], bins=bins, density=True, color=COL[arm], alpha=0.35, lw=0)
        ax.hist(real[arm], bins=bins, density=True, histtype="step", color=COL[arm], lw=2,
                ls="--" if arm == "C" else "-")
        ax.hist(msu, bins=bins, density=True, histtype="step", color=INK, lw=1.5)
        ax.hist(oul, bins=bins, density=True, histtype="step", color=INK, lw=1.5, ls=":")
        ax.axvline(thr, color=MUTED, lw=1, ls="--")
        ax.set_title(NAME[arm] if arm in NAME else arm, color=INK)
        ax.set_xlabel("detector logit (higher = more fake)")
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("density of real faces")
    h = [Patch(facecolor=COL["clean"], alpha=0.35, edgecolor=COL["clean"], label="FF++ real faces (this arm)"),
         Line2D([0], [0], color=INK, lw=1.5, label="MSU android (phone)"),
         Line2D([0], [0], color=INK, lw=1.5, ls=":", label="OULU (phone)"),
         Line2D([0], [0], color=MUTED, lw=1, ls="--", label=f"frozen threshold {thr:.2f}")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Detector scores of real faces: FF++ arms vs real phone frames", y=1.02, fontsize=11)
    fig.tight_layout()
    save(fig, out)


def fig2(tab, arms, out):
    d = tab[(tab.dataset == "ff") & tab.method.isin(SEEN)]
    y = d.label.to_numpy(int)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for arm in arms:
        fpr, tpr, _ = roc_curve(y, d[arm].to_numpy())
        ax.plot(np.clip(fpr, 1e-3, 1), tpr, color=COL[arm], lw=2, ls="--" if arm == "C" else "-", label=NAME[arm])
        i = np.searchsorted(fpr, 0.05, side="right") - 1
        ax.plot([0.05], [tpr[max(i, 0)]], marker="o", ms=7, color=COL[arm], mec="white", mew=1.5, zorder=4)
    ax.axvline(0.05, color=MUTED, lw=1, ls="--")
    ax.annotate("5% false alarms", xy=(0.05, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom", color=MUTED, fontsize=8)
    xx = np.logspace(-3, 0, 100)
    ax.plot(xx, xx, color=AXIS, lw=1, zorder=0, label="chance")
    ax.set_xscale("log"); ax.set_xlim(2e-3, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("false-alarm rate (real faces flagged, log scale)")
    ax.set_ylabel("fakes caught")
    ax.set_title("FF++ test, seen manipulation methods", pad=16)
    ax.legend(loc="lower right", fontsize=8)
    style(ax, grid="both")
    save(fig, out)


def fig3(kid, arms, out):
    k = kid[kid.arm.isin(arms)].copy()
    groups = [(s, r) for s in ["FF++ test reals", "Celeb-DF test reals"] for r in ["MSU android test", "OULU"]]
    groups = [g for g in groups if ((k.real_set == g[0]) & (k.phone_ref == g[1])).any()]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    w = 0.8 / len(arms)
    for j, arm in enumerate(arms):
        v = [k[(k.real_set == s) & (k.phone_ref == r) & (k.arm == arm)].kid_mean.iloc[0] * 1000 for s, r in groups]
        e = [k[(k.real_set == s) & (k.phone_ref == r) & (k.arm == arm)].kid_sd.iloc[0] * 1000 for s, r in groups]
        x = np.arange(len(groups)) + (j - (len(arms) - 1) / 2) * w
        ax.bar(x, v, width=w - 0.04, color=COL[arm], edgecolor="white", linewidth=1.5, label=NAME[arm],
               hatch="//" if arm == "C" else None, yerr=e, error_kw=dict(ecolor=INK, lw=1, capsize=0))
    pp = kid[kid.arm == "phone-vs-phone"]
    ref_handle = None
    if len(pp):
        s = pp.kid_mean.iloc[0] * 1000
        ax.axhline(s, color=MUTED, lw=1.2, ls="--", zorder=5)
        ref_handle = Line2D([0], [0], color=MUTED, lw=1.2, ls="--", label=f"scale: MSU vs OULU = {s:.0f}")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{s.replace(' test reals', '')}\nvs {r.replace(' android test', '')}" for s, r in groups])
    ax.set_ylabel("KID x1000 (lower = closer to phone frames)")
    ax.set_title("Image-feature distance of real faces to real phone frames (error bars: SD over 100 paired subsets)")
    handles, labels = ax.get_legend_handles_labels()
    if ref_handle is not None:
        handles.append(ref_handle); labels.append(ref_handle.get_label())
    ax.legend(handles, labels, loc="upper left", ncol=3, fontsize=8)
    ax.margins(y=0.15)
    style(ax)
    save(fig, out)


def fig4(stats, arms, out):
    panels = [("FF++ (seen methods)", "AUC", "FF++ frame AUC", 0.5),
              ("FF++ (seen methods)", "TPR @ 5% FAR", "FF++ fakes caught at 5% FAR", 0.05),
              ("Celeb-DF", "AUC", "Celeb-DF frame AUC", 0.5),
              ("Celeb-DF", "TPR @ 5% FAR", "Celeb-DF fakes caught at 5% FAR", 0.05)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 2.9), sharey=True)
    ypos = np.arange(len(arms))[::-1]
    for ax, (subset, metric, title, chance) in zip(axes, panels):
        for y, arm in zip(ypos, arms):
            r = stats[(stats.subset == subset) & (stats.metric == metric) & (stats.arm == arm)].iloc[0]
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COL[arm], lw=2.5, solid_capstyle="round")
            ax.plot([r.estimate], [y], marker="o", ms=8, color=("white" if arm == "C" else COL[arm]),
                    mec=COL[arm], mew=2, zorder=3)
            ax.text(r.ci_hi + 0.035, y, f"{r.estimate:.2f}", va="center", fontsize=8, color=INK)
        ax.axvline(chance, color=MUTED, lw=1, ls="--")
        ax.set_xlim(0, 1.16); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_title(title)
        ax.set_yticks(ypos); ax.set_yticklabels([NAME[a] for a in arms])
        ax.set_xlabel("estimate with 95% CI (bootstrap over videos)")
        style(ax, grid="x")
    fig.suptitle("Frozen detector under each degradation (dashed line = chance)", y=1.04, fontsize=11)
    fig.tight_layout()
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="runs/detector/logits_clean.csv")
    ap.add_argument("--deg", default="runs/degraded_eval/logits_degraded.csv")
    ap.add_argument("--stats", default="runs/degraded_eval/stats_ci.csv")
    ap.add_argument("--kid", default="runs/kid/kid_summary.csv")
    ap.add_argument("--detector", default="runs/detector")
    ap.add_argument("--out", default="runs/figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    thr = json.load(open(Path(a.detector) / "detector.json"))["threshold"]
    clean, tab, arms = load(a)
    print(f"paired frames: {len(tab)}; arms {arms}")
    fig1(clean, tab, arms, thr, out / "fig1_real_logits.png")
    fig2(tab, arms, out / "fig2_roc.png")
    if Path(a.kid).exists():
        fig3(pd.read_csv(a.kid), arms, out / "fig3_kid.png")
    else:
        print("kid_summary.csv not found: skipped fig3")
    if Path(a.stats).exists():
        fig4(pd.read_csv(a.stats), arms, out / "fig4_main_results.png")
    else:
        print("stats_ci.csv not found: skipped fig4")


if __name__ == "__main__":
    main()
