r"""Statistics from the SAVED logits (CPU only, no model, no GPU):
  (a) 95 % bootstrap CIs, resampling VIDEOS (same unit as metrics.video_level), shared across arms so that
      differences vs clean get their own paired CI;
  (b) McNemar tests clean vs each variant on paired frames at the frozen threshold;
  (c) re-thresholded analysis: how much of the loss is calibration shift (the frozen threshold no longer fits)
      and how much is lost ranking (still bad after re-calibrating on the arm's own real faces).

Run from C:\learning-to-degrade (the folder that holds metrics.py):
    .\.venv\Scripts\python.exe stats_degraded.py
Reads : runs\degraded_eval\logits_degraded.csv, runs\detector\{logits_clean.csv,detector.json}
Writes: runs\degraded_eval\stats_report.txt, stats_ci.csv, stats_diff_vs_clean.csv, stats_mcnemar.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from metrics import auc_eer

SEEN = ["real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
UNIT = ["dataset", "method", "video_id"]          # same definition of a video as metrics.video_level


# ------------------------------------------------------------------ metrics on numpy arrays
def auc_fast(y, s):
    """Rank-based AUC (ties averaged), identical to sklearn's roc_auc_score."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def make_metrics(thr, far):
    tag = f"TPR @ {far:.0%} FAR"
    thr_tag = f"threshold for {far:.0%} FAR"

    def full(y, s):
        real, fake = s[y == 0], s[y == 1]
        t = np.quantile(real, 1 - far) if len(real) else np.nan
        return {
            "AUC": auc_fast(y, s),
            "recall @ frozen thr": float(np.mean(fake > thr)) if len(fake) else np.nan,
            "FAR @ frozen thr": float(np.mean(real > thr)) if len(real) else np.nan,
            "accuracy @ frozen thr": float(np.mean((s > thr).astype(int) == y)),
            tag: float(np.mean(fake > t)) if len(fake) else np.nan,
            thr_tag: float(t),
        }

    def auc_only(y, s):
        return {"AUC": auc_fast(y, s)}

    return full, auc_only


# ------------------------------------------------------------------ data
def load_paired(deg_csv, clean_csv):
    """Wide table: one row per test frame, one logit column per arm (clean, A, B, C ...), paired by clean_path."""
    deg = pd.read_csv(deg_csv)
    clean = pd.read_csv(clean_csv)
    recipes = sorted(deg.recipe.unique())
    cols = {}
    for R in recipes:
        d = deg[deg.recipe == R]
        if d.clean_path.duplicated().any():
            raise SystemExit(f"recipe {R}: duplicate clean_path rows in logits_degraded.csv")
        cols[R] = d.set_index("clean_path")["logit"]
    meta = deg[deg.recipe == recipes[0]].set_index("clean_path")[["dataset", "split", "label", "method", "video_id"]]
    cl = clean.drop_duplicates("out_path").set_index("out_path")["logit"].rename("clean")
    wide = pd.concat([meta, cl] + [cols[R].rename(R) for R in recipes], axis=1, join="inner")
    n_expected = len(meta)
    print(f"paired frames: {len(wide)} (frames of recipe {recipes[0]}: {n_expected}); arms: clean + {recipes}")
    if len(wide) < n_expected:
        print(f"WARNING: {n_expected - len(wide)} frames missing in at least one arm and were dropped.")
    wide["label"] = wide["label"].astype(int)
    return wide.reset_index(), ["clean"] + recipes


def subsets(w):
    ff = w.dataset == "ff"
    return {
        "FF++ (seen methods)": (w[ff & w.method.isin(SEEN)], "full"),
        "FaceShifter (unseen)": (w[ff & w.method.isin(["real", "FaceShifter"])], "auc"),
        "Celeb-DF": (w[w.dataset == "celeb"], "full"),
    }


def prepare(sub, arms):
    y = sub["label"].to_numpy(int)
    L = sub[arms].to_numpy(float)
    key = sub[UNIT].astype(str).agg("|".join, axis=1)
    codes = pd.factorize(key)[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    return y, L, groups


def bootstrap(y, L, groups, fn, B, rng):
    names = list(fn(y, L[:, 0]).keys())
    out = np.full((len(names), B, L.shape[1]), np.nan)
    ng = len(groups)
    for b in range(B):
        rows = np.concatenate([groups[i] for i in rng.integers(0, ng, ng)])
        yy = y[rows]
        for k in range(L.shape[1]):
            m = fn(yy, L[rows, k])
            for j, n in enumerate(names):
                out[j, b, k] = m[n]
    return names, out


def fmt(v, lo=None, hi=None, signed=False, nd=3):
    f = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
    s = f.format(v)
    return s if lo is None else f"{s} [{f.format(lo)}, {f.format(hi)}]"


# ------------------------------------------------------------------ McNemar
def mcnemar_rows(w, arms, thr):
    ff = w.dataset == "ff"
    sets = {
        "FF++ fakes (recall)": w[ff & w.method.isin(SEEN[1:])],
        "FF++ reals (not flagged)": w[ff & (w.method == "real")],
        "FF++ all (accuracy)": w[ff & w.method.isin(SEEN)],
        "Celeb-DF fakes (recall)": w[(w.dataset == "celeb") & (w.label == 1)],
        "Celeb-DF reals (not flagged)": w[(w.dataset == "celeb") & (w.label == 0)],
        "Celeb-DF all (accuracy)": w[w.dataset == "celeb"],
    }
    rows = []
    for sname, d in sets.items():
        y = d["label"].to_numpy(int)
        ok_clean = ((d["clean"].to_numpy() > thr).astype(int) == y)
        for a in arms[1:]:
            ok_var = ((d[a].to_numpy() > thr).astype(int) == y)
            b = int(np.sum(ok_clean & ~ok_var))     # right on clean, wrong on variant
            c = int(np.sum(~ok_clean & ok_var))     # wrong on clean, right on variant
            p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
            rows.append({"set": sname, "arm": a, "n": len(d), "clean_right_variant_wrong": b,
                         "clean_wrong_variant_right": c, "p_value": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deg", default=r"runs/degraded_eval/logits_degraded.csv")
    ap.add_argument("--clean", default=r"runs/detector/logits_clean.csv")
    ap.add_argument("--detector", default="runs/detector")
    ap.add_argument("--out", default="runs/degraded_eval")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--far", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "stats_report.txt", "w", encoding="utf-8")

    def log(s=""):
        print(s); logf.write(s + "\n")

    thr = json.load(open(Path(a.detector) / "detector.json"))["threshold"]
    w, arms = load_paired(a.deg, a.clean)
    full, auc_only = make_metrics(thr, a.far)
    rng = np.random.default_rng(a.seed)
    log(f"frozen threshold = {thr:.4f}; bootstrap = {a.boot} replicates resampling videos "
        f"({'/'.join(UNIT)}), seed {a.seed}; resamples shared across arms\n")

    ci_rows, diff_rows, printed = [], [], {}
    for sname, (sub, kind) in subsets(w).items():
        fn = full if kind == "full" else auc_only
        y, L, groups = prepare(sub, arms)
        est = {n: [] for n in fn(y, L[:, 0])}
        for k in range(len(arms)):
            for n, v in fn(y, L[:, k]).items():
                est[n].append(v)
        # parity check with metrics.py / eval_degraded.py
        for k, arm in enumerate(arms):
            ref = auc_eer(y, L[:, k])[0]
            if abs(ref - est["AUC"][k]) > 1e-9:
                log(f"WARNING: AUC mismatch {sname} {arm}: {ref} vs {est['AUC'][k]}")
        names, bs = bootstrap(y, L, groups, fn, a.boot, rng)
        tbl = pd.DataFrame(index=names, columns=arms, dtype=object)
        dtb = pd.DataFrame(index=names, columns=arms[1:], dtype=object)
        for j, n in enumerate(names):
            for k, arm in enumerate(arms):
                lo, hi = np.nanpercentile(bs[j, :, k], [2.5, 97.5])
                tbl.loc[n, arm] = fmt(est[n][k], lo, hi, nd=2 if "threshold" in n else 3)
                ci_rows.append({"subset": sname, "metric": n, "arm": arm, "estimate": est[n][k],
                                "ci_lo": lo, "ci_hi": hi, "n_frames": len(y), "n_videos": len(groups)})
                if k > 0:
                    dd = bs[j, :, k] - bs[j, :, 0]
                    dlo, dhi = np.nanpercentile(dd, [2.5, 97.5])
                    d0 = est[n][k] - est[n][0]
                    star = "" if dlo <= 0 <= dhi else " *"
                    dtb.loc[n, arm] = fmt(d0, dlo, dhi, signed=True, nd=2 if "threshold" in n else 3) + star
                    diff_rows.append({"subset": sname, "metric": n, "arm": arm, "diff_vs_clean": d0,
                                      "ci_lo": dlo, "ci_hi": dhi, "ci_excludes_0": star != ""})
        printed[sname] = (tbl, dtb, len(y), len(groups))

    # ---- (a) CIs
    log("=" * 100)
    log("(a) Estimates with 95% bootstrap CI (resampling videos)")
    log("=" * 100)
    for sname, (tbl, dtb, n, nv) in printed.items():
        log(f"\n--- {sname}: {n} frames, {nv} videos ---")
        log(tbl.to_string())
    log("\n" + "=" * 100)
    log("Difference vs clean, same resamples. '*' = 95% CI excludes 0")
    log("=" * 100)
    for sname, (tbl, dtb, n, nv) in printed.items():
        log(f"\n--- {sname} ---")
        log(dtb.to_string())

    # ---- (c) re-thresholded / calibration vs ranking summary (FF++ and Celeb-DF)
    log("\n" + "=" * 100)
    log(f"(c) Calibration vs ranking: recall at the FROZEN threshold vs recall after re-calibrating the threshold "
        f"to {a.far:.0%} FAR on the arm's own real faces")
    log("=" * 100)
    cidf = pd.DataFrame(ci_rows)
    tag = f"TPR @ {a.far:.0%} FAR"
    thr_tag = f"threshold for {a.far:.0%} FAR"
    for sname in ["FF++ (seen methods)", "Celeb-DF"]:
        d = cidf[cidf.subset == sname]
        piv = lambda m: d[d.metric == m].set_index("arm")["estimate"].reindex(arms)
        summ = pd.DataFrame({
            "AUC (ranking only)": piv("AUC"),
            "FAR @ frozen thr": piv("FAR @ frozen thr"),
            "recall @ frozen thr": piv("recall @ frozen thr"),
            f"threshold for {a.far:.0%} FAR": piv(thr_tag),
            f"recall @ {a.far:.0%} FAR (re-calibrated)": piv(tag),
        })
        summ["recall regained by re-calibrating"] = summ.iloc[:, 4] - summ["recall @ frozen thr"]
        log(f"\n--- {sname} (frozen threshold {thr:.2f}) ---")
        log(summ.round(3).T.to_string())
    log("\nReading guide: if 'recall @ frozen thr' is low but 'recall @ 5% FAR (re-calibrated)' is high, the loss is mostly "
        "calibration (the frozen threshold no longer fits). If both are low, the ranking itself is damaged. "
        "'recall @ frozen thr' is only comparable across arms when 'FAR @ frozen thr' is similar (an arm whose reals are "
        "pushed up can keep its recall only by flagging many reals; compare at equal FAR instead). "
        "The re-calibrated threshold uses only each arm's own real faces (no fakes), but it is computed on the test "
        "reals, so treat it as a descriptive diagnostic, not as a deployable result.")

    # ---- (b) McNemar
    mc = mcnemar_rows(w, arms, thr)
    log("\n" + "=" * 100)
    log("(b) McNemar exact test, clean vs variant, paired frames at the frozen threshold")
    log("    'clean right -> variant wrong' = b, 'clean wrong -> variant right' = c; p from a two-sided exact binomial on b vs c")
    log("=" * 100)
    show = mc.copy()
    show["p_value"] = show["p_value"].map(lambda p: "<1e-4" if p < 1e-4 else f"{p:.4f}")
    log(show.to_string(index=False))
    log("\nCaution: frames of one video are correlated, so these p-values are too optimistic. Rely on the video-level "
        "bootstrap CIs in (a) for inference; McNemar is reported because it was in the plan.")

    log("\nNotes: single run, single seed. Arm C = FastCUT epoch 2, which failed the visual and Level-2 go/no-go "
        "(skin-tone drift); report it as a negative result, not as a phone-capture model. Bootstrap resamples videos "
        "within each subset (a real FF++ video and the fakes made from it are not resampled together); the Celeb-DF "
        "subset is the fixed 4,000-frame sample.")
    pd.DataFrame(ci_rows).to_csv(out / "stats_ci.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(out / "stats_diff_vs_clean.csv", index=False)
    mc.to_csv(out / "stats_mcnemar.csv", index=False)
    log(f"\nsaved {out / 'stats_report.txt'}, stats_ci.csv, stats_diff_vs_clean.csv, stats_mcnemar.csv")


if __name__ == "__main__":
    main()
