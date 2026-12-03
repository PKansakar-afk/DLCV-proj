r"""KID (primary) and FID (secondary) between REAL faces of {clean, A, B, C} and the real phone references.

Question answered: do the degraded real faces look closer to real phone frames than the clean ones do?
Pre-stated rule: an arm is "phone-like" only if its KID to the phone references is LOWER than clean's
(in almost all paired subsets). Absolute values are not comparable with published FID/KID numbers (Inception
weights from timm, not the original TF graph); only differences between arms matter.

Sets (same as Level 2 in eval_degraded.py):
  real faces : FF++ test reals (1,120 frames) and Celeb-DF test reals (2,000 frames; the fixed 4,000-frame sample)
  phone refs : MSU android test (1,595) and OULU (343), rows of runs\detector\logits_clean.csv
  scale      : KID between the two phone sets (MSU vs OULU)

Run from C:\learning-to-degrade (GPU is used if available; features are cached, re-runs are fast):
    .\.venv\Scripts\python.exe kid_fid.py
Writes runs\kid\{features.npz, kid_fid_report.txt, kid_summary.csv, kid_subsets.csv, fid.csv}
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ math (numpy only)
def poly_kernel(a, b):
    return (a @ b.T / a.shape[1] + 1.0) ** 3


def mmd2_unbiased(x, y):
    m, n = len(x), len(y)
    kxx, kyy, kxy = poly_kernel(x, x), poly_kernel(y, y), poly_kernel(x, y)
    sxx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    return float(sxx + syy - 2.0 * kxy.mean())


def sqrtm_psd(a):
    w, v = np.linalg.eigh(a)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def fid_from_stats(mu1, s1, r1, mu2, s2):
    """r1 = sqrtm_psd(s1). tr sqrt(s1 s2) = sum sqrt(eig(r1 s2 r1))."""
    ev = np.linalg.eigvalsh(r1 @ s2 @ r1)
    tr = np.sqrt(np.clip(ev, 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr)


# ------------------------------------------------------------------ lists of images
def build_lists(deg, clean_all):
    recipes = sorted(deg.recipe.unique())
    sets = {}
    for name, ds in [("FF++ test reals", "ff"), ("Celeb-DF test reals", "celeb")]:
        d0 = deg[(deg.dataset == ds) & (deg.label == 0)]
        per = {R: d0[d0.recipe == R].drop_duplicates("clean_path").set_index("clean_path")["out_path"]
               for R in recipes}
        common = sorted(set.intersection(*[set(s.index) for s in per.values()]))
        sets[name] = {"clean": list(common), **{R: [per[R][k] for k in common] for R in recipes}}
    refs = {"MSU android test": list(clean_all[(clean_all.dataset == "msu") & (clean_all.split == "test")].out_path),
            "OULU": list(clean_all[clean_all.dataset == "oulu"].out_path)}
    return recipes, sets, refs


# ------------------------------------------------------------------ features (needs torch + timm)
def extract(paths, data, batch, log):
    import torch
    import timm
    from PIL import Image
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = timm.create_model("inception_v3.tf_in1k", pretrained=True, num_classes=0)
        log("Inception weights: inception_v3.tf_in1k")
    except Exception as e:                                   # older timm / no such tag
        log(f"inception_v3.tf_in1k not available ({e}); falling back to inception_v3.tv_in1k")
        model = timm.create_model("inception_v3.tv_in1k", pretrained=True, num_classes=0)
    model = model.eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
    size = cfg["input_size"][1]
    bicubic = getattr(Image, "Resampling", Image).BICUBIC
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = [np.asarray(Image.open(data / p).convert("RGB").resize((size, size), bicubic),
                              dtype=np.float32) / 255.0 for p in paths[i:i + batch]]
            x = (torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2) - mean) / std
            out.append(model(x.to(dev)).float().cpu().numpy())
            if (i // batch) % 20 == 0:
                log(f"  features {min(i + batch, len(paths))}/{len(paths)}")
    return np.concatenate(out)


def get_features(paths, data, cache_file, batch, log):
    paths = list(dict.fromkeys(paths))
    old_paths, old_feats = [], np.zeros((0, 0), dtype=np.float32)
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        old_paths, old_feats = [str(p) for p in z["paths"]], z["feats"]
    have = set(old_paths)
    todo = [p for p in paths if p not in have]
    log(f"images needed: {len(paths)}; cached: {len(paths) - len(todo)}; to compute: {len(todo)}")
    if todo:
        new = extract(todo, data, batch, log).astype(np.float32)
        feats = new if len(old_paths) == 0 else np.concatenate([old_feats, new])
        allp = old_paths + todo
        np.savez(cache_file, paths=np.array(allp), feats=feats)
    else:
        feats, allp = old_feats, old_paths
    return feats, {p: i for i, p in enumerate(allp)}


# ------------------------------------------------------------------ analysis
def kid_subsets(X, Y, ix, iy):
    return np.array([mmd2_unbiased(X[a], Y[b]) for a, b in zip(ix, iy)])


def analyse(recipes, sets, refs, F, idx, K, S, seed, do_fid, log):
    arms = ["clean"] + recipes
    rng = np.random.default_rng(seed)
    sub_rows, sum_rows, fid_rows = [], [], []
    get = lambda ps: F[[idx[p] for p in ps]].astype(np.float64)
    Yd = {r: get(p) for r, p in refs.items()}
    ref_stats = {}
    if do_fid:
        for r, Y in Yd.items():
            ref_stats[r] = (Y.mean(0), np.cov(Y, rowvar=False))

    for sname, per in sets.items():
        Xd = {a: get(per[a]) for a in arms}
        arm_stats = {}
        if do_fid:
            for a in arms:
                s1 = np.cov(Xd[a], rowvar=False)
                arm_stats[a] = (Xd[a].mean(0), s1, sqrtm_psd(s1))
        for rname, Y in Yd.items():
            nx = len(per["clean"])
            s = min(S, nx, len(Y))
            ix = [rng.choice(nx, s, replace=False) for _ in range(K)]      # same subsets for all arms (paired)
            iy = [rng.choice(len(Y), s, replace=False) for _ in range(K)]
            kid = {a: kid_subsets(Xd[a], Y, ix, iy) for a in arms}
            log(f"\n--- {sname}  vs  {rname}  (n_real={nx}, n_phone={len(Y)}, subset size {s}, {K} paired subsets) ---")
            hdr = f"{'arm':8s} {'KID x1000 (mean +- sd over subsets)':40s} {'diff vs clean x1000 (paired)':32s} closer than clean"
            log(hdr)
            for a in arms:
                d = kid[a] - kid["clean"]
                closer = int(np.sum(kid[a] < kid["clean"])) if a != "clean" else None
                row = {"real_set": sname, "phone_ref": rname, "arm": a, "kid_mean": kid[a].mean(),
                       "kid_sd": kid[a].std(ddof=1), "diff_mean": d.mean() if a != "clean" else np.nan,
                       "diff_sd": d.std(ddof=1) if a != "clean" else np.nan,
                       "subsets_closer_than_clean": closer, "subsets": K, "subset_size": s}
                if do_fid:
                    mu1, s1, r1 = arm_stats[a]
                    mu2, s2 = ref_stats[rname]
                    row["fid"] = fid_from_stats(mu1, s1, r1, mu2, s2)
                    fid_rows.append({"real_set": sname, "phone_ref": rname, "arm": a, "fid": row["fid"]})
                sum_rows.append(row)
                dtxt = "-" if a == "clean" else f"{row['diff_mean'] * 1000:+.2f} +- {row['diff_sd'] * 1000:.2f}"
                ctxt = "-" if closer is None else f"{closer}/{K}"
                log(f"{a:8s} {row['kid_mean'] * 1000:8.2f} +- {row['kid_sd'] * 1000:5.2f}{'':25s} {dtxt:32s} {ctxt}"
                    + (f"   FID {row['fid']:.1f}" if do_fid else ""))
                for k, v in enumerate(kid[a]):
                    sub_rows.append({"real_set": sname, "phone_ref": rname, "arm": a, "subset": k, "kid": v})

    # scale: phone vs phone
    (r1n, Y1), (r2n, Y2) = list(Yd.items())[:2]
    s = min(S, len(Y1), len(Y2))
    ix = [rng.choice(len(Y1), s, replace=False) for _ in range(K)]
    iy = [rng.choice(len(Y2), s, replace=False) for _ in range(K)]
    pk = kid_subsets(Y1, Y2, ix, iy)
    log(f"\n--- scale: KID between the two phone sets, {r1n} vs {r2n} (subset size {s}) ---")
    log(f"KID x1000 = {pk.mean() * 1000:.2f} +- {pk.std(ddof=1) * 1000:.2f}")
    if do_fid:
        mu1, s1 = Y1.mean(0), np.cov(Y1, rowvar=False)
        pf = fid_from_stats(mu1, s1, sqrtm_psd(s1), Y2.mean(0), np.cov(Y2, rowvar=False))
        log(f"FID = {pf:.1f}")
        fid_rows.append({"real_set": r1n, "phone_ref": r2n, "arm": "phone-vs-phone", "fid": pf})
    sum_rows.append({"real_set": r1n, "phone_ref": r2n, "arm": "phone-vs-phone", "kid_mean": pk.mean(),
                     "kid_sd": pk.std(ddof=1), "subsets": K, "subset_size": s})
    return pd.DataFrame(sum_rows), pd.DataFrame(sub_rows), pd.DataFrame(fid_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\dlcv_data")
    ap.add_argument("--clean", default="runs/detector/logits_clean.csv")
    ap.add_argument("--deg", default="runs/degraded_eval/logits_degraded.csv")
    ap.add_argument("--out", default="runs/kid")
    ap.add_argument("--subsets", type=int, default=100)
    ap.add_argument("--subset-size", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fid", action="store_true")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "kid_fid_report.txt", "w", encoding="utf-8")

    def log(s=""):
        print(s, flush=True); logf.write(s + "\n")

    deg = pd.read_csv(a.deg)
    clean_all = pd.read_csv(a.clean)
    recipes, sets, refs = build_lists(deg, clean_all)
    log("KID (primary) / FID (secondary): real faces of each arm vs real phone references.")
    log("Rule fixed in advance: an arm is phone-like only if its KID to the phone refs is LOWER than clean's.")
    log("Arm C = FastCUT epoch 2, which failed the visual and Level-2 criteria; shown for completeness.")
    log("FID uses n < 2048 samples (rank-deficient covariance): biased, secondary only. Values are not comparable "
        "with published numbers; only differences between arms matter.")
    log("Framing confound: MSU crops are tighter than FF++ crops, so every FF++ arm is expected to be far from MSU; "
        "read the DIFFERENCES from clean, and compare with the phone-vs-phone scale.")
    log(f"arms: clean + {recipes}; sets: " + ", ".join(f"{k} n={len(v['clean'])}" for k, v in sets.items())
        + "; refs: " + ", ".join(f"{k} n={len(v)}" for k, v in refs.items()))

    paths = [p for per in sets.values() for ps in per.values() for p in ps] + [p for ps in refs.values() for p in ps]
    F, idx = get_features(paths, Path(a.data), out / "features.npz", a.batch, log)
    summ, subs, fids = analyse(recipes, sets, refs, F, idx, a.subsets, a.subset_size, a.seed, not a.no_fid, log)
    summ.to_csv(out / "kid_summary.csv", index=False)
    subs.to_csv(out / "kid_subsets.csv", index=False)
    if len(fids):
        fids.to_csv(out / "fid.csv", index=False)
    log(f"\nsaved {out / 'kid_fid_report.txt'}, kid_summary.csv, kid_subsets.csv, fid.csv")


if __name__ == "__main__":
    main()
