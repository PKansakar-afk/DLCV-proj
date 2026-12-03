r"""Local Gradio demo for "Learning to Degrade" (CPU or GPU, nothing leaves your machine).

   cd C:\learning-to-degrade
   .\.venv\Scripts\python.exe -m pip install gradio matplotlib
   .\.venv\Scripts\python.exe demo_app.py                      # then open http://127.0.0.1:7860
   .\.venv\Scripts\python.exe demo_app.py --check some_face.jpg   # no UI: score one image and print (smoke test)

Put this file next to common.py and degrade.py. It uses the FROZEN detector (runs\detector\best.pt + detector.json) and the
same degradation code as the experiments. Generator C is not included: it failed its checks (negative result).

What it shows (all on ONE image you choose, so it is an illustration, not evidence):
  tab 1  clean / recipe A / recipe B (seeded) / the pre-declared "toward-phone" combination -> logit and verdict
  tab 2  one operation at a time (JPEG, downscale, exposure, blur, noise, unsharp, zoom) with a dose-response curve
  tab 3  the study's headline numbers and caveats
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from degrade import SIZE, jpeg, recipe_A, recipe_B  # noqa: E402

# ------------------------------------------------------------------ constants taken from the results log
FROZEN_THR = 2.1172
REF = {"FF++ real mean (clean)": -5.80, "MSU phone real mean": -12.55, "OULU phone real mean": -7.90,
       "FF++ fake mean (clean)": 6.32}
COLORS = {"clean": "#257de0", "A": "#f47230", "B": "#00b894", "combo": "#f2a600"}   # fixed order, as in the report figures


# ------------------------------------------------------------------ transforms (BGR uint8 256x256 -> same); same as sweep_diagnostics.py
def f_gain(g):
    return lambda im, rng: np.clip(im.astype(np.float32) * g, 0, 255).astype(np.uint8)


def f_jpeg(q):
    return lambda im, rng: jpeg(im, int(q))


def f_down(s):
    def f(im, rng):
        n = max(8, int(round(SIZE * s)))
        x = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
        return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return f


def f_blur(sig):
    return lambda im, rng: im if sig <= 0 else cv2.GaussianBlur(im, (0, 0), sig)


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


# name -> (factory, slider min, max, step, default, grid used in the study's sweep, value meaning "no change")
OPS = {
    "JPEG quality (lower = more compression)": (f_jpeg, 10, 95, 5, 50, [95, 85, 75, 50, 35, 20], None),
    "Downscale factor (smaller = lower resolution)": (f_down, 0.2, 1.0, 0.05, 0.6, [0.9, 0.75, 0.6, 0.45, 0.3], 1.0),
    "Exposure gain (<1 darker, >1 brighter)": (f_gain, 0.5, 1.6, 0.05, 0.85, [0.6, 0.7, 0.85, 1.15, 1.3, 1.5], 1.0),
    "Gaussian blur sigma": (f_blur, 0.0, 3.0, 0.25, 1.0, [0.5, 1.0, 1.5, 2.0, 3.0], 0.0),
    "Gaussian noise sigma (0-255 scale)": (f_noise, 0, 20, 1, 5, [2, 5, 10, 20], 0),
    "Unsharp masking amount": (f_unsharp, 0.0, 2.0, 0.25, 1.0, [0.5, 1.0, 2.0], 0.0),
    "Centre zoom (crop fraction; smaller = tighter)": (f_zoom, 0.6, 1.0, 0.05, 0.8, [0.9, 0.8, 0.7], 1.0),
}
COMBO = chain(f_zoom(0.8), f_gain(1.15), f_unsharp(1.0))   # the pre-declared "toward-phone" combination


# ------------------------------------------------------------------ detector
class Detector:
    def __init__(self, det_dir, device="auto"):
        import torch
        from common import build_model, MEAN, STD
        self.torch = torch
        self.dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu")
        det_dir = Path(det_dir)
        self.model = build_model(pretrained=False).to(self.dev)
        self.model.load_state_dict(torch.load(det_dir / "best.pt", map_location=self.dev))
        self.model.eval()
        self.mean = torch.tensor(MEAN, device=self.dev)[None, :, None, None]
        self.std = torch.tensor(STD, device=self.dev)[None, :, None, None]
        try:
            self.thr = float(json.load(open(det_dir / "detector.json"))["threshold"])
        except Exception:
            self.thr = FROZEN_THR

    def score(self, bgr_list):
        torch = self.torch
        with torch.inference_mode():
            x = np.ascontiguousarray(np.stack(bgr_list)[..., ::-1])            # BGR -> RGB
            x = torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.dev.type == "cuda"):
                y = self.model(x)
            return y.float().squeeze(1).cpu().numpy()


DET = None          # set in main()


# ------------------------------------------------------------------ face cropping (same idea as build_dataset.py: square, 1.4 x box, 256 px, never padded)
_mtcnn = None
_haar = None


def detect_face(rgb):
    """-> (x0, y0, x1, y1) of the largest face or None. Tries MTCNN (facenet-pytorch), then OpenCV Haar."""
    global _mtcnn, _haar
    try:
        if _mtcnn is None:
            from facenet_pytorch import MTCNN
            _mtcnn = MTCNN(keep_all=True, device="cpu")
        from PIL import Image
        boxes, probs = _mtcnn.detect(Image.fromarray(rgb))
        if boxes is not None and len(boxes):
            b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            return [float(v) for v in b], "MTCNN"
    except Exception:
        _mtcnn = False if _mtcnn is None else _mtcnn
    try:
        if _haar is None:
            _haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        f = _haar.detectMultiScale(g, 1.1, 5, minSize=(48, 48))
        if len(f):
            x, y, w, h = max(f, key=lambda r: r[2] * r[3])
            return [float(x), float(y), float(x + w), float(y + h)], "OpenCV Haar"
    except Exception:
        pass
    return None, None


def square_crop(img, box, margin=1.4):
    H, W = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = min(max(box[2] - box[0], box[3] - box[1]) * margin, H, W)
    x = int(round(min(max(cx - side / 2, 0), W - side)))
    y = int(round(min(max(cy - side / 2, 0), H - side)))
    s = int(round(side))
    return img[y:y + s, x:x + s]


def to_crop256(rgb, already_crop):
    """RGB uint8 image -> (BGR 256x256 crop, status text)."""
    if rgb is None:
        return None, "Upload or pick a face image."
    rgb = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
    H, W = rgb.shape[:2]
    if already_crop or (H == SIZE and W == SIZE):
        crop, msg = rgb, "Used as a ready-made face crop (no detection)."
        if H != W:
            s = min(H, W); y, x = (H - s) // 2, (W - s) // 2
            crop, msg = rgb[y:y + s, x:x + s], "Not square: used the centre square (no detection)."
    else:
        box, how = detect_face(rgb)
        if box is None:
            s = min(H, W); y, x = (H - s) // 2, (W - s) // 2
            crop = rgb[y:y + s, x:x + s]
            msg = "WARNING: no face found, using the centre square. Results are less meaningful."
        else:
            crop, msg = square_crop(rgb, box), f"Face found with {how}; square crop of 1.4 x the box."
    interp = cv2.INTER_AREA if crop.shape[0] > SIZE else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (SIZE, SIZE), interpolation=interp)
    return cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), msg


# ------------------------------------------------------------------ analysis
def verdict(logit, thr):
    return "flagged FAKE" if logit > thr else "passes as REAL"


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def arms_for(crop, seed):
    rng = np.random.default_rng(int(seed))
    a, _ = recipe_A(crop)
    b, pb = recipe_B(crop, rng)
    c = COMBO(crop, rng)
    return [("clean", "clean", crop), ("A", "A: fixed recipe", a), ("B", "B: randomised", b),
            ("combo", "toward-phone combo", c)], pb


def make_plot(rows, thr, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    names = [r[1] for r in rows]
    ys = np.arange(len(rows))[::-1]
    for y, (key, name, logit) in zip(ys, rows):
        ax.plot([thr, logit], [y, y], color="#b8b8b8", lw=1.6, zorder=1)
        ax.scatter([logit], [y], s=90, color=COLORS.get(key, "#257de0"), edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{logit:+.2f}", (logit, y), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
    ax.axvline(thr, color="#222222", ls="--", lw=1.2)
    ax.text(thr, len(rows) - 0.35, f" frozen threshold {thr:.2f}\n (right = flagged fake)", fontsize=8, va="bottom")
    ref_sorted = sorted(zip(REF.items(), [":", "-.", "-.", ":"]), key=lambda t: t[0][1])   # alternate label rows by x order
    for i, ((lab, v), ls) in enumerate(ref_sorted):
        ax.axvline(v, color="#8a8a8a", ls=ls, lw=1, zorder=0)
        ax.text(v, -0.8 - 0.75 * (i % 2), lab, rotation=0, fontsize=7, ha="center", va="top", color="#555555",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_ylim(-1.0, len(rows) - 0.1)
    ax.set_clip_on(False)
    lo = min([r[2] for r in rows] + list(REF.values()) + [thr]) - 3
    hi = max([r[2] for r in rows] + list(REF.values()) + [thr]) + 3
    ax.set_xlim(lo, hi)
    ax.set_xlabel("detector logit (higher = more fake)", labelpad=26)
    ax.set_title(title, fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.32, top=0.88)
    return fig


def run_arms(crop, seed):
    import gradio as gr
    if crop is None:
        raise gr.Error("Upload an image first.")
    arms, pb = arms_for(crop, seed)
    logits = DET.score([a[2] for a in arms])
    thr = DET.thr
    gallery = [(rgb(a[2]), f"{a[1]}   {l:+.2f}   {verdict(l, thr)}") for a, l in zip(arms, logits)]
    fig = make_plot([(a[0], a[1], float(l)) for a, l in zip(arms, logits)], thr, "This image under each recipe")
    base = verdict(logits[0], thr)
    flips = [a[1] for a, l in zip(arms[1:], logits[1:]) if verdict(l, thr) != base]
    lines = [f"**Clean image: {logits[0]:+.2f}, {base}.**"]
    if flips:
        lines.append("The verdict changes under: " + ", ".join(flips) + ".")
    else:
        lines.append("The verdict does not change under any recipe for this image.")
    lines.append("")
    lines.append("| arm | logit | verdict |\n|---|---|---|\n" + "\n".join(
        f"| {a[1]} | {l:+.2f} | {verdict(l, thr)} |" for a, l in zip(arms, logits)))
    lines.append("")
    lines.append(f"Recipe B draws (seed {int(seed)}): `{json.dumps(pb)}`")
    lines.append("")
    lines.append("*One image is an illustration, not evidence. On the test set, recipes A and B cut the share of fakes caught at the "
                 "frozen threshold from 0.89 to about 0.13, but a single real face often stays below the threshold. Real phone "
                 "frames score **lower** than clean FF++ faces (mean -12.6 MSU, -7.9 OULU, against -5.8), and no recipe moves "
                 "real faces that way.*")
    return gallery, fig, "\n".join(lines)


def run_op(crop, op_name, value):
    import gradio as gr
    if crop is None:
        raise gr.Error("Upload an image first.")
    factory, lo, hi, step, default, grid, nochange = OPS[op_name]
    rng = np.random.default_rng(0)
    cur = factory(value)(crop, rng)
    pts = [(g, factory(g)(crop, np.random.default_rng(0))) for g in grid]
    imgs = [crop, cur] + [p[1] for p in pts]
    logits = DET.score(imgs)
    thr = DET.thr
    l0, l1, lg = float(logits[0]), float(logits[1]), logits[2:]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    xs = list(grid)
    order = np.argsort(xs)
    xs_s = [xs[i] for i in order]
    ys_s = [float(lg[i]) for i in order]
    if nochange is not None and nochange not in xs_s:
        pos = int(np.searchsorted(xs_s, nochange))
        xs_s.insert(pos, nochange); ys_s.insert(pos, l0)
    ax.plot(xs_s, ys_s, color="#257de0", lw=2, marker="o", ms=6, zorder=2, label="this image, study's sweep grid")
    ax.scatter([value], [l1], s=130, marker="D", color="#f47230", edgecolor="white", linewidth=1.5, zorder=4, label="current slider setting")
    ax.axhline(thr, color="#222222", ls="--", lw=1.2)
    ax.text(ax.get_xlim()[0], thr, " frozen threshold", fontsize=8, va="bottom")
    ax.axhline(REF["MSU phone real mean"], color="#8a8a8a", ls="-.", lw=1)
    ax.text(ax.get_xlim()[1], REF["MSU phone real mean"], "MSU phone real mean ", fontsize=7, ha="right", va="bottom", color="#555555")
    ax.axhline(REF["OULU phone real mean"], color="#8a8a8a", ls="-.", lw=1)
    ax.text(ax.get_xlim()[1], REF["OULU phone real mean"], "OULU phone real mean ", fontsize=7, ha="right", va="bottom", color="#555555")
    ax.set_xlabel(op_name.split(" (")[0])
    ax.set_ylabel("logit (higher = more fake)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#eeeeee", zorder=0)
    fig.tight_layout()

    md = (f"**Clean: {l0:+.2f}, {verdict(l0, thr)}.  With this setting: {l1:+.2f}, {verdict(l1, thr)}.**  "
          f"(change {l1 - l0:+.2f} logits)\n\n"
          "Reading the study's sweep: smoothing (blur, downscale, JPEG) tends to push scores *toward fake* and destroys the ranking of "
          "fakes versus reals; noise and sharpening push scores *toward real* (down to the phone range), so fakes would be missed at the "
          "frozen threshold. Exposure and mild zoom change little.")
    return [(rgb(crop), f"clean  {l0:+.2f}"), (rgb(cur), f"{op_name.split(' (')[0]} = {value}  {l1:+.2f}  {verdict(l1, thr)}")], fig, md


def op_changed(op_name):
    import gradio as gr
    _, lo, hi, step, default, _, _ = OPS[op_name]
    return gr.Slider(minimum=lo, maximum=hi, step=step, value=default, label="Setting")


# ------------------------------------------------------------------ UI
SUMMARY = """
### What the study found (single run, frozen Xception trained on clean FaceForensics++)

| | clean | A (fixed) | B (randomised) |
|---|---|---|---|
| FF++ frame AUC | 0.977 | 0.707 | 0.564 |
| fakes caught at the frozen threshold | 0.888 | 0.126 | 0.125 |
| fakes caught at 5 % false alarms (threshold re-set) | 0.893 | 0.204 | 0.095 |
| mean real-face logit | -5.80 | -4.04 | -4.73 |
| W1 distance to real MSU phone faces (lower = closer) | 6.76 | 8.52 | 7.82 |
| KID x1000 to MSU phone faces (lower = closer) | 99.5 | 142.8 | 135.1 |

1. **A and B wreck detection, mostly by losing ranking**, not by shifting the threshold (recall at 5 % false alarms stays low).
2. **Neither moves real faces toward real phone frames**: the phone frames are scored *more real* (MSU -12.6, OULU -7.9) than clean FF++ faces,
   and no recipe is closer than clean in detector-score space or in Inception-feature space.
3. **The detector is fragile in two ways**: smoothing loses ranking and pushes reals toward "fake"; noise and sharpening push everything
   toward "real". Sharpening or noise reproduces the phone *scores*; low resolution does not.
4. **Generator C (FastCUT) failed** its visual, logit-distance and KID checks and is reported as a negative result.

**Limits:** no phone-captured fakes exist in the data; MSU crops are tighter and phone faces sharper than FF++; only 140 real FF++ test videos;
KID is dominated by content; logit W1 is a weak match; one architecture, one run, one seed. This demo applies simulated transforms to one image.
"""


def build_ui(examples):
    import gradio as gr
    with gr.Blocks(title="Learning to Degrade: demo") as demo:
        gr.Markdown("# Learning to Degrade: do simulated capture degradations resemble real phone frames?\n"
                    "Frozen Xception deepfake detector (trained on clean FaceForensics++). Pick a face, see what the "
                    "degradation recipes do to its score. *Research illustration, not an authenticity check: it runs locally and "
                    "stores nothing.*")
        crop_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(label="Face image", type="numpy", sources=["upload", "webcam", "clipboard"], height=300)
                already = gr.Checkbox(label="Already a tight face crop (skip face detection)", value=False)
                if examples:
                    gr.Examples(examples=[[e[0]] for e in examples], inputs=[inp],
                                label="Examples from the test crops: " + ", ".join(sorted({e[1] for e in examples})))
            with gr.Column(scale=1):
                crop_view = gr.Image(label="256 px crop fed to the detector", interactive=False, height=300)
                status = gr.Markdown("")

        def prepare(img, skip):
            crop, msg = to_crop256(img, skip)
            if crop is None:
                return None, None, msg
            return rgb(crop), crop, msg

        inp.change(prepare, [inp, already], [crop_view, crop_state, status])
        already.change(prepare, [inp, already], [crop_view, crop_state, status])

        with gr.Tabs():
            with gr.Tab("1 · Recipes A, B and the toward-phone combination"):
                seed = gr.Number(label="Seed for recipe B (it is random per image)", value=1234, precision=0)
                go = gr.Button("Score clean / A / B / toward-phone", variant="primary")
                gal = gr.Gallery(label="Same face under each recipe (caption: logit and verdict at the frozen threshold)",
                                 columns=4, height=300, object_fit="contain")
                plot = gr.Plot(label="Logits against the frozen threshold and the real-phone reference means")
                txt = gr.Markdown()
                go.click(run_arms, [crop_state, seed], [gal, plot, txt])
            with gr.Tab("2 · One operation at a time"):
                names = list(OPS)
                op = gr.Dropdown(names, value=names[3], label="Operation")
                _, lo, hi, step, default, _, _ = OPS[names[3]]
                val = gr.Slider(minimum=lo, maximum=hi, step=step, value=default, label="Setting")
                op.change(op_changed, [op], [val])
                go2 = gr.Button("Apply and score", variant="primary")
                gal2 = gr.Gallery(label="Clean versus processed", columns=2, height=300, object_fit="contain")
                plot2 = gr.Plot(label="Dose-response on this image")
                txt2 = gr.Markdown()
                go2.click(run_op, [crop_state, op, val], [gal2, plot2, txt2])
            with gr.Tab("3 · What the study found"):
                gr.Markdown(SUMMARY)
                for rel, cap in [("runs/figures/fig1_real_logits.png", "Real-face logits per arm against real phone frames"),
                                 ("runs/figures/fig4_main_results.png", "AUC and recall at 5 % FAR with 95 % intervals"),
                                 ("runs/sweep/sweep_dose_response.png", "Diagnostic sweep (38 settings)")]:
                    p = HERE / rel
                    if cap and p.exists():
                        gr.Image(value=str(p), label=cap, interactive=False)
    return demo


def pick_examples(data_root, per_group=4):
    """A few test crops from labels.csv: FF++ real, FF++ fake, MSU, OULU. Returns [(path, group)]."""
    import pandas as pd
    root = Path(data_root)
    f = root / "labels.csv"
    if not f.exists():
        return []
    df = pd.read_csv(f)
    df = df[(df.detected == 1) & (df.split == "test")]
    groups = [("FF++ real", df[(df.dataset == "ff") & (df.label == 0)]),
              ("FF++ fake", df[(df.dataset == "ff") & (df.label == 1) & (df.method != "FaceShifter")]),
              ("MSU phone real", df[df.dataset == "msu"]), ("OULU phone real", df[df.dataset == "oulu"])]
    out = []
    for name, d in groups:
        for p in d.sample(min(per_group, len(d)), random_state=3).out_path:
            if (root / p).exists():
                out.append((str(root / p), name))
    return out


def main():
    global DET
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="runs/detector")
    ap.add_argument("--data", default=r"C:\dlcv_data", help="for example images; pass '' to skip")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public link (off by default; keep it off for private faces)")
    ap.add_argument("--check", default=None, help="score one image without the UI and print the result")
    a = ap.parse_args()
    DET = Detector(a.detector, a.device)
    print(f"detector loaded on {DET.dev}; frozen threshold {DET.thr:.4f}")

    if a.check:
        im = cv2.imread(a.check, cv2.IMREAD_COLOR)
        crop, msg = to_crop256(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), False)
        print(msg)
        arms, pb = arms_for(crop, 1234)
        for (k, name, _), l in zip(arms, DET.score([x[2] for x in arms])):
            print(f"  {name:22s} {l:+8.3f}  {verdict(l, DET.thr)}")
        return

    examples = pick_examples(a.data) if a.data else []
    demo = build_ui(examples)
    demo.launch(server_name="127.0.0.1", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
