# Learning to Degrade

Do simulated capture degradations resemble real phone frames for deepfake detection?

Course project for *Deep Learning in Computer Vision*, Asian Institute of Technology.
Author: Prasiddha Kansakar (st126233@ait.asia).

An Xception deepfake detector is trained once on clean FaceForensics++ (FF++) and then **frozen**. We apply three degradation generators to FF++ and Celeb-DF test faces and compare them with **genuine faces captured by real phones** (MSU-MFSD Android and OULU-NPU):

| Arm | What it is |
|---|---|
| **A** | Fixed recipe: darken 0.85, downscale to 45 %, JPEG q35, upscale |
| **B** | Randomised Real-ESRGAN-style pipeline: two stages of blur, resize, noise, JPEG (seeded per image) |
| **C** | Learned unpaired image-to-image model (FastCUT) trained on MSU phone crops. **It failed its checks and is reported as a negative result.** |

Three questions:

- **RQ1.** How much does each recipe hurt detection, and is the loss a shifted threshold or lost ranking?
- **RQ2.** Do the recipes move real FF++ faces toward real phone frames, in detector-score space and in image-feature space?
- **RQ3.** Which individual operations does the detector react to?

Decision rule fixed in advance: a recipe is phone-like only if its logit Wasserstein-1 distance (W1) and its KID to the phone frames are **lower** than those of the clean images.

## Main findings (single run, one seed, frame level)

| | clean | A | B |
|---|---|---|---|
| FF++ frame AUC | 0.977 | 0.707 | 0.564 |
| Fakes caught at the frozen threshold | 0.888 | 0.126 | 0.125 |
| Fakes caught at 5 % false alarms (threshold re-set) | 0.893 | 0.204 | 0.095 |
| Mean real-face logit | -5.80 | -4.04 | -4.73 |
| W1 to MSU phone faces (lower = closer) | 6.76 | 8.52 | 7.82 |
| KID x1000 to MSU phone faces (lower = closer) | 99.5 | 142.8 | 135.1 |

1. A and B wreck detection, mostly by **losing ranking**, not by shifting the threshold.
2. **No recipe is phone-like.** Real phone faces are scored *more real* than clean FF++ faces (mean logit about -10.2 against -5.8), and every recipe moves scores the other way. KID agrees.
3. The detector is fragile in **two ways**: smoothing (blur, downscale, JPEG) loses ranking and pushes reals toward "fake"; noise and sharpening push everything toward "real". Sharpening or noise reproduces the phone *scores*; low resolution does not.
4. Generator C produced colour casts and skin-tone changes, not a capture pipeline. It is excluded from the main comparison.

### Limitations (read before citing the numbers)

- No phone-captured **fakes** exist in the data, so "phone capture hurts detection" cannot be tested directly. The sweep applies simulated transforms to FF++ crops.
- MSU crops are tighter than FF++ crops and phone faces are sharper, so these differences are confounded with capture quality.
- KID is dominated by dataset content (clean FF++ to MSU is about as far as MSU to OULU). Logit W1 is a weak one-dimensional match.
- The FF++ test set has only 140 real videos. One architecture, one run, one seed.
- The "toward-phone" combination in the sweep was pre-declared, but its direction was informed by earlier looks at phone statistics.

## Repository layout

```
common.py              dataset class, model builder (timm legacy_xception), prediction
metrics.py             AUC / EER, thresholds, false-alarm rate, video-level aggregation
degrade.py             recipes A and B
build_dataset.py       builds the 29,512 face crops and labels.csv (MTCNN, 1.4x square crop, 256 px)
check_data.py          sanity checks on the crops and splits
train_detector.py      trains and freezes the detector (writes runs/detector)
make_degraded.py       applies A and B to the test crops
prep_cut_data.py       prepares trainA / trainB / test folders for FastCUT
patch_cut.py           patches the CUT repo for newer Python / PyTorch
collect_C.py           collects FastCUT outputs into the degraded set
run_C.ps1              applies C to the test crops (PowerShell)
run_C_epoch.ps1        re-applies C at a chosen epoch (-Epoch N), backs up the previous output
val_epoch_montage.py   epoch comparison on validation images only (used to pick C's checkpoint)
eval_degraded.py       scores clean / A / B / C with the frozen detector; W1 table
stats_degraded.py      bootstrap CIs over videos, McNemar, re-thresholded analysis
kid_fid.py             KID / FID against the phone references
sweep_diagnostics.py   38-setting one-operation-at-a-time sweep
make_figures.py        report figures from the saved CSVs
demo_app.py            local Gradio demo
runs/                  outputs (detector, degraded_eval, kid, sweep, figures)
```

The datasets, the 29,512 crops, model weights and the FastCUT repository are **not** included.

## Setup

Developed and run on Windows 11 with PowerShell, Python 3.12 and an RTX 3050 Laptop GPU (4 GB). The demo also runs on CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch timm opencv-python numpy pandas scipy scikit-learn matplotlib tqdm facenet-pytorch gradio
```

No pinned `requirements.txt` is included yet. Install a CUDA build of PyTorch if you want GPU speed. On the author's laptop the PyTorch `DataLoader` crashed with worker processes ("paging file too small"), so every script uses **0 workers**. Run the scripts as `.\.venv\Scripts\python.exe script.py` from the repository folder (they import `common.py`, `metrics.py` and `degrade.py` from there).

### Data

Download the datasets yourself under their own licences and terms (research use):

- FaceForensics++ (extracted frames, c23) and Celeb-DF.
- MSU-MFSD (Android, genuine) and OULU-NPU (genuine). These need a data-use agreement.
- The FastCUT code: <https://github.com/taesungp/contrastive-unpaired-translation> (only needed to reproduce generator C).

The scripts assume `C:\dlcv_data` for data (pass `--data` to change it) and `C:\cut` for the CUT repository. The FF++ split is pair-aware (72/14/14 %) and built from folder names, because the Kaggle release has no split files.

## Reproduce the experiments

Run from the repository folder, in this order. Scripts whose arguments are not listed accept `--help`.

```powershell
# 1. Crops and detector
.\.venv\Scripts\python.exe build_dataset.py --help
.\.venv\Scripts\python.exe check_data.py --help
.\.venv\Scripts\python.exe train_detector.py --help      # writes runs\detector\{best.pt,detector.json,logits_clean.csv}

# 2. Recipes A and B, then score everything with the frozen detector
.\.venv\Scripts\python.exe make_degraded.py --data C:\dlcv_data
.\.venv\Scripts\python.exe eval_degraded.py --data C:\dlcv_data

# 3. Generator C (optional; reported as a negative result)
#    prep_cut_data.py, patch_cut.py, FastCUT training (see the CUT repo), val_epoch_montage.py,
#    then run_C_epoch.ps1 -Epoch 2 and eval_degraded.py again

# 4. Statistics, feature distances, sweep, figures
.\.venv\Scripts\python.exe stats_degraded.py
.\.venv\Scripts\python.exe kid_fid.py
.\.venv\Scripts\python.exe sweep_diagnostics.py --data C:\dlcv_data
.\.venv\Scripts\python.exe make_figures.py
```

Outputs are written to `runs\degraded_eval`, `runs\kid`, `runs\sweep` and `runs\figures`.

**Protocol discipline.** Generators were not tuned on numbers already seen on the test sets. A and B were specified before test results; C's checkpoint (epoch 2) was chosen on training-side images; the sweep grid and the decision rule were fixed in advance and every setting is reported.

## Demo

A local Gradio app shows what the recipes do to **one** face. It is an illustration, not evidence.

```powershell
.\.venv\Scripts\python.exe demo_app.py --check path\to\face.jpg   # no UI: print logits (smoke test)
.\.venv\Scripts\python.exe demo_app.py                           # open http://127.0.0.1:7860
```

- **Tab 1:** clean, A, B (seeded) and the toward-phone combination, with each logit and the verdict at the frozen threshold, plotted against the real-phone reference means.
- **Tab 2:** one operation at a time (JPEG, downscale, exposure, blur, noise, unsharp, zoom) with a dose-response curve.
- Needs `runs\detector\best.pt` and `detector.json`. The frozen threshold is 2.1172. Options: `--detector`, `--data` (example crops), `--device {auto,cpu,cuda}`, `--port`, `--share`.
- Runs locally and stores nothing. Leave `--share` off for private faces, and only use photos you have the right to use.

## Ethics

Only existing public datasets are used, under their research-use terms. No new human-subject data is collected. The repository reports aggregate trends, not an evasion procedure, and makes no claim about any specific commercial system.

## AI assistance

Claude (Anthropic) helped with planning the analysis, writing and debugging code, and drafting the report and demo; ChatGPT was used earlier for language editing of the related proposal. All experiments were run by the author, who reviewed the results and takes responsibility for them.

## Citation and licence

The report is `DLCV_Proj.pdf` (IEEE format). <!-- TODO: add the repository URL and a BibTeX entry once public. -->

<!-- TODO: add a LICENSE file (e.g. MIT for the code). The datasets keep their own licences. -->
