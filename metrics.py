"""Metrics shared by all experiments (numpy / sklearn only)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def auc_eer(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(roc_auc_score(y, s)), float((fpr[i] + fnr[i]) / 2)


def best_threshold(y, s):
    """Threshold maximising balanced accuracy (Youden's J). Chosen ONCE on clean FF++ val, then frozen."""
    fpr, tpr, thr = roc_curve(np.asarray(y), np.asarray(s))
    return float(thr[int(np.argmax(tpr - fpr))])


def accuracy(y, s, thr):
    return float(np.mean((np.asarray(s) > thr).astype(int) == np.asarray(y)))


def false_alarm_rate(s_real, thr):
    """Share of REAL images the detector calls fake at the frozen threshold."""
    s_real = np.asarray(s_real)
    return float(np.mean(s_real > thr)) if len(s_real) else float("nan")


def video_level(df, logit_col="logit"):
    """Mean logit per video. A video is identified by (dataset, method, video_id) because the same FF++ pair id
    appears once per manipulation method."""
    keys = ["dataset", "method", "video_id"]
    return df.groupby(keys, as_index=False).agg(label=("label", "first"), **{logit_col: (logit_col, "mean")},
                                                n=(logit_col, "size"))
