"""Degradation generators A (handcrafted) and B (randomised, Real-ESRGAN-style). Images are BGR uint8, 256x256.
Generator C (learned FastCUT) comes later."""
import cv2
import numpy as np

SIZE = 256
INTERP = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]


def jpeg(im, q):
    ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ A: fixed recipe (no randomness at all)
def recipe_A(im):
    """darken x0.85 -> downscale to 45% -> JPEG q=35 -> upscale back to 256 (bicubic)."""
    x = np.clip(im.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    s = int(round(SIZE * 0.45))
    x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)
    x = jpeg(x, 35)
    return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), {}


# ------------------------------------------------------------------ B: randomised two-stage recipe
def _exposure(x, rng, P):
    gain = float(np.exp(rng.uniform(np.log(0.6), np.log(1.25))))
    gamma = float(rng.uniform(0.8, 1.3))
    P.update(gain=round(gain, 3), gamma=round(gamma, 3))
    y = 255.0 * (x.astype(np.float32) / 255.0) ** gamma * gain
    return np.clip(y, 0, 255).astype(np.uint8)


def _blur(x, rng, p, P, k):
    if rng.random() > p:
        return x
    if rng.random() < 0.25:  # motion blur
        L = int(rng.integers(3, 10)); ang = float(rng.uniform(0, 180))
        ker = np.zeros((L, L), np.float32); ker[L // 2, :] = 1
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), ang, 1.0), (L, L))
        if ker.sum() < 1e-6:
            return x
        P[f"motion{k}"] = L
        return cv2.filter2D(x, -1, ker / ker.sum())
    sigma = float(rng.uniform(0.3, 2.2)); P[f"blur{k}"] = round(sigma, 2)
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _noise(x, rng, p, P, k):
    if rng.random() > p:
        return x
    xf = x.astype(np.float32)
    if rng.random() < 0.5:  # gaussian, grey (same on all channels) or colour
        s = float(rng.uniform(1, 12)); P[f"gauss{k}"] = round(s, 1)
        n = rng.normal(0, s, xf.shape[:2] + (1,)) if rng.random() < 0.4 else rng.normal(0, s, xf.shape)
        y = xf + n
    else:  # poisson (signal-dependent) noise
        lam = float(10 ** rng.uniform(2.3, 3.3)); P[f"poisson{k}"] = int(lam)
        y = rng.poisson(np.clip(xf, 0, 255) / 255.0 * lam) / lam * 255.0
    return np.clip(y, 0, 255).astype(np.uint8)


def recipe_B(im, rng):
    """exposure jitter, then two stages of [blur -> random downscale -> noise -> JPEG], then resize back to 256."""
    P = {}
    x = _exposure(im, rng, P)
    for k, (pb, sc_lo, pn) in enumerate([(0.8, 0.5, 0.9), (0.5, 0.5, 0.6)], start=1):
        x = _blur(x, rng, pb, P, k)
        sc = float(rng.uniform(sc_lo, 1.0)); P[f"scale{k}"] = round(sc, 2)
        s = max(48, int(round(x.shape[0] * sc)))
        x = cv2.resize(x, (s, s), interpolation=INTERP[int(rng.integers(3))])
        x = _noise(x, rng, pn, P, k)
        q = int(rng.integers(35, 96)); P[f"jpeg{k}"] = q
        x = jpeg(x, q)
    x = cv2.resize(x, (SIZE, SIZE), interpolation=INTERP[1 + int(rng.integers(2))])
    return x, P
