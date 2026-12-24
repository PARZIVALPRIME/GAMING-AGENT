"""Stand-in for the handful of OpenCV calls the agent makes, for machines without opencv-python.

Kaggle's image has OpenCV, so the agent's `cv2` code path is the one that plays in the competition.
Without OpenCV the agent falls back to a coarser numpy path (4x4-cell blobs), which is NOT what runs
on Kaggle. Putting this directory on PYTHONPATH makes local evaluation exercise the same code path.
Evaluation-side only: never part of a submission. numpy + scipy.ndimage.

Semantics follow OpenCV for uint8 input: RGB2HSV with H in 0..179, S and V in 0..255 (rounded as
OpenCV's fixed-point tables do), inRange -> 0/255, 8-connected components with stats and centroids.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as _ndi

__version__ = "0.0-kestrel-shim"
COLOR_RGB2HSV = 41
CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CC_STAT_HEIGHT, CC_STAT_AREA = 0, 1, 2, 3, 4
TM_CCOEFF_NORMED = 5
_EIGHT = np.ones((3, 3), bool)
_SHIFT = 12
_SDIV = np.zeros(256, np.int32)
_SDIV[1:] = np.rint((255 << _SHIFT) / np.arange(1, 256)).astype(np.int32)
_HDIV = np.zeros(256, np.int32)
_HDIV[1:] = np.rint((180 << _SHIFT) / (6.0 * np.arange(1, 256))).astype(np.int32)
_HALF = 1 << (_SHIFT - 1)


def cvtColor(src, code):
    if code != COLOR_RGB2HSV:
        raise NotImplementedError(f"cvtColor code {code}")
    a = np.asarray(src)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    v = np.maximum(np.maximum(r, g), b)
    diff = (v - np.minimum(np.minimum(r, g), b)).astype(np.intp)
    ri, gi, bi = r.astype(np.int32), g.astype(np.int32), b.astype(np.int32)
    d32 = diff.astype(np.int32)
    h = (ri - gi) + 4 * d32                                 # v == b
    vg = v == g
    np.copyto(h, (bi - ri) + 2 * d32, where=vg)
    np.copyto(h, gi - bi, where=(v == r))
    h = (h * _HDIV[diff] + _HALF) >> _SHIFT
    h += (h < 0) * 180
    s = (d32 * _SDIV[v] + _HALF) >> _SHIFT
    out = np.empty(a.shape[:2] + (3,), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = h, s, v
    return out


def inRange(src, lowerb, upperb):
    a = np.asarray(src)
    lo, hi = np.asarray(lowerb), np.asarray(upperb)
    ok = (a >= lo) & (a <= hi)
    if ok.ndim == 3:
        ok = ok.all(-1)
    return ok.astype(np.uint8) * 255


def absdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == np.uint8 and b.dtype == np.uint8:
        return np.maximum(a, b) - np.minimum(a, b)
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)


def dilate(src, kernel, iterations=1):
    out = np.asarray(src)
    k = np.asarray(kernel).astype(bool)
    for _ in range(max(1, int(iterations))):
        out = _ndi.maximum_filter(out, footprint=k, mode="constant", cval=0)
    return out


def connectedComponentsWithStats(image, connectivity=8, ltype=None):
    m = np.asarray(image) != 0
    lab, n = _ndi.label(m, structure=_EIGHT if connectivity == 8 else None)
    lab = lab.astype(np.int32, copy=False)
    h, w = m.shape
    stats = np.zeros((n + 1, 5), np.int32)
    cent = np.zeros((n + 1, 2), np.float64)
    flat = lab.ravel()
    area = np.bincount(flat, minlength=n + 1)
    ys, xs = np.divmod(np.arange(h * w), w)
    sx = np.bincount(flat, weights=xs, minlength=n + 1)
    sy = np.bincount(flat, weights=ys, minlength=n + 1)
    safe = np.maximum(area, 1)
    cent[:, 0], cent[:, 1] = sx / safe, sy / safe
    stats[:, 4] = area
    if area[0]:
        bys, bxs = np.nonzero(~m.any(1)), np.nonzero(~m.any(0))
        rows, cols = np.nonzero((~m).any(1))[0], np.nonzero((~m).any(0))[0]
        stats[0, :4] = (cols[0], rows[0], cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1)
    for i, sl in enumerate(_ndi.find_objects(lab), start=1):
        if sl is not None:
            ysl, xsl = sl
            stats[i, :4] = (xsl.start, ysl.start, xsl.stop - xsl.start, ysl.stop - ysl.start)
    return n + 1, lab, stats, cent


def matchTemplate(image, templ, method):
    if method != TM_CCOEFF_NORMED:
        raise NotImplementedError("only TM_CCOEFF_NORMED")
    from scipy.signal import fftconvolve
    img = np.asarray(image, np.float64)
    tpl = np.asarray(templ, np.float64)
    if img.ndim == 3:
        return sum(matchTemplate(img[..., c], tpl[..., c], method) for c in range(img.shape[2])) / img.shape[2]
    th, tw = tpl.shape
    t0 = tpl - tpl.mean()
    num = fftconvolve(img, t0[::-1, ::-1], mode="valid")
    ones = np.ones((th, tw))
    s1 = fftconvolve(img, ones, mode="valid")
    s2 = fftconvolve(img * img, ones, mode="valid")
    var = np.maximum(s2 - s1 * s1 / (th * tw), 0.0)
    den = np.sqrt(var * (t0 * t0).sum())
    out = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def minMaxLoc(src):
    a = np.asarray(src)
    i0, i1 = int(a.argmin()), int(a.argmax())
    y0, x0 = divmod(i0, a.shape[1])
    y1, x1 = divmod(i1, a.shape[1])
    return float(a.flat[i0]), float(a.flat[i1]), (x0, y0), (x1, y1)
