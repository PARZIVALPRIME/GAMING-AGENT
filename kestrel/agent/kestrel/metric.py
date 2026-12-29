"""metric.py - the metric lock: find THE number a game is scored on, learn its font, read it on the CPU.

cfg switch: use_metric_lock (default False). Nothing in core.py calls this module unless the switch is on.

Why: everything that learns inside a game (attempt tournament, robot tuning, best-of-run, the patient
lane's "did that move help") is only as good as the score it sees. Today the score is a model guess per
coach reply (SCORE=? in most real-time replies, mph read as score, high score read as score), or a
0.15 s model read of a box the coach marked. This module turns the score into a CPU signal:

  1. find   (CPU, every discover_s): text-like regions of the frame that stay in place (HUD), and which
            of them change. No OCR: edges, a horizontal smear, connected components, persistence.
  2. pick   (model, ONE thinking call, again only on a veto): a Set-of-Mark picture - the frame with
            numbered boxes plus a zoomed strip of every box - and the brief's scoring sentence. The model
            copies the text of every mark and names the mark, the token, the kind and the direction.
  3. teach  (no model call): the model's copy of each mark labels that mark's glyphs, one by one.
            Later unknown glyphs trigger a no-think "copy this text" read of one small crop (0.15 s).
  4. read   (CPU, every read_s, ~1 ms per region): segment glyphs, nearest template, parse the token.
  5. judge  (CPU): every read region gets a behaviour class from its own time series - rising with
            resets (a current score), never down while another resets (a best / high score), up and
            down (speed, health, position), ~1 unit per second down (a timer), steady 1/s up (a clock),
            down in chunks after our clicks (cash). A pick that behaves like speed, a timer or a high
            score is vetoed and the best other region takes the lock.

Contract (all CPU, no model calls inside; the caller owns the server):
    m = MetricLock(brief_text, cfg)
    m.observe(rgb_full, t, playing=True, acted=False)    # every step or every few steps
    if m.need_pick():  img, prompt = m.pick_request();  ... m.on_pick_reply(text, t)
    req = m.need_teach(t)                                 # None or (rid, PIL crop, prompt)
    if req: ... m.on_teach_reply(rid, text)
    m.value() / m.signal() / m.attempts() / m.status()

Numbers in this file are tuned only on the synthetic HUDs of runs/check_metric.py; see that file.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:                                   # fast labelling when available (Kaggle images ship scipy)
    from scipy import ndimage as _ndi
except Exception:                      # noqa: BLE001
    _ndi = None

GW, GH = 10, 14                        # glyph template size
MAX_MARKS = 12
DEFAULTS = {
    "metric_discover_s": 2.0,          # how often the HUD search runs
    "metric_read_s": 2.0,              # how often the other taught regions are read (the locked one: every step)
    "metric_locked_every": 2,          # read the locked metric every Nth step (a pending change: the next step)
    "metric_sure_d": 0.06,             # a reading whose every glyph is this close is taken at once (else read twice)
    "metric_teach_other_s": 6.0,       # teach requests for regions other than the locked one (behaviour needs them)
    "metric_glyph_max_d": 0.11,         # above: unsure glyph -> no reading; repeated -> one teach (0.15 s no-think)
    "metric_glyph_margin": 0.015,      # best vs best other character
    "metric_teach_gap_s": 2.0,         # at most one teach request per region per gap
    "metric_discover_locked_s": 10.0,  # HUD search interval once the lock reads cleanly
    "metric_series_n": 240,            # readings kept per region
}

# ----------------------------------------------------------------------------------------- numbers

_NUM = re.compile(r"(?<![\d.,])([-+]?)\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s?([kKmMbB](?![a-zA-Z]))?")
_TIME = re.compile(r"(?<!\d)(\d{1,3}):(\d{2})(?:[:.](\d{1,3}))?(?!\d)")


def tokens(text: str, money: bool = False) -> list[float]:
    """Every number in a HUD text, left to right. 1,250 -> 1250; $5,760 -> 5760; 12m -> 12 (metres);
    1.5k -> 1500; 2M -> 2e6 only in a money game; 1:23 -> 83 s; 1250/2000 -> 1250, 2000; **1250** -> 1250."""
    s = (text or "").replace("*", " ").replace("~", " ").replace("\u2009", "").replace("\u00a0", " ")
    out: list[tuple[int, float]] = []
    taken = []
    for m in _TIME.finditer(s):
        a, b, c = m.group(1), m.group(2), m.group(3)
        v = int(a) * 60 + int(b) + (float("0." + c) if c else 0.0)
        out.append((m.start(), v))
        taken.append((m.start(), m.end()))
    for m in _NUM.finditer(s):
        if any(a <= m.start() < b for a, b in taken):
            continue
        sign, whole, frac, suf = m.groups()
        v = float(whole.replace(",", "")) + (float("0." + frac) if frac else 0.0)
        if suf in ("k", "K"):
            v *= 1e3
        elif suf in ("M", "B", "b") and money:
            v *= 1e6 if suf == "M" else 1e9
        if sign == "-":
            v = -v
        out.append((m.start(), v))
    return [v for _, v in sorted(out)]


# ------------------------------------------------------------------------------------ regions

@dataclass
class Region:
    rid: int
    box: tuple[int, int, int, int]       # x0, y0, x1, y1 in full-frame pixels
    seen: int = 1                        # discoveries it was found in
    changed: int = 0                     # discoveries in which its picture changed
    sig: np.ndarray | None = None
    text: str = ""                       # the model's last copy
    numeric: bool = False
    tok: int | None = None               # which number of the text is the metric (picked region)
    series: list = field(default_factory=list)   # (t, value) CPU readings
    fails: int = 0
    reads: int = 0
    last_teach: float = -1e9
    kind: str = "unknown"
    lh: int = 0                          # text height when taught (an occluded crop reads another height)
    pending: float | None = None         # a changed value waits for a second identical read
    first: float | None = None           # first reading, and the sum of every rise since (money earned)
    rises: float = 0.0
    accepted: int = 0                    # readings taken (the series keeps only the last metric_series_n)


def _gray(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _label(mask: np.ndarray):
    """Connected components (8-connected) -> list of (x0, y0, x1, y1, area)."""
    if _ndi is not None:
        lab, n = _ndi.label(mask, structure=np.ones((3, 3), bool))
        if n == 0:
            return []
        objs = _ndi.find_objects(lab)
        areas = np.bincount(lab.ravel(), minlength=n + 1)
        return [(s[1].start, s[0].start, s[1].stop, s[0].stop, int(areas[i + 1])) for i, s in enumerate(objs) if s]
    # numpy/python fallback: run-length union-find (fine for HUD-sized masks a few times a second)
    h, w = mask.shape
    parent: list[int] = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev: list[tuple[int, int, int]] = []
    runs_all = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        cur = []
        j = 0
        for s, e in zip(starts.tolist(), ends.tolist()):
            lid = len(parent)
            parent.append(lid)
            while j < len(prev) and prev[j][1] < s - 1:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= e:
                a, b = find(prev[k][2]), find(lid)
                if a != b:
                    parent[b] = a
                k += 1
            cur.append((s, e, lid))
            runs_all.append((y, s, e, lid))
        prev = cur
    boxes: dict[int, list[int]] = {}
    for y, s, e, lid in runs_all:
        r = find(lid)
        b = boxes.get(r)
        if b is None:
            boxes[r] = [s, y, e, y + 1, e - s]
        else:
            b[0], b[1], b[2], b[3], b[4] = min(b[0], s), min(b[1], y), max(b[2], e), max(b[3], y + 1), b[4] + e - s
    return [tuple(b) for b in boxes.values()]


def find_text_regions(rgb: np.ndarray, max_regions: int = 40) -> list[tuple[int, int, int, int]]:
    """Text-line-like boxes: strong edges smeared along x, then components of text-line shape.
    Frames wider than 1000 px are searched at half size (4x cheaper); boxes come back in full-frame pixels."""
    f = 2 if max(rgb.shape[:2]) > 1000 else 1
    if f == 2:
        h2, w2 = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
        g = rgb[:h2, :w2, 1].astype(np.uint16)              # green ~ luminance; 2x2 mean
        g = ((g[0::2, 0::2] + g[1::2, 0::2] + g[0::2, 1::2] + g[1::2, 1::2]) >> 2).astype(np.float32)
        boxes = _find_boxes(g, max_regions, min_h=5)
        return [(x0 * 2, y0 * 2, x1 * 2, y1 * 2) for x0, y0, x1, y1 in boxes]
    return _find_boxes(rgb, max_regions, min_h=7)


def _find_boxes(rgb: np.ndarray, max_regions: int, min_h: int) -> list[tuple[int, int, int, int]]:
    g = rgb if rgb.ndim == 2 else _gray(rgb)
    h, w = g.shape
    dx = np.zeros_like(g)
    dy = np.zeros_like(g)
    dx[:, 1:] = np.abs(np.diff(g, axis=1))
    dy[1:, :] = np.abs(np.diff(g, axis=0))
    e = (dx > 48) | (dy > 48)
    k = 5 if min_h >= 7 else 3                               # horizontal smear (closing of glyph gaps)
    c = np.cumsum(np.pad(e.astype(np.int32), ((0, 0), (k, k))), axis=1)
    sm = (c[:, 2 * k:] - c[:, :-2 * k]) > 0
    sm = sm[:, :w] if sm.shape[1] >= w else np.pad(sm, ((0, 0), (0, w - sm.shape[1])))
    out = []
    for x0, y0, x1, y1, area in _label(sm):
        bh, bw = y1 - y0, x1 - x0
        if not (min_h <= bh <= 90) or bw < 0.35 * bh or bw > 0.5 * w or bh > 0.25 * h:
            continue
        dens = e[y0:y1, x0:x1].mean()
        if not (0.06 <= dens <= 0.65):
            continue
        out.append([x0, y0, x1, y1])
    # join boxes on one line separated by a word gap ("SCORE" + "1250")
    out.sort(key=lambda b: (b[1], b[0]))
    merged: list[list[int]] = []
    for b in sorted(out, key=lambda b: b[0]):
        for m in merged:
            hh = min(m[3] - m[1], b[3] - b[1])
            ov = min(m[3], b[3]) - max(m[1], b[1])
            if ov > 0.6 * hh and abs((m[3] - m[1]) - (b[3] - b[1])) < 0.5 * hh and 0 <= b[0] - m[2] < 1.2 * hh:
                m[0], m[1], m[2], m[3] = min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])
                break
        else:
            merged.append(list(b))
    merged.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return [tuple(b) for b in merged[:max_regions]]


def _sig(rgb: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    im = Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1])).convert("L").resize((32, 8), Image.BILINEAR)
    return np.asarray(im, np.float32)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _same_slot(a, b) -> bool:
    """Same HUD slot: the boxes overlap a lot, or share the text row and touch (a number grew a digit)."""
    if _iou(a, b) > 0.45:
        return True
    hh = min(a[3] - a[1], b[3] - b[1])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    ox = min(a[2], b[2]) - max(a[0], b[0])
    return oy > 0.7 * hh and ox > 0.5 * min(a[2] - a[0], b[2] - b[0])


# -------------------------------------------------------------------------------------- glyphs

def _ink(crop: np.ndarray) -> np.ndarray:
    """Text pixels of a HUD crop: far from the crop's border colour (text may be light or dark)."""
    a = crop.astype(np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    d = np.abs(a - bg).max(axis=2)
    hi = np.percentile(d, 99) if d.size else 0
    return d > max(36.0, 0.45 * hi)


def segment(crop: np.ndarray):
    """Glyphs of a one-line crop, left to right: list of (feature, aspect, top, bottom, x0, x1), with
    ' ' entries (None) for word gaps. Returns ([], 0) when there is no ink."""
    ink = _ink(crop)
    rows = np.nonzero(ink.sum(1) > 0)[0]
    if len(rows) == 0:
        return [], 0
    # the main text band: longest run of inked rows (drops stray pixels from neighbours)
    runs, s = [], rows[0]
    for a, b in zip(rows[:-1], rows[1:]):
        if b != a + 1:
            runs.append((s, a + 1))
            s = b
    runs.append((s, rows[-1] + 1))
    t0, t1 = max(runs, key=lambda r: r[1] - r[0])
    lh = t1 - t0
    if lh < 5:
        return [], 0
    band = ink[t0:t1]
    cols = band.sum(0) > 0
    if cols[0] or cols[-1]:                       # text runs past the crop: a reading would miss a digit
        return [], -lh
    d = np.diff(np.concatenate(([0], cols.astype(np.int8), [0])))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    pieces = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        wdt = e - s
        n = 1
        if wdt > 1.15 * lh:                       # touching glyphs: split evenly
            n = max(2, int(round(wdt / (0.62 * lh))))
        for i in range(n):
            pieces.append((s + (wdt * i) // n, s + (wdt * (i + 1)) // n))
    out = []
    prev_end = None
    for s, e in pieces:
        if prev_end is not None and s - prev_end > 0.42 * lh:
            out.append(None)
        prev_end = e
        g = band[:, s:e]
        r = np.nonzero(g.sum(1) > 0)[0]
        if len(r) == 0:
            continue
        y0, y1 = r[0], r[-1] + 1
        m = Image.fromarray((g[y0:y1] * 255).astype(np.uint8)).resize((GW, GH), Image.BILINEAR)
        out.append((np.asarray(m, np.float32).ravel() / 255.0, (e - s) / lh, y0 / lh, y1 / lh, s, e))
    return out, lh


class Glyphs:
    """A per-game font library learnt from the model's copies of HUD text."""

    def __init__(self, max_d: float = 0.11, margin: float = 0.015, per_char: int = 8):
        self.max_d, self.margin, self.per_char = max_d, margin, per_char
        self.chars: list[str] = []
        self.vecs = np.zeros((0, GW * GH + 3), np.float32)

    @staticmethod
    def _f(g) -> np.ndarray:
        vec, asp, top, bot = g[0], g[1], g[2], g[3]
        return np.concatenate([vec, np.float32([asp * 0.7, top * 0.9, bot * 0.9]) * math.sqrt(GW * GH / 3) * 0.25])

    def learn(self, crop: np.ndarray, text: str) -> bool:
        segs, _ = segment(crop)
        glyphs = [g for g in segs if g is not None]
        chars = [c for c in (text or "") if not c.isspace()]
        if not glyphs or len(glyphs) != len(chars):
            return False
        for c, g in zip(chars, glyphs):
            have = sum(1 for x in self.chars if x == c)
            f = self._f(g)
            if have >= self.per_char:
                continue
            if have:                                   # skip near-duplicates of an existing template
                idx = [i for i, x in enumerate(self.chars) if x == c]
                if np.abs(self.vecs[idx] - f).mean(1).min() < 0.02:
                    continue
            self.chars.append(c)
            self.vecs = np.vstack([self.vecs, f[None]])
        return True

    def read(self, crop: np.ndarray, segs=None) -> tuple[str | None, float]:
        """(text, worst glyph distance); text None when a glyph is unknown or ambiguous."""
        if not self.chars:
            return None, 9.9
        if segs is None:
            segs, _ = segment(crop)
        if not segs:
            return None, 9.9
        out, worst = [], 0.0
        chars = np.array(self.chars)
        for g in segs:
            if g is None:
                out.append(" ")
                continue
            d = np.abs(self.vecs - self._f(g)[None]).mean(1)
            i = int(d.argmin())
            best = float(d[i])
            other = d[chars != chars[i]]
            gap = float(other.min() - best) if other.size else 1.0
            worst = max(worst, best)
            if best > self.max_d or gap < max(self.margin, 0.25 * best):
                return None, max(best, worst)
            out.append(self.chars[i])
        return "".join(out).strip(), worst


# ----------------------------------------------------------------------------------- behaviour

def behaviour(series: list, acted_ts: list | None = None) -> str:
    """Class of one region's readings over time (see the module docstring)."""
    if len(series) < 6:
        return "unknown"
    ts = np.array([t for t, _ in series], float)
    vs = np.array([v for _, v in series], float)
    d = np.diff(vs)
    ch = np.nonzero(d != 0)[0]
    if len(ch) < 3:
        return "static"
    up, dn = d[ch] > 0, d[ch] < 0
    prev = vs[ch]
    reset = dn & ((vs[ch + 1] <= 0.25 * np.maximum(prev, 1e-9)) | (vs[ch + 1] <= vs.min() + 1e-9))
    small_dn = dn & ~reset
    span = max(ts[-1] - ts[0], 1e-6)
    if dn.mean() >= 0.7:
        rate = -(vs[-1] - vs[0]) / span
        return "timer" if 0.4 <= rate <= 2.5 else "falling"
    if acted_ts is not None and small_dn.sum() >= 1:
        near = sum(1 for i in np.nonzero(small_dn)[0]
                   if any(0 <= ts[i + 1] - a <= 1.5 for a in acted_ts))
        if near >= 0.7 * small_dn.sum() and up.sum() >= 2 * small_dn.sum():
            return "cash"
    if small_dn.sum() >= max(2, 0.25 * len(ch)):
        return "oscillating"
    if up.mean() >= 0.9 and not reset.any():
        steps = d[ch][up]
        rate = (vs[-1] - vs[0]) / span
        if 0.6 <= rate <= 1.6 and np.allclose(steps, steps[0], atol=0.01):
            return "clock"
        return "never_down"
    return "rising"


def _is_running_max(a: list, b: list) -> bool:
    """a (a high score) equals the running max of b (the current score) at matching times, b resets."""
    if len(a) < 6 or len(b) < 6:
        return False
    bt = np.array([t for t, _ in b])
    bv = np.array([v for _, v in b])
    if not (np.diff(bv) < 0).any():
        return False
    ok = n = 0
    for t, v in a:
        i = np.searchsorted(bt, t, side="right")
        if i == 0:
            continue
        n += 1
        ok += v >= bv[:i].max() - 1e-6
    return n >= 5 and ok >= 0.9 * n and max(v for _, v in a) >= bv.max() - 1e-6


# ------------------------------------------------------------------------------------- the lock

PICK_PROMPT = """You see a game frame with numbered boxes (marks) on text, and below it each mark enlarged.
The game's brief says how it is scored: "{scoring}"

1. Copy the text of EVERY mark exactly as shown, one line each: `<mark>: <text>` (write `<mark>: -` if it is not text).
2. Then answer, one line each:
METRIC: <the mark showing the number the game is scored on NOW, in this attempt; - if none is shown>
VALUE: <that number exactly as shown>
KIND: <current | best | total | cash | distance | time_alive | timer | level | other>
DIRECTION: <max | min>
Rules: a high score / best / record is not the current score. Speed (mph, km/h), health, lives, ammo, fps and
a countdown are not the score unless the brief scores them. Money: if the brief scores money EARNED and the
screen shows cash you can spend, answer KIND: cash."""

TEACH_PROMPT = "Copy the text in this image exactly, character for character, on one line. Nothing else."


def scoring_sentence(brief: str) -> str:
    """The brief's sentence that says what is scored (falls back to the whole brief, shortened)."""
    for s in re.split(r"(?<=[.!?])\s+", brief or ""):
        if re.search(r"\b(score|scored|points?|dollars|money|maximi[sz]e|minimi[sz]e|time|survive|distance|level)\b",
                     s, re.I):
            return s.strip()[:300]
    return (brief or "")[:300]


class MetricLock:
    def __init__(self, brief: str = "", cfg: dict | None = None):
        c = dict(DEFAULTS)
        c.update(cfg or {})
        self.cfg = c
        self.brief = brief or ""
        self.scoring = scoring_sentence(self.brief)
        self.money = bool(re.search(r"\$|dollar|money|cash|gold|coins?", self.brief, re.I))
        self.direction = "min" if re.search(r"minimi[sz]e|fastest|lowest time|least time", self.brief, re.I) else "max"
        self.glyphs = Glyphs(c["metric_glyph_max_d"], c["metric_glyph_margin"])
        self.regions: dict[int, Region] = {}
        self._next = 1
        self.marks: list[int] = []                 # region ids shown in the last pick picture
        self.locked: int | None = None
        self.locked_by = ""                        # "model" | "veto" | ""
        self.kind = "unknown"
        self.picked = False
        self.vetoes: list[tuple[float, int, int, str]] = []
        self.acted_ts: list[float] = []
        self._frame: np.ndarray | None = None
        self._t_disc = -1e9
        self._t_read = -1e9
        self._discoveries = 0
        self.attempt_vals: list[float] = []        # best value of each finished attempt (locked region)
        self._att_best: float | None = None
        self.timing = {"observe_ms": [], "discover_ms": [], "read_ms": []}
        self.not_it: dict[int, str] = {}           # region -> why it is not the metric (vetoes)
        self._fresh: set[int] = set()              # regions first seen at the last search
        self._t_teach_other = -1e9
        self._steps = 0
        self._mark_of: dict[int, int] = {}
        self._want_pick = False

    # ---- per step -------------------------------------------------------------------------
    def observe(self, rgb: np.ndarray, t: float, playing: bool = True, acted: bool = False) -> None:
        t_start = time.perf_counter()
        self._steps += 1
        self._frame = rgb
        if acted:
            self.acted_ts.append(t)
            self.acted_ts = self.acted_ts[-200:]
        lr = self.regions.get(self.locked) if self.locked else None
        steady = lr is not None and len(lr.series) >= 10 and lr.fails <= 0.1 * max(1, lr.reads)
        gap = self.cfg["metric_discover_locked_s"] if steady else self.cfg["metric_discover_s"]
        if playing and t - self._t_disc >= gap:
            self._t_disc = t
            t1 = time.perf_counter()
            self._discover(rgb)
            self.timing["discover_ms"].append((time.perf_counter() - t1) * 1e3)
        if self.glyphs.chars:
            t1 = time.perf_counter()
            if t - self._t_read >= self.cfg["metric_read_s"]:
                self._t_read = t
                self._read_all(rgb, t)
            elif lr is not None and (self._steps % self.cfg["metric_locked_every"] == 0 or lr.pending is not None
                                     or self.kind == "cash" or lr.kind == "cash"):
                self._read_one(lr, rgb, t)             # the locked metric: every 2nd step (cash: every step)
            self.timing["read_ms"].append((time.perf_counter() - t1) * 1e3)
        self.timing["observe_ms"].append((time.perf_counter() - t_start) * 1e3)
        for k in self.timing:
            if len(self.timing[k]) > 4000:
                del self.timing[k][:2000]

    def _discover(self, rgb: np.ndarray) -> None:
        self._discoveries += 1
        boxes = find_text_regions(rgb)
        hit = set()
        for b in boxes:
            # the best-matching region of this slot; the locked one, then taught ones, win ties (duplicates of a slot
            # appear when a sprite touched the text at its first sighting)
            near = [r for r in self.regions.values() if r.rid not in hit and _same_slot(r.box, b)]
            r = max(near, key=lambda r: (r.rid == self.locked, r.numeric, round(_iou(r.box, b), 1), r.seen),
                    default=None)
            if r is None:
                r = Region(self._next, b)
                self._next += 1
                self.regions[r.rid] = r
                r.sig = _sig(rgb, b)
            else:
                rh, bh = r.box[3] - r.box[1], b[3] - b[1]
                if abs(bh - rh) <= 0.25 * rh:          # a clean sighting (a sprite touching it changes the height)
                    u = (min(r.box[0], b[0]), min(r.box[1], b[1]), max(r.box[2], b[2]), max(r.box[3], b[3]))
                    r.box = u if (u[2] - u[0]) <= 1.6 * max(r.box[2] - r.box[0], b[2] - b[0]) else b
                s = _sig(rgb, r.box)
                if r.sig is not None and np.abs(s - r.sig).mean() > 6.0:
                    r.changed += 1
                r.sig = s
                r.seen += 1
            hit.add(r.rid)
        # forget transient regions (sprites, a moving title): seen once and gone at the next search
        for rid in [r.rid for r in self.regions.values()
                    if r.rid not in hit and r.rid != self.locked and not r.numeric and r.seen <= 1
                    and r.rid not in self._fresh]:
            self.regions.pop(rid, None)
        self._fresh = {rid for rid in hit if self.regions[rid].seen == 1}

    def _crop(self, rgb: np.ndarray, box, pad: int = 3) -> np.ndarray:
        """The region plus room for a number to grow by a digit or two to the right."""
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = box
        ph = max(pad, (y1 - y0) // 4)
        return rgb[max(0, y0 - ph):min(h, y1 + ph), max(0, x0 - pad):min(w, x1 + pad + int(1.4 * (y1 - y0)))]

    def _read_one(self, r: Region, rgb: np.ndarray, t: float) -> None:
        crop = self._crop(rgb, r.box)
        r.reads += 1
        segs, segs_lh = segment(crop)
        if segs_lh < 0:                                   # the number outgrew its box: search the HUD again soon
            r.fails += 1
            self._t_disc = min(self._t_disc, t - self.cfg["metric_discover_s"] + 0.5)
            return
        if r.lh and abs(segs_lh - r.lh) > 0.2 * r.lh:   # something covers the text: no reading
            r.fails += 1
            return
        txt, worst = self.glyphs.read(crop, segs)
        toks = tokens(txt, self.money) if txt else []
        if not toks:
            r.fails += 1
            return
        v = toks[r.tok] if (r.tok is not None and r.tok < len(toks)) else toks[-1]
        last = r.series[-1][1] if r.series else None
        if last is not None and v != last and worst > self.cfg["metric_sure_d"]:
            if r.pending != v:                            # an unsure change counts once it is read twice in a row
                r.pending = v
                return
        r.pending = None
        if r.first is None:
            r.first = v
        elif last is not None and v > last:
            r.rises += v - last
        r.series.append((t, v))
        r.accepted += 1
        if len(r.series) > self.cfg["metric_series_n"]:
            del r.series[: len(r.series) - self.cfg["metric_series_n"]]
        if r.rid == self.locked:
            self._attempt(v)

    def _read_all(self, rgb: np.ndarray, t: float) -> None:
        for r in self.regions.values():
            if r.numeric:
                self._read_one(r, rgb, t)
        for r in self.regions.values():
            if r.numeric and len(r.series) >= 6:
                r.kind = behaviour(r.series, self.acted_ts)
        self._veto(t)

    def _attempt(self, v: float) -> None:
        b = self._att_best
        r = self.regions.get(self.locked) if self.locked else None
        kind = r.kind if r else "unknown"
        if b is not None and b > 0 and v < 0.25 * b and kind not in ("cash", "timer", "falling", "oscillating"):
            self.attempt_vals.append(b)              # a reset: the attempt is over
            self._att_best = v
        else:
            self._att_best = v if b is None else max(b, v)

    # ---- model: pick ---------------------------------------------------------------------
    def candidates(self) -> list[Region]:
        h, w = (self._frame.shape[:2] if self._frame is not None else (1000, 1600))
        live = [r for r in self.regions.values() if r.seen >= 2]

        def rank(r):
            x0, y0, x1, y1 = r.box
            edge = min(y0, h - y1, x0, w - x1) / max(h, w)
            return (r.changed > 0, -edge, r.seen)
        return sorted(live, key=rank, reverse=True)[:MAX_MARKS]

    def need_pick(self) -> bool:
        if self._want_pick:
            return True
        return (not self.picked) and self._discoveries >= 3 and len(self.candidates()) > 0

    def pick_request(self):
        """(PIL picture, prompt). The picture: the frame at <=1024 px with numbered boxes, and under it a strip
        of every mark enlarged to 48 px high (the model reads small HUD text far better that way)."""
        rgb = self._frame
        cands = self.candidates()
        self.marks = [r.rid for r in cands]
        self._want_pick = False
        self._mark_of = {rid: i for i, rid in enumerate(self.marks, 1)}
        h, w = rgb.shape[:2]
        s = min(1.0, 1024 / max(h, w))
        top = Image.fromarray(rgb).resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        except Exception:                          # noqa: BLE001
            font = ImageFont.load_default()
        crops = []
        for i, r in enumerate(cands, 1):
            c = Image.fromarray(np.ascontiguousarray(self._crop(rgb, r.box)))
            k = 48 / max(1, c.height)
            crops.append((i, c.resize((max(1, int(c.width * k)), 48), Image.BILINEAR)))
        strip_h = sum(c.height + 8 for _, c in crops) + 8
        W = max(top.width, max([c.width + 60 for _, c in crops] or [0]))
        out = Image.new("RGB", (W, top.height + strip_h), (255, 255, 255))
        out.paste(top, (0, 0))
        d = ImageDraw.Draw(out)
        for i, r in enumerate(cands, 1):
            x0, y0, x1, y1 = [int(v * s) for v in r.box]
            d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(255, 0, 255), width=2)
            d.rectangle([x0 - 2, y0 - 22, x0 + 22, y0 - 2], fill=(255, 0, 255))
            d.text((x0 + 2, y0 - 22), str(i), fill=(255, 255, 255), font=font)
        y = top.height + 8
        for i, c in crops:
            d.text((6, y + 14), f"{i}:", fill=(0, 0, 0), font=font)
            out.paste(c, (50, y))
            y += c.height + 8
        prompt = PICK_PROMPT.format(scoring=self.scoring.replace('"', "'"))
        notes = [f"Mark {self._mark_of[rid]} is NOT the score: its number behaves like a {why}."
                 for rid, why in self.not_it.items() if rid in self._mark_of]
        return out, prompt + ("\n" + "\n".join(notes) if notes else "")

    def on_pick_reply(self, text: str, t: float = 0.0) -> bool:
        """Parse the pick reply; teach every copied mark; lock the metric. True when a metric is locked."""
        self.picked = True
        texts: dict[int, str] = {}
        f: dict[str, str] = {}
        for line in (text or "").splitlines():
            line = line.strip().strip("`")
            m = re.match(r"^(\d{1,2})\s*[:.)]\s*(.*)$", line)
            if m:
                texts[int(m.group(1))] = m.group(2).strip()
                continue
            m = re.match(r"^(METRIC|VALUE|KIND|DIRECTION)\s*:\s*(.*)$", line, re.I)
            if m:
                f[m.group(1).upper()] = m.group(2).strip()
        rgb = self._frame
        for i, rid in enumerate(self.marks, 1):
            r = self.regions.get(rid)
            if r is None or i not in texts or texts[i] in ("-", ""):
                continue
            r.text = texts[i]
            r.numeric = bool(tokens(r.text, self.money))
            if r.numeric and rgb is not None:
                crop = self._crop(rgb, r.box)
                if self.glyphs.learn(crop, r.text):
                    r.lh = segment(crop)[1]
        dirn = (f.get("DIRECTION") or "").lower()
        if dirn.startswith("min"):
            self.direction = "min"
        elif dirn.startswith("max"):
            self.direction = "max"
        self.kind = (f.get("KIND") or "unknown").lower().split()[0] if f.get("KIND") else "unknown"
        m = re.search(r"\d+", f.get("METRIC") or "")
        if not m or not (1 <= int(m.group()) <= len(self.marks)):
            return False
        r = self.regions.get(self.marks[int(m.group()) - 1])
        if r is None or not r.numeric:
            return False
        toks = tokens(r.text, self.money)
        want = tokens(f.get("VALUE") or "", self.money)
        r.tok = toks.index(want[0]) if (want and want[0] in toks) else len(toks) - 1
        self.locked, self.locked_by = r.rid, "model"
        return True

    # ---- model: teach --------------------------------------------------------------------
    def need_teach(self, t: float):
        """(rid, PIL crop, prompt) for the locked region when its glyphs keep failing; else None."""
        r = self.regions.get(self.locked) if self.locked else None
        if r is None or self._frame is None:
            return None
        recent_fail = r.reads >= 2 and r.fails / max(1, r.reads) > 0.2
        pick = None
        if (recent_fail or not r.series) and t - r.last_teach >= self.cfg["metric_teach_gap_s"]:
            pick = r
        elif r.series and t - self._t_teach_other >= self.cfg["metric_teach_other_s"]:
            # the others need a few readings too, or their behaviour (speed? high score?) stays unknown
            todo = [o for o in self.regions.values() if o.numeric and o.rid != r.rid and len(o.series) < 6
                    and o.reads >= 2 and o.fails > 0.5 * o.reads]
            if todo:
                pick = min(todo, key=lambda o: o.last_teach)
                self._t_teach_other = t
        if pick is None:
            return None
        pick.last_teach = t
        pick.fails = pick.reads = 0
        c = Image.fromarray(np.ascontiguousarray(self._crop(self._frame, pick.box)))
        k = max(1.0, 48 / max(1, c.height))
        return pick.rid, c.resize((int(c.width * k), int(c.height * k)), Image.BILINEAR), TEACH_PROMPT

    def on_teach_reply(self, rid: int, text: str, crop_rgb: np.ndarray | None = None) -> bool:
        r = self.regions.get(rid)
        if r is None:
            return False
        crop = crop_rgb if crop_rgb is not None else (self._crop(self._frame, r.box) if self._frame is not None else None)
        if crop is None or not self.glyphs.learn(crop, (text or "").strip().strip("`")):
            return False
        r.lh = r.lh or segment(crop)[1]
        r.numeric = r.numeric or bool(tokens(text, self.money))
        return True

    # ---- judge ---------------------------------------------------------------------------
    def _veto(self, t: float) -> None:
        r = self.regions.get(self.locked) if self.locked else None
        if r is None or r.kind == "unknown":
            return
        bad = None
        if self.direction == "max" and r.kind in ("oscillating", "timer", "falling"):
            bad = r.kind
            if r.kind == "oscillating" and self.kind == "cash":
                bad = None                                # spending makes cash go down: the model said so
        partner = None
        if r.kind in ("never_down", "static"):
            for o in self.regions.values():
                if o.rid != r.rid and o.numeric and o.kind in ("rising", "unknown") and _is_running_max(r.series, o.series):
                    partner, bad = o, "best"
                    break
        if not bad:
            return
        alt = partner or self._best_other(r.rid)
        self.vetoes.append((t, r.rid, alt.rid if alt else -1, bad))
        self.not_it[r.rid] = bad
        if alt is not None:
            alt.tok = alt.tok if alt.tok is not None else len(tokens(alt.text, self.money)) - 1
            self.locked, self.locked_by = alt.rid, "veto"
            self.kind = alt.kind
            self._att_best = None
        else:
            self._want_pick = True

    def _best_other(self, not_rid: int) -> Region | None:
        words = re.compile(r"score|points?|pts|\$|dist|meters?|\bm\b|time|level|gold|coins?|cash", re.I)
        ok = [o for o in self.regions.values()
              if o.rid != not_rid and o.rid not in self.not_it and o.numeric
              and o.kind in ("rising", "clock", "cash", "never_down")]
        ok.sort(key=lambda o: (bool(words.search(o.text)), o.kind == "rising", len(o.series)), reverse=True)
        return ok[0] if ok else None

    # ---- outputs -------------------------------------------------------------------------
    def value(self) -> float | None:
        r = self.regions.get(self.locked) if self.locked else None
        return r.series[-1][1] if (r and r.series) else None

    def signal(self) -> float | None:
        """The number to learn from: cash -> money earned (sum of rises); minimize -> minus the value; else the value."""
        r = self.regions.get(self.locked) if self.locked else None
        if not (r and r.series):
            return None
        if r.kind == "cash" or self.kind == "cash":
            return float((r.first or 0.0) + r.rises)
        v = r.series[-1][1]
        return -v if self.direction == "min" else v

    def attempts(self) -> list[float]:
        return list(self.attempt_vals) + ([self._att_best] if self._att_best is not None else [])

    def status(self) -> dict:
        r = self.regions.get(self.locked) if self.locked else None
        return {"locked": self.locked, "by": self.locked_by, "text": r.text if r else None,
                "kind": r.kind if r else None, "value": self.value(), "direction": self.direction,
                "glyphs": len(self.glyphs.chars), "vetoes": len(self.vetoes),
                "regions": sum(1 for x in self.regions.values() if x.seen >= 2)}
