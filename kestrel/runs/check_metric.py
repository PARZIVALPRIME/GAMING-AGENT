"""CPU check for kestrel/metric.py (the metric lock), in the style of runs/check_v15_breaks.py.

Synthetic games: a moving playfield (sprites, a static title) under a HUD with several numbers - the score
(rises, resets at each death), a high score (running max), a speed (up and down), a countdown, lives - and
every frame goes through a JPEG round trip as obs.image does. A stand-in model answers the pick prompt by
copying the true HUD text of each mark (and picks the mark a scenario tells it to: right or wrong), and
answers teach requests with the true text.

Each scenario prints PASS/FAIL lines:
  M1 the HUD numbers become marks within 3 discoveries (6 s)
  M2 after the pick, the locked metric's CPU reading is at most 1 s old on >= 90% of steps where no sprite
     covers it, and <= 0.5% (1% for the hard fonts) of the values it accepts are wrong
  M3 a wrong pick (speed / high score / countdown) is vetoed to the true score within 40 s
  M4 the countdown is classed timer, the speed oscillating, the high score never_down / static
  M5 cash with spending: signal() = money earned (knowable from the first reading on) within 10%
  M6 cost: observe() mean <= 8 ms per step; discovery p95 <= 80 ms on this machine (1 CPU)
  M7 token parsing of HUD formats

    cd agent_src/kestrel && python runs/check_metric.py [--seconds 120] [--quick]
"""
from __future__ import annotations

import argparse
import io
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from kestrel import metric as M  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def font(name: str, size: int):
    for root in ("/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts"):
        for p in Path(root).rglob(name) if Path(root).exists() else []:
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


class Game:
    """A synthetic real-time game with a HUD. step(dt, acted) advances it; render() gives the JPEG-decoded frame."""

    def __init__(self, seed=0, w=1600, h=1000, fnt=("DejaVuSans-Bold.ttf", 30), colour=(255, 255, 255),
                 textured=False, money=False, small=False, hud_clear=False):
        self.rng = random.Random(seed)
        self.w, self.h, self.money, self.textured = w, h, money, textured
        self.font = font(*fnt)
        self.colour = colour
        self.t = 0.0
        self.score = 0
        self.hi = 5400 if not money else 0
        self.speed = 90.0
        self.timer = 180.0
        self.lives = 3
        self.cash = 0
        self.earned = 0
        self.next_death = 25.0
        self.hud_clear = hud_clear                 # sprites stay out of the HUD bands (a panel UI)
        self.sprites = [[self.rng.uniform(0, w), self.rng.uniform(0, h), self.rng.uniform(-200, 200),
                         self.rng.uniform(-200, 200), self.rng.randint(10, 60),
                         tuple(self.rng.randint(40, 255) for _ in range(3))] for _ in range(14)]
        bg = np.zeros((h, w, 3), np.uint8)
        bg[..., 2] = np.linspace(20, 70, h, dtype=np.uint8)[:, None]
        if textured:
            noise = np.random.default_rng(seed).integers(0, 40, (h // 8, w // 8, 1), dtype=np.uint8)
            bg = bg + np.kron(noise, np.ones((8, 8, 1), np.uint8))[:h, :w]
        self.bg = Image.fromarray(bg)
        s = 0.55 if small else 1.0
        self.pos = {"score": (int(30 * s), int(24 * s)), "hi": (int(w - 330 * s), int(24 * s)),
                    "timer": (int(w / 2 - 90 * s), int(24 * s)), "speed": (int(30 * s), int(h - 70 * s)),
                    "lives": (int(w - 260 * s), int(h - 70 * s))}
        self.boxes: dict[str, tuple] = {}

    def texts(self) -> dict[str, str]:
        if self.money:
            return {"score": f"${self.cash:,}", "lives": f"LIVES {self.lives}", "timer": self._clock()}
        return {"score": f"SCORE {self.score}", "hi": f"HI {self.hi}", "timer": f"TIME {self._clock()}",
                "speed": f"{int(self.speed)} mph", "lives": f"LIVES {self.lives}"}

    def _clock(self) -> str:
        s = max(0, int(self.timer))
        return f"{s // 60}:{s % 60:02d}"

    def step(self, dt: float, acted: bool = False) -> None:
        self.t += dt
        self.timer = max(0.0, self.timer - dt)
        self.speed = float(np.clip(self.speed + self.rng.uniform(-9, 9), 40, 160))
        if self.money:
            if self.rng.random() < 0.35:
                g = self.rng.choice([10, 20, 50])
                self.cash += g
                self.earned += g
            if acted and self.cash >= 150:
                self.cash -= 150
        else:
            if self.rng.random() < 0.3:
                self.score += self.rng.choice([10, 10, 20, 50])
            if self.t >= self.next_death:
                self.lives -= 1
                self.score = 0
                self.next_death += self.rng.uniform(18, 30)
                if self.lives == 0:
                    self.lives = 3
            self.hi = max(self.hi, self.score)
        for sp in self.sprites:
            sp[0] = (sp[0] + sp[2] * dt) % self.w
            sp[1] = (sp[1] + sp[3] * dt) % self.h
            if self.hud_clear:
                sp[1] = min(max(sp[1], 140 + sp[4]), self.h - 140 - sp[4])

    def render(self) -> np.ndarray:
        im = self.bg.copy()
        d = ImageDraw.Draw(im)
        for x, y, _, _, r, c in self.sprites:
            if self.rng.random() < 0.5:
                d.ellipse([x - r, y - r, x + r, y + r], fill=c)
            else:
                d.rectangle([x - r, y - r / 2, x + r, y + r / 2], fill=c)
        d.text((self.w // 2 - 200, self.h // 2 - 200), "SPACE RAIDERS", fill=(120, 120, 160), font=self.font)
        for k, txt in self.texts().items():
            x, y = self.pos[k]
            d.text((x, y), txt, fill=self.colour, font=self.font)
            self.boxes[k] = d.textbbox((x, y), txt, font=self.font)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=75)
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))

    def occluded(self, key: str) -> bool:
        """A sprite overlaps this HUD item in the frame last rendered (no reader can read it then)."""
        b = self.boxes.get(key)
        if b is None:
            return False
        return any(x + r >= b[0] - 4 and x - r <= b[2] + 40 and y + r >= b[1] - 4 and y - r <= b[3] + 4
                   for x, y, _, _, r, _ in self.sprites)

    def item_at(self, box) -> str | None:
        best, key = 0.0, None
        for k, b in self.boxes.items():
            ix = max(0, min(b[2], box[2]) - max(b[0], box[0]))
            iy = max(0, min(b[3], box[3]) - max(b[1], box[1]))
            a = (b[2] - b[0]) * (b[3] - b[1])
            if a and ix * iy / a > best:
                best, key = ix * iy / a, k
        return key if best > 0.5 else None


def stand_in_pick(game: Game, lock: M.MetricLock, pick: str) -> str:
    texts = game.texts()
    lines, metric_i, value = [], "-", ""
    for i, rid in enumerate(lock.marks, 1):
        k = game.item_at(lock.regions[rid].box)
        lines.append(f"{i}: {texts[k] if k else '-'}")
        if k == pick:
            metric_i = str(i)
            value = M.tokens(texts[k], True)[-1] if M.tokens(texts[k], True) else ""
            value = texts[k].split()[-1]
    kind = "cash" if game.money else ("current" if pick == "score" else "other")
    lines += [f"METRIC: {metric_i}", f"VALUE: {value}", f"KIND: {kind}", "DIRECTION: max"]
    return "\n".join(lines)


def truth(game: Game, key: str) -> float:
    return M.tokens(game.texts()[key], True)[-1]


def run(name: str, game: Game, pick: str, seconds: float, want_veto: bool = False, acting: bool = False) -> dict:
    lock = M.MetricLock(brief=("Score is the dollars earned from kills; maximize it." if game.money
                               else "Shoot the rocks. Score is the points you earn in one life; maximize it."))
    t, dt = 0.0, 0.2
    found_at = None
    picked_at = None
    reads = ok = wrong = fresh_n = 0
    bad_ex: list = []
    teaches = 0
    last_truth, seen_earned = None, 0.0
    first_seen = None
    veto_at = None
    truths: dict[float, float] = {}
    rng = random.Random(7)
    while t < seconds:
        acted = acting and rng.random() < 0.15
        game.step(dt, acted)
        t += dt
        rgb = game.render()
        truths[round(t, 3)] = truth(game, "score")
        cur = truths[round(t, 3)]
        if last_truth is not None and cur > last_truth:
            seen_earned += cur - last_truth          # money earned as any reader can see it: per-frame rises
        elif last_truth is None:
            seen_earned = cur
        last_truth = cur
        n_before = {rid: r.accepted for rid, r in lock.regions.items()}
        prev_truth = truths.get(round(t - dt, 3), truths[round(t, 3)])
        lock.observe(rgb, t, playing=True, acted=acted)
        if found_at is None:
            keys = {game.item_at(r.box) for r in lock.candidates()}
            if all(k in keys for k in game.texts()):
                found_at = t
        if lock.need_pick():
            lock.pick_request()                  # numbers the marks (the picture goes to the model)
            lock.on_pick_reply(stand_in_pick(game, lock, pick if picked_at is None else "score"), t)
            picked_at = t if picked_at is None else picked_at
        req = lock.need_teach(t)
        if req is not None:
            teaches += 1
            rid = req[0]
            k = game.item_at(lock.regions[rid].box)
            if k:
                lock.on_teach_reply(rid, game.texts()[k])
        r = lock.regions.get(lock.locked) if lock.locked else None
        if r is not None and game.item_at(r.box) == "score" and veto_at is None and lock.vetoes:
            veto_at = t                          # the lock is back on the score (by a veto or a re-pick)
        if r is not None and game.item_at(r.box) == "score" and lock.glyphs.chars:
            recent = [truths.get(round(t - i * dt, 3)) for i in range(6)]      # the truth over the last 1 s
            if r.accepted and first_seen is None:
                first_seen = (seen_earned, r.first)              # what a reader could know from its first value on
            if r.accepted > n_before.get(r.rid, 0):              # a fresh value must be right (a change is
                v = r.series[-1][1]                              # accepted on its 2nd read: 1 step old)
                good = any(x is not None and abs(v - x) < 1e-6 for x in recent)   # stale is not wrong
                wrong += not good
                if not good and len(bad_ex) < 5:
                    bad_ex.append((round(t, 1), v, recent[:3]))
                fresh_n += 1
            if not game.occluded("score") and picked_at is not None and t >= picked_at + 20:
                reads += 1                       # a clear step after a 20 s warm-up: is the reading <= 1 s old?
                ok += bool(r.series) and any(x is not None and abs(r.series[-1][1] - x) < 1e-6 for x in recent)
    kinds = {game.item_at(r.box): r.kind for r in lock.regions.values() if r.numeric and game.item_at(r.box)}
    obs = np.array(lock.timing["observe_ms"])
    disc = np.array(lock.timing["discover_ms"] or [0])
    out = {"teach_calls": teaches, "bad_ex": bad_ex, "fresh": fresh_n, "found_at": found_at, "picked_at": picked_at, "reads": reads, "ok": ok, "wrong": wrong,
           "veto_at": veto_at, "kinds": kinds, "status": lock.status(), "signal": lock.signal(),
           "earned": game.earned, "seen_earned": seen_earned,
           "knowable": None if first_seen is None else first_seen[1] + seen_earned - first_seen[0],
           "read_ms_mean": float(np.mean(lock.timing["read_ms"] or [0])), "disc_n": len(lock.timing["discover_ms"]), "obs_p50": float(np.percentile(obs, 50)), "obs_mean": float(obs.mean()), "disc_p95": float(np.percentile(disc, 95)),
           "disc_p50": float(np.percentile(disc, 50)), "glyphs": len(lock.glyphs.chars), "vetoes": lock.vetoes}
    print(f"--- {name}: {out}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    secs = 60 if a.quick else a.seconds

    # M7 parsing
    cases = {"1,250": [1250], "$5,760": [5760], "12m": [12], "1250/2000": [1250, 2000], "~1200": [1200],
             "**1250**": [1250], "1:23": [83], "TIME 0:05.5": [5.5], "1.5k": [1500], "SCORE 0": [0],
             "120 mph": [120], "HI 5400": [5400], "$2M": [2e6]}
    bad = {k: (M.tokens(k, True), v) for k, v in cases.items() if M.tokens(k, True) != v}
    check("M7 HUD formats parse", not bad, str(bad) if bad else f"{len(cases)} formats")

    base = run("S1 sans bold 30px, right pick", Game(seed=1), "score", secs)
    check("M1 every HUD number is a mark within 6 s", base["found_at"] is not None and base["found_at"] <= 6.01,
          f"found at {base['found_at']}")
    rate = base["ok"] / max(1, base["reads"])
    check("M2 locked score (after 20 s warm-up): reading <=1 s old on >=90% of clear steps; <=0.5% of fresh values wrong",
          rate >= 0.90 and base["wrong"] <= 0.005 * max(1, base["fresh"]),
          f"{base['ok']}/{base['reads']} clear steps current, {base['fresh']} fresh values, {base['teach_calls']} teach calls, {base['wrong']} wrong, {base['glyphs']} glyph templates")
    k = base["kinds"]
    check("M4 behaviour: timer=timer, speed=oscillating, hi=never_down/static, score=rising",
          k.get("timer") == "timer" and k.get("speed") == "oscillating" and k.get("hi") in ("never_down", "static")
          and k.get("score") == "rising", str(k))
    check("M6 cost: observe mean <= 8 ms, discovery p95 <= 80 ms",
          base["obs_mean"] <= 8.0 and base["disc_p95"] <= 80.0,
          f"observe p50 {base['obs_p50']:.2f} ms, mean {base['obs_mean']:.2f} ms (reads {base['read_ms_mean']:.2f} ms/step, {base['disc_n']} searches), discovery p50 {base['disc_p50']:.1f} / p95 {base['disc_p95']:.1f} ms")
    for nm, wrong_pick in (("speed", "speed"), ("high score", "hi"), ("countdown", "timer")):
        r = run(f"S2 wrong pick: {nm}", Game(seed=2), wrong_pick, secs)
        ok = r["veto_at"] is not None and r["picked_at"] is not None and r["veto_at"] - r["picked_at"] <= 40
        check(f"M3 a pick of the {nm} is vetoed to the score within 40 s", ok,
              f"picked {r['picked_at']}, vetoed to score at {r['veto_at']}, vetoes {r['vetoes'][:2]}")
    mo = run("S3 money: cash with spending (HUD in a clear panel)", Game(seed=3, money=True, fnt=("DejaVuSans.ttf", 28), hud_clear=True), "score", secs, acting=True)
    sig, earned = mo["signal"] or 0, mo["knowable"] or 0
    check("M5 cash: signal() = money earned since the first reading (+ the cash then) within 10%",
          earned > 0 and abs(sig - earned) <= 0.10 * earned,
          f"signal {sig:.0f}, knowable {earned:.0f} (true earned {mo['earned']}: spends before the lock and a buy in the "
          f"same frame as a gain are invisible to any reader), kind {mo['status']['kind']}, reads {mo['ok']}/{mo['reads']}")
    sm = run("S4 small serif yellow on texture, 640x640", Game(seed=4, w=640, h=640, fnt=("DejaVuSerif-Bold.ttf", 16),
             colour=(255, 230, 40), textured=True, small=True), "score", secs)
    rate = sm["ok"] / max(1, sm["reads"])
    check("M2b small serif on texture: <=1 s old on >=80% of clear steps; <=1% wrong", rate >= 0.80 and sm["wrong"] <= 0.01 * max(1, sm["fresh"]),
          f"{sm['ok']}/{sm['reads']} current, {sm['fresh']} fresh, {sm['wrong']} wrong; found at {sm['found_at']}")
    cl = run("S5 proportional Carlito 26px", Game(seed=5, fnt=("Carlito-Regular.ttf", 26), colour=(40, 255, 120)), "score", secs)
    rate = cl["ok"] / max(1, cl["reads"])
    check("M2c proportional font: <=1 s old on >=90% of clear steps; <=1% wrong", rate >= 0.90 and cl["wrong"] <= 0.01 * max(1, cl["fresh"]),
          f"{cl['ok']}/{cl['reads']} current, {cl['fresh']} fresh, {cl['wrong']} wrong")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
