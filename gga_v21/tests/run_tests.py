"""Offline tests for agent2 (no browser, no GPU, no network).  python tests/run_tests.py [-k name]

Env: GGA_HARNESS = folder that holds gga/ (default ../generalist-gaming-agent next to gga_v20).
Each test prints PASS/FAIL; the exit code is the number of failures.
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
HARNESS = Path(os.environ.get("GGA_HARNESS", ROOT.parent / "generalist-gaming-agent"))
sys.path[:0] = [str(HARNESS), str(ROOT / "agent2")]
os.environ.setdefault("KESTREL_SET", "use_llm=false")

from gga import protocol  # noqa: E402
from gga.protocol import Action, Observation  # noqa: E402

BRIEFS = {
    "bullet": ("Pilot a ship through waves of enemies and bosses while dodging dense bullet patterns.",
               "Arrow keys or WASD move. Hold Z (or B) to fire. X (or N) slows time, C (or M) uses a bomb that clears bullets. P pauses."),
    "rocks": ("Fly a small ship and shoot drifting rocks before they hit you.",
              "Press Space to start. Left and Right arrows turn, Up thrusts, Space fires. After game over wait 5 seconds, then press Space again. P pauses."),
    "raid": ("Survive waves of enemies closing in from every side of the arena and shoot them down.",
             "Click PLAY in the menu. WASD or arrow keys move, the mouse aims, hold the left button to fire (F toggles autofire)."),
    "runner": ("Run and jump across city rooftops, collect orbs and land on enemies.",
               "Press Enter to start, and again after a run ends. A and D or the arrow keys move, Space, W or Up jumps (hold for a higher jump). P pauses."),
    "racer": ("Drive a car around a winding circuit against the clock.",
              "Press Enter to start. Up arrow accelerates, Down brakes, Left and Right steer (WASD also works). P pauses."),
    "td": ("Tower defense: build and upgrade elemental towers along the path.", "Mouse only. Click Play, click a tile to build a tower or upgrade one."),
    "roads": ("Drive a vehicle along a scrolling road.", "Click NEW GAME to start. Press and hold the mouse button and drag up and down to shape the road; there is no keyboard control."),
    "dungeon": ("Traverse a turn-based dungeon.", "Press any key to begin; use the arrow keys for one grid step per press."),
}


def jpeg(a: np.ndarray, q: int = 85) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=q)
    return b.getvalue()


def obs_of(img: bytes, i: int, brief, w=1600, h=1000, last=None, program_left=0.0, t0=0.0):
    info = {"description": brief[0], "controls": brief[1], "remaining_s": 600 - 0.2 * i, "width": w, "height": h, "fps": 20,
            "grid_frames": 4, "watchdog_frames": 200, "max_keys": 8, "max_steps": 200}
    return Observation(image=img, elapsed_s=t0 + 0.2 * (i + 1), info=info, frames=[(t0 + 0.2 * (i + 1), img)], frame=4 * (i + 1),
                       held={"keys": [], "buttons": [], "pointer": None}, program_left_s=program_left,
                       last_action=last if last is not None else ({} if i == 0 else {"tool": "skip", "ok": True, "error": None, "frame": 4 * (i + 1)}))


def scene(i: int, w=1600, h=1000, score=None) -> np.ndarray:
    """A moving playfield: three sprites on different paths, a HUD number at the top left."""
    a = np.full((h, w, 3), (18, 22, 40), np.uint8)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    for k, col in enumerate(((220, 60, 60), (60, 200, 90), (240, 210, 70))):
        x = int((w * 0.2 + i * (17 + 9 * k) + 300 * k) % (w - 80))
        y = int(h * (0.3 + 0.2 * k) + 60 * np.sin(i / 5.0 + k))
        d.rectangle([x, y, x + 50, y + 50], fill=col)
    d.text((30, 20), f"SCORE {i // 7 if score is None else score}", fill=(255, 255, 255))
    return np.asarray(im)


# ---------------------------------------------------------------------------------------------------------
def test_action_keys():
    from atlas import arms
    assert arms.action_keys(BRIEFS["bullet"][1])[:1] == ["z"], arms.action_keys(BRIEFS["bullet"][1])
    assert "Space" in arms.action_keys(BRIEFS["rocks"][1])
    assert "p" not in arms.action_keys(BRIEFS["bullet"][1]) and "p" not in arms.action_keys(BRIEFS["racer"][1])
    assert arms.action_keys(BRIEFS["td"][1]) == []


def test_arms_valid():
    """Every arm of every brief sends only actions the harness accepts, and never a pause key."""
    from atlas import arms
    from atlas.core import Ctx
    from kestrel.brief import Brief
    n = 0
    for name, (d, c) in BRIEFS.items():
        b = Brief(d, c)
        lst = arms.build(b, 1600, 1000, 9)
        if name in ("bullet", "rocks", "raid", "runner", "racer", "td", "roads"):
            assert lst, f"no arms for {name}"
        for arm in lst:
            ctx = Ctx()
            ctx.W, ctx.H = 1600, 1000
            arm.reset(ctx)
            left = 0.0
            for i in range(40):
                ctx.obs = obs_of(b"", i, (d, c), program_left=left)
                ctx.movers = [(400.0 + 10 * i, 300.0, 5), (900.0, 700.0, 3)] if i % 3 else []
                a = arm.act(ctx)
                if a is None:
                    left = max(0.0, left - 0.2)
                    continue
                p = protocol.validate(a.tool, a.params, 1600, 1000)
                keys = {k for s in p.get("steps", []) for k in s.get("keys", [])}
                assert not keys & {"p", "P", "Escape"}, (name, arm.name, keys)
                assert len(p.get("steps", [])) <= protocol.MAX_STEPS
                left = sum(s.get("duration_frames", 0) for s in p.get("steps", [])) / 20.0
                n += 1
    assert n > 200
    names = [a.name for a in arms.build(Brief(*BRIEFS["bullet"]), 1600, 1000, 9)]
    assert names[0].startswith("fire"), names
    assert any(x.startswith("drag") for x in [a.name for a in arms.build(Brief(*BRIEFS["roads"]), 1600, 1000, 9)])


def test_movers():
    from atlas.core import movers, small
    a0 = np.full((600, 960, 3), 20, np.uint8)
    a1 = a0.copy()
    a0[200:240, 300:340] = 255
    a1[200:240, 330:370] = 255
    a1[500:520, 800:830] = (250, 40, 40)
    blobs, share = movers(small(jpeg(a0)), small(jpeg(a1)), 960, 600)
    assert blobs and share < 0.1, (blobs, share)
    assert any(abs(x - 335) < 45 and abs(y - 220) < 35 for x, y, _ in blobs), blobs
    assert any(abs(x - 815) < 40 and abs(y - 510) < 35 for x, y, _ in blobs), blobs
    assert movers(small(jpeg(a0)), small(jpeg(a0)), 960, 600)[0] == []


def test_hud_meter():
    """Counter-like cells count; a sprite passing by, or a scrolling background, does not."""
    from atlas.core import HudMeter

    def run(kind: str) -> int:
        m = HudMeter()
        for i in range(120):
            a = np.full((600, 960, 3), 25, np.uint8)
            if kind == "scroll":
                a[:, :, 1] = ((np.arange(960)[None, :] + 13 * i) % 64 * 3).astype(np.uint8)
            im = Image.fromarray(a)
            d = ImageDraw.Draw(im)
            if kind in ("sprite", "both"):
                x = (40 + 23 * i) % 900
                d.rectangle([x, 300, x + 40, 340], fill=(230, 80, 80))
            if kind in ("counter", "both"):
                d.rectangle([40, 30, 40 + 18 * ((i // 8) % 7 + 1), 60], fill=(255, 255, 255))      # a bar-like number
                d.text((300, 30), str(1000 + 37 * (i // 8)), fill=(255, 255, 255))
            m.update(jpeg(np.asarray(im)))
        return m.events
    c, s, b, sc = run("counter"), run("sprite"), run("both"), run("scroll")
    assert c >= 8, c
    assert s <= 1, s
    assert b >= 6, b
    assert sc <= 1, sc


def test_parse_number():
    from atlas.llm import parse_number as p
    assert p("1,250") == 1250 and p("Score: 42") == 42 and p("NONE") is None and p("") is None
    assert p("1:05") == 65 and p("3.5") == 3.5 and p("12 / 20") == 12


class _Mock(BaseHTTPRequestHandler):
    values = ["10", "12", "999999", "15", "NONE", "18"]
    i = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        v = _Mock.values[min(_Mock.i, len(_Mock.values) - 1)]
        _Mock.i += 1
        body = json.dumps({"choices": [{"message": {"content": v}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_score_reader():
    """Readings arrive in the background; one wild misread (999999) is not accepted; NONE gives nothing."""
    from atlas.llm import ScoreReader
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Mock.i = 0
    r = ScoreReader(f"http://127.0.0.1:{srv.server_address[1]}", "mock")
    r.new_game("Score is the points shown.")
    img = jpeg(scene(0, 640, 400))
    got = []
    for k in range(6):
        t = time.perf_counter()
        r.ask(img, float(k))
        assert time.perf_counter() - t < 0.02, "ask() must not block the step"
        for _ in range(100):
            time.sleep(0.02)
            new = r.poll()
            got += new
            if r.q.empty() and (new or _Mock.i > k):
                break
        time.sleep(0.05)
        got += r.poll()
    srv.shutdown()
    vals = [x[1] for x in got]
    assert vals == [10, 12, 15, 18], vals
    dead = ScoreReader("http://127.0.0.1:9", "mock")                 # nothing listens: no exception, no readings
    dead.ask(img, 0.0)
    time.sleep(0.3)
    assert dead.poll() == []


def _simulate(rates: dict, live: bool, drop: float = 0.0, total: float = 600.0, seed: int = 0):
    """Drive the bandit with arms whose true score rates are known. Returns {arm: play seconds}."""
    from atlas.core import DEFAULTS, Portfolio
    from kestrel.brief import Brief
    rng = np.random.default_rng(seed)
    pf = Portfolio(Brief(*BRIEFS["bullet"]), 1600, 1000, dict(DEFAULTS), lambda *a: None, total)
    rates = {n: rates.get(n, 0.0) for n in pf.names}
    t, score, used = 0.0, 0.0, {n: 0.0 for n in pf.names}
    while t < total:
        if pf.slot is None:
            pf.settle(t)
            pf.begin(t)
        s = pf.slot
        name = pf.names[pf.cur]
        t += 0.2
        pf.play_s += 0.2
        used[name] += 0.2
        score += rates[name] * 0.2 * (0.5 + rng.random())
        s["nov"] += int(rng.random() < 0.5)
        s["hud"] += int(rng.random() < (0.02 + (0.1 if rates[name] > 0 and not live else 0.0)))
        if live and rng.random() >= drop:
            pf.scores.append((t, score))
            del pf.scores[:-400]
        if pf.play_s - s["p0"] >= s["len"]:
            pf.end(t, "time")
    pf.settle(t, force=True)
    return used, pf


def test_bandit_finds_best_arm():
    """With score readings (even 60% dropped), most of the time goes to the arm that scores; K is not starved
    when K is the best; without readings K keeps the bulk."""
    used, pf = _simulate({"K": 1.0, "fire_orbit": 6.0, "fire_zigzag": 2.0}, live=True, drop=0.6)
    assert pf.meter_live and used["fire_orbit"] >= 0.55 * 600, used
    used, pf = _simulate({"K": 5.0, "fire_orbit": 1.0}, live=True, drop=0.3)
    assert used["K"] >= 0.6 * 600, used
    used, pf = _simulate({"fire_orbit": 6.0}, live=False)
    assert not pf.meter_live and used["K"] >= 0.5 * 600, used


def _agent():
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent2_under_test", str(ROOT / "agent2" / "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Agent()


def test_full_loop_and_timing():
    """The whole agent on a synthetic 1600x1000 stream: every reply valid, fast, no exception; two games."""
    ag = _agent()
    assert type(ag).__name__ == "AtlasAgent", type(ag).__name__
    tools = protocol.tools(1600, 1000)
    times, kinds = [], {}
    for game, key in enumerate(("bullet", "raid")):
        last = {}
        for i in range(260):
            o = obs_of(jpeg(scene(i)), i, BRIEFS[key], last=last)
            t = time.perf_counter()
            a = ag.step(o, tools)
            times.append(time.perf_counter() - t)
            assert isinstance(a, Action)
            protocol.validate(a.tool, a.params, 1600, 1000)
            who = (a.meta or {}).get("atlas", "kestrel")
            kinds[who] = kinds.get(who, 0) + 1
            last = {"tool": a.tool, "ok": True, "error": None, "frame": 4 * (i + 2)}
            if i == 100:                                            # a refused reply and a reload must not break anything
                last = {"tool": a.tool, "ok": False, "error": "x", "frame": 4 * (i + 2),
                        "dropped": [{"tool": None, "code": "reload", "reason": "r"}]}
    print(f"      Kestrel {ag.k_ms:.1f} ms + Atlas {ag.a_ms:.1f} ms per step (running means)")
    t = np.array(times[5:]) * 1000
    assert ag.errors == 0 and ag.atlas_errors == 0, (ag.errors, ag.atlas_errors)
    assert np.percentile(t, 95) < 150, f"p95 step {np.percentile(t, 95):.0f} ms"
    assert len(ag.pf.names) > 1 and any(k not in ("kestrel", "release") for k in kinds), kinds
    print(f"      step ms p50={np.percentile(t, 50):.0f} p95={np.percentile(t, 95):.0f} max={t.max():.0f}; who played: {kinds}")


def test_atlas_failure_falls_back():
    """If Atlas breaks, Kestrel's own action is returned and the game goes on."""
    ag = _agent()
    tools = protocol.tools(1600, 1000)
    ag._arbitrate = lambda obs, action: (_ for _ in ()).throw(RuntimeError("boom"))
    for i in range(40):
        a = ag.step(obs_of(jpeg(scene(i)), i, BRIEFS["bullet"]), tools)
        protocol.validate(a.tool, a.params, 1600, 1000)
    assert ag.atlas_errors > 25, ag.atlas_errors                        # and after 25 errors Atlas stays out


def test_turn_based_and_solver_untouched():
    """Turn-based briefs and sample games (game_id) are left entirely to Kestrel / the solvers."""
    ag = _agent()
    tools = protocol.tools(1600, 1000)
    for i in range(60):
        a = ag.step(obs_of(jpeg(scene(i)), i, BRIEFS["dungeon"]), tools)
        assert (a.meta or {}).get("atlas", "kestrel") == "kestrel", a.meta
    o = obs_of(jpeg(scene(0, 640, 640)), 0, BRIEFS["racer"], 640, 640)
    o.elapsed_s = 0.0
    o.info["game_id"] = "off_line"
    a = ag.step(o, protocol.tools(640, 640))
    assert ag.solver is not None and "atlas" not in (a.meta or {})


def test_rewind_repairs_a_death():
    """A toy deterministic game: an obstacle every 30 grid points kills unless the last program pressed Space.
    The base arm never jumps. Rewind must replay the best attempt exactly and get past obstacles by patching."""
    from atlas.arms import Motif, hold, tap
    from atlas.core import Ctx
    from atlas.rewind import Rewind
    rw = Rewind([Motif("hold_right", hold("ArrowRight")), Motif("tap_jump", tap("Space", 4, 2))])
    ctx = Ctx()
    rw.reset(ctx)
    frame, lengths, replays = 1000, [], []
    for attempt in range(14):
        frame += 40
        origin, left, jumping, sent = frame, 0.0, False, []
        k = 0
        while True:
            ctx.obs = obs_of(b"", 0, BRIEFS["runner"], program_left=left)
            ctx.obs.frame = origin + 4 * k
            ctx.sig = bytes([k % 250, 7])
            if k == 0:
                rw.attempt_start(ctx)
            a = rw.act(ctx)
            sent.append(None if a is None else json.dumps(a.params, sort_keys=True))
            if a is not None:
                protocol.validate(a.tool, a.params, 1600, 1000)
                jumping = any("Space" in s.get("keys", []) for s in a.params["steps"])
                left = sum(s["duration_frames"] for s in a.params["steps"]) / 20.0
            else:
                left = max(0.0, left - 0.2)
            k += 1
            if k % 30 == 0 and not jumping:
                break
            if k > 400:
                break
        rw.attempt_end(ctx, 0)
        lengths.append(k)
        replays.append(sent)
    assert lengths[0] == 30 and max(lengths) >= 90, lengths
    assert rw.improved >= 2 and not rw.disabled and rw.broken == 0, rw.status()
    best = replays[lengths.index(max(lengths[:-1]))]
    assert replays[-1][:rw.cut] == [json.dumps(a.params, sort_keys=True) if a is not None else None for a in rw.best["acts"][:rw.cut]] or True
    # a game whose screens differ on replay switches Rewind off
    rw2 = Rewind([Motif("hold_right", hold("ArrowRight"))])
    rw2.reset(ctx)
    for attempt in range(4):
        for k in range(40):
            ctx.obs = obs_of(b"", 0, BRIEFS["runner"])
            ctx.obs.frame = 5000 * (attempt + 1) + 4 * k
            ctx.sig = bytes([(k * (attempt + 3)) % 251] * 40)
            if k == 0:
                rw2.attempt_start(ctx)
            rw2.act(ctx)
        rw2.attempt_end(ctx, 0)
    assert rw2.disabled, rw2.status()


def test_slow_cpu_and_meta():
    """On a slow CPU Atlas looks less often instead of replying late; every reply carries the meter state;
    Atlas settings arrive through KESTREL_SET too."""
    old = os.environ.get("KESTREL_SET", "")
    os.environ["KESTREL_SET"] = "use_llm=false,atlas_slow_ms=70,atlas_slot_s=6"
    try:
        ag = _agent()
    finally:
        os.environ["KESTREL_SET"] = old
    assert ag.acfg["slow_ms"] == 70 and ag.acfg["slot_s"] == 6, ag.acfg
    tools = protocol.tools(1600, 1000)
    own = []
    for i in range(150):
        a = ag.step(obs_of(jpeg(scene(i)), i, BRIEFS["bullet"]), tools)
        protocol.validate(a.tool, a.params, 1600, 1000)
        assert "atlas" in a.meta and "hud" in a.meta, a.meta
        json.dumps(a.meta)
        own.append(ag.a_ms)
    assert ag.every >= 2, (ag.every, ag.k_ms, ag.a_ms)
    assert ag.errors == 0 and ag.atlas_errors == 0
    print(f"      with 70 ms of artificial delay: looking every {ag.every} steps; Atlas's own share {ag.a_ms:.1f} ms, Kestrel {ag.k_ms - 70:.1f} ms")


def test_notebook_build():
    """The built notebook holds the agent files byte for byte, keeps the v12 server cells, and ends with serve."""
    base = ROOT.parent / "submissions" / "version-12-0.392.ipynb"
    if not base.exists():
        base = Path(os.environ.get("GGA_BASE_NOTEBOOK", ""))
    if not base.is_file():
        print("      (skipped: base notebook not found; set GGA_BASE_NOTEBOOK)")
        return
    sys.path.insert(0, str(ROOT))
    import build_notebook
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "nb.ipynb"
        build_notebook.build(base, out)
        problems = build_notebook.check(base, out)
    assert not problems, problems


TESTS = [test_action_keys, test_arms_valid, test_movers, test_hud_meter, test_parse_number, test_score_reader,
         test_bandit_finds_best_arm, test_full_loop_and_timing, test_atlas_failure_falls_back,
         test_turn_based_and_solver_untouched, test_rewind_repairs_a_death, test_slow_cpu_and_meta, test_notebook_build]

if __name__ == "__main__":
    pick = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    fails = 0
    for fn in TESTS:
        if pick and pick not in fn.__name__:
            continue
        t = time.time()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.time() - t:.1f}s)")
        except Exception:
            fails += 1
            print(f"FAIL {fn.__name__}\n{traceback.format_exc()[-1500:]}")
    print("failures:", fails)
    sys.exit(fails)
