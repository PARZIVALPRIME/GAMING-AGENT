"""Save a game's observation frames (one per grid point) while a kernel plays, for offline inspection.

    python local_eval/dump_frames.py --harness ~/gga_pool --game pool_trex --seconds 30 \
        --kernel '{"type":"jump","mode":"runner"}' --out runs/frames_trex
"""
import argparse
import json
import os
import signal
import sys
from pathlib import Path

if not hasattr(signal, "SIGKILL"):
    signal.SIGKILL = signal.SIGTERM
if not hasattr(os, "getloadavg"):
    os.getloadavg = lambda: (0.0, 0.0, 0.0)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))

ap = argparse.ArgumentParser()
ap.add_argument("--harness", required=True)
ap.add_argument("--game", required=True)
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--kernel", default=None, help="kernel JSON; without it only the start key is pressed")
ap.add_argument("--start", default="tap Space")
ap.add_argument("--every", type=int, default=1, help="save every Nth frame")
ap.add_argument("--out", required=True)
a = ap.parse_args()

if os.name == "nt":
    from playwright.async_api._generated import BrowserType
    _orig = BrowserType.launch

    async def _launch(self, *x, **kw):
        kw.setdefault("channel", "chrome")
        return await _orig(self, *x, **kw)
    BrowserType.launch = _launch
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(HERE / "_nobrowsers")

harness = Path(a.harness).expanduser().resolve()
sys.path.insert(0, str(harness))
sys.path.insert(0, str(HERE))
os.environ.setdefault("GGA_ROOT", str(harness))
os.environ.setdefault("GGA_HEADLESS", "1")
import readers_local  # noqa: E402
from gga.game import Game  # noqa: E402
from gga.protocol import EpisodeEnded  # noqa: E402
from kestrel import act, vis  # noqa: E402
from kestrel.cfg import DEFAULTS  # noqa: E402
from kestrel.core import KestrelAgent  # noqa: E402
from kestrel.kernels import S, make_kernel  # noqa: E402

extra = harness / "extra_readers.json"
readers_local.install(harness, json.loads(extra.read_text()) if extra.exists() else None)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = dict(DEFAULTS)
def _spec(text):
    """JSON, @file.json, or key=value,key=value (PowerShell strips the quotes of JSON passed to python)."""
    if text.startswith("@"):
        return json.loads(Path(text[1:]).read_text())
    try:
        return json.loads(text)
    except ValueError:
        return dict(kv.split("=", 1) for kv in text.split(","))


ctl = make_kernel(_spec(a.kernel), cfg) if a.kernel else None
s = S()
game = Game(a.game)
game.initialize({"minutes": max(1.0, a.seconds / 60.0)})
prev, n, log, box, mapper = None, 0, [], None, None
try:
    while not game.is_terminal():
        try:
            obs = game.get_observation()
        except EpisodeEnded:
            break
        if obs.elapsed_s >= a.seconds:
            break
        cur = vis.decode(obs.image)
        if box is None or n % 25 == 1:                    # as core._perceive: the game area only
            nb = vis.content_box(cur)
            if nb != box:
                box, prev = nb, None
                W, H = KestrelAgent._viewport(obs, game.tools())
                k = W / cur.shape[1]
                mapper = act.Mapper(W, H, (int(box[0] * k), int(box[1] * k), int(box[2] * k), int(box[3] * k)))
        x0, y0, x1, y1 = box
        view = cur[y0:y1, x0:x1]
        first, span = None, 4
        if len(obs.frames) >= 2:
            f0 = vis.decode(obs.frames[0][1])
            if f0.shape == cur.shape:
                first = f0[y0:y1, x0:x1]
                span = max(1, round((obs.frames[-1][0] - obs.frames[0][0]) * 20))
        if first is None and prev is not None and prev.shape == view.shape:
            first = prev
        s.update(view, first, span, obs.elapsed_s, [], (0, 0), 5)
        prev = view
        cmd = a.start if n == 0 else (ctl.step(s) if ctl is not None else "")
        if n % a.every == 0:
            (out / f"{n:04d}.jpg").write_bytes(obs.image)
        things = [(b.name, b.x, b.y, b.w, b.h, round(b.vx, 1), round(b.vy, 1)) for b in s.things()[:12]]
        log.append({"n": n, "t": obs.elapsed_s, "cmd": cmd, "desc": getattr(ctl, "status", ctl.describe)() if ctl else "", "box": box,
                    "things": things})
        action = act.from_text(cmd, mapper)[0] if cmd else None
        if action is not None:
            game.handle_tool(action.tool, action.params)
        else:
            game.handle_tool("skip", {})
        n += 1
finally:
    game.stop()
(out / "log.json").write_text(json.dumps(log, indent=0))
print("frames:", n, "best:", game.best_value, "score:", game.get_score())
