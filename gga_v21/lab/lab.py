"""Browserless lab: play real open-source browser games against an agent with the harness's timing rules.

No Chromium, no GPU: the game runs in Node (lab/labhost.js: vm context + software canvas + virtual clock), this
driver plays the part of gga/game.py: 20 fps, a grid point every 4 frames, a reply takes effect at the next grid
point, a new program replaces the running one, `skip` keeps it, the last state is released 10 s after a program
ends. Tool expansion and validation are the harness's own code (gga.inputs.Inputs.steps, gga.protocol.validate).

    python lab/lab.py --list
    python lab/lab.py --probe all                      # which games load and render here
    python lab/lab.py --agent agent2/agent.py --games roads,radius_raid --minutes 3 --out runs/x

Env: GGA_HARNESS (folder holding gga/), GGA_GAMES (folder holding gga_data/ and pool/), LAB_SHARP (path of the
`sharp` npm module if it is not resolvable; only needed for games that load image files).
"""
from __future__ import annotations

import argparse
import ast
import builtins
import base64
import csv
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
HARNESS = Path(os.environ.get("GGA_HARNESS", HERE.parent.parent / "generalist-gaming-agent"))
GAMES = Path(os.environ.get("GGA_GAMES", HERE.parent.parent / "games_unpacked"))
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
from gga import protocol  # noqa: E402
from gga.inputs import Inputs, schedule  # noqa: E402
from gga.protocol import Action, Observation, normalize_key  # noqa: E402

FPS, CADENCE, WATCHDOG = 20, 4, 200
READER = "globalThis.__ggaGroundTruthRead=()=>{%s};"

try:
    import cv2

    def jpeg(a: np.ndarray, q: int = 85) -> bytes:
        return cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
except Exception:  # pragma: no cover
    import io

    from PIL import Image

    def jpeg(a: np.ndarray, q: int = 85) -> bytes:
        b = io.BytesIO()
        Image.fromarray(a).save(b, "JPEG", quality=q)
        return b.getvalue()


# ---- font atlas -------------------------------------------------------------------------------------------
def ensure_atlas(path: Path) -> Path:
    if path.exists():
        return path
    from PIL import Image, ImageDraw, ImageFont
    size, cell, base = 40, 58, 44

    def find(names):
        for n in names:
            for d in ("", "/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/", "/System/Library/Fonts/Supplemental/",
                      "/usr/share/fonts/truetype/liberation/"):
                try:
                    return ImageFont.truetype(d + n, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    out = {"size": size, "base": base}
    chars = [chr(c) for c in range(32, 127)] + list("°×÷•←↑→↓♥★▲▼◀▶█▓▒░·–—’“”…©€£")
    for face, names in (("regular", ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"]),
                        ("bold", ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"])):
        font = find(names)
        glyphs, x, strips = {}, 0, []
        for ch in chars:
            try:
                l, t, r, b = font.getbbox(ch, anchor="ls")
                adv = font.getlength(ch)
            except Exception:
                l, t, r, b, adv = 0, 0, 0, 0, size * 0.5
            w = max(0, r - l)
            im = Image.new("L", (max(1, w), cell), 0)
            if w > 0:
                ImageDraw.Draw(im).text((-l, base), ch, fill=255, font=font, anchor="ls")
            strips.append(np.asarray(im))
            glyphs[ch] = {"x": x, "w": w, "adv": float(adv), "ox": float(l)}
            x += max(1, w)
        strip = np.concatenate(strips, axis=1)
        out[face] = {"w": int(strip.shape[1]), "h": cell, "glyphs": glyphs, "px": base64.b64encode(strip.tobytes()).decode()}
    path.write_text(json.dumps(out))
    return path


# ---- game registry ----------------------------------------------------------------------------------------
def _hook(path: str, body: str, replace=()) -> dict:
    app = ""
    if body:
        js = READER % body
        app = f"<script>{js}</script>" if path.endswith((".html", ".htm")) else js
    return {"replace": [list(r) for r in replace], "append": app}


def registry() -> dict[str, dict]:
    reg: dict[str, dict] = {}
    base = GAMES / "gga_data"
    p = base / "practice"
    if (p / "games.json").exists():
        g = json.loads((p / "games.json").read_text())
        rd = json.loads((p / "gga_practice" / "readers.json").read_text())
        for gid, v in g["games"].items():
            if gid not in rd:
                continue
            hooks = {h["path"]: _hook(h["path"], h.get("body", ""), h.get("replace", ())) for h in rd[gid]["hooks"]}
            sc = v.get("scoring") or {}
            reg[gid] = dict(id=gid, src="practice", root=str(p / "assets"), entry=v["entry"], genre=v.get("genre", ""),
                            viewport=v.get("viewport") or g.get("default_viewport", [1600, 1000]), description=v["description"],
                            controls=v["controls"], reference=sc.get("reference"), floor=sc.get("floor", 0) or 0, hooks=hooks)
    p = base / "gym"
    if (p / "games.csv").exists():
        rd = json.loads((p / "readers.json").read_text())
        for row in csv.DictReader(open(p / "games.csv", encoding="utf-8")):
            gid = row["game"]
            r = rd.get(gid)
            hooks = {r["path"]: _hook(r["path"], r["js"])} if r else {}
            ref = float(row["reference_score"]) if row.get("reference_score") else None
            fl = float(row["random_score"]) if row.get("random_score") else 0.0
            reg[gid] = dict(id=gid, src="gym", root=str(p / "games"), entry=row["start_file"].split("games/", 1)[-1],
                            genre=row["genre"], viewport=[int(row["width"]), int(row["height"])], description=row["description"],
                            controls=row["controls"], reference=ref, floor=0.0, random=fl, hooks=hooks)
    p = base / "jam"
    if (p / "data" / "extra_games" / "games_extra.json").exists():
        g = json.loads((p / "data" / "extra_games" / "games_extra.json").read_text())
        readers: dict[str, dict] = {}
        src = (p / "tools" / "extra_games.py").read_text()
        env: dict = {}

        def _reader(game_id, path, body, note="", replace=(), html=False, more=()):
            h = {path: _hook(path, body, replace)}
            for mp, mr in more:
                h[mp] = _hook(mp, "", mr)
            readers[game_id] = h

        env["_reader"] = _reader
        for node in ast.parse(src).body:
            try:
                if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Constant, ast.JoinedStr)):
                    exec(compile(ast.Module([node], []), "x", "exec"), env)
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "_reader":
                    exec(compile(ast.Module([node], []), "x", "exec"), env)
            except Exception:
                pass
        for gid, v in g["games"].items():
            cal = v.get("calibration") or {}
            sc = v.get("scoring") or {}
            idle = float(cal.get("idle") or 0.0)
            ref = sc.get("reference") or (cal.get("best_other") if (cal.get("best_other") or 0) > idle else None)
            key = gid if gid not in reg else "jam_" + gid
            reg[key] = dict(id=key, src="jam", root=str(p / "data" / "extra_games"), entry=v["entry"], genre=v.get("genre", ""),
                            viewport=v.get("viewport") or g.get("default_viewport", [1600, 1000]), description=v["description"],
                            controls=v["controls"], reference=ref, floor=idle, hooks=readers.get(gid, {}), trivial=v.get("trivial"))
    # the 12 GitHub classics of kestrel/local_eval/pool.py (sources unzipped from games/gga_pool_src.zip into GGA_GAMES/pool)
    pool_py = Path(os.environ.get("GGA_POOL_PY", HERE.parent.parent / "kestrel" / "local_eval" / "pool.py"))
    if pool_py.is_file() and (GAMES / "pool").is_dir():
        try:
            spec = importlib.util.spec_from_file_location("lab_pool_defs", str(pool_py))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for gid, g in mod.GAMES.items():
                d = GAMES / "pool" / g["repo"].split("/")[1]
                if not (d / g["entry"]).is_file():
                    continue
                hook = g.get("hook") or g["entry"]
                js = g.get("js") or (READER % g["body"] if g.get("body") else "")
                app = f"<script>{js}</script>" if hook.endswith((".html", ".htm")) else js
                key = gid if gid.startswith("pool_") else "pool_" + gid
                reg[key] = dict(id=key, src="pool", root=str(d), entry=g["entry"], genre=g.get("genre", ""), viewport=g.get("viewport") or [1600, 1000],
                                description=g["description"], controls=g["controls"], reference=g.get("reference"), floor=g.get("floor", 0) or 0,
                                hooks={hook: {"replace": [list(r) for r in g.get("replace", [])], "append": app}})
        except Exception as e:  # noqa: BLE001
            print("pool games not loaded:", repr(e)[:200], file=sys.stderr)
    return reg


# ---- driver -----------------------------------------------------------------------------------------------
class LabGame:
    def __init__(self, spec: dict, minutes: float = 10.0, seed: int = 20260927, blind: bool = True, viewport=None):
        self.spec, self.minutes, self.blind = spec, minutes, blind
        self.W, self.H = viewport or spec["viewport"]
        vp = os.environ.get("LAB_VIEWPORT")                       # e.g. 960x600: faster lab runs of 1600x1000 games
        if vp and not viewport and list(spec["viewport"]) == [1600, 1000]:
            self.W, self.H = (int(v) for v in vp.split("x"))
        self.thin = os.environ.get("LAB_THIN", "1") != "0"        # only the grid frame is pictured (obs.frames has 1 entry)
        atlas = ensure_atlas(HERE / "atlas.json")
        cfg = dict(root=spec["root"], entry=spec["entry"], width=self.W, height=self.H, seed=seed, atlas=str(atlas),
                   hooks=spec.get("hooks", {}))
        self._cfg = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(cfg, self._cfg)
        self._cfg.close()
        self.proc = subprocess.Popen(["node", "--experimental-vm-modules", "--no-warnings", str(HERE / "labhost.js"), self._cfg.name],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.frame = 0
        self.keys: list[str] = []
        self.buttons: set[str] = set()
        self.pointer = None
        self.prog: list[tuple[int, dict]] = []
        self.prog_all: list[tuple[int, dict]] = []
        self.prog_end = 0
        self.release_at = None
        self.last_step = None
        self.last_action: dict = {}
        self.errors: list[str] = []
        self.best = None
        self.reader = None
        self.states: dict[str, int] = {}
        self.reloads = 0
        self.dropped = False
        self._inp = Inputs(SimpleNamespace(viewport=(self.W, self.H), frame=0, page=None))
        self.tools = protocol.tools(self.W, self.H)
        self.recent: list[tuple[float, bytes]] = []
        self.raw = None
        self._frames(CADENCE, None)

    # -- node I/O
    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                err = self.proc.stderr.read().decode(errors="ignore")[-2000:]
                raise RuntimeError("lab host died: " + err)
            buf += chunk
        return bytes(buf)

    def _cmd(self, obj: dict) -> dict:
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        self.proc.stdin.flush()
        (n,) = struct.unpack("<I", self._read(4))
        return json.loads(self._read(n))

    def _frames(self, n: int, events) -> None:
        hdr = self._cmd({"op": "frames", "n": n, "events": events, "pix": not self.thin})
        if "fatal" in hdr:
            raise RuntimeError(hdr["fatal"])
        size = self.W * self.H * 3
        k = hdr["nframes"]
        for i in range(k):
            a = np.frombuffer(self._read(size), np.uint8).reshape(self.H, self.W, 3)
            self.raw = a
            self.recent.append(((self.frame + n - (k - 1 - i)) / FPS, jpeg(a)))
        self.frame += n
        self.recent = self.recent[-CADENCE:]
        for e in hdr.get("errors", []):
            if len(self.errors) < 30:
                self.errors.append(e)
        self.best, self.reader = hdr.get("best"), hdr.get("reader")
        for s in hdr.get("states", []):
            self.states[str(s)] = self.states.get(str(s), 0) + 1
        if hdr.get("dropped"):
            self.dropped = True
            self.keys, self.buttons, self.pointer, self.prog, self.prog_all, self.release_at = [], set(), None, [], [], None
        self.reloads = hdr.get("reloads", 0)

    def eval(self, code: str):
        return json.loads(self._cmd({"op": "eval", "code": code})["result"])

    # -- inputs
    def _apply(self, step: dict) -> list[dict]:
        ev = []
        keys = [normalize_key(k) for k in step.get("keys", [])]
        buttons = set(step.get("buttons", []))
        for b in sorted(self.buttons - buttons):
            ev.append({"t": "mu", "b": b})
        if "x" in step and [int(step["x"]), int(step["y"])] != self.pointer:
            self.pointer = [int(step["x"]), int(step["y"])]
            ev.append({"t": "mm", "x": self.pointer[0], "y": self.pointer[1]})
        for k in [k for k in self.keys if k not in keys]:
            ev.append({"t": "ku", "key": k})
        for k in keys:
            if k not in self.keys:
                ev.append({"t": "kd", "key": k})
        for b in sorted(buttons - self.buttons):
            ev.append({"t": "md", "b": b})
        if "wheel" in step:
            ev.append({"t": "wh", "dx": step["wheel"][0], "dy": step["wheel"][1]})
        self.keys, self.buttons = list(dict.fromkeys(keys)), buttons
        return ev

    def step_grid(self) -> None:
        evs = [[] for _ in range(CADENCE)]
        f0 = self.frame
        for i in range(CADENCE):
            f = f0 + i
            while self.prog and self.prog[0][0] <= f:
                evs[i] += self._apply(self.prog.pop(0)[1])
            if self.release_at is not None and not self.prog and f >= self.release_at:
                evs[i] += self._apply({"keys": [], "buttons": []})
                self.release_at = None
        self._frames(CADENCE, evs)

    def install(self, action: Action, think_s: float = 0.0) -> None:
        tool, f0 = action.tool, self.frame + CADENCE
        la = {"tool": tool, "ok": True, "error": None, "received_frame": self.frame, "run_frame": self.frame,
              "wall_latency_s": think_s, "frame": f0}
        if self.dropped:
            la["dropped"] = [{"tool": None, "code": "reload", "reason": protocol.DROPPED["reload"]}]
            self.dropped = False
        self.last_action = la
        if tool == "skip":
            return
        try:
            params = protocol.validate(tool, action.params, self.W, self.H)
            keys, buttons, pointer = list(self.keys), set(self.buttons), self.pointer
            keep = [(s, st) for s, st in self.prog if s < f0]
            for _, st in keep:                                   # the held state at f0
                keys = [normalize_key(k) for k in st.get("keys", [])]
                buttons = set(st.get("buttons", []))
                if "x" in st:
                    pointer = [int(st["x"]), int(st["y"])]
            bk, bb = set(keys), set(buttons)
            if self.prog and self.last_step is not None and len(keep) < len(self.prog):   # a program is cut short
                bk &= {normalize_key(k) for k in self.last_step.get("keys", [])}
                bb &= set(self.last_step.get("buttons", []))
            steps = self._inp.steps(tool, params, baseline=(bk, bb), physical=(set(keys), set(buttons)))
            if len(steps) > protocol.MAX_STEPS:
                raise ValueError("too many steps")
            starts, end, _ = schedule(steps, f0, set(keys), set(buttons), tuple(pointer) if pointer else None)
        except (ValueError, KeyError, TypeError) as e:
            la["ok"], la["error"] = False, str(e)[:300]
            return
        if len(keep) < len(self.prog):
            la["replaced"] = {"tool": "sequence", "released": []}
        self.prog = keep + list(zip(starts, steps))
        self.prog_all = list(zip(starts, steps))
        self.prog_end, self.last_step, self.release_at = end, steps[-1], end + WATCHDOG

    def observe(self) -> Observation:
        total = self.minutes * 60
        info = {"description": self.spec["description"], "controls": self.spec["controls"],
                "remaining_s": max(0.0, total - self.frame / FPS), "width": self.W, "height": self.H, "fps": FPS,
                "grid_frames": CADENCE, "watchdog_frames": WATCHDOG, "max_keys": protocol.MAX_KEYS, "max_steps": protocol.MAX_STEPS}
        if not self.blind:
            info.update(game_id=self.spec["id"], title=self.spec["id"], genre=self.spec.get("genre", ""))
        program = []
        for i, (s, st) in enumerate(self.prog_all):
            e = self.prog_all[i + 1][0] if i + 1 < len(self.prog_all) else (self.release_at or self.prog_end)
            if e > self.frame:
                program.append({"keys": list(st.get("keys", [])), "buttons": list(st.get("buttons", [])), "x": st.get("x"),
                                "y": st.get("y"), "start_frame": s, "end_frame": e})
        return Observation(image=self.recent[-1][1], elapsed_s=self.frame / FPS, info=info, frames=list(self.recent),
                           held={"keys": list(self.keys), "buttons": sorted(self.buttons), "pointer": self.pointer},
                           program_left_s=max(0.0, (self.prog_end - self.frame) / FPS), last_action=dict(self.last_action),
                           frame=self.frame, program=program, history=[])

    def score(self) -> float | None:
        ref, fl = self.spec.get("reference"), self.spec.get("floor", 0) or 0
        if self.best is None or ref is None or ref == fl:
            return None
        return float(min(1.0, max(0.0, (self.best - fl) / (ref - fl))))

    def close(self) -> None:
        try:
            self.proc.stdin.write(b'{"op":"quit"}\n')
            self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        try:
            os.unlink(self._cfg.name)
        except Exception:
            pass


def load_agent(path: str):
    spec = importlib.util.spec_from_file_location("lab_agent_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(mod)
    return mod.Agent()


def play(spec: dict, agent, minutes: float, seed: int = 20260927, blind: bool = True, lag_points: int = 0, viewport=None,
         dump: str | None = None, dump_every: int = 0) -> dict:
    """One episode. lag_points: every reply lands this many grid points late (latency robustness)."""
    g = LabGame(spec, minutes, seed, blind, viewport)
    total = int(minutes * 60 * FPS)
    think, by_min, exc, t0 = [], [], 0, time.time()
    refused = 0
    try:
        obs = g.observe()
        while g.frame < total:
            builtins.__lab_reader__ = g.reader               # test-only side channel (ATLAS oracle meter)
            t = time.perf_counter()
            try:
                a = agent.step(obs, g.tools)
                if not isinstance(a, Action):
                    a = Action("skip", {})
            except Exception as e:                                  # the harness plays skip
                exc += 1
                if exc <= 3:
                    g.errors.append("agent exception: " + repr(e)[:300])
                a = Action("skip", {})
            dt = time.perf_counter() - t
            think.append(dt)
            for _ in range(lag_points):
                g.step_grid()
            g.install(a, dt)
            if not g.last_action.get("ok", True):
                refused += 1
            g.step_grid()
            if dump and dump_every and (g.frame // CADENCE) % dump_every == 0:
                Path(dump).mkdir(parents=True, exist_ok=True)
                (Path(dump) / f"{g.frame:06d}.jpg").write_bytes(g.recent[-1][1])
            while len(by_min) < g.frame // (60 * FPS):
                by_min.append(g.best)
            obs = g.observe()
        th = np.array(think) * 1000 if think else np.zeros(1)
        extra = {}
        try:                                                     # lab convenience: the agent's own end-of-game summary
            if getattr(agent, "pf", None) is not None:
                agent.pf.end(agent.pf.ctx.t, "game end")
                agent.pf.settle(agent.pf.ctx.t, force=True)
                extra["atlas"] = agent.pf.summary()
        except Exception:  # noqa: BLE001
            pass
        return dict(**extra, game=spec["id"], src=spec["src"], genre=spec.get("genre"), minutes=minutes, raw_best=g.best, score=g.score(),
                    reference=spec.get("reference"), floor=spec.get("floor"), best_by_minute=by_min, steps=len(think),
                    think_ms_p50=float(np.percentile(th, 50)), think_ms_p95=float(np.percentile(th, 95)), think_ms_max=float(th.max()),
                    on_time=float((th <= 150).mean()), agent_exceptions=exc, refused=refused, states=g.states, reloads=g.reloads,
                    errors=g.errors[:6], wall_s=round(time.time() - t0, 1))
    finally:
        g.close()


def probe(spec: dict, frames: int = 240, outdir: str | None = None) -> dict:
    """Does the game load, render and react here? Idle, then random keys and clicks."""
    rng = np.random.default_rng(0)
    try:
        g = LabGame(spec, 1.0)
    except Exception as e:
        return dict(game=spec["id"], ok=False, why="load: " + str(e)[:200])
    try:
        g._frames(40, None)
        a0 = g.raw.copy()
        keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "z", "x", "w", "a", "s", "d"]
        diffs = []
        for i in range(frames // CADENCE):
            r = rng.random()
            if r < 0.5:
                act = Action("press_key", {"key": keys[int(rng.integers(len(keys)))], "hold_ms": 150})
            elif r < 0.8:
                act = Action("click", {"x": int(rng.integers(g.W)), "y": int(rng.integers(g.H))})
            else:
                act = Action("click", {"x": g.W // 2, "y": g.H // 2})
            prev = g.raw
            g.install(act)
            g.step_grid()
            diffs.append(float(np.abs(g.raw.astype(np.int16) - prev.astype(np.int16)).mean()))
        a1 = g.raw
        colors = len(np.unique(a1.reshape(-1, 3)[::97], axis=0))
        if outdir:
            Path(outdir).mkdir(parents=True, exist_ok=True)
            (Path(outdir) / f"{spec['id']}.jpg").write_bytes(jpeg(a1, 80))
        ok = colors >= 2 and (max(diffs) > 0.05 or colors >= 12)
        return dict(game=spec["id"], src=spec["src"], ok=bool(ok), colors=colors, motion=round(float(np.mean(diffs)), 3), reader=g.reader,
                    best=g.best, states=g.states, errors=len(g.errors), first_error=(g.errors[0][:160] if g.errors else ""),
                    changed=round(float(np.abs(a1.astype(np.int16) - a0.astype(np.int16)).mean()), 2))
    except Exception as e:
        return dict(game=spec["id"], ok=False, why="run: " + str(e)[:200])
    finally:
        g.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--probe")
    ap.add_argument("--agent")
    ap.add_argument("--games", default="")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--out")
    ap.add_argument("--lag", type=int, default=0)
    ap.add_argument("--dump-every", type=int, default=0)
    ap.add_argument("--open", action="store_true", help="pass game_id/title/genre like the 4 sample games")
    a = ap.parse_args()
    reg = registry()
    if a.list:
        for k, v in reg.items():
            print(f"{k:28s} {v['src']:8s} {v['genre']:14s} ref={v.get('reference')} floor={v.get('floor')}")
        return
    if a.probe:
        ids = list(reg) if a.probe == "all" else a.probe.split(",")
        for gid in ids:
            print(json.dumps(probe(reg[gid], outdir=a.out)), flush=True)
        return
    agent = load_agent(a.agent)
    res = []
    for gid in a.games.split(","):
        r = play(reg[gid], agent, a.minutes, blind=not a.open, lag_points=a.lag, dump=(a.out and str(Path(a.out) / gid)), dump_every=a.dump_every)
        res.append(r)
        print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
