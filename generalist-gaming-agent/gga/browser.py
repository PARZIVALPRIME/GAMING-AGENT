"""One Chromium session running one game in lockstep (gga/lockstep.py).

Async Playwright drives a headed browser (run the process under xvfb-run, or
set GGA_HEADLESS=1). Assets are served from the local bundle over loopback
HTTP: no network, and no bundle means no episode. Files a game's score Reader
pins are served instrumented (gga/state.py), so the page can report the score
from its own state.

Observations come from Chromium's compositor screencast: once the episode
clock starts, frames run one at a time and each keeps its own timestamped
picture (gga/game.py publishes them per grid point). Actions are input
programs (gga/inputs.py) run on the game clock.

Hardening: a crashed Chromium is relaunched (headless if the crash took Xvfb
with it), navigation off the game page is undone by the driver at the next
grid point (which drops the running program) and pages it opens are closed,
the last good frame is served when capture fails, and action params are
bounded. A game's request for fullscreen does nothing (NO_FULLSCREEN_JS).

Every document the harness serves (the game page, its iframes, the page of a
relaunch) is seeded before any of its scripts runs: Math.random, and
crypto.getRandomValues/randomUUID from a separate stream, so how much one
consumes never shifts the other. The seed is GGA_SEED (an integer, used mod
2**32), else DEFAULT_SEED. It is read once per GameBrowser, and a gateway
subprocess inherits it, so every episode of a run gets the same value. The
default is public. Engine RNGs seeded from a clock are pinned by their game's
Reader. Web Workers and worklets are not seeded.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import io
import json
import logging
import os
import re
import secrets
import socket
import sys
import threading
import time
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from .inputs import Inputs, navigating
from . import lockstep as ls
from .protocol import LOAD_SETTLE_S, EpisodeEnded
from .spec import ASSETS, REPO, GameSpec
from .state import OBSERVER_JS, READ_JS, Reader, instrument, validate

CHROMIUM_ARGS = [
    "--disable-blink-features=AutomationControlled",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    # software WebGL/WebGPU under Xvfb; some engines need an adapter
    "--enable-gpu",
    "--enable-webgl",
    "--use-gl=angle",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    # Requests reach 127.0.0.1 only: any other address goes to a proxy on a closed port,
    # whatever proxy the environment sets, and the loopback hosts that bypass proxies
    # (localhost, [::1], 127.0.0.2) fail to resolve, as every DNS lookup does.
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
    "--proxy-server=http://127.0.0.1:9",
    # WebRTC sends STUN over UDP to IP literals past both. With UDP allowed only through
    # a proxy (an HTTP proxy carries none), a page gathers no ICE candidates. Headed
    # Chrome reads only the first switch, the headless shell only the second.
    "--webrtc-ip-handling-policy=disable_non_proxied_udp",
    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
]
# Headless on Linux with no X display to reach: ANGLE's default GL backend (GLX)
# cannot start, so Chromium falls back to SwiftShader (Vulkan), which loses most
# games' WebGL context (blarglike and cavebots among them; its GPU process
# crashes), or, when DISPLAY names a server that is gone (the headless relaunch
# after Xvfb died), to no WebGL at all. ANGLE on the system's EGL renders with the
# same Mesa llvmpipe as headed; with no usable EGL, Chromium falls back exactly as
# before. A reachable display keeps the default: GLX there needs no EGL. Headed
# launches never add these.
NO_DISPLAY_ARGS = ["--use-angle=gl-egl"]
# glvnd tries a GPU driver's EGL before Mesa's (NVIDIA's 10_nvidia.json sorts
# first), which would render the game on the GPU the model uses, and faster than
# headed's llvmpipe. With NO_DISPLAY_ARGS, Chromium gets Mesa's EGL alone when its
# vendor file is there and nobody chose an EGL vendor (chromium_env).
MESA_EGL_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
EGL_VENDOR_VARS = ("__EGL_VENDOR_LIBRARY_FILENAMES", "__EGL_VENDOR_LIBRARY_DIRS")
_egl_warned = False                    # chromium_env has said Mesa's vendor file is missing
X11_SOCKET = "/tmp/.X11-unix/X%s"
LOAD_HOLD_S = 15.0                     # episode start: navigation to the render check, whatever the load event's timing
LOAD_MAX_S = 45.0
READ_TIMEOUT_S = 5.0
CLOSE_TIMEOUT_S = 10.0                 # let video/context flush, but never forever
FRAME_HANG_S = 60.0                    # a _frame_eval call not done in this long: the page hung, handled as a crash
GL_LOST_FRAMES = 20                    # this many frames with a WebGL context lost and a still picture: relaunched
PICTURE_WAIT_S = 5.0                   # every frame draws (gga/lockstep.py tick), so a frame
                                       # waits this long for its picture, then shows the previous one (late)
PICTURE_SLOW_S = 1.0                   # a picture later than this is slow, and the wait after a late one
LATE_FRAMES = 32                       # frames after a late picture that wait only PICTURE_SLOW_S
PICTURE_QUIET_S = 0.02                 # no newer screencast frame for this long: it is the last
RECENT_KEPT = 2 * ls.CADENCE           # the latest frames' pictures, always kept (the observation's `frames`)
HISTORY_KEPT = 32                      # at most this many older pictures since the handout, evenly spaced


DEFAULT_SEED = 20260927                # public: see the module docstring
SEED_ENV = "GGA_SEED"
CRYPTO_SEED_XOR = 0x9E3779B9          # the crypto stream's seed is seed ^ this

# mulberry32 streams: Math.random as before (same values for the same seed),
# crypto from its own. The browser's own getRandomValues/randomUUID runs first
# and keeps its errors (receiver, integer array type, 65536 bytes) before any
# byte is drawn; the seeded bytes then overwrite its output.
SEED_JS = r"""(() => {
  const stream = s => () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let v = Math.imul(s ^ (s >>> 15), s | 1);
    v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
    return (v ^ (v >>> 14)) >>> 0; };
  const seed = %(seed)d, next = stream(seed), bytes = stream((seed ^ %(xor)d) >>> 0);
  Object.defineProperty(globalThis, '__ggaSeed', {value: seed});
  Math.random = function random() { return next() / 4294967296; };
  const C = globalThis.Crypto && Crypto.prototype;
  if (!C || typeof C.getRandomValues !== 'function') return;
  const fill = b => {
    for (let i = 0; i < b.length; i += 4) {
      const v = bytes();
      for (let j = 0; j < 4 && i + j < b.length; j++) b[i + j] = (v >>> (8 * j)) & 255; } };
  const get = C.getRandomValues, uuid = C.randomUUID;
  C.getRandomValues = function getRandomValues(array) {
    get.call(this, array);
    fill(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    return array; };
  if (typeof uuid === 'function') C.randomUUID = function randomUUID() {
    uuid.call(this);
    const b = new Uint8Array(16);
    fill(b);
    b[6] = (b[6] & 15) | 64; b[8] = (b[8] & 63) | 128;        // version 4, RFC 4122 variant
    const h = Array.from(b, x => x.toString(16).padStart(2, '0')).join('');
    return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`; };
})();"""


def _x_display_reachable() -> bool:
    """Whether DISPLAY names an X server that accepts a connection. A display on
    another host (ssh forwarding) is taken as reachable: Chromium keeps its default."""
    display = os.environ.get("DISPLAY", "")
    local = re.fullmatch(r"(?:unix)?:(\d+)(?:\.\d+)?", display)
    if not local:
        return bool(display)
    path = X11_SOCKET % local.group(1)
    for address in ("\0" + path, path):           # the abstract socket, then the file
        try:                                      # (no free descriptor counts as unreachable too)
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(1.0)
                sock.connect(address)
                return True
        except OSError:
            pass
    return False


def chromium_args(headless: bool) -> list[str]:
    """CHROMIUM_ARGS, exactly, for headed launches (Xvfb) and headless ones that
    can reach an X display; other headless launches on Linux add NO_DISPLAY_ARGS."""
    if headless and sys.platform.startswith("linux") and not _x_display_reachable():
        return CHROMIUM_ARGS + NO_DISPLAY_ARGS
    return list(CHROMIUM_ARGS)


def chromium_env(args: list[str]) -> dict[str, str] | None:
    """Chromium's environment for a launch with NO_DISPLAY_ARGS: ours, with EGL
    pinned to Mesa's vendor file if it exists and no EGL_VENDOR_VARS is set. None
    otherwise: Chromium inherits ours, as before (a missing file is said once a process)."""
    global _egl_warned
    if NO_DISPLAY_ARGS[0] not in args or any(name in os.environ for name in EGL_VENDOR_VARS):
        return None
    if not os.path.isfile(MESA_EGL_VENDOR):
        if not _egl_warned:
            _egl_warned = True
            print(f"{MESA_EGL_VENDOR} is missing: Chromium uses the system's EGL", file=sys.stderr, flush=True)
        return None
    return {**os.environ, "__EGL_VENDOR_LIBRARY_FILENAMES": MESA_EGL_VENDOR}


def page_seed() -> int:
    """The page seed for this process, mod 2**32: GGA_SEED, else DEFAULT_SEED. A
    value that is not an integer is an error: a secret seed must never fall back
    silently. Errors never echo the value (it may be the secret one)."""
    if SEED_ENV not in os.environ:
        return DEFAULT_SEED
    try:
        return int(os.environ[SEED_ENV].strip()) & 0xFFFFFFFF
    except ValueError:
        raise ValueError(f"{SEED_ENV} must be an integer") from None


def _seed_script(seed: int) -> str:
    return SEED_JS % {"seed": seed & 0xFFFFFFFF, "xor": CRYPTO_SEED_XOR}


# A canvas in fullscreen gets a screencast picture only every other frame (each
# missing one waits PICTURE_WAIT_S): a fullscreen request resolves and does nothing.
# It then fires the change event with no fullscreen element, as an exit would, so
# a game undoes what it did for fullscreen (resizing the canvas, say).
NO_FULLSCREEN_JS = r"""(() => {
  const none = change => function () {
    queueMicrotask(() => this.dispatchEvent(new Event(change, {bubbles: true, composed: true})));
    return Promise.resolve();
  };
  for (const [P, names] of [
      [Element.prototype, ['requestFullscreen', 'webkitRequestFullscreen', 'webkitRequestFullScreen']],
      [globalThis.HTMLVideoElement && HTMLVideoElement.prototype, ['webkitEnterFullscreen', 'webkitEnterFullScreen']]])
    for (const name of names) if (P && typeof P[name] === 'function')
      P[name] = none(name.startsWith('webkit') ? 'webkitfullscreenchange' : 'fullscreenchange');
})();"""


def _blank(image: bytes) -> bool:
    """True for a near-uniform very dark/bright frame (nothing rendered)."""
    from PIL import Image, ImageStat
    stat = ImageStat.Stat(Image.open(io.BytesIO(image)).convert("L"))
    return stat.stddev[0] < 5.0 and not 10.0 < stat.mean[0] < 245.0


def _page_key(url: str) -> tuple[str, str, str]:
    parts = urlsplit(url)                 # ignore query/fragment (SPA routing)
    return parts.scheme, parts.netloc, parts.path


def _style_script(css: str) -> str:
    """An init script that styles the top document before any of its own scripts
    run. An adopted stylesheet needs no element yet (the script can run before
    <html> exists) and cascades after the page's own stylesheets."""
    return ("(() => { if (window.top !== window) return;"
            " const sheet = new CSSStyleSheet(); sheet.replaceSync(%s);"
            " document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet]; })();" % json.dumps(css))


def picture_kept(f: int, newest: int, handed: int) -> bool:
    """Whether frame f's picture is kept (newest the latest frame, handed the last one handed
    out, counted alike): only frames after the handout; the last RECENT_KEPT all, and of the
    older ones every stride-th from the first after the handout, the stride doubling so that at
    most HISTORY_KEPT stay, whatever the reply's length. A frame dropped is never needed again:
    a doubled stride keeps a subset. history spreads its frames over these (gga/game.py)."""
    if f <= handed:
        return False
    if f > newest - RECENT_KEPT:
        return True
    stride = 1
    while (newest - handed) // stride > HISTORY_KEPT:
        stride *= 2
    return (f - handed - 1) % stride == 0


def _kill_driver(pw: Any) -> None:
    """After a close that outran its bound: Playwright's driver process goes, and the Chromium
    it started goes with it (its control pipe closes), so a wedged browser does not outlive the
    game. The handle is private to Playwright, pinned in requirements.txt."""
    with contextlib.suppress(Exception):
        pw._impl_obj._connection._transport._proc.kill()


def _close_popup(page: Any) -> None:
    """Close a page the game or the agent opened beside the game's own."""
    task = asyncio.ensure_future(page.close())
    task.add_done_callback(lambda f: f.cancelled() or f.exception())


class _AssetHandler(SimpleHTTPRequestHandler):
    """Serves the bundle to the game's own page, under a path only the run knows
    (loopback is shared with whatever else runs on the machine), listing nothing;
    a Reader's instrumented files come from memory."""

    def __init__(self, *args: Any, patched: dict[str, bytes], token: str, **kwargs: Any):
        self.patched, self.token = patched, token
        super().__init__(*args, **kwargs)

    def log_message(self, *args: Any) -> None:
        pass

    def list_directory(self, path: Any) -> None:
        self.send_error(404)

    def _admit(self) -> bool:
        if self.path.startswith(f"/{self.token}/"):
            return True
        self.send_error(404)
        return False

    def translate_path(self, path: str) -> str:
        return super().translate_path(path.removeprefix(f"/{self.token}"))

    def do_HEAD(self) -> None:
        if self._admit():
            super().do_HEAD()

    def do_GET(self) -> None:
        if not self._admit():
            return
        path = unquote(urlsplit(self.path).path).removeprefix(f"/{self.token}")
        body = self.patched.get(path.lstrip("/"))
        if body is None:
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(path))   # not ".js?cachebust=1"
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve_assets(patched: dict[str, bytes], token: str) -> tuple[ThreadingHTTPServer, int]:
    handler = functools.partial(_AssetHandler, directory=str(ASSETS), patched=patched, token=token)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


class OffGame(RuntimeError):
    """The page has navigated off the game (a link, an external page)."""


class GameBrowser:
    def __init__(self, spec: GameSpec, video_dir: str | None = None, reader: Reader | None = None):
        self.spec, self.video_dir, self.reader = spec, video_dir, reader
        self._vframes = 0                 # virtual frames run, every page of the episode
        self._vstart = 0                  # _vframes when the episode clock started
        self.seed = page_seed()           # one value for every launch of this episode
        self._pause_script: str | None = None    # the in-game pause policy's init script
        self.inputs = Inputs(self)
        self._headless = os.environ.get("GGA_HEADLESS") == "1"
        self._last: tuple[float, bytes] | None = None    # (elapsed s, jpeg)
        # once the episode clock starts (gga/game.py): run frames one at a time and keep
        # each frame's own screencast picture, numbered, for the observation (frame_pictures())
        self.pictured = False
        self.halt = False                 # the wall-time cap or stop() has ended the episode
        self.frame_limit: int | None = None   # the budget's last episode frame; none runs past it
                                              # (frames run one at a time there), and once it has run
                                              # no program step is sent (gga/inputs.py)
        self._shots: deque = deque(maxlen=64)   # (screencast timestamp ms, jpeg)
        self._shot: asyncio.Event | None = None   # set on each screencast frame
        self._pictures: dict[int, bytes] = {}   # episode frame number -> its picture
        self.handed = 0                         # the episode frame last handed out (gga/game.py)
        self._shot_at = 0.0                     # when the last screencast frame arrived
        self._ended: dict[int, float] = {}       # episode frame number -> when its work ended (epoch ms)
        self._late: int | None = None            # the last frame whose picture never came
        self._gl_lost = 0                        # frames in a row with a WebGL context lost and a still picture
        self.picture_stats = {"drawn": 0, "slow": 0, "late": 0}
        self.environment: dict[str, Any] = {}     # what renders the game (render_stats), set at launch
        self._env_task: asyncio.Future | None = None   # _environment's query, held while it runs
        self._cdp = None
        self._pw = self._browser = self._ctx = self._page = None
        self._loaded = False              # the game has loaded in this page (about:blank before it is no leaving)
        self._relaunch: asyncio.Future | None = None
        self._closing = self._closed = False
        self._holding = False             # inside start(): the episode's first load
        self._video_path: str | None = None
        self._t0 = time.monotonic()
        self._video_t0 = self._t0

    @property
    def video_start_s(self) -> float:
        """Episode time at which the current recording segment began: negative
        normally (recording starts before the clock, during loading), positive
        after a mid-episode relaunch."""
        return self._video_t0 - self._t0

    # -- what the input executor needs from its host ---------------------------
    @property
    def page(self) -> Any:
        return self._page

    @property
    def viewport(self) -> tuple[int, int]:
        return self.spec.viewport

    @property
    def frame(self) -> int:
        """Virtual frames run so far this episode, across relaunches."""
        return self._vframes

    @property
    def episode_frame(self) -> int:
        """Frames since the episode clock started (frame 0)."""
        return self._vframes - self._vstart

    @property
    def alive(self) -> bool:
        """The browser session is up (the lifecycle listeners drop it at once)."""
        return self._cdp is not None

    def off_game(self) -> bool:
        """The page, alive, is somewhere other than the game (no round trip),
        about:blank included once the game has loaded in it (a new page starts
        there); a browser that died is not off the game but crashed."""
        page = self._page
        url = page.url if page is not None and self.alive else None
        if not url or (url == "about:blank" and not self._loaded):
            return False
        return _page_key(url) != _page_key(self._url)

    def elapsed(self) -> float:
        """Game seconds since the episode started: the frames run since the clock started."""
        return (self._vframes - self._vstart) / ls.FPS

    async def run_frames(self, n: int) -> None:
        """Let the game compute exactly n more frames, and wait for them.
        After halt (the wall-time cap) no more frames run, nor past frame_limit
        (a relaunch or reload near the end of the budget)."""
        while n > 0:
            if self.halt:
                raise EpisodeEnded("the episode's wall time ran out")
            if self.frame_limit is not None and self.episode_frame >= self.frame_limit:
                raise EpisodeEnded("the episode's budget ran out")
            if self._page is None or self._cdp is None:
                raise RuntimeError("browser session lost")
            if self.pictured:
                await self._run_pictured_frame()
                n -= 1
                continue
            step = min(n, ls.FPS)         # at most a second at a time, so a halt lands soon
            await self._frame_eval("n => globalThis.__ggaLockstep.run(n)", step)
            self._vframes += step
            n -= step

    async def _frame_eval(self, js: str, arg: Any = None) -> Any:
        """Run lockstep frames in the page. A navigation (a game reloading
        itself) destroys the page's context mid-call: the frames then run in
        the new document once it has loaded, instead of the game freezing.
        A call not done within FRAME_HANG_S fails as a crash does, a load's batches
        too (up to a second of frames each; the slowest measured took about 20 s)."""
        for attempt in range(3):
            try:
                return await asyncio.wait_for(self._page.evaluate(js, arg), FRAME_HANG_S)
            except TimeoutError:
                raise RuntimeError(f"page crash: no frames ran within {FRAME_HANG_S:g} s") from None
            except Exception as exc:
                if self.off_game():
                    raise OffGame(f"the page navigated off the game, to {self._page.url}") from exc
                if attempt == 2 or not navigating(exc):
                    raise
                await self._page.wait_for_load_state("load", timeout=60_000)
                if self.off_game():
                    raise OffGame(f"the page navigated off the game, to {self._page.url}") from exc

    async def _run_pictured_frame(self) -> None:
        """One frame, then its picture. Chrome draws a frame's picture
        after the frame's work ends (gga/lockstep.py stamps that moment), so a
        screencast frame stamped between this frame's end and the next one's
        shows it, and every frame draws one (the lockstep tick). The next frame
        waits for the first; when it ends, the last one in between is kept (Chrome can
        still be finishing the previous picture right after a frame ends). A slow
        draw is waited for (_picture_wait): a frame whose picture never comes
        shows the previous frame's (late)."""
        ended = await self._frame_eval(
            "() => { const L = globalThis.__ggaLockstep; L.tick(true);"
            " return L.run(1).then(f => [L.stamps(f)[0], L.lost ? L.lost() : 0]); }")
        ended, lost = ended if isinstance(ended, list) else (ended, 0)
        self._vframes += 1
        frame = self._vframes
        self._ended[frame] = ended
        started = time.monotonic()
        fresh = await self._shots_after(ended, quiet=False, wait_s=self._picture_wait(frame))
        slow = time.monotonic() - started > PICTURE_SLOW_S
        previous = self._ended.get(frame - 1)
        if previous is not None:          # the previous frame's picture: its window has closed, and
            # with this frame's first screencast frame in, every one stamped before it has arrived
            shown = [jpeg for stamp, jpeg in self._shots if previous <= stamp < ended]
            if shown:
                self._pictures[frame - 1] = shown[-1]
        if not fresh:
            self._late = frame
        self.picture_stats["late" if not fresh else "slow" if slow else "drawn"] += 1
        picture = fresh[0] if fresh else (
            self._pictures.get(frame - 1) or (self._last[1] if self._last else None))
        if picture is not None:
            self._pictures[frame] = picture
        # a WebGL context lost and the picture unchanged (a late one shows the previous): compared only then
        still = lost and picture is not None and picture == self._pictures.get(frame - 1)
        self._gl_lost = self._gl_lost + 1 if still else 0
        handed = self._vstart + self.handed
        for old in [f for f in self._pictures if not picture_kept(f, frame, handed)]:
            del self._pictures[old]
            self._ended.pop(old, None)
        if self._gl_lost >= GL_LOST_FRAMES:      # a GPU process crash: crashed() matches, the driver relaunches
            self._gl_lost = 0
            raise RuntimeError("browser session lost: the game's WebGL context was lost")

    def _picture_wait(self, frame: int) -> float:
        """How long frame `frame` waits for its picture: PICTURE_WAIT_S, or only
        PICTURE_SLOW_S within LATE_FRAMES of a picture that never came, so a
        page that stops drawing costs little."""
        recent = self._late is not None and frame - self._late <= LATE_FRAMES
        return PICTURE_SLOW_S if recent else PICTURE_WAIT_S

    async def _shots_after(self, stamp_ms: float, quiet: bool, wait_s: float) -> list[bytes]:
        """Screencast frames stamped at or after stamp_ms: the first to come,
        or with `quiet`, all of them once none has come for PICTURE_QUIET_S;
        [] after wait_s without any."""
        if self._shot is None:
            self._shot = asyncio.Event()
        start = time.monotonic()
        while True:
            fresh = [jpeg for stamp, jpeg in self._shots if stamp >= stamp_ms]
            now = time.monotonic()
            until = start + wait_s
            if fresh:
                if not quiet:
                    return fresh
                until = min(until, self._shot_at + PICTURE_QUIET_S)
            if now >= until:
                return fresh
            self._shot.clear()
            try:
                await asyncio.wait_for(self._shot.wait(), until - now)
            except asyncio.TimeoutError:
                pass

    async def begin_pictures(self) -> None:
        """Before the first pictured frame: let pictures of earlier frames,
        which a slow game may still be drawing, arrive first (an idle page
        sends none, so this waits only PICTURE_SLOW_S)."""
        await self._shots_after(0.0, quiet=True, wait_s=PICTURE_SLOW_S)

    async def settle_picture(self) -> None:
        """At a grid point: the current frame's picture is about to
        be published, so wait until the screencast has gone quiet and keep the
        last screencast frame since the frame ended."""
        ended = self._ended.get(self._vframes)
        if ended is None:
            return
        fresh = await self._shots_after(ended, quiet=True, wait_s=self._picture_wait(self._vframes))
        if fresh:
            self._pictures[self._vframes] = fresh[-1]

    def frame_pictures(self, count: int, upto: int | None = None) -> list[tuple[int, float, bytes]]:
        """The pictures of the `count` frames up to frame `upto` (default
        the latest) as (frame, elapsed s, jpeg), oldest first; frame numbers count
        from the episode start."""
        last = self._vframes if upto is None else upto
        out = []
        for f in range(last - count + 1, last + 1):
            picture = self._pictures.get(f)
            if picture is not None and f > self._vstart:
                out.append((f - self._vstart, (f - self._vstart) / ls.FPS, picture))
        return out

    async def recover(self) -> None:
        """Relaunch Chromium after a crash; the game restarts from its start.
        Callers arriving during a relaunch wait for that one.
        """
        if self._closing or self._closed:
            raise RuntimeError("browser is closing")
        if self._relaunch is None or self._relaunch.done():
            self._relaunch = asyncio.ensure_future(self._relaunch_browser())
            self._relaunch.add_done_callback(lambda f: f.cancelled() or f.exception())
        await asyncio.shield(self._relaunch)

    async def _close_one(self, closer: Any) -> bool:
        """Best-effort bounded close for one Playwright resource; False if it outran the bound."""
        if closer is None:
            return True
        task = asyncio.ensure_future(closer())
        try:
            done, _ = await asyncio.wait({task}, timeout=CLOSE_TIMEOUT_S)
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(lambda f: f.cancelled() or f.exception())
            raise
        if not done:
            # wait_for() waits for a cancellation-suppressing coroutine and
            # therefore is not a hard bound. Leave that close task detached;
            # Playwright may still finish it, but teardown can make progress.
            task.cancel()
            task.add_done_callback(lambda f: f.cancelled() or f.exception())
            await asyncio.sleep(0)        # deliver cancellation before loop shutdown
            return False
        try:
            task.result()
        except Exception:
            pass
        return True

    async def _teardown_runtime(self) -> None:
        """Invalidate and close one complete or partial Playwright attempt.

        Once resource references are detached, a shielded cleanup owns them.
        If a relaunch is cancelled, cleanup still settles before cancellation
        propagates, so a browser/driver cannot be orphaned between attempts.
        """
        self._cdp = None
        ctx, browser, pw = self._ctx, self._browser, self._pw
        self._ctx = self._browser = self._pw = self._page = None

        async def cleanup() -> None:
            for closer in (getattr(ctx, "close", None), getattr(browser, "close", None),
                           getattr(pw, "stop", None)):
                if not await self._close_one(closer):
                    _kill_driver(pw)  # what is left to close then fails at once

        task = asyncio.ensure_future(cleanup())
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        if not task.cancelled():
            task.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _relaunch_browser(self) -> None:
        self.inputs.reset()               # held inputs died with the browser
        await self._teardown_runtime()
        if self._closing:
            raise RuntimeError("browser is closing")
        try:
            await self._launch()
        except EpisodeEnded:              # the wall-time cap (halt): no second launch
            await self._teardown_runtime()
            raise
        except Exception:
            # Keep this explicit even though the built-in _launch cleans its
            # own partial attempt; alternate launchers and future refactors
            # must satisfy the same headed-to-headless boundary.
            await self._teardown_runtime()
            if self._headless or self._closing:
                raise
            # A hard crash can take Xvfb with it; headless still renders
            # (chromium_args: ANGLE on EGL when the display is gone).
            # _launch() has already discarded every partial headed resource.
            self._headless = True
            await self._launch()

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        if not self.spec.entry_path.is_file():
            raise FileNotFoundError(f"missing game bundle: {self.spec.entry_path}")
        reader = self.reader
        if reader:
            # per-game code, imported only for a game with a reader: a package
            # whose readers are withheld still imports and runs
            from .readers.pause import pause_input_script, without_pause
            reader, self._pause_script = without_pause(reader), pause_input_script(self.spec.id)
        patched = instrument(reader, ASSETS) if reader else {}   # fails closed
        token = secrets.token_hex(16)
        self._assets_server, port = _serve_assets(patched, token)
        self._url = f"http://127.0.0.1:{port}/{token}/{quote(self.spec.entry)}"
        self._holding = True              # the first load waits LOAD_HOLD_S, off the episode clock
        try:
            try:
                await self._launch()
            except EpisodeEnded:          # the wall-time cap (halt): no second launch
                raise
            except Exception as exc:
                # Xvfb died earlier in this process: headless still renders, as for a
                # relaunch. With a display that answers, the failure stands.
                if (self._headless or self._closing or not sys.platform.startswith("linux")
                        or _x_display_reachable()):
                    raise
                print(f"{self.spec.id}: headed launch failed with no X display ({exc!r:.120}); "
                      "launching headless", file=sys.stderr, flush=True)
                await self._teardown_runtime()
                self._headless = True
                await self._launch()
        except BaseException:
            self._assets_server.shutdown()
            self._assets_server.server_close()
            raise
        finally:
            self._holding = False
        self._start_clock()

    def _start_clock(self) -> None:
        """The episode starts now: frames captured during loading are rebased."""
        self._t0 = time.monotonic()
        self._vstart = self._vframes
        self._last = (0.0, self._last[1])

    async def _environment(self, browser: Any) -> None:
        """What renders the game, for render_stats: headed (Xvfb, usually Mesa
        llvmpipe) or headless (chromium_args: Mesa llvmpipe through EGL or the
        display's GLX, else SwiftShader), and the GL renderer Chrome picked.
        Asked of the browser, not the page, while the game loads (a loaded
        machine can take seconds to answer); never fails or delays a launch.
        Filled in as the answers arrive."""
        env: dict[str, Any] = {"headless": self._headless}
        self.environment, cdp = env, None
        try:
            env["browser"] = browser.version
            cdp = await browser.new_browser_cdp_session()
            gpu = (await cdp.send("SystemInfo.getInfo"))["gpu"]
            env["gl_renderer"] = gpu.get("auxAttributes", {}).get("glRenderer")
            env["webgl"] = gpu.get("featureStatus", {}).get("webgl")
        except Exception as exc:
            env["gl_renderer"] = f"unknown ({type(exc).__name__})"
        finally:
            if cdp is not None:
                with contextlib.suppress(Exception):
                    await cdp.detach()

    async def _launch(self) -> None:
        """(Re)create the Playwright driver, browser, context, page, and feeds."""
        previous_last = self._last
        w, h = self.spec.viewport
        from playwright.async_api import async_playwright
        if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ:
            pinned = REPO / "models" / "ms-playwright"
            try:
                available = pinned.exists()
            except OSError:
                # This optional pin may link to another user's private cache.
                # Let Playwright use its normal cache when we cannot inspect it.
                available = False
            if available:
                os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(pinned))
        try:
            self._pw = await async_playwright().start()
            args = chromium_args(self._headless)
            self._browser = await self._pw.chromium.launch(
                headless=self._headless, args=args, env=chromium_env(args))
            self._env_task = asyncio.ensure_future(self._environment(self._browser))
            record = ({"record_video_dir": self.video_dir,
                       "record_video_size": {"width": w, "height": h}}
                      if self.video_dir else {})
            self._ctx = await self._browser.new_context(   # one zone and language on every host
                viewport={"width": w, "height": h}, device_scale_factor=1,
                timezone_id="UTC", locale="en-US", **record)
            await self._ctx.add_init_script(ls.lockstep_script())   # first: every later script sees it
            await self._ctx.add_init_script(_seed_script(self.seed))
            await self._ctx.add_init_script(NO_FULLSCREEN_JS)
            # Styled before the game's scripts run, without scrollbars: restyled after load, a game
            # hears of its new size in wall time (resize observers), and some runs laid out the
            # screen differently (cavebots). A full-viewport game is restyled after load (_load).
            if not self.spec.full_viewport:   # (!important: before the page's own stylesheets)
                await self._ctx.add_init_script(_style_script(
                    self.CANVAS_CSS % " !important" + " " + self.NO_SCROLL_CSS))
            if self.reader:
                await self._ctx.add_init_script(OBSERVER_JS)
            if self._pause_script:
                await self._ctx.add_init_script(self._pause_script)
            self._page, self._loaded = await self._ctx.new_page(), False
            # A link or window.open (popups are not blocked) would otherwise
            # render and record beside the game until the episode ends.
            game = self._page
            self._ctx.on("page", lambda page: page is game or _close_popup(page))
            self._video_t0 = time.monotonic()      # until the recording's first frame comes
            if self.video_dir:
                await self._watch_video_start(game)
            self._cdp = await self._ctx.new_cdp_session(self._page)
            self._listen_lifecycle()
            self._listen_screencast()
            if self.pictured:             # a relaunch: each load frame waits for its picture
                await self._start_screencast()
            await self._load()
            if not self.pictured:
                await self._start_screencast()
        except BaseException:
            await self._teardown_runtime()
            self._last = previous_last
            raise

    async def _watch_video_start(self, page: Any) -> None:
        """Stamp _video_t0 when the recording's first frame arrives. The webm
        starts at that frame (Playwright's recorder counts from its first
        screencast frame, the page's first paint, about 1 s into the load), not
        at new_page(). A second client of the page's screencast gets the
        recorder's own frames; it leaves after the first. Best-effort: the
        new_page() stamp stays if no frame comes. Relies on Playwright 1.60: the
        recorder is the first client, so a second one neither restarts nor resizes
        the feed nor delays its acks, and leaving does not stop it (re-check when the
        playwright pin moves)."""
        seen = False

        def first(_frame: Any) -> None:
            nonlocal seen
            if seen:
                return
            seen = True
            if page is self._page:
                self._video_t0 = time.monotonic()
            stop = asyncio.ensure_future(page.screencast.stop())
            stop.add_done_callback(lambda f: f.cancelled() or f.exception())

        try:
            await page.screencast.start(on_frame=first)
        except Exception as exc:                  # the new_page() stamp stays: cues lag by the load
            logging.getLogger(__name__).info("%s: recording start not watched: %s", self.spec.id, exc)

    async def _load(self) -> None:
        """Navigate to the bundle, wait until it renders, run the start policy."""
        await self._page.goto(self._url, wait_until="load", timeout=60_000)
        # no page to go back to: a sideways wheel's overscroll gesture would leave the game for it
        await self._cdp.send("Page.resetNavigationHistory")
        self._loaded = True
        if self.spec.full_viewport:
            # A viewport-sized game: the body margin would push its right and bottom
            # edges out of the viewport; a wheel scrolls nothing.
            await self._page.add_style_tag(content="body { margin: 0; } " + self.NO_SCROLL_CSS)
            if self.spec.resize_on_load:  # it measured the old margin: make it fill the viewport
                await self._page.evaluate("window.dispatchEvent(new Event('resize'))")
        else:
            await self._page.add_style_tag(content=self.CANVAS_CSS % "")
        # the hold in virtual frames, however long they take
        await self.run_frames(ls.frames(LOAD_HOLD_S if self._holding else LOAD_SETTLE_S))
        deadline = time.monotonic() + LOAD_MAX_S
        while True:                       # slow WebGL splashes outlive any fixed hold
            if not _blank(await self._capture() or self._last[1]):
                break
            if time.monotonic() > deadline:   # fast-fail for broken renders
                raise RuntimeError("game render stayed blank after load")
            await self.run_frames(ls.FPS)
        await self.inputs.focus()
        for step in self.spec.start_policy:
            await self.inputs.perform(self.inputs.steps(step["tool"], step.get("params", {})))
        await self.inputs.release()

    CANVAS_CSS = "canvas { vertical-align: top%s; }"   # the inline-canvas baseline gap, without resizing
    # a scrollbar that shows while a game loads narrows the screen it lays out (cavebots)
    NO_SCROLL_CSS = "html, body { overflow: hidden !important; }"

    async def reload_game(self) -> None:
        """The page left the game; load it again. The running
        program is lost (the driver reports it)."""
        self.inputs.cancel()
        try:
            await self.inputs.release_raw()
        except Exception:
            pass
        await self._load()

    async def close(self) -> str | None:
        """Tear down; returns the recording path if video was enabled.

        Best-effort throughout: a crashed browser must not turn /stop into a
        500. After a mid-episode relaunch, earlier .webm segments remain in
        the video dir; the returned path is the final segment.
        """
        if self._closed:
            return self._video_path
        self._closing = True              # recover() can no longer create work
        relaunch = self._relaunch
        if relaunch is not None and not relaunch.done():
            relaunch.cancel()
            try:
                await relaunch
            except BaseException:
                pass
        await self.release()
        try:
            video = self._page.video
        except Exception:
            video = None
        await self._teardown_runtime()    # context close flushes the webm
        path = None
        if video:
            task = asyncio.ensure_future(video.path())
            try:
                done, _ = await asyncio.wait({task}, timeout=CLOSE_TIMEOUT_S)
            except asyncio.CancelledError:
                task.cancel()
                task.add_done_callback(lambda f: f.cancelled() or f.exception())
                raise
            if done:
                try:
                    path = task.result()
                except Exception:
                    pass
            else:
                task.cancel()
                task.add_done_callback(lambda f: f.cancelled() or f.exception())
                await asyncio.sleep(0)
        server = getattr(self, "_assets_server", None)
        if server is not None:
            server.shutdown()
            server.server_close()
        self._video_path = str(path) if path else None
        self._closed = True
        return self._video_path

    # -- observations --------------------------------------------------------
    def _listen_lifecycle(self) -> None:
        """Invalidate a dead runtime immediately, even with a fresh/frozen frame.

        Old-runtime close events during teardown must not invalidate its replacement.
        Recovery remains serialized by recover(), when the next observation/action arrives.
        """
        browser, page = self._browser, self._page

        def lost(reason: str) -> None:
            if browser is not self._browser or page is not self._page or self._cdp is None:
                return
            self._cdp = None
            self.inputs.reset()
            logging.getLogger(__name__).warning("%s: %s; browser recovery needed", self.spec.id, reason)

        def crash(*_: Any) -> None:
            lost("page crashed")
            # Playwright fails a later call on a crashed page but never settles one in
            # flight (the frame the driver waits for, an input); closing the
            # page fails it, and the crash is recovered like a closed page.
            closing = asyncio.ensure_future(page.close())
            closing.add_done_callback(lambda f: f.cancelled() or f.exception())

        def navigated(frame: Any) -> None:
            if page is self._page and frame is page.main_frame:
                self.inputs.new_document()

        page.on("crash", crash)
        page.on("close", lambda *_: lost("page closed"))
        page.on("framenavigated", navigated)
        browser.on("disconnected", lambda *_: lost("browser disconnected"))

    def _listen_screencast(self) -> None:
        """Accept screencast frames only from the current CDP session."""
        session = self._cdp

        async def on_frame(event: dict[str, Any]) -> None:
            if session is not self._cdp:
                return
            await self._on_frame(event)

        session.on("Page.screencastFrame", on_frame)

    async def _start_screencast(self) -> None:
        w, h = self.spec.viewport
        await self._cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": 85, "maxWidth": w, "maxHeight": h})

    async def _capture(self) -> bytes:
        """One on-demand frame, for load checks and a silent screencast."""
        try:                              # a hung renderer fails the load like a blank one
            shot = await asyncio.wait_for(
                self._cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 85}), LOAD_MAX_S)
        except TimeoutError:
            raise TimeoutError(f"the renderer did not answer a screenshot in {LOAD_MAX_S:g} s") from None
        full = base64.b64decode(shot["data"])
        self._last = (self.elapsed(), full)
        return full

    async def _on_frame(self, event: dict[str, Any]) -> None:
        now = self.elapsed()              # publish first: the ack is a round trip
        self._last = (now, base64.b64decode(event["data"]))
        if self.pictured:
            stamp = (event.get("metadata") or {}).get("timestamp")
            if stamp is not None:
                self._shots.append((float(stamp) * 1000, self._last[1]))
                self._shot_at = time.monotonic()
                if self._shot is not None:
                    self._shot.set()
        try:
            await self._cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})
        except Exception:
            pass

    async def read(self) -> dict[str, Any]:
        """One validated reading of the game's own state, the trusted score
        source; a hung page yields 'unavailable' rather than a stall. The page is
        read as it stands: reading never lets the game run."""
        try:
            raw = await asyncio.wait_for(self._page.evaluate(READ_JS), READ_TIMEOUT_S)
        except Exception as exc:
            raw = {"state": "unavailable", "reason": f"reader failed: {exc!r}"}
        return validate(raw)

    # -- actions -------------------------------------------------------------
    async def peek(self) -> dict[str, Any] | None:
        """A validated reading as it stands; None if the page cannot answer."""
        page = self._page
        if page is None or self._cdp is None:
            return None
        try:
            return validate(await asyncio.wait_for(page.evaluate(READ_JS), READ_TIMEOUT_S))
        except Exception:
            return None

    async def release(self) -> None:
        """Cancel the current program and release every held control.
        Bounded: input dispatch waits for the page, and a hung page must not
        hold up stop() (and with it the final score and the recording)."""
        self.inputs.cancel()

        try:
            await asyncio.wait_for(self.inputs.release(), READ_TIMEOUT_S)
        except Exception:
            pass

    def held(self) -> dict[str, list[str]]:
        return self.inputs.held()

    def last_frame(self) -> tuple[float, bytes] | None:
        """The latest frame (elapsed s, jpeg), kept after close."""
        return self._last

    def program_left(self) -> float:
        return self.inputs.program_left()
