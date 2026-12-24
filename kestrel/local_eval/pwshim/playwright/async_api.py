"""The subset of playwright.async_api the GGA harness uses, over the Node driver's pipe protocol."""
from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import struct
import sys
from typing import Any, Callable

_CLI_CANDIDATES = (
    "/usr/local/lib/node_modules/docgen-utils/node_modules/playwright-core/cli.js",
    "/usr/local/lib/node_modules/playwright-core/cli.js",
    "/usr/local/lib/node_modules/playwright/node_modules/playwright-core/cli.js",
    "/usr/lib/node_modules/playwright-core/cli.js",
)


class Error(Exception):
    pass


class TimeoutError(Error):  # noqa: A001 - mirrors playwright's name
    pass


def _cli() -> str:
    path = os.environ.get("GGA_PW_CLI")
    if path and os.path.isfile(path):
        return path
    for cand in _CLI_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    raise Error("no playwright-core driver found: set GGA_PW_CLI to .../playwright-core/cli.js")


# ----------------------------------------------------------------------------- values
def _ser(value: Any, top: bool = False) -> dict:
    if value is None:
        return {"v": "undefined" if top else "null"}
    if isinstance(value, bool):
        return {"b": value}
    if isinstance(value, float):
        if math.isnan(value):
            return {"v": "NaN"}
        if math.isinf(value):
            return {"v": "Infinity" if value > 0 else "-Infinity"}
        return {"n": value}
    if isinstance(value, int):
        return {"n": value}
    if isinstance(value, str):
        return {"s": value}
    if isinstance(value, (list, tuple)):
        return {"a": [_ser(v) for v in value], "id": id(value) & 0x7FFFFFFF}
    if isinstance(value, dict):
        return {"o": [{"k": str(k), "v": _ser(v)} for k, v in value.items()], "id": id(value) & 0x7FFFFFFF}
    raise Error(f"cannot serialize {type(value).__name__}")


def _parse(value: Any, refs: dict | None = None) -> Any:
    if value is None:
        return None
    refs = {} if refs is None else refs
    if "v" in value:
        v = value["v"]
        return {"Infinity": math.inf, "-Infinity": -math.inf, "-0": -0.0, "NaN": math.nan}.get(v)
    if "n" in value:
        n = value["n"]
        return int(n) if isinstance(n, float) and n.is_integer() and abs(n) < 2 ** 53 else n
    if "s" in value:
        return value["s"]
    if "b" in value:
        return value["b"]
    if "bi" in value:
        return int(value["bi"])
    if "d" in value:
        return value["d"]
    if "u" in value:
        return value["u"]
    if "ref" in value:
        return refs.get(value["ref"])
    if "a" in value:
        out: list = []
        refs[value.get("id")] = out
        out.extend(_parse(v, refs) for v in value["a"])
        return out
    if "o" in value:
        obj: dict = {}
        refs[value.get("id")] = obj
        for e in value["o"]:
            obj[e["k"]] = _parse(e["v"], refs)
        return obj
    if "e" in value:
        return Error(value["e"].get("m", "error"))
    if "r" in value:
        return value["r"].get("p")
    return None


# ----------------------------------------------------------------------------- plumbing
class _Emitter:
    def __init__(self) -> None:
        self._handlers: dict[str, list[Callable]] = {}

    def on(self, event: str, handler: Callable) -> None:
        self._handlers.setdefault(event, []).append(handler)

    def remove_listener(self, event: str, handler: Callable) -> None:
        if handler in self._handlers.get(event, []):
            self._handlers[event].remove(handler)

    def _emit(self, event: str, *args: Any) -> None:
        for handler in list(self._handlers.get(event, [])):
            try:
                res = handler(*args)
                if asyncio.iscoroutine(res):
                    task = asyncio.ensure_future(res)
                    task.add_done_callback(lambda f: f.cancelled() or f.exception())
            except Exception as exc:  # noqa: BLE001 - a listener must not kill the reader
                print(f"[pwshim] listener for {event!r} raised {exc!r}", file=sys.stderr)


class _Transport:
    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self._proc = proc


class _Connection:
    def __init__(self) -> None:
        self._objects: dict[str, "_Object"] = {}
        self._waiting: dict[int, asyncio.Future] = {}
        self._last = 0
        self._transport: _Transport | None = None
        self._reader: asyncio.Future | None = None
        self._closed: str | None = None
        self._write_lock = asyncio.Lock()

    async def start(self) -> "Playwright":
        env = dict(os.environ)
        env.setdefault("PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD", "1")
        proc = await asyncio.create_subprocess_exec(
            os.environ.get("GGA_PW_NODE") or shutil.which("node") or "node", _cli(), "run-driver",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            env=env, limit=2 ** 26)
        self._transport = _Transport(proc)
        self._reader = asyncio.ensure_future(self._read())
        root = _Object(self, "Root", "", {})
        result = await root._send("initialize", {"sdkLanguage": "python"})
        pw = self._objects[result["playwright"]["guid"]]
        assert isinstance(pw, Playwright)
        return pw

    async def _read(self) -> None:
        proc = self._transport._proc
        try:
            while True:
                head = await proc.stdout.readexactly(4)
                body = await proc.stdout.readexactly(struct.unpack("<I", head)[0])
                self._dispatch(json.loads(body))
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.CancelledError) as exc:
            self._fail(f"Target page, context or browser has been closed (driver ended: {type(exc).__name__})")
        except Exception as exc:  # noqa: BLE001
            self._fail(f"Target page, context or browser has been closed (driver read failed: {exc!r})")

    def _fail(self, reason: str) -> None:
        self._closed = reason
        for fut in list(self._waiting.values()):
            if not fut.done():
                fut.set_exception(Error(reason))
        self._waiting.clear()
        for obj in list(self._objects.values()):
            if isinstance(obj, Browser):
                obj._emit("disconnected", obj)

    def _dispatch(self, msg: dict) -> None:
        if "id" in msg and msg["id"] in self._waiting:
            fut = self._waiting.pop(msg["id"])
            if fut.done():
                return
            if msg.get("error"):
                err = msg["error"].get("error") or {}
                text = err.get("message") or str(msg["error"])
                cls = TimeoutError if err.get("name") == "TimeoutError" else Error
                fut.set_exception(cls(text))
            else:
                fut.set_result(msg.get("result") or {})
            return
        guid, method, params = msg.get("guid", ""), msg.get("method"), msg.get("params") or {}
        if method == "__create__":
            cls = _TYPES.get(params["type"], _Object)
            cls(self, params["type"], params["guid"], params.get("initializer") or {}, parent=guid)
            return
        obj = self._objects.get(guid)
        if method == "__dispose__":
            if obj is not None:
                obj._dispose()
            return
        if method == "__adopt__":
            child = self._objects.get(params.get("guid"))
            if child is not None and obj is not None:
                child._reparent(guid)
            return
        if obj is not None:
            obj._event(method, params)

    async def send(self, guid: str, method: str, params: dict | None) -> dict:
        if self._closed:
            raise Error(self._closed)
        self._last += 1
        ident = self._last
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiting[ident] = fut
        data = json.dumps({"id": ident, "guid": guid, "method": method, "params": params or {},
                           "metadata": {"internal": False}}).encode()
        proc = self._transport._proc
        try:
            async with self._write_lock:
                proc.stdin.write(struct.pack("<I", len(data)) + data)
                await proc.stdin.drain()
        except Exception as exc:  # noqa: BLE001
            self._waiting.pop(ident, None)
            raise Error(f"Target page, context or browser has been closed ({exc!r})") from None
        return await fut

    async def stop(self) -> None:
        proc = self._transport._proc if self._transport else None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.is_closing():
                proc.stdin.close()
            await asyncio.wait_for(proc.wait(), 8.0)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        if self._reader is not None:
            self._reader.cancel()


class _Object(_Emitter):
    def __init__(self, conn: _Connection, kind: str, guid: str, init: dict, parent: str = "") -> None:
        super().__init__()
        self._connection, self._type, self._guid, self._init, self._parent = conn, kind, guid, init, parent
        self._children: set[str] = set()
        conn._objects[guid] = self
        owner = conn._objects.get(parent)
        if owner is not None and owner is not self:
            owner._children.add(guid)
        self._impl_obj = self               # the harness reaches pw._impl_obj._connection._transport._proc

    async def _send(self, method: str, params: dict | None = None) -> dict:
        return await self._connection.send(self._guid, method, params)

    def _obj(self, ref: dict | None) -> Any:
        return self._connection._objects.get(ref["guid"]) if ref else None

    def _event(self, method: str, params: dict) -> None:
        pass

    def _reparent(self, parent: str) -> None:
        old = self._connection._objects.get(self._parent)
        if old is not None:
            old._children.discard(self._guid)
        self._parent = parent
        new = self._connection._objects.get(parent)
        if new is not None:
            new._children.add(self._guid)

    def _dispose(self) -> None:
        for child in list(self._children):
            obj = self._connection._objects.get(child)
            if obj is not None:
                obj._dispose()
        self._connection._objects.pop(self._guid, None)
        owner = self._connection._objects.get(self._parent)
        if owner is not None:
            owner._children.discard(self._guid)


# ----------------------------------------------------------------------------- API objects
class Playwright(_Object):
    @property
    def chromium(self) -> "BrowserType":
        return self._obj(self._init["chromium"])

    async def stop(self) -> None:
        await self._connection.stop()


class BrowserType(_Object):
    async def launch(self, headless: bool | None = None, args: list[str] | None = None,
                     env: dict[str, str] | None = None, executable_path: str | None = None,
                     timeout: float = 180_000, **_: Any) -> "Browser":
        params: dict[str, Any] = {"timeout": float(timeout), "handleSIGINT": False, "handleSIGTERM": False,
                                  "handleSIGHUP": False}
        if headless is not None:
            params["headless"] = bool(headless)
        if args:
            params["args"] = list(args)
        if env is not None:
            params["env"] = [{"name": str(k), "value": str(v)} for k, v in env.items()]
        exe = executable_path or os.environ.get("GGA_PW_EXECUTABLE")
        if exe:
            params["executablePath"] = exe
        return self._obj((await self._send("launch", params))["browser"])


class Browser(_Object):
    @property
    def version(self) -> str:
        return self._init.get("version", "")

    def _event(self, method: str, params: dict) -> None:
        if method == "close":
            self._emit("disconnected", self)

    async def new_context(self, viewport: dict | None = None, device_scale_factor: float | None = None,
                          timezone_id: str | None = None, locale: str | None = None,
                          record_video_dir: str | None = None, record_video_size: dict | None = None,
                          **_: Any) -> "BrowserContext":
        params: dict[str, Any] = {}
        if viewport is not None:
            params["viewport"] = {"width": int(viewport["width"]), "height": int(viewport["height"])}
        else:
            params["noDefaultViewport"] = True
        if device_scale_factor is not None:
            params["deviceScaleFactor"] = float(device_scale_factor)
        if timezone_id:
            params["timezoneId"] = timezone_id
        if locale:
            params["locale"] = locale
        if record_video_dir:
            params["recordVideo"] = {"dir": str(record_video_dir)}
            if record_video_size:
                params["recordVideo"]["size"] = {"width": int(record_video_size["width"]),
                                                 "height": int(record_video_size["height"])}
        return self._obj((await self._send("newContext", params))["context"])

    async def new_browser_cdp_session(self) -> "CDPSession":
        return self._obj((await self._send("newBrowserCDPSession"))["session"])

    async def close(self, reason: str | None = None) -> None:
        try:
            await self._send("close", {"reason": reason} if reason else {})
        except Error:
            pass


class BrowserContext(_Object):
    def _event(self, method: str, params: dict) -> None:
        if method == "page":
            page = self._obj(params.get("page"))
            if page is not None:
                self._emit("page", page)
        elif method == "close":
            self._emit("close", self)

    async def add_init_script(self, script: str | None = None, path: str | None = None) -> None:
        if path is not None:
            with open(path, encoding="utf-8") as fh:
                script = fh.read()
        await self._send("addInitScript", {"source": script or ""})

    async def new_page(self) -> "Page":
        return self._obj((await self._send("newPage"))["page"])

    async def new_cdp_session(self, page: "Page") -> "CDPSession":
        return self._obj((await self._send("newCDPSession", {"page": {"guid": page._guid}}))["session"])

    async def close(self, reason: str | None = None) -> None:
        try:
            await self._send("close", {"reason": reason} if reason else {})
        except Error:
            pass


class Frame(_Object):
    def __init__(self, *a: Any, **k: Any) -> None:
        super().__init__(*a, **k)
        self.url = self._init.get("url", "")
        self._load_states = set(self._init.get("loadStates") or [])
        self._page: Page | None = None
        self._state_event = asyncio.Event()

    def _event(self, method: str, params: dict) -> None:
        if method == "loadstate":
            if params.get("add"):
                self._load_states.add(params["add"])
                self._state_event.set()
            if params.get("remove"):
                self._load_states.discard(params["remove"])
        elif method == "navigated":
            self.url = params.get("url", self.url)
            if not params.get("error") and self._page is not None:
                self._page._emit("framenavigated", self)

    async def goto(self, url: str, wait_until: str | None = None, timeout: float = 30_000, **_: Any) -> None:
        params: dict[str, Any] = {"url": url, "timeout": float(timeout)}
        if wait_until:
            params["waitUntil"] = wait_until
        await self._send("goto", params)

    async def evaluate(self, expression: str, arg: Any = None) -> Any:
        result = await self._send("evaluateExpression", {
            "expression": expression, "arg": {"value": _ser(arg, top=True), "handles": []}})
        return _parse(result.get("value"))

    async def add_style_tag(self, content: str | None = None, url: str | None = None, **_: Any) -> None:
        params = {k: v for k, v in (("content", content), ("url", url)) if v is not None}
        await self._send("addStyleTag", params)

    async def wait_for_load_state(self, state: str = "load", timeout: float = 30_000) -> None:
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout / 1000.0
        while state not in self._load_states:
            self._state_event.clear()
            left = end - loop.time()
            if left <= 0:
                raise TimeoutError(f"Timeout {timeout}ms exceeded waiting for load state {state!r}")
            try:
                await asyncio.wait_for(self._state_event.wait(), min(left, 0.25))
            except asyncio.TimeoutError:
                pass


class _Keyboard:
    def __init__(self, page: "Page") -> None:
        self._page = page

    async def down(self, key: str) -> None:
        await self._page._send("keyboardDown", {"key": key})

    async def up(self, key: str) -> None:
        await self._page._send("keyboardUp", {"key": key})

    async def press(self, key: str, delay: float | None = None) -> None:
        params: dict[str, Any] = {"key": key}
        if delay:
            params["delay"] = float(delay)
        await self._page._send("keyboardPress", params)


class _Mouse:
    def __init__(self, page: "Page") -> None:
        self._page = page

    async def move(self, x: float, y: float, steps: int | None = None) -> None:
        params: dict[str, Any] = {"x": float(x), "y": float(y)}
        if steps:
            params["steps"] = int(steps)
        await self._page._send("mouseMove", params)

    async def down(self, button: str = "left", click_count: int | None = None) -> None:
        params: dict[str, Any] = {"button": button}
        if click_count:
            params["clickCount"] = int(click_count)
        await self._page._send("mouseDown", params)

    async def up(self, button: str = "left", click_count: int | None = None) -> None:
        params: dict[str, Any] = {"button": button}
        if click_count:
            params["clickCount"] = int(click_count)
        await self._page._send("mouseUp", params)

    async def wheel(self, delta_x: float, delta_y: float) -> None:
        await self._page._send("mouseWheel", {"deltaX": float(delta_x), "deltaY": float(delta_y)})


class Page(_Object):
    def __init__(self, *a: Any, **k: Any) -> None:
        super().__init__(*a, **k)
        self.main_frame: Frame = self._obj(self._init["mainFrame"])
        self.main_frame._page = self
        self.keyboard, self.mouse = _Keyboard(self), _Mouse(self)
        self.video = None
        self._closed = bool(self._init.get("isClosed"))

    @property
    def url(self) -> str:
        return self.main_frame.url

    def is_closed(self) -> bool:
        return self._closed

    def _event(self, method: str, params: dict) -> None:
        if method == "close":
            self._closed = True
            self._emit("close", self)
        elif method == "crash":
            self._emit("crash", self)

    async def goto(self, url: str, **kw: Any) -> None:
        await self.main_frame.goto(url, **kw)

    async def evaluate(self, expression: str, arg: Any = None) -> Any:
        return await self.main_frame.evaluate(expression, arg)

    async def add_style_tag(self, **kw: Any) -> None:
        await self.main_frame.add_style_tag(**kw)

    async def wait_for_load_state(self, state: str = "load", timeout: float = 30_000) -> None:
        await self.main_frame.wait_for_load_state(state, timeout)

    async def close(self, run_before_unload: bool | None = None, reason: str | None = None) -> None:
        if self._closed:
            return
        try:
            await self._send("close", {k: v for k, v in (("runBeforeUnload", run_before_unload),
                                                           ("reason", reason)) if v is not None})
        except Error:
            pass


class CDPSession(_Object):
    def _event(self, method: str, params: dict) -> None:
        if method == "event":
            self._emit(params.get("method", ""), params.get("params") or {})

    async def send(self, method: str, params: dict | None = None) -> dict:
        msg: dict[str, Any] = {"method": method}
        if params is not None:
            msg["params"] = params
        return (await self._send("send", msg)).get("result") or {}

    async def detach(self) -> None:
        try:
            await self._send("detach")
        except Error:
            pass


_TYPES = {"Playwright": Playwright, "BrowserType": BrowserType, "Browser": Browser,
          "BrowserContext": BrowserContext, "Page": Page, "Frame": Frame, "CDPSession": CDPSession}


class _Starter:
    async def start(self) -> Playwright:
        return await _Connection().start()

    async def __aenter__(self) -> Playwright:
        self._pw = await self.start()
        return self._pw

    async def __aexit__(self, *exc: Any) -> None:
        await self._pw.stop()


def async_playwright() -> _Starter:
    return _Starter()
