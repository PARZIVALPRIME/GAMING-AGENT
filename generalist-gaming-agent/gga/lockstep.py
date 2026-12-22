"""Lockstep: every game, locally and in the evaluation service, runs on a
virtual clock, so it computes the same frames however loaded the machine.

The page's clocks advance only when the harness runs frames, exactly 1/FPS s
per frame (LOCKSTEP_JS): performance.now, Date, event timestamps, animation
frames, timers, idle callbacks and scheduler.postTask all run on that clock.
A slow machine renders the same frames more slowly; apart from what stays
outside this clock (end of this docstring) and the limits below, it no longer
changes what the game computes. A fast one is held to the wall clock: game time never runs
ahead of real time, so a light game plays at 1.0x, not as fast as it can draw.
Input program steps start on frame boundaries (gga/inputs.py), and the episode
lasts its budget in virtual seconds.

The game does not wait for the agent (gga/game.py): it runs by itself at FPS
on a fixed grid of points every CADENCE frames (point k is episode frame
k * CADENCE). A reply counts as received at the frames run when it arrives or,
when the game renders slower than real time, at the frames a full-speed game
would have run since its observation was handed out, whichever is later, and
takes effect at the first grid point after that frame; the agent's next
observation is that point, with the pictures of its last CADENCE frames (taken
from Chrome's screencast, gga/browser.py). A late reply is never dropped: it
takes effect at a later point. Which point a reply reaches depends on its
latency, so scores are not exactly repeatable across runs.

Loads (fetch, XHR, WebAssembly compiles, image and audio decodes, IndexedDB,
the Cache API, FileReader) finish in wall time, so the next frame waits for any
in flight: a game sees each complete at the same frame on every run, as long as
it finishes within LOAD_WAIT_MS of wall time (MSG_WAIT_MS for a page's own
messages), after which frames stop waiting for it. Images
report their loads in the order the page asked for them (an engine that packs
them into a texture atlas as they arrive packs them the same way every run).
Messages a page posts to itself (a common setImmediate) are waited for too, and
pointer moves reach the page before the next frame runs (one the page has not
confirmed within 250 ms of wall time goes on unconfirmed, and counts in
render_stats' input_timeouts). WebGL hides parallel
shader compilation, so no engine draws an object before its shader is ready.
CSS animations and transitions run on the virtual clock. What stays outside it:
audio callbacks, <audio> and <video> elements, and Web Workers.
"""
from __future__ import annotations

FPS = 20                              # frames per virtual second
CADENCE = 4                           # a grid point every 4 frames (200 ms)
EPOCH_MS = 1_767_225_600_000          # Date.now() at virtual time 0: 2026-01-01T00:00:00Z


def frames(seconds: float) -> int:
    return round(seconds * FPS)


LOCKSTEP_JS = r"""(() => {
  const W = globalThis;
  if (W.__ggaLockstep) return;
  const FRAME_MS = 1000 / %(fps)d, EPOCH_MS = %(epoch)d;
  const realRAF = W.requestAnimationFrame && W.requestAnimationFrame.bind(W);
  const realTimeout = W.setTimeout.bind(W), realClearTimeout = W.clearTimeout.bind(W);
  const report = e => realTimeout(() => { throw e; }, 0);   // to window.onerror, as uncaught
  const realPerfNow = W.Performance.prototype.now, realDateNow = W.Date.now.bind(W.Date);
  // the wall clock, as Chrome stamps screencast frames; performance.timeOrigin +
  // now() drifts from it over minutes, which mislabelled pictures late in a game
  const realEpoch = () => realDateNow();
  const realNow = () => realPerfNow.call(W.performance);      // ms, the real clock
  let vt = 0, frames = 0;             // virtual ms and frames since this document started

  // Loads finish in wall time. The next frame waits for every load in flight
  // (fetch and its body, XHR, WebAssembly compiles, image loads and decodes,
  // audio decodes), so a game sees each one complete at the same frame on every
  // run. A load still pending after LOAD_WAIT_MS no longer holds frames back.
  const LOAD_WAIT_MS = 10000, loads = new Map();
  let nextLoad = 1;
  const begin = () => { const id = nextLoad++; loads.set(id, realNow()); return () => loads.delete(id); };
  const track = p => {
    if (!p || typeof p.then !== 'function') return p;
    const end = begin();
    p.then(end, end);
    return p;
  };
  // Messages a page posts to itself (window.postMessage, MessageChannel) are a
  // common setImmediate, which some engines run their file reads on. They run in
  // wall time, so the next frame waits for those in flight too, unless they have
  // been pending without a break for MSG_WAIT_MS: then the page keeps a message
  // loop running (an engine's main loop), and frames stop waiting for messages.
  const MSG_WAIT_MS = 5000;
  let messages = 0, messagesSince = 0, messageLoop = false;
  const posted = () => { if (messages++ === 0) messagesSince = realNow(); };
  const delivered = () => { if (messages > 0) messages--; };
  const messaging = () => {
    if (messageLoop || messages === 0) return false;
    if (realNow() - messagesSince < MSG_WAIT_MS) return true;
    messageLoop = true;
    return false;
  };
  if (W.postMessage && W.addEventListener) {
    const post = W.postMessage;
    W.postMessage = function postMessage(...a) {
      const r = post.apply(this, a);
      if (this === W || this === undefined) posted();
      return r;
    };
    W.addEventListener('message', ev => { if (ev.source === W) delivered(); }, true);
  }
  if (W.MessageChannel) {
    const RealChannel = W.MessageChannel;
    const MessageChannel = function MessageChannel() {
      const ch = new RealChannel();
      for (const [from, to] of [[ch.port1, ch.port2], [ch.port2, ch.port1]]) {
        const post = from.postMessage;
        from.postMessage = function postMessage(...a) { const r = post.apply(this, a); posted(); return r; };
        to.addEventListener('message', delivered);
      }
      return ch;
    };
    MessageChannel.prototype = RealChannel.prototype;
    W.MessageChannel = MessageChannel;
  }
  const loading = () => {
    const now = realNow();
    for (const [id, since] of loads) {
      if (now - since < LOAD_WAIT_MS) return true;
      loads.delete(id);
    }
    return messaging();
  };
  const wrap = (obj, name) => {
    const f = obj && obj[name];
    if (typeof f !== 'function') return;
    obj[name] = function (...a) { return track(f.apply(this, a)); };
  };
  wrap(W, 'fetch');
  if (W.Response) for (const m of ['arrayBuffer', 'blob', 'bytes', 'formData', 'json', 'text']) wrap(W.Response.prototype, m);
  if (W.ReadableStreamDefaultReader) wrap(W.ReadableStreamDefaultReader.prototype, 'read');
  if (W.WebAssembly) for (const m of ['compile', 'instantiate', 'compileStreaming', 'instantiateStreaming']) wrap(W.WebAssembly, m);
  wrap(W, 'createImageBitmap');
  if (W.BaseAudioContext) wrap(W.BaseAudioContext.prototype, 'decodeAudioData');
  if (W.FontFace) wrap(W.FontFace.prototype, 'load');
  wrap(W.Blob && W.Blob.prototype, 'arrayBuffer');
  wrap(W.Blob && W.Blob.prototype, 'text');
  wrap(W.Blob && W.Blob.prototype, 'bytes');
  wrap(W.Worklet && W.Worklet.prototype, 'addModule');
  wrap(W.AudioContext && W.AudioContext.prototype, 'resume');
  if (W.CacheStorage) for (const m of ['open', 'match', 'has', 'keys', 'delete']) wrap(W.CacheStorage.prototype, m);
  if (W.Cache) for (const m of ['match', 'matchAll', 'add', 'addAll', 'put', 'delete', 'keys']) wrap(W.Cache.prototype, m);
  // event-based loads: tracked from the call until one of `events` fires
  const watchEvents = (obj, name, events, target = r => r) => {
    const f = obj && obj[name];
    if (typeof f !== 'function') return;
    obj[name] = function (...a) {
      const r = f.apply(this, a), t = target.call(this, r);
      if (t && t.addEventListener) {
        const end = begin();
        for (const e of events) t.addEventListener(e, end, {once: true});
      }
      return r;
    };
  };
  if (W.IDBFactory) for (const m of ['open', 'deleteDatabase']) watchEvents(W.IDBFactory.prototype, m, ['success', 'error', 'blocked']);
  if (W.IDBDatabase) watchEvents(W.IDBDatabase.prototype, 'transaction', ['complete', 'error', 'abort']);
  if (W.FileReader) for (const m of ['readAsArrayBuffer', 'readAsBinaryString', 'readAsDataURL', 'readAsText'])
    watchEvents(W.FileReader.prototype, m, ['loadend'], function () { return this; });
  if (W.XMLHttpRequest) {
    const send = W.XMLHttpRequest.prototype.send;
    W.XMLHttpRequest.prototype.send = function (...a) {
      const end = begin();
      this.addEventListener('loadend', end, {once: true});
      try { return send.apply(this, a); } catch (e) { end(); throw e; }
    };
  }
  // An image or script element loads once its src is set. Images load in
  // parallel, but each image's load (or error) event reaches the page in the
  // order the page set the srcs: in network order, engines that file images as
  // they arrive (a texture atlas) lay them out differently on every run.
  // The frame gate holds the next frame until all are delivered.
  const Img = W.HTMLImageElement;
  const imgOrder = [], imgPending = new WeakMap();   // entries {el, settled, skip, end}
  const imgFlush = () => {
    while (imgOrder.length && (imgOrder[0].settled || imgOrder[0].skip)) {
      const e = imgOrder.shift();
      if (imgPending.get(e.el) === e) imgPending.delete(e.el);
      if (!e.skip) {
        e.delivering = true;
        try { e.el.dispatchEvent(new Event(e.settled)); } catch (err) { report(err); }
        e.delivering = false;
      }
      realClearTimeout(e.timer);
      e.end();
    }
  };
  // One listener per image, attached when it is created, so it runs before any
  // of the page's: it holds an image's event until its turn, then lets it pass.
  const primed = new WeakSet();
  const prime = el => {
    if (primed.has(el)) return;
    primed.add(el);
    const hold = ev => {
      const e = imgPending.get(el);
      if (!e || e.delivering) return;               // not ours to order, or our delivery
      ev.stopImmediatePropagation();
      if (!e.settled && !e.skip) { e.settled = ev.type; imgFlush(); }
    };
    el.addEventListener('load', hold);
    el.addEventListener('error', hold);
  };
  if (Img && W.Image) {
    const RealImage = W.Image;
    const Image = function Image(...a) { const el = new RealImage(...a); prime(el); return el; };
    Image.prototype = RealImage.prototype;
    W.Image = Image;
  }
  if (W.Document && Img) {
    const create = W.Document.prototype.createElement;
    W.Document.prototype.createElement = function createElement(...a) {
      const el = create.apply(this, a);
      if (el instanceof Img) prime(el);
      return el;
    };
  }
  const loadImage = (el, apply) => {
    prime(el);
    const old = imgPending.get(el);
    if (old) old.skip = true;                       // a new src replaces the load in flight
    const entry = {el, settled: null, skip: false, delivering: false, end: begin()};
    imgPending.set(el, entry);
    imgOrder.push(entry);
    entry.timer = realTimeout(() => { entry.skip = true; imgFlush(); }, LOAD_WAIT_MS);
    apply();
    imgFlush();
  };
  if (Img) wrap(Img.prototype, 'decode');
  const watch = el => {                           // scripts: the frame gate waits for them
    const end = begin();
    el.addEventListener('load', end, {once: true});
    el.addEventListener('error', end, {once: true});
  };
  for (const C of [Img, W.HTMLScriptElement]) {
    const d = C && Object.getOwnPropertyDescriptor(C.prototype, 'src');
    if (!d || !d.set) continue;
    Object.defineProperty(C.prototype, 'src', {...d, set(v) {
      if (C === Img && v) return loadImage(this, () => d.set.call(this, v));
      d.set.call(this, v);
      if (v) watch(this);
    }});
  }
  if (W.Element) {
    const setAttr = W.Element.prototype.setAttribute;
    W.Element.prototype.setAttribute = function setAttribute(name, value) {
      const src = String(name).toLowerCase() === 'src' && value;
      if (src && Img && this instanceof Img) return loadImage(this, () => setAttr.call(this, name, value));
      const r = setAttr.call(this, name, value);
      if (src && W.HTMLScriptElement && this instanceof W.HTMLScriptElement) watch(this);
      return r;
    };
  }

  // Timers on virtual time, fired in due order between and during frames.
  const timers = new Map();
  let nextTimer = 1;
  const addTimer = (handler, delay, args, repeat) => {
    const fn = typeof handler === 'function' ? handler : () => (0, eval)(String(handler));
    delay = Number(delay) || 0;
    if (!(delay >= 0 && delay <= 2147483647)) delay = 0;
    // at least 1 ms, so a zero-delay chain cannot spin inside one frame
    const t = {id: nextTimer++, fn, args, delay: Math.max(1, delay), repeat};
    t.due = vt + t.delay;
    timers.set(t.id, t);
    return t.id;
  };
  W.setTimeout = function setTimeout(h, d, ...a) { return addTimer(h, d, a, false); };
  W.setInterval = function setInterval(h, d, ...a) { return addTimer(h, d, a, true); };
  W.clearTimeout = W.clearInterval = function clear(id) { timers.delete(id); };
  const fireDue = until => {
    for (let guard = 0; guard < 100000; guard++) {
      let t = null;
      for (const x of timers.values())
        if (x.due <= until && (!t || x.due < t.due || (x.due === t.due && x.id < t.id))) t = x;
      if (!t) return;
      vt = Math.max(vt, t.due);
      if (t.repeat) t.due += t.delay; else timers.delete(t.id);
      try { t.fn.apply(W, t.args); } catch (e) { report(e); }
    }
  };

  // Animation frames: one call per virtual frame, stamped with its virtual time.
  let rafs = new Map(), nextRaf = 1;
  W.requestAnimationFrame = function requestAnimationFrame(cb) {
    if (typeof cb !== 'function') return realRAF(cb);    // the browser's TypeError
    const id = nextRaf++;
    rafs.set(id, cb);
    return id;
  };
  W.cancelAnimationFrame = function cancelAnimationFrame(id) { rafs.delete(id); };
  if (W.requestIdleCallback) {
    const idle = {didTimeout: false, timeRemaining: () => 5};
    W.requestIdleCallback = function requestIdleCallback(cb) { return addTimer(() => cb(idle), 0, [], false); };
    W.cancelIdleCallback = W.clearTimeout;
  }
  // scheduler.postTask drives some WASM event loops: an undelayed task
  // runs once at the next frame, so a polling loop updates once per frame; a
  // delayed one is a virtual timer.
  let tasks = [];
  if (W.Scheduler && W.Scheduler.prototype.postTask) {
    W.Scheduler.prototype.postTask = function postTask(cb, options) {
      const signal = options && options.signal, delay = Number(options && options.delay) || 0;
      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) return reject(signal.reason);
        const go = () => {
          if (signal && signal.aborted) return reject(signal.reason);
          try { resolve(cb()); } catch (e) { reject(e); }
        };
        if (delay > 0) {
          const id = addTimer(go, delay, [], false);
          if (signal) signal.addEventListener('abort', () => { timers.delete(id); reject(signal.reason); }, {once: true});
        } else {
          tasks.push(go);
        }
      });
    };
  }

  // Clocks. A page that spins on the clock (a frame limiter's busy wait)
  // would never see it move between frames: past SPIN reads in one frame,
  // each read advances it 1 us. Deterministic: so is the number of reads.
  let reads = 0;
  const SPIN = 10000;
  const clock = () => (++reads > SPIN ? (vt += 0.001) : vt);
  W.Performance.prototype.now = function now() { return clock(); };
  const RealDate = W.Date;
  const GgaDate = function Date(...args) {
    if (!new.target) return new RealDate(EPOCH_MS + Math.floor(clock())).toString();
    return Reflect.construct(RealDate, args.length ? args : [EPOCH_MS + Math.floor(clock())], new.target);
  };
  Object.setPrototypeOf(GgaDate, RealDate);
  GgaDate.prototype = RealDate.prototype;
  GgaDate.now = function now() { return EPOCH_MS + Math.floor(clock()); };
  RealDate.prototype.constructor = GgaDate;
  W.Date = GgaDate;
  const stamp = W.Event && Object.getOwnPropertyDescriptor(W.Event.prototype, 'timeStamp');
  if (stamp && stamp.get)
    Object.defineProperty(W.Event.prototype, 'timeStamp', {...stamp, get() { return vt; }});

  // CSS animations and transitions (the page's Web Animations) run on the
  // virtual clock too: each frame sets them to the time since this document
  // first saw them, so a fade or spinner is at the same point on every run.
  const animSeen = new WeakMap();
  const syncAnimations = () => {
    const d = W.document;
    if (!d || typeof d.getAnimations !== 'function') return;
    let list;
    try { list = d.getAnimations(); } catch (e) { return; }
    for (const a of list) {
      try {
        if (!animSeen.has(a)) { animSeen.set(a, vt); a.pause(); }
        a.currentTime = vt - animSeen.get(a);
      } catch (e) {}
    }
  };

  // WebGL without KHR_parallel_shader_compile: with it, an engine can draw an
  // object before its shader is ready (asynchronous compilation),
  // differently on each run as compiling takes wall time.
  for (const C of [W.WebGLRenderingContext, W.WebGL2RenderingContext]) {
    if (!C) continue;
    const getExt = C.prototype.getExtension, getList = C.prototype.getSupportedExtensions;
    const hidden = name => /parallel_shader_compile/i.test(String(name));
    C.prototype.getExtension = function getExtension(name) { return hidden(name) ? null : getExt.call(this, name); };
    C.prototype.getSupportedExtensions = function getSupportedExtensions() {
      const list = getList.call(this);
      return list && list.filter(n => !hidden(n));
    };
  }

  // Chromium delivers a pointer move or a wheel turn at its next real frame,
  // which can come before or after the next virtual one: the harness waits,
  // through pointerAt() and wheelSeen(), until the page has it before it runs
  // the next frame (false after 250 ms; after one it could not confirm, only a
  // frame's time, until one is confirmed again). Every move fires pointermove
  // (a page that cancels pointerdown gets no mousemove while a button is held),
  // or, during a native drag, dragover (dragenter instead on the move into
  // another element). Under pointer lock the position stays put, so there each
  // move is confirmed by a pointermove of its own, as each wheel turn is by a
  // wheel event: the harness waits for each (or gives up on it) before it sends
  // the next. Only the browser's own (trusted) events count, and a miss of
  // either kind shortens the next wait of both.
  let pointer = null, moves = 0, confirmed = 0, wheels = 0, wheelsSeen = 0, waiter = null, missed = false;
  const locked = () => !!(W.document && W.document.pointerLockElement);
  const event = () => { if (waiter) waiter(); };
  const moved = ev => {
    if (!ev.isTrusted) return;          // the page's own dispatchEvent is not the harness's move
    pointer = [ev.clientX, ev.clientY];
    if (ev.type === 'pointermove') moves++;
    event();
  };
  if (W.addEventListener) {
    for (const type of ['pointermove', 'mousemove', 'dragover', 'dragenter']) W.addEventListener(type, moved, true);
    W.addEventListener('wheel', ev => { if (ev.isTrusted) { wheels++; event(); } }, {capture: true, passive: true});
  }
  const confirm = (there, settle) => new Promise(resolve => {
    const check = () => { if (there()) done(true); };
    const done = ok => {
      if (waiter === check) waiter = null;
      realClearTimeout(timer);
      settle();
      missed = !ok;
      resolve(ok);
    };
    const timer = realTimeout(() => done(false), missed ? FRAME_MS : 250);
    waiter = check;
    check();
  });
  const pointerAt = (x, y) => confirm(
    () => locked() ? moves > confirmed : !!pointer && Math.abs(pointer[0] - x) < 1 && Math.abs(pointer[1] - y) < 1,
    () => { confirmed = locked() ? confirmed + 1 : moves; });
  const wheelSeen = () => confirm(() => wheels > wheelsSeen, () => { wheelsSeen++; });

  // A GPU process crash loses every WebGL context, and the games here do not
  // rebuild what they drew with, restored or not: gga/browser.py relaunches a
  // game whose picture then stands still. lost() counts the canvases the browser
  // took a context from that are still in the document.
  const glLost = new Set();
  if (W.addEventListener) {
    W.addEventListener('webglcontextlost', ev => { if (ev.isTrusted) glLost.add(ev.target); }, true);
  }
  const lost = () => { let n = 0; for (const c of glLost) if (c.isConnected) n++; return n; };

  // Cadence (gga/browser.py): every frame changes one pixel's alpha between
  // 0.001 and 0.002, which no picture shows, so Chrome draws, and sends a
  // screencast frame for, every frame, even when the game draws nothing.
  let ticking = false, tickEl = null;
  const tick = () => {
    const root = W.document && W.document.documentElement;
    if (!root) return;
    if (!tickEl || tickEl.parentNode !== root) {
      tickEl = W.document.createElement('div');
      tickEl.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;pointer-events:none;z-index:2147483647';
      root.appendChild(tickEl);
    }
    tickEl.style.background = frames %% 2 ? 'rgba(0,0,0,0.002)' : 'rgba(0,0,0,0.001)';
  };

  // One virtual frame: the timers due before it, then the animation frames.
  const children = [];                // same-origin iframes run on this document's frames
  const frame = () => {
    const target = Math.max(vt, (frames + 1) * FRAME_MS);
    reads = 0;
    fireDue(target);
    vt = Math.max(vt, target);        // a spin may have carried the clock past the frame
    frames++;
    const due = rafs;
    rafs = new Map();
    const at = vt, queued = tasks;
    tasks = [];
    for (const go of queued) go();
    syncAnimations();
    for (const cb of due.values()) { try { cb(at); } catch (e) { report(e); } }
    for (let i = children.length - 1; i >= 0; i--) {
      const c = children[i];
      try {
        if (c.win.closed || !c.win.frameElement) throw 0;
        c.frame();
      } catch (e) { children.splice(i, 1); }
    }
    if (ticking) tick();
  };

  let parent = null;
  try { if (W.top !== W && W.top.__ggaLockstep) parent = W.top.__ggaLockstep; } catch (e) {}
  let budget = 0, waiting = [];
  // when each recent frame's work ended, in epoch ms of the wall clock: a
  // screencast frame stamped later shows it (gga/browser.py)
  const STAMPS = 256, stamps = new Array(STAMPS).fill(null);
  const run = n => new Promise(resolve => {
    budget += Math.max(0, n | 0);
    if (budget === 0) resolve(frames); else waiting.push(resolve);
  });
  if (parent) parent.adopt({win: W, frame, loading});
  else if (realRAF) {
    // The real frame loop paces the virtual one: at most one virtual frame per
    // painted frame, so the game draws every frame it computes, and never ahead
    // of the wall clock: the next frame is due FRAME_MS after this one was (or
    // ran, when it ran late), and runs at most half a frame early, for vsync
    // jitter. A game that draws faster than FPS runs at 1.0x, a slower one as
    // fast as it draws, without catching up afterwards.
    let due = -Infinity;
    const pump = now => {
      realRAF(pump);
      if (budget <= 0 || now < due - FRAME_MS / 2 || loading() ||
          children.some(c => { try { return c.loading(); } catch (e) { return false; } })) return;
      due = Math.max(due, now) + FRAME_MS;
      budget--;
      frame();
      stamps[frames %% STAMPS] = realEpoch();
      if (budget === 0) { const w = waiting; waiting = []; w.forEach(r => r(frames)); }
    };
    realRAF(pump);
  }
  Object.defineProperty(W, '__ggaLockstep', {value: Object.freeze({
    run, adopt: c => { children.push(c); }, frames: () => frames, now: () => vt,
    track: p => track(p),             // a load the frame gate cannot see (a dynamic import())
    pointerAt, wheelSeen, lost,
    tick: on => { ticking = !!on; },
    stamps: from => { const out = []; for (let f = Math.max(from, frames - STAMPS + 1, 1); f <= frames; f++) out.push(stamps[f %% STAMPS]); return out; }})});
})();"""


def lockstep_script() -> str:
    return LOCKSTEP_JS % {"fps": FPS, "epoch": EPOCH_MS}
