"""Trusted game-state readers: the score comes from the game's own code, never pixels.

A Reader pins bundle files by sha256 and instruments them at serve time (text
anchors and an appended JavaScript reader, or a binary transform for WASM and
data packs) so the page exposes ``globalThis.__ggaGroundTruthRead()`` returning
{state, value, details?}. States: loading, menu, setup, playing, terminal,
unavailable. OBSERVER_JS wraps that reader, polls it every animation frame and
keeps the run's best value, so host cadence cannot miss a peak. Unknown or
changed builds fail closed: no reader, no score.

Ported from the organizer verifier's ground-truth modules (spec 2026-09-09.2);
the per-game definitions are data in gga/readers/.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

READER = "__ggaGroundTruthRead"
STATES = frozenset({"loading", "menu", "setup", "playing", "terminal", "unavailable"})
ADMIN_MODE = "game admin mode was active"   # a tampered reading: never scored, never fallen back from
READ_JS = f"() => typeof globalThis.{READER}==='function' ? globalThis.{READER}() : null"
VENDOR = Path(__file__).parent / "vendor"     # tracked files a bundle lacks, outside the ignored assets/


@dataclass(frozen=True)
class Hook:
    """One pinned bundle file and how to instrument it (path relative to assets/)."""
    path: str
    sha256: str
    replace: tuple[tuple[str, str], ...] = ()     # exact anchor -> replacement, each once
    append: str = ""                              # JavaScript appended to the file
    transform: Callable[[bytes], bytes] | None = None   # binary patch (wasm, pck)

    def apply(self, original: bytes) -> bytes:
        digest = hashlib.sha256(original).hexdigest()
        if digest != self.sha256:
            raise ValueError(f"{self.path}: sha256 {digest[:12]} is not the pinned {self.sha256[:12]}")
        if self.transform is not None:
            return self.transform(original)
        text = original.decode("utf-8")
        for anchor, replacement in self.replace:
            if text.count(anchor) != 1:
                raise ValueError(f"{self.path}: anchor occurs {text.count(anchor)} times: {anchor[:50]!r}")
            text = text.replace(anchor, replacement, 1)
        return (text + "\n" + self.append + "\n").encode()


@dataclass(frozen=True)
class Reader:
    """A game's audited score source: hooks to instrument, pins to verify unchanged."""
    game: str
    hooks: tuple[Hook, ...]
    pins: tuple[tuple[str, str], ...] = ()        # (path, sha256)
    supplements: tuple[tuple[str, str, str], ...] = ()   # (bundle path, VENDOR path, sha256), served
    aggregation: str = "max"                      # best over the run: max | min
    note: str = ""


def reader_js(body: str) -> str:
    return f"globalThis.{READER}=()=>{{{body}}};"


def instrument(reader: Reader, root: Path) -> dict[str, bytes]:
    """Patched bytes per bundle path; every hook and pin must match the bundle."""
    patched = {h.path: h.apply((root / h.path).read_bytes()) for h in reader.hooks}
    for path, sha256 in reader.pins:
        digest = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"{path}: sha256 {digest[:12]} is not the pinned {sha256[:12]}")
    for path, source, sha256 in reader.supplements:
        data = (VENDOR / source).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha256:
            raise ValueError(f"{source}: sha256 {digest[:12]} is not the pinned {sha256[:12]}")
        patched[path] = data
    return patched


def validate(raw: Any) -> dict[str, Any]:
    """One reading, normalized: menu/loading/setup show 0 but award nothing;
    malformed, admin-mode or unavailable readings are unavailable, never 0."""
    def unavailable(reason: str) -> dict[str, Any]:
        return {"state": "unavailable", "value": None, "metric_valid": False, "reason": reason}
    if not isinstance(raw, dict):
        return unavailable("reader returned no state")
    if isinstance(raw.get("details"), dict) and raw["details"].get("admin_mode"):
        return unavailable(ADMIN_MODE)
    state, value, best = raw.get("state"), raw.get("value"), raw.get("best_value")
    if state not in STATES or state == "unavailable":
        return unavailable(str(raw.get("reason", "unknown runtime state")))
    if not _number(value) or (best is not None and (
            not _number(best) or raw.get("best_aggregation") not in {"max", "min"})):
        return unavailable("metric is not a finite number")
    playing = state in {"playing", "terminal"}
    return {**raw, "value": value if playing else 0, "metric_valid": playing}


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# Installed before navigation. The game's script later assigns the reader;
# the property setter captures it, and a per-frame tick retains the best value
# for readers that do not track their own (engine readers supply best_value).
# A rejected reading earns nothing and is not sticky; once the game is ready it
# is counted (one per frame) and later readings say so in their details. Only
# tampering sticks: admin mode, a removed reader or an inconsistent best.
OBSERVER_JS = """(() => {
  let sourceRead = null, best = null, sourceTracksBest = false;
  let ready = false, failure = null, failures = 0, firstFailure = null, failedAt = null;
  const reject = (reason, sticky = false) => {
    const unavailable = {state:'unavailable',value:null,reason};
    if (ready) {
      const at = performance.now();
      if (at !== failedAt) { failures += 1; failedAt = at; }
      if (!firstFailure) firstFailure = {reason, at_ms:at};
      if (sticky) failure = unavailable;
    }
    return unavailable;
  };
  const counted = raw => {        // the larger count, its own or an engine observer's
    const details = raw.details || {};
    if (failures <= (details.observer_failures || 0)) return raw;
    return {...raw, details:{...details, observer_failures:failures,
                             first_observer_failure:firstFailure}};
  };
  const observe = () => {
    if (failure) return {...failure};
    if (!sourceRead) return ready ? reject('source reader disappeared', true) : null;
    try {
      const raw = sourceRead();
      if (!raw || typeof raw !== 'object' || Array.isArray(raw))
        return reject('source reader returned no valid object');
      if (raw.details && raw.details.admin_mode) {
        ready = true;
        return reject('game admin mode was active', true);
      }
      if (raw.state === 'unavailable')
        return reject(raw.reason || 'source reader reported unavailable');
      if (!['loading','menu','setup','playing','terminal'].includes(raw.state)
          || !Number.isFinite(raw.value) || raw.valid === false)
        return reject('source reader returned invalid state or metric');
      if (raw.best_value != null) {
        if (!Number.isFinite(raw.best_value)
            || !['max','min'].includes(raw.best_aggregation))
          return reject('source reader returned invalid best metric', true);
        if (['playing','terminal'].includes(raw.state)
            && (raw.best_aggregation === 'max'
                ? raw.best_value < raw.value : raw.best_value > raw.value))
          return reject('source reader best is worse than current metric', true);
      }
      if (raw.state !== 'loading') ready = true;
      if ('best_value' in raw) { sourceTracksBest = true; return counted(raw); }
      if (['playing','terminal'].includes(raw.state))
        best = best === null ? raw.value : Math.max(best, raw.value);
      return counted({...raw, best_value:best, best_aggregation:'max',
                      best_sampling:'browser_animation_frame'});
    } catch (error) {
      return reject('source reader failed: ' + String(error));
    }
  };
  delete globalThis.__ggaGroundTruthRead;
  Object.defineProperty(globalThis, '__ggaGroundTruthRead', {
    configurable:true,
    get:() => sourceRead || ready ? observe : undefined,
    set:reader => {
      sourceRead = typeof reader === 'function' ? reader : null;
      sourceTracksBest = false;
    }
  });
  const tick = () => {
    if (!sourceTracksBest) observe();
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();"""
