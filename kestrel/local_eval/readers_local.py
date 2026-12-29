"""Local stand-in score readers for the four sample games.

The participant dataset ships no readers (gga/readers/__init__.py is empty), so local runs
are unscored. These read each game's OWN counter from the page, through the harness's own
Reader/Hook mechanism (gga/state.py), so local scores use the same code path as the
evaluation (best reading over the run, normalized by games.json).

Provenance: the three JS readers follow the public notebook "gga-first-agent-qwen-and-pixel-solvers"
(Sameer Shaikh); verified here against the bundle (anchors occur exactly once, sha256 pinned
from assets.sha256). They are NOT the organizers' readers: treat local scores as estimates.
cavebots is a Go/WASM build with no page-visible counter: it gets no reader (scored None) and
is reported through proxies only.

Never imported by the submission; evaluation-side only.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path


def install(harness_root: Path, extra: dict | None = None) -> list[str]:
    """Register local readers into gga.readers.READERS. Returns the game ids that got one."""
    import gga.readers
    from gga.state import Hook, Reader

    # gga/browser.py imports gga.readers.pause for any game that has a reader; it is withheld too.
    pause = types.ModuleType("gga.readers.pause")
    pause.pause_input_script = lambda game_id: None
    pause.without_pause = lambda reader: reader
    sys.modules["gga.readers.pause"] = gga.readers.pause = pause

    pins = {}
    for line in (harness_root / "assets.sha256").read_text().splitlines():
        if line.strip():
            sha, path = line.split(None, 1)
            pins[path.strip()] = sha

    def js_reader(game, path, body, replace=()):
        return Reader(game, (Hook(path, pins[path], replace=tuple(replace),
                                  append="globalThis.__ggaGroundTruthRead=()=>{" + body + "};"),))

    readers = {
        "off_line": js_reader(
            "off_line", "Racing/off-line/web_build/src/js/script.js",
            "if (typeof score !== 'number') return {state:'loading', value:0};"
            "return {state:'playing', value:Math.floor(score/10), details:{ticks:score}}"),
        "asteroid_capitalist": js_reader(
            "asteroid_capitalist", "Action/asteroid-capitalist/web_build/dist/app.js",
            "const x = globalThis.__ggaAsteroid;"
            "return x ? {state:'playing', value:x.score} : {state:'loading', value:0}",
            replace=(("var x={score:0};", "var x={score:0};globalThis.__ggaAsteroid=x;"),)),
        "blarglike": js_reader(
            "blarglike", "Adventure/blarglike/web_build/html5game/Blarglike.js",
            "const g = globalThis.global;"
            "if (!g || typeof g.gmlplayer_floor !== 'number' || typeof g.gmlplayer_nutrients !== 'number')"
            "  return {state:'loading', value:0};"
            "return {state:'playing', value:g.gmlplayer_floor * g.gmlplayer_nutrients,"
            "        details:{floor:g.gmlplayer_floor, nutrients:g.gmlplayer_nutrients}}"),
    }
    # extra open games: {"game_id": {"path": "<file under assets/>", "body": "<js returning {state,value}>",
    #                                "replace": [[anchor, replacement], ...]}}  ("js": full script instead of body)
    for game, spec in (extra or {}).items():
        replace = tuple(tuple(r) for r in spec.get("replace", ()))
        if "gym_js" in spec:                            # game-gym readers: a function body, wrapped by the harness
            from gga.state import reader_js
            js = reader_js(spec["gym_js"])
            if spec["path"].endswith(".html"):
                js = "<script>" + js + "</script>"
            readers[game] = Reader(game, (Hook(spec["path"], pins[spec["path"]], append=js),))
        elif "js" in spec:
            js = spec["js"]
            if spec["path"].endswith(".html"):
                js = "<script>" + js + "</script>"
            readers[game] = Reader(game, (Hook(spec["path"], pins[spec["path"]], replace=replace, append=js),))
        else:
            readers[game] = js_reader(game, spec["path"], spec["body"], replace)
    gga.readers.READERS.update(readers)
    return sorted(readers)
