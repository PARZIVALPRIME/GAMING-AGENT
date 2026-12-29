#!/usr/bin/env python3
"""A pool of open-source browser games played through the competition harness, for scored local runs.

    python local_eval/pool.py fetch --src ~/gga_pool_src
    python local_eval/pool.py build --src ~/gga_pool_src --harness ../generalist-gaming-agent --out /tmp/gga_pool
    python local_eval/run_eval.py --harness /tmp/gga_pool --extra-readers /tmp/gga_pool/extra_readers.json \
        --games $(python local_eval/pool.py ids) --blind --minutes 5 --agent agent/agent.py

`build` writes a harness copy whose games.json lists the pool games (published false, so hidden like the
test games), their assets, sha256 pins of the instrumented files, and the readers that expose each
game's own score variable. References are rough guesses at a competent human's 10-minute value, not
measurements: compare raw values between agent versions, use normalized scores only as a summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

LOADING = "return {state:'loading', value:0};"
EXTERNAL_HREF = re.compile(r"""(<a\b[^>]*?\bhref\s*=\s*)(["'])(?!#|javascript:)[^"']*\2""", re.I)

GAMES: dict[str, dict] = {
    "pool_2048": {
        "repo": "gabrielecirulli/2048", "commit": "478b6ec346e3787f589e4af751378d06ded4cbbc", "license": "MIT",
        "entry": "index.html", "title": "2048", "genre": "Puzzle", "reference": 8000,
        "description": "Slide numbered tiles on a 4x4 grid; two equal tiles that collide merge into one with their sum. "
                       "Score is the sum of all merged tiles; maximize it.",
        "controls": "Arrow keys slide all tiles. When no move is left the game is over: press R or click New Game to start again.",
        "hook": "js/application.js",
        "replace": [["new GameManager(4, KeyboardInputManager, HTMLActuator, LocalStorageManager);",
                     "globalThis.__gga2048 = new GameManager(4, KeyboardInputManager, HTMLActuator, LocalStorageManager);"]],
        "body": "const g = globalThis.__gga2048; if (!g) " + LOADING +
                "return {state: g.over ? 'terminal' : 'playing', value: g.score};",
    },
    "pool_tetris": {
        "repo": "jakesgordon/javascript-tetris", "commit": "e5c0c42f7dac0f3514a55eff656c6e22e95d68ed", "license": "MIT",
        "entry": "index.html", "title": "Tetris", "genre": "Puzzle", "reference": 6000,
        "description": "Falling blocks: rotate and place the pieces so they complete horizontal rows, which then clear. "
                       "Score rises for every piece placed and much more for clearing several rows at once; maximize it.",
        "controls": "Press Space to play. Left/Right arrows move the piece, Up rotates it, Down drops it faster. "
                    "When the stack reaches the top the game ends: press Space to play again.",
        "hook": "index.html",
        "body": "if (typeof score !== 'number') " + LOADING +
                "return {state: playing ? 'playing' : 'menu', value: score};",
    },
    "pool_flappy": {
        "repo": "nebez/floppybird", "commit": "efd2c7f740299688e524e57bfa3f635c9b857f82", "license": "Apache-2.0",
        "entry": "index.html", "title": "Floppy Bird", "genre": "Arcade", "reference": 30,
        "description": "Fly a bird through gaps between pipes without touching them or the ground. "
                       "Score is the number of pipes passed in one flight; maximize it.",
        "controls": "Press Space or click to flap (the bird falls otherwise). The first flap starts the game. "
                    "After a crash press Space to replay.",
        "hook": "js/main.js",
        "body": "if (typeof score !== 'number' || typeof states === 'undefined') " + LOADING +
                "const s = currentstate == states.GameScreen ? 'playing' : currentstate == states.ScoreScreen ? 'terminal' : 'menu';"
                "return {state: s, value: score};",
    },
    "pool_trex": {
        "repo": "wayou/t-rex-runner", "commit": "5455bfa408ec6b707c7300ff194b7390733a766d", "license": "BSD-3-Clause",
        "entry": "index.html", "title": "T-Rex Runner", "genre": "Platformer", "reference": 1500,
        "description": "A dinosaur runs to the right ever faster; jump over cacti and duck under birds. "
                       "Score is the distance run before crashing; maximize it.",
        "controls": "Press Space or Up to start and to jump; hold Down to duck. After a crash press Space to run again.",
        "hook": "index.js",
        "body": "const r = globalThis.Runner && Runner.instance_; if (!r) " + LOADING +
                "return {state: r.playing ? 'playing' : (r.crashed ? 'terminal' : 'menu'),"
                "        value: Math.round(Math.ceil(r.distanceRan) * 0.025)};",
    },
    "pool_hextris": {
        "repo": "Hextris/hextris", "commit": "3f4847dc8fd7dab3d1c87e6324b9159d92fbd396", "license": "GPL-3.0",
        "entry": "index.html", "title": "Hextris", "genre": "Puzzle", "reference": 2000,
        "description": "Coloured blocks fall onto a central hexagon from all sides; rotate it so that three or more "
                       "blocks of the same colour touch and clear. The game ends when blocks stack past the outer ring. "
                       "Score is the points from cleared blocks; maximize it.",
        "controls": "Press Enter or click the play button to start. Left/Right arrow keys rotate the hexagon. "
                    "After a game over press Enter to play again.",
        "hook": "js/main.js",
        "body": "if (typeof score !== 'number' || typeof gameState === 'undefined') " + LOADING +
                "return {state: (gameState == 1 || gameState == 2) ? 'playing' : 'menu', value: score};",
    },
    "pool_asteroids": {
        "repo": "dmcinnes/HTML5-Asteroids", "commit": "930301cbda83ed3b120f64b801d937d077ee2da0", "license": "MIT",
        "entry": "index.html", "title": "Asteroids", "genre": "Shooter", "reference": 10000,
        "description": "Pilot a ship among drifting asteroids and shoot them; large ones split into smaller ones. "
                       "Avoid collisions. Score is the points from destroyed asteroids and saucers; maximize it.",
        "controls": "Press Space to start. Left/Right arrows rotate, Up thrusts, Space fires. "
                    "When all ships are lost press Space to start again.",
        "hook": "game.js",
        "body": "if (typeof Game === 'undefined' || typeof Game.score !== 'number') " + LOADING +
                "return {state: 'playing', value: Game.score};",
    },
    "pool_racer": {
        "repo": "jakesgordon/javascript-racer", "commit": "3e8a060b5900755db27f899612a74a77427c853e", "license": "MIT",
        "entry": "v4.final.html", "title": "Outrun Racer", "genre": "Racing", "reference": 20000,
        "description": "Drive a car along a curvy, hilly road with traffic. Stay on the road and avoid the other cars, "
                       "which slow you down. Score is the total distance driven; maximize it.",
        "controls": "Hold Up to accelerate, Down to brake, Left/Right to steer. The race starts at once.",
        "hook": "common.js",
        "js": "(() => { let laps = 0, last = null;"
              " globalThis.__ggaGroundTruthRead = () => {"
              "  if (typeof position !== 'number' || typeof trackLength !== 'number' || !trackLength) " + LOADING +
              "  if (last !== null && position < last - trackLength / 2) laps += 1;"
              "  last = position;"
              "  return {state: 'playing', value: Math.floor((laps * trackLength + position) / segmentLength)}; }; })();",
    },
    "pool_pong": {
        "repo": "jakesgordon/javascript-pong", "commit": "ca3240536e4f79ab7144388e56ed19de715b6662", "license": "MIT",
        "entry": "index.html", "title": "Pong", "genre": "Sports", "reference": 9,
        "description": "Table tennis against the computer: move your paddle on the left to return the ball past the "
                       "computer's paddle on the right. Score is your points in one match (a match ends at 9); maximize it.",
        "controls": "Press 1 to start a single-player match. Q moves your paddle up, A moves it down. "
                    "After a match press 1 again.",
        "hook": "pong.js",
        "replace": [["initialize: function(runner, cfg) {", "initialize: function(runner, cfg) { globalThis.__ggaGame = this;"]],
        "body": "const p = globalThis.__ggaGame; if (!p || !p.scores) " + LOADING +
                "return {state: p.playing ? 'playing' : 'menu', value: p.scores[0]};",
    },
    "pool_breakout": {
        "repo": "jakesgordon/javascript-breakout", "commit": "eed59e2affa9423b93d2ac8ff93061bb88b33284", "license": "MIT",
        "entry": "index.html", "title": "Breakout", "genre": "Arcade", "reference": 3000,
        "description": "Bounce a ball off your paddle to break the rows of bricks above; do not let the ball fall past "
                       "the paddle. Score is the points from broken bricks; maximize it.",
        "controls": "Press Space to start and to launch the ball. Left/Right arrows move the paddle. "
                    "After the last life press Space to play again.",
        "hook": "breakout.js",
        "replace": [["initialize: function(runner, cfg) {", "initialize: function(runner, cfg) { globalThis.__ggaGame = this;"]],
        "body": "const g = globalThis.__ggaGame; if (!g || !g.score || typeof g.score.score !== 'number') " + LOADING +
                "return {state: 'playing', value: g.score.score};",
    },
    "pool_pacman": {
        "repo": "daleharvey/pacman", "commit": "3acc5e2bb10e93c8f08eceb1562e1a16d672a1c6", "license": "WTFPL",
        "entry": "index.html", "title": "Pacman", "genre": "Arcade", "reference": 3000,
        "description": "Guide Pac-Man through a maze eating dots while four ghosts chase you; eating a power pill lets "
                       "you eat the ghosts for a while. Score is the points from dots, pills and ghosts; maximize it.",
        "controls": "Press N to start a new game. Arrow keys move. After the last life press N again.",
        "hook": "pacman.js",
        "replace": [["user  = new Pacman.User({", "user  = globalThis.__ggaPac = new Pacman.User({"]],
        "body": "const u = globalThis.__ggaPac; if (!u) " + LOADING +
                "return {state: 'playing', value: u.theScore()};",
    },
    "pool_adarkroom": {
        "repo": "doublespeakgames/adarkroom", "commit": "1fada4620b6c66bd07bf15a3f1eb8223df8bc1d7", "license": "MPL-2.0",
        "entry": "index.html", "title": "A Dark Room", "genre": "Simulation", "reference": 1000,
        "description": "A text-based survival and village-building game: keep the fire burning, gather wood, build huts "
                       "and traps, and grow a village. Score is the resources stored plus 20 per building and 10 per "
                       "villager; maximize it.",
        "controls": "Click the buttons on the page (for example 'light fire', 'stoke fire', 'gather wood'); new buttons "
                    "and locations appear as the game goes on.",
        "hook": "script/scoring.js",
        "body": "try { if (typeof $SM === 'undefined') " + LOADING +
                " const sum = o => Object.values(o || {}).reduce((a, v) => a + (Number.isFinite(v) ? v : 0), 0);"
                " const v = sum($SM.get('stores')) + 20 * sum($SM.get('game.buildings')) + 10 * ($SM.get('game.population') || 0);"
                " return {state: 'playing', value: Math.floor(v)}; } catch (e) { " + LOADING + " }",
    },
    "pool_platformer": {
        "repo": "jakesgordon/javascript-tiny-platformer", "commit": "50cbd06c410efe768b7c76f4458387a194130339", "license": "MIT",
        "entry": "index.html", "title": "Tiny Platformer", "genre": "Platformer", "reference": 20,
        "description": "Run and jump around a single-screen level collecting gold treasure; jump on monsters from above "
                       "to defeat them (touching them otherwise sends you back to the start). Score is treasure collected "
                       "plus monsters defeated; maximize it.",
        "controls": "Left/Right arrows run, Space jumps. The level starts at once.",
        "hook": "platformer.js",
        "replace": [['case "player"   : player = entity; break;',
                     'case "player"   : player = globalThis.__ggaPlayer = entity; break;']],
        "body": "const p = globalThis.__ggaPlayer; if (!p || typeof p.collected !== 'number') " + LOADING +
                "return {state: 'playing', value: (p.collected || 0) + (p.killed || 0)};",
    },
}


def ids() -> list[str]:
    return list(GAMES)


def _name(repo: str) -> str:
    return repo.split("/")[1]


def fetch(src: Path) -> None:
    """Clone every pool game at its pinned commit (needs internet)."""
    src.mkdir(parents=True, exist_ok=True)
    for game, g in GAMES.items():
        d = src / _name(g["repo"])
        if not d.is_dir():
            subprocess.run(["git", "clone", "-q", f"https://github.com/{g['repo']}.git", str(d)], check=False)
        if not d.is_dir():
            print(f"{game}: clone failed", flush=True)
            continue
        subprocess.run(["git", "-C", str(d), "checkout", "-q", g["commit"]], check=False)
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        print(f"{game}: {g['repo']} @ {head[:10]}" + ("" if head == g["commit"] else "  (NOT the pinned commit)"), flush=True)


def build(src: Path, harness: Path, out: Path, games: list[str] | None = None,
          samples: list[str] | None = None) -> list[str]:
    """Harness copy with the pool games in games.json/assets, pins and readers. Returns the games built.
    samples: published sample games to play too (their assets are linked from the harness; run them --blind)."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(harness / "gga", out / "gga", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    registry = json.loads((harness / "games.json").read_text(encoding="utf-8"))
    pins = (harness / "assets.sha256").read_text(encoding="utf-8").rstrip("\n").splitlines()
    readers, built = {}, []
    for game in (list(GAMES) if games is None else games):
        g = GAMES[game]
        repo = src / _name(g["repo"])
        if not (repo / g["entry"]).is_file():
            print(f"{game}: not fetched, skipped", flush=True)
            continue
        dest = out / "assets" / "Pool" / game
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(repo, dest, ignore=shutil.ignore_patterns(".git"))
        # outbound links would navigate off the game (the harness has no network); the test builds have none
        for page in dest.rglob("*.html"):
            html = page.read_text(encoding="utf-8", errors="replace")
            page.write_text(EXTERNAL_HREF.sub(r"\1\2#\2", html), encoding="utf-8")
        hook = f"Pool/{game}/{g['hook']}"
        text = (out / "assets" / hook).read_text(encoding="utf-8")
        bad = [a for a, _ in g.get("replace", ()) if text.count(a) != 1]
        if bad:
            print(f"{game}: anchor not found once in {g['hook']}: {bad[0][:60]!r}; skipped", flush=True)
            continue
        pins.append(f"{hashlib.sha256((out / 'assets' / hook).read_bytes()).hexdigest()}  {hook}")
        js = g.get("js") or ("globalThis.__ggaGroundTruthRead=()=>{" + g["body"] + "};")
        readers[game] = {"path": hook, "js": js, "replace": g.get("replace", [])}
        registry["games"][game] = {
            "title": g["title"], "genre": g["genre"], "description": g["description"], "controls": g["controls"],
            "split": "pool", "published": False, "entry": f"Pool/{game}/{g['entry']}",
            "scoring": {"metric": "score", "direction": "maximize", "reference": g["reference"], "floor": g.get("floor", 0)},
        }
        built.append(game)
    for sid in samples or []:
        entry = registry["games"].get(sid, {}).get("entry")
        if not entry:
            print(f"{sid}: not a game of this harness, skipped", flush=True)
            continue
        top = Path(*Path(entry).parts[:2])
        dest = out / "assets" / top
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.symlink_to(harness / "assets" / top, target_is_directory=True)
            except OSError:
                shutil.copytree(harness / "assets" / top, dest)
        built.append(sid)
    (out / "games.json").write_text(json.dumps(registry, indent=1), encoding="utf-8")
    (out / "assets.sha256").write_text("\n".join(pins) + "\n", encoding="utf-8")
    (out / "extra_readers.json").write_text(json.dumps(readers, indent=1), encoding="utf-8")
    for d in ("kit",):
        if (harness / d).is_dir() and not (out / d).exists():
            try:
                (out / d).symlink_to(harness / d, target_is_directory=True)
            except OSError:
                pass
    print(f"pool built at {out}: {', '.join(built)}", flush=True)
    return built


def add_gym(gym: Path, out: Path, games: list[str] | None = None) -> list[str]:
    """Add the games of the abishek9324/gga-game-gym dataset (games/, games_gym.json, readers.json) to a pool
    harness built by build(): assets, pins, hidden registry rows and readers. Returns the games added."""
    registry = json.loads((out / "games.json").read_text(encoding="utf-8"))
    pins = (out / "assets.sha256").read_text(encoding="utf-8").rstrip("\n").splitlines()
    readers = json.loads((out / "extra_readers.json").read_text(encoding="utf-8"))
    rows = json.loads((gym / "games_gym.json").read_text(encoding="utf-8"))["games"]
    defs = json.loads((gym / "readers.json").read_text(encoding="utf-8"))
    added = []
    for game in (list(rows) if games is None else games):
        row, r = rows.get(game), defs.get(game)
        if row is None or r is None:
            print(f"{game}: not in the gym, skipped", flush=True)
            continue
        top = Path(*Path(row["entry"]).parts[:2])
        dest = out / "assets" / top
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(gym / "games" / top, dest)
        sha = hashlib.sha256((out / "assets" / r["path"]).read_bytes()).hexdigest()
        if sha != r["sha256"]:
            print(f"{game}: reader file changed (sha mismatch), skipped", flush=True)
            continue
        pins.append(f"{sha}  {r['path']}")
        readers[game] = {"path": r["path"], "gym_js": r["js"]}
        registry["games"][game] = {**row, "published": False, "split": "gym"}
        added.append(game)
    (out / "games.json").write_text(json.dumps(registry, indent=1), encoding="utf-8")
    (out / "assets.sha256").write_text("\n".join(pins) + "\n", encoding="utf-8")
    (out / "extra_readers.json").write_text(json.dumps(readers, indent=1), encoding="utf-8")
    print(f"gym games added: {', '.join(added)}", flush=True)
    return added


def pack(src: Path, out: Path) -> None:
    """Zip the fetched games (no .git) with a POOL_SRC.txt marker, for upload as a Kaggle dataset."""
    import zipfile
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("POOL_SRC.txt", "\n".join(f"{g['repo']} {g['commit']} {g['license']}" for g in GAMES.values()) + "\n")
        for g in GAMES.values():
            d = src / _name(g["repo"])
            for p in sorted(d.rglob("*")):
                # Kaggle unpacks nested archives too; one beside a same-named folder fails dataset creation
                if p.suffix.lower() in (".zip", ".gz", ".tar", ".7z", ".rar"):
                    continue
                if p.is_file() and ".git" not in p.relative_to(d).parts:
                    z.write(p, p.relative_to(src).as_posix())
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "build", "ids", "pack"))
    ap.add_argument("--src", default=str(Path.home() / "gga_pool_src"))
    ap.add_argument("--harness", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--games", default=None, help="comma-separated subset")
    a = ap.parse_args()
    if a.cmd == "ids":
        print(",".join(ids()))
    elif a.cmd == "fetch":
        fetch(Path(a.src))
    elif a.cmd == "pack":
        pack(Path(a.src), Path(a.out or "gga_pool_src.zip"))
    else:
        if not (a.harness and a.out):
            sys.exit("build needs --harness and --out")
        build(Path(a.src), Path(a.harness), Path(a.out), a.games.split(",") if a.games else None)


if __name__ == "__main__":
    main()
