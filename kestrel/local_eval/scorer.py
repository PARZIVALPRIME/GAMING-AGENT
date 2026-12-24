#!/usr/bin/env python3
"""Local blind scorer for the Generalist Gaming Agent competition (evaluation side only).

    python local_eval/scorer.py --harness ../generalist-gaming-agent --agent agent/agent.py \
        --games all --minutes 3 --blind --out runs/my_run

It plays the four sample games through the official harness (gga.game.Game, the class the
evaluation service drives) and reports the organizers' 0..1 score:

    score = min(1, max(0, (value - floor) / (human - floor)))

  * value   the best reading of the game's own progress counter over the run. For off_line,
            asteroid_capitalist and blarglike it is read from the page through the harness's own
            Reader mechanism (readers_local.py). For cavebots (a WASM build with no page-visible
            counter) it is read from the screen by this evaluator (cave_reader.py). The AGENT never
            sees any of it: it gets pixels, the brief and the documented observation fields only.
  * human   games.json scoring.reference (asteroid 5760 dollars, blarglike 902, cavebots 600 s,
            off_line 781).
  * floor   games.json scoring.floor (blarglike 1), else 0; `--floors FILE` raises it to what a
            do-nothing agent measured here (written by `--agent idle --write-floors FILE`).

--blind hides game_id, title and genre, exactly what a hidden game sends, so the sample-game solvers
stay off and the generalist plays. --alt-briefs swaps in reworded briefs (nothing may key on the sample
games' exact text). --repeats N plays each game with N page seeds (GGA_SEED).

Timing fidelity (--sync, default on). On Kaggle the agent has its own CPU and every reply lands on the
next grid point (the executed v6.3/v7.1 notebooks report "lag": {"1": 899} for every game). A small
machine renders WebGL games several times slower than real time and shares one core between the
browser and the agent, so replies would slip grid points for reasons that do not exist on Kaggle.
With --sync the game is held at a grid point until the reply to the observation in hand is queued
(at most --hold-s of wall time), and that reply counts as received one frame after the handout.
A step slower than --hold-s is charged its real latency, as the harness does.

Stand-in model (--mock SCRIPT.py): an OpenAI-compatible endpoint inside this process whose reply
delays are in GAME time, so a 6 s coach is 6 s of play however slowly the machine renders. It tests
the code around the model (parsing, sandbox, controller hand-over, tournament), never model quality.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import importlib.util
import json
import os
import statistics
import sys
import threading
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAK = ("game_id", "title", "genre")
FAST_RENDER_ARGS = ["--webgl-antialiasing-mode=none", "--webgl-msaa-sample-count=0"]


def setup_paths(harness: Path, use_cv2_shim: bool = True) -> list[str]:
    """Put the harness and, where the real packages are missing, the local stand-ins on the path
    (of this process and of the agent's process). Returns what was added, for the report."""
    added = []
    extra = []
    if importlib.util.find_spec("playwright") is None:
        extra.append(str(HERE / "pwshim"))
        added.append("playwright stand-in (node driver)")
        if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ and Path("/opt/docgen-browsers").is_dir():
            os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/docgen-browsers"
    if use_cv2_shim and importlib.util.find_spec("cv2") is None:
        extra.append(str(HERE / "cv2shim"))
        added.append("opencv stand-in (numpy/scipy)")
    for p in [str(harness), str(HERE)] + extra:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(extra + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    os.environ.setdefault("GGA_ROOT", str(harness))
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("GGA_HEADLESS", "1")
    return added


def install_sync(hold_s: float, emu_frames: int = 1) -> dict:
    """Hold the game for the agent (see the module docstring). Returns a stats dict."""
    import gga.game as gg

    stats = {"held_points": 0, "hold_timeouts": 0, "hold_wall_s": 0.0}
    orig_at_point, orig_counted = gg.Game._at_point, gg.counted_frame

    async def at_point(self, point):
        t0 = time.monotonic()
        waited = False
        while True:
            with self._turn:
                deciding = (self._handed == point - 1 and not self._queued and self._handed_at is not None
                            and not self._driver_done and not self._stopped and not self._stopping)
            if not deciding:
                break
            waited = True
            if time.monotonic() - t0 >= hold_s:
                stats["hold_timeouts"] += 1
                break
            await asyncio.sleep(0.002)
        if waited:
            stats["held_points"] += 1
            stats["hold_wall_s"] += time.monotonic() - t0
        return await orig_at_point(self, point)

    def counted(run_frame, handed_run, latency_s, fps):
        if handed_run is None or latency_s is None:
            return run_frame
        if latency_s > hold_s:
            return orig_counted(run_frame, handed_run, latency_s, fps)
        return handed_run + emu_frames

    gg.Game._at_point = at_point
    gg.counted_frame = counted
    return stats


def tune_browser(fast_render: bool, load_hold_s: float | None) -> None:
    from gga import browser as gb
    if fast_render:
        for a in FAST_RENDER_ARGS:
            if a not in gb.CHROMIUM_ARGS:
                gb.CHROMIUM_ARGS.append(a)
    if load_hold_s is not None:
        gb.LOAD_HOLD_S = float(load_hold_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True, help="dataset root (contains gga/, games.json, assets/)")
    ap.add_argument("--agent", required=True, help="path to agent.py, or 'idle' for the do-nothing agent")
    ap.add_argument("--games", default="all", help="all, or comma-separated ids")
    ap.add_argument("--minutes", type=float, default=None, help="episode length (default: the game's own, 10)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--blind", action="store_true", help="hide game identity, as for hidden games")
    ap.add_argument("--alt-briefs", default=None, help="json {game: {description, controls}} to swap in")
    ap.add_argument("--salt", default="local")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-sync", action="store_true", help="charge the agent's real wall latency (needs a fast machine)")
    ap.add_argument("--hold-s", type=float, default=8.0, help="--sync: the longest the game is held for one reply")
    ap.add_argument("--no-fast-render", action="store_true", help="keep WebGL antialiasing (slower software rendering)")
    ap.add_argument("--load-hold-s", type=float, default=5.0, help="frames run before the episode clock starts (harness: 15)")
    ap.add_argument("--no-cv2-shim", action="store_true", help="without OpenCV, use the agent's numpy fallback instead")
    ap.add_argument("--floors", default=None, help="json {game: raw idle value} measured with --agent idle")
    ap.add_argument("--write-floors", default=None, help="write the raw values of this run as floors (use with --agent idle)")
    ap.add_argument("--mock", default=None, help="python file defining reply(kind, n, text, images, game_t) for a stand-in model")
    ap.add_argument("--mock-port", type=int, default=8017)
    ap.add_argument("--steps-log", action="store_true", help="write <game>_r<k>.jsonl with every step")
    ap.add_argument("--agent-env", action="append", default=[], help="KEY=VALUE passed to the agent process")
    args = ap.parse_args()

    harness = Path(args.harness).resolve()
    shims = setup_paths(harness, use_cv2_shim=not args.no_cv2_shim)
    for kv in args.agent_env:
        k, _, v = kv.partition("=")
        os.environ[k] = v

    import cave_reader
    import readers_local
    from gga import lockstep as ls
    from gga.agent_worker import DECISION_LIMIT_S, AgentError, AgentSession, AgentTimeout
    from gga.game import Game
    from gga.protocol import EpisodeEnded
    from gga.scoring import floor_of, normalize
    from gga.spec import load_games

    tune_browser(not args.no_fast_render, args.load_hold_s)
    sync_stats = None if args.no_sync else install_sync(args.hold_s)
    scored = readers_local.install(harness)
    specs = load_games()
    games = sorted(specs) if args.games == "all" else [g.strip() for g in args.games.split(",")]
    alt = json.loads(Path(args.alt_briefs).read_text()) if args.alt_briefs else {}
    idle_floors = json.loads(Path(args.floors).read_text()) if args.floors else {}
    out = Path(args.out or HERE.parent / "runs" / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)

    clock = {"game": None}                         # the game being played, for the stand-in model's game-time delays
    mock = None
    if args.mock:
        import mock_coach
        mock = mock_coach.start(args.mock, args.mock_port, lambda: clock["game"])
        os.environ["KESTREL_SET"] = ",".join(filter(None, [
            os.environ.get("KESTREL_SET", ""), f'llm_url="http://127.0.0.1:{args.mock_port}"']))

    agent_path = str((HERE.parent / "agent" / "idle_agent.py") if args.agent == "idle" else Path(args.agent).resolve())
    session = AgentSession(agent_path, str(out / "agent.log"))
    t_load = time.monotonic()
    agent = session.ready()
    load_s = time.monotonic() - t_load
    print(f"agent loaded in {load_s:.1f}s | page readers: {scored} + cavebots (screen) | blind={args.blind} "
          f"sync={not args.no_sync} | stand-ins: {shims or 'none'}", flush=True)

    def shown(obs, game_id):
        info = dict(obs.info)
        if args.blind:
            for k in LEAK:
                info.pop(k, None)
        if game_id in alt:
            info.update(alt[game_id])
        return dataclasses.replace(obs, info=info)

    def scale(game_id, raw):
        """The organizers' rule on a raw value; the floor is games.json's, raised to a measured idle value."""
        sc = dict(specs[game_id].scoring or {})
        if game_id in idle_floors:
            sc["idle"] = idle_floors[game_id]
        floor = floor_of(sc)
        if raw is None:
            return None, floor
        return normalize(float(raw), float(sc["reference"]), sc.get("direction", "maximize"), floor), floor

    results = []
    for game_id in games:
        for rep in range(args.repeats):
            seed = zlib.crc32(f"{args.salt}:{game_id}:{rep}".encode()) & 0xFFFFFFFF
            os.environ["GGA_SEED"] = str(seed)
            minutes = args.minutes or specs[game_id].minutes
            game = Game(game_id)
            clock["game"] = game
            cave = cave_reader.CaveReader() if game_id == "cavebots" else None
            row = {"game": game_id, "repeat": rep, "seed": seed, "minutes": minutes, "steps": 0, "refused": 0,
                   "status": "ok", "lag": {}}
            lat = []
            log = (out / f"{game_id}_r{rep}.jsonl").open("w") if args.steps_log else None
            t0 = time.monotonic()
            try:
                # a slow renderer must not run into the wall cap: the budget is game time
                game.initialize({"minutes": minutes, "wall_s": minutes * 60 * 30 + 900})
                tools = game.tools()
                end = ls.frames(minutes * 60)
                while not game.is_terminal():
                    try:
                        obs = game.get_observation()
                    except EpisodeEnded:
                        break
                    if game.is_terminal() or obs.info.get("remaining_s") == 0.0:
                        break
                    if cave is not None:
                        cave.see(obs.elapsed_s, obs.image)
                    if obs.frame is not None and obs.frame + ls.CADENCE > end:
                        continue
                    t_obs = time.monotonic()
                    try:
                        if agent.busy():
                            raise AgentTimeout("still deciding")
                        action = agent.step(shown(obs, game_id), tools, deadline=t_obs + DECISION_LIMIT_S, kill=False)
                        tool, params, meta = action.tool, action.params, action.meta
                    except AgentTimeout:
                        row["status"] = "decision_timeout"
                        break                              # the evaluation service ends the game here
                    except AgentError as exc:              # an exception in step(): the service plays skip
                        row["agent_errors"] = row.get("agent_errors", 0) + 1
                        row.setdefault("first_agent_error", f"{exc}\n{exc.traceback}"[-1500:])
                        if agent.closed:
                            agent = session.ready()
                        tool, params, meta = "skip", {}, {"fallback": "exception"}
                    think = time.monotonic() - t_obs
                    res = game.handle_tool(tool, params)
                    row["steps"] += 1
                    lat.append(think * 1000)
                    if not res.get("ok", False) and res.get("error") != "episode is stopped":
                        row["refused"] += 1
                        row.setdefault("first_refusal", f"{tool}: {res.get('error')}")
                    lag = None if res.get("frame") is None or obs.frame is None else (res["frame"] - obs.frame) // ls.CADENCE
                    if lag is not None:
                        row["lag"][str(lag)] = row["lag"].get(str(lag), 0) + 1
                    if log is not None:
                        log.write(json.dumps({"t": obs.elapsed_s, "frame": obs.frame, "tool": tool, "params": params,
                                              "ok": res.get("ok"), "err": res.get("error"),
                                              "think_ms": round(think * 1000, 1), "lag_points": lag, "meta": meta},
                                             default=repr) + "\n")
            except Exception as exc:  # noqa: BLE001
                row["status"] = f"error: {exc!r}"[:300]
            finally:
                try:
                    row["elapsed_s"] = game.elapsed_s
                except Exception:  # noqa: BLE001
                    pass
                game.stop()
                clock["game"] = None
                if log is not None:
                    log.close()
                if session.worker is not None:
                    session.worker.settle(DECISION_LIMIT_S)
            if cave is not None:
                row["raw"] = cave.best(row.get("elapsed_s"))
                row["reader"] = "screen"
                row["reader_detail"] = cave.detail()
            else:
                game.get_score()
                row["raw"] = game.best_value
                row["reader"] = "page"
            row["score"], row["floor"] = scale(game_id, row["raw"])
            row["reference"] = (specs[game_id].scoring or {}).get("reference")
            row["wall_s"] = round(time.monotonic() - t0, 1)
            rs = game.render_stats or {}
            row["speed"] = rs.get("speed")
            row["best_by_minute"] = rs.get("best_by_minute")
            row["cadence"] = {k: v for k, v in game.cadence_stats.items() if k != "lag"}
            if game.driver_error:
                row["status"] = f"error: {game.driver_error}"[:300]
            lat.sort()
            lat = lat or [0.0]
            row["think_ms_p50"], row["think_ms_p95"] = round(lat[len(lat) // 2], 1), round(lat[max(0, int(len(lat) * 0.95) - 1)], 1)
            n = sum(row["lag"].values()) or 1
            row["on_time"] = round(row["lag"].get("1", 0) / n, 3)
            results.append(row)
            sc = "-" if row["score"] is None else f"{row['score']:.3f}"
            print(f"{game_id:20s} r{rep} score={sc:>6s} raw={row['raw']} floor={row['floor']} ref={row['reference']} "
                  f"steps={row['steps']} refused={row['refused']} on_time={row['on_time']:.0%} "
                  f"think_p50={row['think_ms_p50']:.0f}ms speed={row['speed']} wall={row['wall_s']:.0f}s {row['status']}",
                  flush=True)
            (out / "results.json").write_text(json.dumps({"partial": True, "episodes": results}, indent=1, default=repr))
    session.close()
    if mock is not None:
        mock.stop()

    summary = {}
    for game_id in games:
        vals = [r["score"] for r in results if r["game"] == game_id and r["score"] is not None]
        raws = [r["raw"] for r in results if r["game"] == game_id and r["raw"] is not None]
        summary[game_id] = {"n": len(vals), "mean": statistics.fmean(vals) if vals else None,
                            "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                            "raw_mean": statistics.fmean(raws) if raws else None}
    means = [s["mean"] for s in summary.values() if s["mean"] is not None]
    overall = statistics.fmean(means) if means else None
    if args.write_floors:
        floors = {g: min(r["raw"] for r in results if r["game"] == g and r["raw"] is not None)
                  for g in games if any(r["game"] == g and r["raw"] is not None for r in results)}
        Path(args.write_floors).write_text(json.dumps(floors, indent=1))
        print("floors written:", floors)
    (out / "results.json").write_text(json.dumps(
        {"args": vars(args), "agent_load_s": round(load_s, 1), "stand_ins": shims, "sync": sync_stats,
         "mock": None if mock is None else mock.stats(), "summary": summary, "mean": overall, "episodes": results},
        indent=1, default=repr))
    print("\nper game (mean over repeats):")
    for g, s in summary.items():
        print(f"  {g:20s} " + ("unscored" if s["mean"] is None else f"{s['mean']:.3f}"
                               + (f" ± {s['sd']:.3f}" if s["sd"] is not None else "") + f"   raw {s['raw_mean']:.1f}"))
    if overall is not None:
        print(f"mean over {len(means)} games: {overall:.4f}")
    print(f"results: {out / 'results.json'}")


if __name__ == "__main__":
    main()
