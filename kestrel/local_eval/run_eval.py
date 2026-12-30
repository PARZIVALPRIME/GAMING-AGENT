#!/usr/bin/env python3
"""Local evaluation that plays like the evaluation service (kaggle_evaluation/gga_gateway.py).

    python local_eval/run_eval.py --harness ../generalist-gaming-agent --agent agent/agent.py \
        --games all --minutes 2 --repeats 3 --blind --out runs/my_run

What it does, and why it is faithful (each point checked against the harness source):
  * ONE agent process for the whole run, loaded before game 1 (gga.agent_worker.AgentSession),
    exactly like the service's single Agent().
  * The same loop as GGAGateway._play_episode: get_observation -> agent.step -> handle_tool.
    The game never waits (gga.game.Game drives itself in lockstep on its own thread).
  * A decision over 90 s ENDS THE GAME with its best score so far (service behaviour), unlike
    gga.runner, which plays skip and carries on.  --lenient restores the runner's behaviour.
  * Scores: gga.game.Game.get_score() = best valid reading of the game's own state, normalized
    by games.json (reference/floor).  Readers are local stand-ins (readers_local.py).
  * --blind strips game_id/title/genre from obs.info (what a hidden game sends: Game._info and
    gga_gateway._serialize_observation); --alt-briefs swaps in reworded briefs to test that
    nothing keys on the sample games' exact text.
  * --latency-ms adds a fixed delay before each reply is delivered, to emulate the gRPC relay
    between containers (unknown on Kaggle; measure it there through obs.last_action.wall_latency_s).
  * Seeds: GGA_SEED = crc32("<salt>:<game>:<repeat>") so repeats differ and runs are reproducible.

Outputs: <out>/results.json, <out>/<game>_r<k>.jsonl (per-step log), and a table on stdout.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAK = ("game_id", "title", "genre")


def _compat() -> None:
    """Python < 3.11: the harness expects asyncio timeouts to be the builtin TimeoutError; and a
    machine without greenlet can still run Playwright's async API with the stub in compat/."""
    compat = str(HERE / "compat")
    need_stub = False
    try:
        import greenlet  # noqa: F401
    except ImportError:
        need_stub = True
    if sys.version_info < (3, 11) or need_stub:
        if compat not in sys.path:
            sys.path.insert(0, compat)
        os.environ["PYTHONPATH"] = compat + os.pathsep + os.environ.get("PYTHONPATH", "")
        if sys.version_info < (3, 11):
            import asyncio
            import asyncio.exceptions
            asyncio.exceptions.TimeoutError = TimeoutError
            asyncio.TimeoutError = TimeoutError


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True, help="dataset root (contains gga/, games.json, assets/)")
    ap.add_argument("--agent", required=True, help="path to agent.py")
    ap.add_argument("--games", default="all", help="all, or comma-separated ids")
    ap.add_argument("--minutes", type=float, default=None, help="episode length (default: the game's own, 10)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--blind", action="store_true", help="hide game identity, as for hidden games")
    ap.add_argument("--alt-briefs", default=None, help="json {game: {description, controls}} to swap in")
    ap.add_argument("--latency-ms", type=float, default=0.0, help="extra transport delay per reply")
    ap.add_argument("--salt", default="local")
    ap.add_argument("--lenient", action="store_true", help="a >90 s decision plays skip instead of ending the game")
    ap.add_argument("--extra-readers", default=None, help="json of extra readers (see readers_local.install)")
    ap.add_argument("--browsers", default=None, help="PLAYWRIGHT_BROWSERS_PATH (default: harness kit copy in /tmp)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--agent-env", action="append", default=[], help="KEY=VALUE passed to the agent process")
    ap.add_argument("--truth-every", type=int, default=0,
                    help="v19: every N decisions log the harness reading (state, value) into the per-step jsonl "
                         "as 'truth' (gauntlet digest); 0 = off")
    ap.add_argument("--practice", default=None, help="gga-practice-pack root: register its readers (harness = its twin)")
    args = ap.parse_args()

    _compat()
    harness = Path(args.harness).resolve()
    sys.path.insert(0, str(harness))
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("GGA_ROOT", str(harness))
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("GGA_HEADLESS", "1")
    if args.browsers:
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = args.browsers
    elif "PLAYWRIGHT_BROWSERS_PATH" not in os.environ and (
            Path("/tmp/browsers").is_dir() or (harness / "kit" / "browsers").is_dir()):
        # the dataset folder may drop executable bits: use a copy
        tmp = Path("/tmp/browsers")
        if not tmp.is_dir():
            import shutil
            import subprocess
            shutil.copytree(harness / "kit" / "browsers", tmp)
            subprocess.run(["chmod", "-R", "+x", str(tmp)], check=False)
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(tmp)
    for kv in args.agent_env:
        k, _, v = kv.partition("=")
        os.environ[k] = v

    import readers_local
    from gga import lockstep as ls
    from gga.agent_worker import DECISION_LIMIT_S, AgentError, AgentSession, AgentTimeout
    from gga.game import Game
    from gga.protocol import EpisodeEnded
    from gga.spec import load_games

    extra = json.loads(Path(args.extra_readers).read_text()) if args.extra_readers else None
    scored = readers_local.install(harness, extra)
    if args.practice:
        sys.path.insert(0, str(Path(args.practice).resolve()))
        import gga.readers
        from gga_practice.install import practice_games
        from gga_practice.readers import build_readers
        gga.readers.READERS.update(build_readers(practice_games()))
        scored = sorted(set(scored) | set(practice_games()))
    specs = load_games()
    games = sorted(specs) if args.games == "all" else [g.strip() for g in args.games.split(",")]
    alt = json.loads(Path(args.alt_briefs).read_text()) if args.alt_briefs else {}
    out = Path(args.out or HERE.parent / "runs" / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)

    session = AgentSession(str(Path(args.agent).resolve()), str(out / "agent.log"))
    t_load = time.monotonic()
    agent = session.ready()
    load_s = time.monotonic() - t_load
    print(f"agent loaded in {load_s:.1f}s; local readers: {scored}; blind={args.blind}", flush=True)

    def shown(obs, game_id):
        info = dict(obs.info)
        if args.blind:
            for k in LEAK:
                info.pop(k, None)
        if game_id in alt:
            info.update(alt[game_id])
        return dataclasses.replace(obs, info=info)

    results = []
    for game_id in games:
        for rep in range(args.repeats):
            os.environ["GGA_SEED"] = str(zlib.crc32(f"{args.salt}:{game_id}:{rep}".encode()) & 0xFFFFFFFF)
            game = Game(game_id)
            row = {"game": game_id, "repeat": rep, "steps": 0, "refused": 0, "status": "ok", "lat_ms": [], "lag": {}}
            log = (out / f"{game_id}_r{rep}.jsonl").open("w")
            t0 = time.monotonic()
            try:
                game.initialize({"minutes": args.minutes} if args.minutes else {})
                tools = game.tools()
                end = ls.frames((args.minutes or specs[game_id].minutes) * 60)
                while not game.is_terminal():
                    try:
                        obs = game.get_observation()
                    except EpisodeEnded:
                        break
                    if game.is_terminal() or obs.info.get("remaining_s") == 0.0:
                        break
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
                        if not args.lenient:
                            break                      # the evaluation service ends the game here
                        tool, params, meta = "skip", {}, {"fallback": "timeout"}
                    except AgentError as exc:          # an exception in step(): the service plays skip
                        row["agent_errors"] = row.get("agent_errors", 0) + 1
                        row.setdefault("first_agent_error", f"{exc}\n{exc.traceback}"[-1500:])
                        if agent.closed:
                            agent = session.ready()
                        tool, params, meta = "skip", {}, {"fallback": "exception"}
                    think = time.monotonic() - t_obs
                    if args.latency_ms:
                        time.sleep(args.latency_ms / 1000.0)
                    res = game.handle_tool(tool, params)
                    row["steps"] += 1
                    row["lat_ms"].append(round(think * 1000, 1))
                    if not res.get("ok", False) and res.get("error") != "episode is stopped":
                        row["refused"] += 1
                        row.setdefault("first_refusal", f"{tool}: {res.get('error')}")
                    lag = None if res.get("frame") is None or obs.frame is None else (res["frame"] - obs.frame) // ls.CADENCE
                    if lag is not None:
                        row["lag"][str(lag)] = row["lag"].get(str(lag), 0) + 1
                    truth = None
                    if args.truth_every and row["steps"] % args.truth_every == 0:
                        try:
                            game.get_score()
                            rd = game.reading or {}
                            truth = {"state": rd.get("state"), "value": rd.get("value"),
                                     "best": game.best_value}
                        except Exception as exc:  # noqa: BLE001
                            truth = {"error": repr(exc)[:120]}
                    log.write(json.dumps({"t": obs.elapsed_s, "frame": obs.frame, "tool": tool, "params": params,
                                          "ok": res.get("ok"), "err": res.get("error"), "think_ms": round(think * 1000, 1),
                                          "lag_points": lag, "meta": meta, "truth": truth}, default=repr) + "\n")
            except Exception as exc:  # noqa: BLE001
                row["status"] = f"error: {exc!r}"[:300]
            finally:
                try:
                    row["elapsed_s"] = game.elapsed_s
                except Exception:  # noqa: BLE001
                    pass
                game.stop()
                log.close()
                if session.worker is not None:
                    session.worker.settle(DECISION_LIMIT_S)
            row["score"] = game.get_score()
            row["raw_best"] = game.best_value
            row["wall_s"] = round(time.monotonic() - t0, 1)
            rs = game.render_stats or {}
            row["speed"] = rs.get("speed")
            row["best_by_minute"] = rs.get("best_by_minute")
            row["cadence"] = {k: v for k, v in game.cadence_stats.items() if k != "lag"}
            if game.driver_error:
                row["status"] = f"error: {game.driver_error}"[:300]
            lat = sorted(row.pop("lat_ms")) or [0.0]
            row["think_ms_p50"], row["think_ms_p95"], row["think_ms_max"] = (
                lat[len(lat) // 2], lat[int(len(lat) * 0.95) - 1 if len(lat) > 1 else 0], lat[-1])
            n = sum(row["lag"].values()) or 1
            row["on_time"] = round(row["lag"].get("1", 0) / n, 3)   # replies that made the very next grid point
            results.append(row)
            sc = "-" if row["score"] is None else f"{row['score']:.3f}"
            print(f"{game_id:22s} r{rep} score={sc:>6s} raw={row['raw_best']} steps={row['steps']} "
                  f"refused={row['refused']} on_time={row['on_time']:.0%} p50={row['think_ms_p50']:.0f}ms "
                  f"p95={row['think_ms_p95']:.0f}ms speed={row['speed']} {row['status']}", flush=True)
    session.close()

    summary = {}
    for game_id in games:
        vals = [r["score"] for r in results if r["game"] == game_id and r["score"] is not None]
        summary[game_id] = {"n": len(vals), "mean": statistics.fmean(vals) if vals else None,
                            "sd": statistics.stdev(vals) if len(vals) > 1 else None}
    scored_means = [s["mean"] for s in summary.values() if s["mean"] is not None]
    overall = statistics.fmean(scored_means) if scored_means else None
    (out / "results.json").write_text(json.dumps(
        {"args": vars(args), "agent_load_s": round(load_s, 1), "summary": summary, "mean_scored": overall,
         "episodes": results}, indent=1, default=repr))
    print("\nper game (mean over repeats; sd):")
    for g, s in summary.items():
        print(f"  {g:22s} " + ("unscored (no local reader)" if s["mean"] is None
                               else f"{s['mean']:.3f}" + (f" ± {s['sd']:.3f}" if s["sd"] is not None else "")))
    if overall is not None:
        print(f"mean over the {len(scored_means)} scored games: {overall:.4f}")
    print(f"results: {out / 'results.json'}")


if __name__ == "__main__":
    main()
