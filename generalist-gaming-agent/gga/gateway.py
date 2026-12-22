"""Trusted HTTP gateway: gga.game.Game behind five routes, for agents in
another process (the local stand-in for the evaluation service's gRPC boundary).
A local run is not a sandbox: an agent under the same user on the same machine
could call these routes itself. The evaluation service keeps the agent apart.

    GET  /health       liveness, elapsed time, terminal flag, current score and reader state
    GET  /tools        the universal action space
    GET  /observation  the grid point the last reply took effect at: its frame, the frames
                       since the previous point, held inputs, elapsed time, game info,
                       frame, program, program_left_s, history
    POST /action       {"tool": ..., "params": {...}}; it returns once the reply has taken
                       effect at its grid point, with the verdict there
    POST /stop         end the episode; returns the score and recording path

The Game owns the browser, the clock, and the deadline; this file only
serializes it, and stops once the runner that started it is gone
(GGA_RUNNER_FD, watch_runner). Launch under xvfb-run:

    python -m gga.gateway --game off_line --port 18600 --minutes 1
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import os
import signal
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from . import lockstep as ls
from .game import Game
from .protocol import EpisodeEnded, minutes_arg


def log(msg: str) -> None:
    """One line per lifecycle event on stderr (the runner keeps it as gateway.log)."""
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def create_app(game_id: str, minutes: float | None = None, video_dir: str | None = None) -> FastAPI:
    game = Game(game_id, video_dir=video_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        log(f"{game_id}: initializing (minutes={minutes or game.spec.minutes})")
        try:
            await asyncio.to_thread(game.initialize, {"minutes": minutes} if minutes else {})
        except Exception as exc:
            log(f"{game_id}: initialize failed: {exc!r}")
            raise
        log(f"{game_id}: ready, clock running")
        try:
            yield
        finally:                               # SIGTERM still flushes the recording
            await asyncio.to_thread(game.stop)

    # sync routes run in a thread pool; the Game serializes browser access
    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        score, reading = game.get_score(), game.reading or {}
        return {"ok": True, "game": game_id, "elapsed_s": game.elapsed_s,
                "terminal": game.is_terminal(), "score": score, "driver_error": game.driver_error,
                "state": reading.get("state"), "value": reading.get("value"),
                "reason": reading.get("reason"),
                "best_value": reading.get("best_value"),
                # the game's own points where a reader adds partial credit on top
                "native": (reading.get("details") or {}).get("native")}

    @app.get("/tools")
    def tools():
        return [asdict(t) for t in game.tools()]

    @app.get("/observation")
    def observation():
        try:
            obs = game.get_observation()
        except EpisodeEnded as exc:
            return JSONResponse({"ok": False, "code": "episode_ended", "error": str(exc)},
                                status_code=410)
        b64 = lambda b: base64.b64encode(b).decode()
        strip = lambda frames: [{"elapsed_s": t, "image_b64": b64(j), "frame": round(t * ls.FPS)}
                                for t, j in frames]
        return {"image_b64": b64(obs.image), "elapsed_s": obs.elapsed_s, "info": obs.info,
                "frames": strip(obs.frames), "history": strip(obs.history), "held": obs.held,
                "program_left_s": obs.program_left_s, "last_action": obs.last_action,
                "frame": obs.frame, "program": obs.program}

    @app.post("/action")
    def action(body: dict):
        params, notice = body.get("params"), body.get("notice")
        result = game.handle_tool(str(body.get("tool")), {} if params is None else params,
                                  notice if isinstance(notice, str) and len(notice) <= 300 else None,
                                  body.get("unseen") is not True)
        return result if result["ok"] else JSONResponse(result, status_code=400)

    @app.post("/stop")
    def stop():
        elapsed = game.elapsed_s              # before the teardown, which takes seconds
        game.stop()
        log(f"{game_id}: stopped at {elapsed}s, score={game.get_score()}, reading={game.reading}")
        if game.wall_capped is not None:
            log(f"{game_id}: wall time ran out at {game.wall_capped}s of game time")
        log(f"{game_id}: replies {game.cadence_stats}, pictures {game.picture_stats}")
        if game.driver_error:
            log(f"{game_id}: the game failed: {game.driver_error}")
        if game.render_stats:
            log(f"{game_id}: render {game.render_stats}")
        score = game.get_score()
        return {"ok": True, "score": score,
                "raw_best": None if score is None else game.best_value,   # a voided run has none
                "video": game.video, "elapsed_s": elapsed, "video_start_s": game.video_start_s,
                "driver_error": game.driver_error, "cadence_stats": game.cadence_stats,
                "render_stats": game.render_stats,
                "reading": game.reading,       # the raw metric and reader state behind the score
                **({"observer_failures": game.observer_failures} if game.observer_failures else {}),
                **({"wall_capped_s": game.wall_capped} if game.wall_capped is not None else {})}

    return app


def watch_runner(fd: int) -> threading.Thread:
    """GGA_RUNNER_FD: the read end of a pipe whose write end only the runner holds, so a
    read returns empty once the runner is gone, however it ended. Then stop as SIGTERM
    does: the episode ends and Chromium closes, and xvfb-run removes its display."""
    def watch() -> None:
        while os.read(fd, 1):                  # nothing is ever written
            pass
        log("the runner is gone: stopping")
        os.kill(os.getpid(), signal.SIGTERM)
    thread = threading.Thread(target=watch, name="gga-runner-watch", daemon=True)
    thread.start()
    return thread


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--minutes", type=minutes_arg, default=None)
    ap.add_argument("--video-dir", default=None)
    args = ap.parse_args()

    if os.environ.get("GGA_RUNNER_FD"):
        watch_runner(int(os.environ["GGA_RUNNER_FD"]))
    import uvicorn
    uvicorn.run(create_app(args.game, args.minutes, args.video_dir),
                host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
