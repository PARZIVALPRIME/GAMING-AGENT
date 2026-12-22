"""Episode runner: gateway and supervised agent in separate processes, one game at a time.

    python -m gga.runner --game off_line --agent random --minutes 1
    python -m gga.runner --games all --agent submission/agent.py
    python -m gga.runner --games private --agent qwen    # one split only

Every game runs in lockstep (gga/lockstep.py) at 20 frames per game second
with a grid point every 4 frames: the game runs by itself on a virtual clock,
held to real time, on a fixed grid of decision points every 4 frames (200 ms).
A reply takes effect at the first grid point after the frame it counts as
received at (the frames run when it arrives, or on a slow render the frames a
full-speed game would have run since the observation), and the agent's next
observation is that point; the agent's own clock is the real one, as in the
evaluation service, which plays the same way. The episode is --minutes of game
time; on a machine too slow to render it in time it ends where the game stands
30 s (a quarter of the allowance, if that is less) before its wall-clock
allowance (the budget plus gga.game.WALL_SLACK_S, load included) runs out, and
episode.json's render_stats says how fast the game ran.

One agent process serves every game of a run, loaded before the first game's
clock starts (the evaluation service keeps one Agent for its whole run); its
prints go to runs/<stamp>_<agent>/agent.log. A game that crashes is played
once more, and scores 0 if it crashes again. A decision that takes over
DECISION_LIMIT_S (90 s) ends the game in the evaluation service; here skip is
played in its place, the game runs on, and the agent's next observation says so
(last_action["notice"], which also covers an exception in step()). The exit
status is non-zero when any game did not finish cleanly. SIGTERM or SIGHUP stops
a run as Ctrl-C does: the game in progress is torn down and its episode.json
says "interrupted"; one that comes while a game is torn down takes effect once
that is done.

--salt SALT (or GGA_SEED_SALT) seeds each game as the evaluation's gateway does,
GGA_SEED = crc32("SALT:<game>"); otherwise every game gets GGA_SEED or the public
default seed. runs/<stamp>_<agent>/run.json records what the run's scores depend on
(commit, uncommitted changes, games.json, the agent, the settings, the host and its
load), never a key, seed or salt. A gateway stops by itself once its runner is gone.

Artifacts per episode in runs/<stamp>_<agent>/<game>/: episode.json (status, steps,
score, video path), steps.jsonl (one record per decision: the action, the
agent's notes, and, on the steps the score was polled, its reading then: every
fifth step), final.jpg (the last frame the agent observed), video/*.webm (the
sealed recording), and with --frames what the agent saw at each step:
frames/NNNN.jpg plus frames/NNNN_strip.jpg.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import zlib
from pathlib import Path

from .agent_worker import DECISION_LIMIT_S, AgentError, AgentSession, AgentTimeout
from . import lockstep as ls
from .client import GatewayClient
from .protocol import EpisodeEnded, Observation, fallback_action, minutes_arg, notice
from .browser import SEED_ENV
from .scoring import print_run
from .spec import REPO, load_games, unknown_games

# a slow start takes the launch (Playwright's 30 s), the navigation (60 s), the 300-frame
# hold (15 s at full speed, longer on a slow render) and the blank-render wait (45 s): about 150 s
HEALTH_TIMEOUT_S = 180
HEALTH_POLL_S = 0.1
MIN_FREE_GB = 2                                # a 10-minute webm is ~60 MB; a full disk truncates artifacts
# The settings run.json records with their values: what changes how games are played or what
# the agents do. Any other GGA_* variable is listed by name only: it may hold a key or a seed.
RUN_ENV = ("GGA_HEADLESS", "GGA_DECISION_LIMIT_S", "GGA_AGENT_LOAD_LIMIT_S", "GGA_VLLM_MODEL")


def _write_json(path: Path, record: dict) -> None:
    """Whole or not at all: a run killed mid-write leaves the previous file, never half of one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=1))
    temporary.replace(path)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _xvfb_run() -> list[str]:
    """`-a` picks a display number racily: concurrent runs can share one, and the
    first to exit takes the others' Chromium with it. `-d` (Fedora/RHEL's
    xvfb-run) lets Xvfb choose a free display; elsewhere fall back to `-a`."""
    if os.environ.get("GGA_HEADLESS") == "1":
        return []
    if shutil.which("xvfb-run") is None:
        raise RuntimeError("xvfb-run is required; install Xvfb or explicitly set GGA_HEADLESS=1")
    usage = subprocess.run(["xvfb-run", "--help"], capture_output=True, text=True).stdout
    return ["xvfb-run", "-d" if "--auto-display" in usage else "-a"]


# A pipe for this process's lifetime, made by its first gateway launch (not at import, which
# every spawned agent worker repeats): only it holds the write end, so every gateway it starts
# reads EOF from the other end once it is gone, however it ended (SIGKILL included).
_lifeline: tuple[int, int] | None = None


def _launch_gateway(game_id: str, port: int, minutes: float | None, out: Path) -> subprocess.Popen:
    global _lifeline
    env = dict(os.environ)
    env.pop("DISPLAY", None)               # xvfb-run provides the display
    _lifeline = _lifeline or os.pipe()     # neither end is inherited unless passed
    env["GGA_RUNNER_FD"] = str(_lifeline[0])   # the gateway stops once this runner is gone (gga/gateway.py)
    return subprocess.Popen(
        _xvfb_run() + [sys.executable, "-m", "gga.gateway",
         "--game", game_id, "--port", str(port),
         "--video-dir", str(out / "video")] + (["--minutes", str(minutes)] if minutes else []),
        cwd=REPO, env=env, stdout=(out / "gateway.log").open("w"),
        stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(_lifeline[0],))


def _save_frames(out: Path, step: int, obs: Observation) -> None:
    """The observation the agent was handed: its frame, and the frames before it
    side by side. steps.jsonl records
    obs_image_sha256 for this file and meta["image_sha256"] for whatever the
    agent sent its model."""
    from PIL import Image
    out.mkdir(exist_ok=True)
    (out / f"{step:04d}.jpg").write_bytes(obs.image)
    if not obs.frames:
        return
    ims = [Image.open(io.BytesIO(jpeg)) for _, jpeg in obs.frames]
    sheet = Image.new("RGB", (sum(im.width for im in ims), max(im.height for im in ims)))
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width
    sheet.save(out / f"{step:04d}_strip.jpg", "JPEG", quality=85)


def _wait_healthy(client: GatewayClient, gateway: subprocess.Popen,
                  timeout_s: float | None = None) -> bool:
    deadline = time.monotonic() + (HEALTH_TIMEOUT_S if timeout_s is None else timeout_s)
    while (remaining := deadline - time.monotonic()) > 0:
        if gateway.poll() is not None:     # died at startup (e.g. broken bundle)
            return False
        try:
            # Before readiness the port refuses at once; once bound, a slow first
            # health (a browser read) must be awaited, not abandoned and re-queued.
            if client.health(timeout_s=remaining).get("ok"):
                return True
        except OSError:
            pass
        if (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(HEALTH_POLL_S, remaining))
    return False


def _end_frame(game_id: str, minutes: float | None) -> int | None:
    """The episode's last frame, None without a budget: the gateway plays the
    game's own length when `minutes` is 0 or None, as the Game counts it."""
    m = minutes or load_games()[game_id].minutes
    return ls.frames(m * 60) if m else None


def _turn(session: AgentSession, agent, obs: Observation, tools, deadline: float, meta: dict):
    """The agent's reply to `obs`, or skip with the reason the harness plays it in
    the agent's place (gga.protocol.NOTICES). The game never ends for it: a
    decision past `deadline` (DECISION_LIMIT_S) keeps running (busy) while skips
    play, and its late answer is discarded; an exception or an unusable reply is
    skipped; a dead process is started again. Returns (action, cause, seen, agent);
    action None ends the episode: a dead agent could not be started again. `seen`
    False: the agent was not shown `obs`."""
    def skip(cause):
        meta["harness_skips"] = meta.get("harness_skips", 0) + 1
        return fallback_action({"fallback": cause})

    def restart():
        try:
            return session.ready()
        except (AgentError, AgentTimeout) as load:
            meta["agent_restart_error"] = str(load)
            return None

    if agent.busy():
        return skip("decision_timeout"), "decision_timeout", False, agent
    if agent.closed:                           # it died while a late decision ran (busy() closed it)
        fresh = restart()                      # a fresh Agent has seen nothing of this game
        return (None, None, True, agent) if fresh is None else (skip("agent_restarted"), "agent_restarted",
                                                                False, fresh)
    try:
        return agent.step(obs, tools, deadline=deadline, kill=False), None, True, agent
    except AgentTimeout as exc:
        meta["decision_timeouts"] = meta.get("decision_timeouts", 0) + 1
        meta.setdefault("decision_timeout", {"elapsed_s": obs.elapsed_s, "reason": str(exc),
                                             "limit_s": DECISION_LIMIT_S})
        meta.setdefault("status", "decision_timeout")     # a label: here the game runs on
        return skip("decision_timeout"), "decision_timeout", True, agent
    except AgentError as exc:                  # an agent crash ends no episode
        meta["agent_errors"] = meta.get("agent_errors", 0) + 1
        if meta["agent_errors"] == 1:          # the first error is the informative one
            meta["agent_error"] = str(exc)
            meta["agent_traceback"] = exc.traceback
        elif str(exc) != meta["agent_error"]:
            meta["agent_last_error"] = str(exc)
        meta.setdefault("status", "agent_error")
        if agent.closed:                       # a dead process: a fresh agent plays on
            fresh = restart()
            return (None, None, True, agent) if fresh is None else (skip("agent_restarted"),
                                                                    "agent_restarted", False, fresh)
        cause = "unusable_reply" if exc.error_class == "UnusableReply" else "agent_exception"
        action = skip(cause)
        action.meta.update(error_class=exc.error_class, error=str(exc)[:200])
        return action, cause, True, agent


def _notice(cause: str | None, action) -> str | None:
    """last_action["notice"] for a skip the harness played in the agent's place."""
    return None if cause is None else notice(cause, limit_s=DECISION_LIMIT_S,
                                             error_class=action.meta.get("error_class", ""))


def _act(client, action, cause, seen: bool) -> dict:
    """client.act with the notice and `seen` when they apply (none for the agent's own reply)."""
    text = _notice(cause, action)
    return client.act(action, **({"notice": text} if text else {}), **({} if seen else {"seen": False}))


def _play(client: GatewayClient, session: AgentSession, agent, tools, log, meta: dict,
          frames_dir: Path | None, end: int | None = None):
    """The game does not wait. Each reply takes effect at the first grid
    point after the frame it counts as received at (D2': the frames run, or on
    a slow render the frames a full-speed game would have run; the gateway
    returns once it has), and the next observation is that point. A point with
    no grid point after it gets no reply: the runner waits for the end."""
    obs = None
    while True:
        turn_started = time.monotonic()
        try:
            obs = client.observe()
        except EpisodeEnded:
            break
        observed = time.monotonic()
        if obs.info.get("remaining_s") == 0.0:
            break                              # the episode has ended
        if end is not None and obs.frame is not None and obs.frame + ls.CADENCE > end:
            continue                           # no grid point is left: wait for the end (its last frames run)
        if frames_dir is not None:
            _save_frames(frames_dir / "frames", meta["steps"] + 1, obs)
        t0 = time.monotonic()
        action, cause, seen, agent = _turn(session, agent, obs, tools, observed + DECISION_LIMIT_S, meta)
        if action is None:
            break
        if seen and (obs.last_action or {}).get("dropped"):  # lost inputs the agent was told of
            meta["dropped"] = meta.get("dropped", 0) + 1
        action_started = time.monotonic()
        result = _act(client, action, cause, seen)
        action_finished = time.monotonic()
        meta["steps"] += 1
        error = result.get("error")
        if not result.get("ok", False) and error != "episode is stopped":
            meta["action_errors"] = meta.get("action_errors", 0) + 1
            meta.setdefault("first_action_error", {"step": meta["steps"], "tool": action.tool,
                                                   "error": error})
        health = client.health() if meta["steps"] % 5 == 1 else {}
        effect = result.get("frame")
        log.write(json.dumps({
            "step": meta["steps"], "elapsed_s": obs.elapsed_s, "frame": obs.frame,
            "received_frame": result.get("received_frame"), "run_frame": result.get("run_frame"),
            "wall_latency_s": result.get("wall_latency_s"), "effect_frame": effect,
            # the grid frames the reply waited for: its latency on the game clock
            "latency_frames": None if effect is None or obs.frame is None else effect - obs.frame,
            "action_sent_s": None if effect is None else round(effect / ls.FPS, 3),   # for gga/replay.py
            "action_sent_wall_s": result.get("wall_at_s"),           # where gga/replay.py places it
            "reply_s": round(action_started - observed, 4),       # observation in hand -> reply sent
            "timings_s": {k: round(v, 4) for k, v in {
                "observation": observed - turn_started, "agent": action_started - t0,
                "action": action_finished - action_started}.items()},
            "tool": action.tool, "params": action.params, "ok": result.get("ok", False),
            "error": error, **({"replaced": result["replaced"]} if result.get("replaced") else {}),
            **({"dropped": result["dropped"]} if result.get("dropped") else {}),
            "score": health.get("score"), "state": health.get("state"), "value": health.get("value"),
            "obs_image_sha256": hashlib.sha256(obs.image).hexdigest(),
            "frames": [round(t * ls.FPS) for t, _ in obs.frames],
            "frames_sha256": [hashlib.sha256(j).hexdigest()[:16] for _, j in obs.frames],
            "history_frames": len(obs.history),
            "meta": action.meta}, default=repr) + "\n")
        log.flush()
    return obs, agent


def run_episode(game_id: str, agent_name: str, minutes: float | None, out: Path,
                frames: bool = False, session: AgentSession | None = None) -> dict:
    """One game. The agent is loaded before the gateway (and the game clock)
    starts; pass a `session` to keep one agent process across games, as the
    evaluation service keeps one Agent for its whole run."""
    out.mkdir(parents=True, exist_ok=True)
    own = session is None
    if own:
        session = AgentSession(agent_name, str(out / "agent.log"))
    restarts = session.restarts                # a run's session counts its earlier games' restarts too
    meta = {"game": game_id, "agent": agent_name, "minutes": minutes, "steps": 0}
    gateway = client = None
    try:
        try:
            agent = session.ready()
        except (AgentError, AgentTimeout) as exc:
            meta.update(status="agent_load_error", agent_error=str(exc),
                        agent_traceback=getattr(exc, "traceback", ""))
            return meta
        port = _free_port()
        client = GatewayClient(f"http://127.0.0.1:{port}")
        gateway = _launch_gateway(game_id, port, minutes, out)
        if not _wait_healthy(client, gateway):
            meta["status"] = ("gateway_exited" if gateway.poll() is not None
                              else "gateway_timeout")
            return meta
        tools = client.tools()
        with (out / "steps.jsonl").open("w") as log:
            obs, agent = _play(client, session, agent, tools, log, meta, out if frames else None,
                               _end_frame(game_id, minutes))
        if obs is not None:                    # a Game past its deadline has stopped itself
            (out / "final.jpg").write_bytes(obs.image)
        meta.setdefault("status", "ok")
    except Exception as exc:
        meta["status"] = f"error: {exc}"
    except BaseException:                      # Ctrl-C, SIGTERM or SIGHUP: the finally still cleans up
        meta["status"] = "interrupted"
        raise
    finally:
        with _teardown():                      # a SIGTERM or SIGHUP now exits once episode.json is written
            try:
                if client is not None:
                    try:                           # flush the recording on every path
                        stopped = client.stop()
                        if stopped.get("ok") is False:     # the gateway's error (gga.client: an HTTP error)
                            raise RuntimeError(stopped.get("error") or "the gateway refused /stop")
                        meta.update({k: stopped.get(k) for k in ("score", "raw_best", "elapsed_s", "video",
                                                                 "video_start_s", "reading")})
                        if stopped.get("wall_capped_s") is not None:
                            meta["wall_capped_s"] = stopped["wall_capped_s"]
                        if stopped.get("cadence_stats"):
                            meta["cadence_stats"] = stopped["cadence_stats"]
                        if stopped.get("render_stats"):
                            meta["render_stats"] = stopped["render_stats"]
                        if stopped.get("observer_failures"):   # readings the score reader failed
                            meta["observer_failures"] = stopped["observer_failures"]
                        if stopped.get("driver_error"):   # the game failed under the agent: a crash (played again)
                            meta["driver_error"] = stopped["driver_error"]
                            meta["status"] = f"error: {stopped['driver_error']}"
                    except Exception as exc:       # no score: not a clean episode (a crash, played once more)
                        meta["stop_error"] = str(exc)[:200]
                        if meta.get("status") == "ok":   # an agent fault keeps its own status: no free replay
                            meta["status"] = "error: the score could not be collected"
                if gateway is not None:
                    try:                           # SIGTERM lets the gateway close Chromium
                        os.killpg(gateway.pid, signal.SIGTERM)
                        gateway.wait(timeout=15)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    try:                           # reap group stragglers (e.g. Xvfb)
                        os.killpg(gateway.pid, signal.SIGKILL)
                    except OSError:
                        pass
                if own:
                    session.close()
                if session.restarts > restarts:    # this episode's own
                    meta["agent_restarts"] = session.restarts - restarts
                _write_json(out / "episode.json", meta)
            except BaseException:          # Ctrl-C cut the teardown short: the gateway's group still goes
                if gateway is not None:
                    with contextlib.suppress(OSError):
                        os.killpg(gateway.pid, signal.SIGKILL)
                raise
        if not own and session.worker is not None and meta.get("status") != "interrupted":
            session.worker.settle(DECISION_LIMIT_S)   # a decision cut off by the deadline: let it land
    return meta


def _crashed(status: str) -> bool:
    """The game or its browser failed and ended the episode. Agent faults
    (agent_error, decision_timeout, agent_load_error) and refused actions are not
    crashes: rerunning those would let an agent buy itself a second attempt."""
    return status in ("gateway_exited", "gateway_timeout") or status.startswith("error")


def run_game(game_id: str, agent_name: str, minutes: float | None, out: Path,
             frames: bool = False, session: AgentSession | None = None) -> dict:
    """One game of a sweep, played once more if it crashed; a second crash
    scores 0. A crash the browser recovers from inside the episode (a relaunch
    that keeps the best score so far) does not count. The crashed attempt's
    artifacts stay in <game>.crash1/."""
    meta = run_episode(game_id, agent_name, minutes, out, frames, session)
    if not _crashed(meta["status"]):
        return meta
    first = out.with_name(f"{out.name}.crash1")
    shutil.rmtree(first, ignore_errors=True)
    out.rename(first)
    print(f"  {meta['status']}: the game crashed; playing it once more", flush=True)
    retry = run_episode(game_id, agent_name, minutes, out, frames, session)
    retry["first_attempt"] = {"status": meta["status"], "score": meta.get("score"),
                              "artifacts": first.name}
    if _crashed(retry["status"]):
        retry.update(score=0.0, raw_best=None, crashed_twice=True)
    _write_json(out / "episode.json", retry)
    return retry


def _label(agent: str) -> str:
    """The run directory's agent part: a built-in name, or a file's name without
    directories ("submission/agent.py" -> "submission_agent")."""
    path = Path(agent)
    if path.suffix != ".py":
        return agent
    return f"{path.parent.name}_{path.stem}" if path.parent.name else path.stem


def _report(meta: dict, episode: Path) -> None:
    """Say why a game went wrong, below its status line."""
    for key in ("agent_error", "agent_last_error", "agent_restart_error", "stop_error"):
        if meta.get(key):
            print(f"    {key.replace('_', ' ')}: {meta[key]}", flush=True)
    if meta.get("agent_errors", 0) > 1:
        print(f"    the agent failed {meta['agent_errors']} times", flush=True)
    if meta.get("first_action_error"):
        first = meta["first_action_error"]
        print(f"    {meta['action_errors']} refused action(s); first at step {first['step']}: "
              f"{first['tool']}: {first['error']}", flush=True)
    if meta.get("decision_timeout"):
        print(f"    {meta.get('decision_timeouts', 1)} decision(s) took over {DECISION_LIMIT_S:g} s: skip was "
              "played here and the game ran on; the evaluation service ends the game there", flush=True)
    if meta.get("agent_traceback"):
        print("    " + meta["agent_traceback"].rstrip().replace("\n", "\n    "), flush=True)
    if meta["status"] != "ok":
        print(f"    details: {episode}", flush=True)


_pending: list[int] | None = None          # during a teardown (_teardown): the signals that came


def _exit_on_signal(signum: int, _frame) -> None:
    """SIGTERM or SIGHUP unwinds like Ctrl-C, so each game's teardown still stops its
    gateway and browser and writes episode.json; one that comes during a teardown
    exits once that is done (_teardown). Once: a closed terminal sends SIGHUP twice,
    and a second exit would cut the teardown short."""
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    if _pending is not None:
        _pending.append(signum)
        return
    sys.exit(128 + signum)


@contextlib.contextmanager
def _teardown():
    """A teardown: a SIGTERM or SIGHUP that comes meanwhile exits once it is done
    (Python runs the handler on the main thread, whichever thread the signal reached)."""
    global _pending
    _pending = []
    try:
        yield
    finally:
        came, _pending = _pending, None
        if came:
            sys.exit(128 + came[0])


def _git(*args: str) -> str | None:
    """git's answer about this checkout; None without git or a checkout (a package)."""
    try:
        done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _run_record(agent: str, games: list[str], salt: str | None, **settings) -> dict:
    """run.json: what the run's scores depend on, to tell runs apart. Environment values
    only for RUN_ENV; no seed or salt, nor any hash of one (a 32-bit seed's is reversible)."""
    digest = lambda data: hashlib.sha256(data).hexdigest()[:16]
    diff, path = _git("diff", "HEAD"), Path(agent)
    return {"commit": _git("rev-parse", "HEAD"),        # uncommitted: a digest of the tracked changes, or False
            "uncommitted": None if diff is None else bool(diff) and digest(diff.encode()),
            "games_json": digest((REPO / "games.json").read_bytes()), "games": games, "agent": agent,
            "agent_file": digest(path.read_bytes()) if path.suffix == ".py" and path.is_file() else None,
            "seeds": "salt" if salt else "GGA_SEED" if SEED_ENV in os.environ else "default",
            **settings, "env": {k: os.environ[k] for k in RUN_ENV if k in os.environ},
            "env_not_recorded": sorted(k for k in os.environ if k.startswith("GGA_") and k not in RUN_ENV),
            "host": socket.gethostname(), "cpus": os.cpu_count(), "load_start": os.getloadavg(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--game", help="one games.json id, e.g. off_line")
    group.add_argument("--games", help="all (every competition split) or one split: "
                       "public, private")
    ap.add_argument("--agent", default="random",
                    help="a built-in agent (random, idle, kaggle_baseline, qwen) or a path to an agent.py")
    ap.add_argument("--minutes", type=minutes_arg, default=None, help="default: each game's own")
    ap.add_argument("--frames", action="store_true", help="save what the agent saw, per step")
    ap.add_argument("--out", default=None, help="run directory (default runs/<stamp>_<agent>)")
    ap.add_argument("--salt", default=os.environ.get("GGA_SEED_SALT") or None,
                    help="seed each game as the evaluation does: GGA_SEED = crc32('SALT:<game>') (default "
                    "GGA_SEED_SALT; without either, every game gets GGA_SEED or the public default). The "
                    "agent can read GGA_SEED_SALT and a game's GGA_SEED from its environment: use a throwaway salt")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):    # text an agent made cannot stop the report
        stream.reconfigure(errors="backslashreplace")

    specs = load_games()
    if args.games:                             # all: the competition splits, never unassigned games
        specs = {k: s for k, s in specs.items()
                 if (s.assigned if args.games == "all" else s.split == args.games)}
        if not specs:
            sys.exit(f"no games in split {args.games!r}")
    elif (error := unknown_games([args.game], specs)) is not None:
        sys.exit(error)
    games = sorted(specs) if args.games else [args.game]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = Path(args.out or REPO / "runs" / f"{stamp}_{_label(args.agent)}")
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < MIN_FREE_GB:
        sys.exit(f"{free_gb:.1f} GB free under {root}: need {MIN_FREE_GB} GB for recordings")
    if args.salt is not None and (not args.salt or SEED_ENV in os.environ):
        sys.exit("--salt (GGA_SEED_SALT) seeds every game itself: give a salt, and unset GGA_SEED")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) == signal.SIG_DFL:   # under nohup SIGHUP stays ignored
            signal.signal(sig, _exit_on_signal)
    # One agent for the whole run, as in the evaluation service; its prints go to agent.log.
    session = AgentSession(args.agent, str(root / "agent.log"))
    record = _run_record(args.agent, games, args.salt, minutes=args.minutes)
    _write_json(root / "run.json", record)
    failed = []
    try:
        for i, game_id in enumerate(games):
            print(f"[{i + 1}/{len(games)}] {game_id} ...", flush=True)
            if args.salt:                      # as the evaluation's gateway (gga_gateway._game_seed)
                os.environ["GGA_SEED"] = str(zlib.crc32(f"{args.salt}:{game_id}".encode()) & 0xFFFFFFFF)
            meta = run_game(game_id, args.agent, args.minutes, root / game_id, args.frames, session=session)
            print(f"  {meta['status']}  steps={meta['steps']}  score={meta.get('score')}", flush=True)
            _report(meta, root / game_id / "episode.json")
            if meta["status"] != "ok":
                failed.append(game_id)
            if meta["status"] == "agent_load_error":
                print("the agent failed to load; no further games were run", flush=True)
                break
    finally:
        with _teardown():                      # the agent's process group is always killed
            session.close()
            record.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), load_end=os.getloadavg(), failed=failed)
            _write_json(root / "run.json", record)
    print(f"artifacts: {root}  (agent output: {root / 'agent.log'})")
    if args.games:
        print_run(root)                        # the per-game table and the public/private means
    if failed:
        sys.exit(f"{len(failed)} game(s) did not finish cleanly: {', '.join(failed)}")


if __name__ == "__main__":
    main()
