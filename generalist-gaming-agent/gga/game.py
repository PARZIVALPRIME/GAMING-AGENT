"""The in-process Game class for the evaluation service's trusted gateway.

The service imports one class per game and drives it with seven synchronous calls:
initialize / get_observation / tools / handle_tool / get_score / is_terminal /
stop. This is that class, for every game at once (games are data in
games.json). The HTTP gateway (gga/gateway.py) is a thin wrapper around it, so
local runs and evaluation runs exercise the same code. Every game runs in
lockstep at 20 fps with a grid point every 4 frames (gga/lockstep.py): the game
runs by itself on a fixed grid of decision points, the same for the evaluation
service and local runs.

The browser is async Playwright; it lives on a private event-loop thread so
the seven methods can be called synchronously from any thread.

    xvfb-run -d python -m gga.game --game off_line --agent random --minutes 1
    (Debian's xvfb-run spells -d as -a)
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
from concurrent.futures import TimeoutError as FutureTimeout
import json
import math
import os
import sys
import threading
import time
from typing import Any

from . import protocol
from .agent_worker import DECISION_LIMIT_S, AgentError, AgentSession, AgentTimeout
from . import lockstep as ls
from .browser import GameBrowser, OffGame
from .inputs import WATCHDOG_S, crashed
from .protocol import DROPPED, HISTORY_FRAMES, MAX_KEYS, MAX_STEPS, EpisodeEnded, Observation, ToolSpec, validate
from .readers import READERS
from .scoring import floor_of, normalize, warn_provisional_reference
from .spec import load_games, unknown_games
from .state import ADMIN_MODE


SAMPLE_S = 1.0                                 # background score sampling interval
CONFIG = ("minutes", "wall_s")                 # what initialize() takes
MAX_RECOVERIES = 3                             # browser relaunches per episode (a failed reload
                                               # is followed by one); reloads after leaving the page are free
REASONS_KEPT = 20                              # the recovery attempts render_stats names, the first ones
# The budget is game time. Wall time is a safety net for a machine that
# renders slower than real time: a game gets its budget plus
# WALL_SLACK_S of wall time from initialize() on, load and stop included (the
# evaluation service passes its own per-game slice as config["wall_s"]), and the
# episode ends where it stands STOP_RESERVE_S before that, leaving the time to
# read the score and close.
WALL_SLACK_S = 240.0
STOP_RESERVE_S = 30.0
LOAD_TIMEOUT_S = 300.0                         # the load's own bound when there is no wall allowance
STEP_HANG_S = 120.0                            # a driver step; over the browser's FRAME_HANG_S, whose error is finer


class _RunDeadline(TimeoutError):
    """The caller's wall-clock wait expired, not the coroutine itself."""


async def _bounded(step: Any) -> Any:
    """A driver step, inputs included (they wait on the page with no bound of their own):
    one the page never finishes fails as a crash does, instead of idling to the wall cap."""
    try:
        return await asyncio.wait_for(step, STEP_HANG_S)
    except TimeoutError:
        raise RuntimeError(f"page crash: a step did not finish within {STEP_HANG_S:g} s") from None


def counted_frame(run_frame: int, handed_run: int | None, latency_s: float | None, fps: int) -> int:
    """D2': the frame a reply counts as received at: the frames that had run, or,
    when the game renders slower than real time, the frames a full-speed game
    would have run since the observation was handed out (handed_run frames had
    run then), whichever is later. Without an anchor, the frames that had run."""
    if handed_run is None or latency_s is None:
        return run_frame
    return max(run_frame, handed_run + math.floor(max(0.0, latency_s) * fps))


def effect_point(counted: int, boundary: int, cadence: int) -> int:
    """The grid point a reply takes effect at: the first one after `counted`,
    never one the driver has already processed."""
    return max(boundary + 1, counted // cadence + 1)


def pick_history(kept: list, first: int, last: int, k: int = HISTORY_FRAMES) -> list:
    """What `history` shows of episode frames first..last (the frames between the previous
    observation and `frames`), from the pictures kept of them, (frame, t, jpeg) oldest first:
    all of them up to k frames, else the kept picture nearest each of k evenly spread frames,
    the first and the last included."""
    if last - first + 1 <= k or len(kept) <= k:
        return kept
    picked = []
    for j in range(k):
        target = first + round(j * (last - first) / (k - 1))
        nearest = min(kept, key=lambda pic: abs(pic[0] - target))
        if nearest not in picked:
            picked.append(nearest)
    return picked


def _host() -> dict[str, Any]:
    """The machine's share for render_stats: the CPUs this process may use, the
    cgroup CPU quota where /sys/fs/cgroup is its own (a container; "max": none)
    and the 1-minute load, which explain a slow render."""
    affinity = getattr(os, "sched_getaffinity", None)          # Linux only
    host: dict[str, Any] = {"cpus": len(affinity(0)) if affinity else os.cpu_count()}
    try:
        host["load_1m"] = round(os.getloadavg()[0], 1)
        with open("/sys/fs/cgroup/cpu.max") as f:
            host["cpu_max"] = f.read().strip()
    except OSError:
        pass
    return host


def _plain(value: Any) -> Any:
    """A value a page reported, for render_stats: plain JSON, each string cut to 200 characters."""
    if isinstance(value, dict):
        return {str(k)[:200]: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value if value is None or isinstance(value, (bool, int, float)) else str(value)[:200]


class Game:
    _now = staticmethod(time.monotonic)            # the wall clock replies are timed with (tests replace it)

    def __init__(self, game_id: str, video_dir: str | None = None) -> None:
        games = load_games()
        if (error := unknown_games([game_id], games)) is not None:
            raise ValueError(error)
        self.spec = games[game_id]
        self.reader = READERS.get(game_id)         # None: the game cannot be scored
        self._browser = GameBrowser(self.spec, video_dir=video_dir, reader=self.reader)
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(
            target=self._loop.run_forever, name=f"Game-{game_id}", daemon=True)
        self._loop_thread.start()
        self._lock = threading.RLock()         # one browser command at a time
        self._budget_s: float | None = None        # game seconds this episode may run
        self._stopping = self._stopped = False
        self._best: float | None = None            # the run's best valid metric
        self._best_lock = threading.Lock()         # merged from callers and the sampler
        self._sampler = None                       # the loop's _sample task, a future
        self._final: float | None = None
        # the game runs by itself, a decision point every ls.CADENCE frames (_drive)
        self._driver = None                        # the loop's _drive task, a future
        self._driver_task: asyncio.Task | None = None   # and the task itself, which stop() waits for
        self._turn = threading.Condition()         # guards the fields below
        self._boundary = 0                         # the last grid point processed
        self._queued: dict[int, dict] = {}         # grid point -> the reply (a ticket) that takes effect there
        self._published: dict[int, Observation] = {}   # the latest grid point's observation, and _want's
        self._handed = -1                          # the last grid point get_observation() returned
        self._handed_frame = 0                     # and its episode frame
        self._want = 1                             # the point the next observation must show (D3)
        self._handed_at: float | None = None       # D2': wall time of the last handout, None: no anchor
        self._handed_run = 0                       # and the frames that had run then
        self._driver_done = False
        self.driver_error: str | None = None       # why the driver stopped early, unrecovered
        self._current: dict | None = None          # the ticket being applied
        self._drops: list[dict[str, Any]] = []     # programs lost (input failures, relaunches, reloads)
        self._drop_mark = 0                        # _drops reported with a reply so far
        self._agent_mark = 0                       # _drops reported to the agent itself so far
        self._shown_drops: dict[int, int] = {}     # per published point: len(_drops) its observation reports
        self._handed_drops = 0                     # and the handed observation's
        self.cadence_stats = {"replies": 0, "refused": 0, "skipped": 0, "replaced": 0,
                              "dropped": 0, "relaunches": 0, "reloads": 0,
                              "behind": 0,         # replies that waited for the wall clock (D2')
                              "lag": {}}           # replies by grid points past the one they answer ("1": the next)
        self._relaunch_reasons: list[str] = []     # the first 20 recovery attempts, kind and error (render_stats)
        self._deadline_timer: threading.Timer | None = None
        self.wall_capped: float | None = None      # game seconds reached when wall time ran out
        self.wall_s: float | None = None           # the wall-clock allowance (initialize)
        self.load_s = 0.0
        self._wall_end: float | None = None        # when stop() began (render_stats)
        self.reading: dict[str, Any] | None = None  # the last state reading
        self._state_s: dict[str, float] = {}       # game seconds per reader state (render_stats)
        self._best_by_minute: list[float | None] = []   # the run's best at each game minute begun (render_stats)
        self._sampled: tuple[str, float] | None = None   # the last counted sample's state and game time
        self.observer_failures: dict[str, Any] | None = None   # readings the page's reader failed: count, first
        self.reader_lost: dict[str, Any] | None = None   # the last time a readable reader went unavailable
        self._readable = False                     # the last reading had a state (_note_lost)
        self._tampered = False                     # admin mode in any reading: the run has no score
        self._last_action: dict[str, Any] = {}     # the previous action's result, for the agent
        self.video: str | None = None

    def _run(self, coro, timeout: float | None = None):
        if threading.current_thread() is self._loop_thread:
            coro.close()
            raise RuntimeError("synchronous Game calls cannot run on the Game loop thread")
        with self._lock:
            return self._run_locked(coro, timeout)

    def _run_locked(self, coro, timeout: float | None = None):
        if self._stopped:
            coro.close()
            raise EpisodeEnded("episode is stopped")
        try:
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        except BaseException:
            coro.close()
            raise
        try:
            return future.result(timeout)
        except FutureTimeout:
            if future.done():
                return future.result()       # propagate an underlying TimeoutError
            future.cancel()
            raise _RunDeadline from None

    def initialize(self, config: dict[str, Any] | None = None) -> None:
        """Load the bundle, run the start policy, start the episode clock.

        config["minutes"] caps the episode in game minutes; absent means the
        game's own length from games.json, 0 or None means no cap.
        config["wall_s"] (default the budget plus WALL_SLACK_S) is the game's
        wall-clock allowance from this call on, load and stop included: on a
        machine too slow to render the budget in time, the episode ends where
        the game stands STOP_RESERVE_S before it (wall_capped, render_stats). A
        load not done by then (by LOAD_TIMEOUT_S without an allowance) raises
        TimeoutError. Any other key is a ValueError.
        """
        t_entry = time.monotonic()
        config = config or {}
        if unknown := sorted(set(config) - set(CONFIG)):
            raise ValueError(f"unknown config {', '.join(unknown)}: initialize takes {', '.join(CONFIG)}")
        minutes = config.get("minutes", self.spec.minutes)
        with self._lock:
            try:
                budget_s = minutes * 60 if minutes else None
                if budget_s is not None and not (0 < budget_s <= threading.TIMEOUT_MAX):   # a NaN fails this too
                    raise ValueError("minutes must produce a positive, finite, supported timer interval")
                wall_s = config.get("wall_s")
                if wall_s is None and budget_s is not None:
                    wall_s = budget_s + WALL_SLACK_S
                if wall_s is not None:
                    wall_s = float(wall_s)
                    if not (math.isfinite(wall_s) and 0 < wall_s <= threading.TIMEOUT_MAX):
                        raise ValueError("wall_s must be a positive, finite number of seconds")
                self.wall_s = wall_s
                reserve = None if self.wall_s is None else min(STOP_RESERVE_S, 0.25 * self.wall_s)
                warn_provisional_reference(self.spec)
                # the load counts toward the allowance (a hung one must not hang the run)
                limit = t_entry + (LOAD_TIMEOUT_S if reserve is None else self.wall_s - reserve)

                async def load() -> None:      # wait_for waits for a cancelled load's teardown (made
                                               # here, start() is never left unawaited by a refused _run)
                    await asyncio.wait_for(self._browser.start(), max(0.0, limit - time.monotonic()))
                try:
                    self._run(load())
                except TimeoutError:
                    if time.monotonic() < limit:
                        raise                          # a timeout inside the load, with its own message
                    raise TimeoutError(f"{self.spec.id}: the game did not load within "
                                       f"{limit - t_entry:g} s") from None
                self._episode_t0 = time.monotonic()
                self.load_s = self._episode_t0 - t_entry
                self._budget_s = budget_s
                if budget_s is not None:
                    self._browser.frame_limit = ls.frames(budget_s)   # no frame or input past the budget
                if self.wall_s is not None:
                    left = max(0.0, t_entry + self.wall_s - reserve - time.monotonic())
                    self._deadline_timer = threading.Timer(left, self._wall_cap)
                    self._deadline_timer.daemon = True
                    self._deadline_timer.start()
                if self.reader:
                    self._sampler = asyncio.run_coroutine_threadsafe(self._sample(), self._loop)
                self._browser.pictured = True
                self._driver = asyncio.run_coroutine_threadsafe(self._drive(), self._loop)
            except BaseException:
                # A caller whose initialize failed may never reach its normal
                # stop/finally path (including the gateway lifespan).
                self.stop()
                raise

    def get_observation(self) -> Observation:
        """The observation of the grid point the last reply took effect at (D3),
        or the next one not yet handed out. Once the episode has ended, the
        deadline passing during this call included, it is the last frame with
        remaining_s 0 and nothing pending: a caller looping on
        `while not is_terminal()` can lose that race and must not fail for it."""
        return self._next_observation()

    def _ended_observation(self) -> Observation:
        b = self._browser
        last = b.last_frame()
        if last is None:                       # never started: there is no frame to show
            raise EpisodeEnded("episode is stopped")
        _, image = last                        # the frame's time, as `frame` (a picture can lag)
        return Observation(image, round(b.elapsed(), 2), self._info(0.0), [],
                           {"keys": [], "buttons": [], "pointer": None}, 0.0, dict(self._last_action),
                           b.episode_frame, [], [])

    def _info(self, remaining: float | None) -> dict[str, Any]:
        width, height = self.spec.viewport
        info = {"description": self.spec.description, "controls": self.spec.controls,
                "remaining_s": remaining, "width": width, "height": height,
                # the clock and the limits (protocol.rules() states the rules)
                "fps": ls.FPS, "grid_frames": ls.CADENCE, "watchdog_frames": ls.frames(WATCHDOG_S),
                "max_keys": MAX_KEYS, "max_steps": MAX_STEPS}
        if self.spec.published:            # every other game's name is withheld, as in the evaluation
            info = {"game_id": self.spec.id, "title": self.spec.title, "genre": self.spec.genre,
                    **info}
        return info

    def tools(self) -> list[ToolSpec]:
        return protocol.tools(*self.spec.viewport)

    def handle_tool(self, name: str, params: dict[str, Any], notice: str | None = None,
                    seen: bool = True) -> dict[str, Any]:
        """The reply takes effect at the first grid point after the frame
        it counts as received at (counted_frame: the frames run, or on a slow
        render the frames a full-speed game would have run; D2'); this returns
        once it has, with the verdict there (refusals included), received_frame,
        run_frame, wall_latency_s and frame (the grid frame), and wall_at_s (the wall
        seconds since the episode clock started when it returns, where gga/replay.py
        finds the moment in the wall-clock recording; not in last_action).
        `notice` (local runs, gga.protocol.NOTICES) says why the harness played this in
        place of the agent's reply; `seen` False marks a reply to an observation the
        agent was not shown (it was still deciding), so the drops it reports are
        reported again until the agent sees them.
        """
        name = str(name).encode("utf-8", "replace").decode()   # one JSON cannot carry is just an unknown tool
        result = self._queue_action(name, params, notice, seen)   # wall_at_s: in the result only
        t0 = getattr(self, "_episode_t0", None)
        return {**result, "wall_at_s": None if t0 is None else round(time.monotonic() - t0, 3)}

    # -- the driver -------------------------------------------------------------
    # The game runs by itself on a fixed grid: point k is episode frame k * CADENCE
    # (frame 0 is the episode start). A reply takes effect at the first point after
    # the frame it counts as received at: the frames run when it arrives, or, when
    # the game renders slower than real time, the frames a full-speed game would
    # have run since its observation was handed out (D2'); there the steps the running program
    # had due are held back (gga/inputs.py), so a replacing reply wins the frame,
    # and the agent's next observation is that point (published once the next
    # frame has run: only then has Chrome sent every picture of the point's frame,
    # gga/browser.py). Its image is the point's frame, before the reply's inputs;
    # held, program and last_action are the state after them.
    async def _drive(self) -> None:
        self._driver_task = asyncio.current_task()
        b, n = self._browser, ls.CADENCE
        end = None if self._budget_s is None else ls.frames(self._budget_s)
        pending = None                             # (grid point, its observation's state)
        recoveries = 0
        try:
            await b.begin_pictures()
            while True:
                try:
                    done = b.episode_frame
                    if pending is not None:
                        if end is not None and done >= end:
                            break                  # the last point: no next frame
                        await _bounded(b.inputs.advance(1, hold_last=(done + 1) % n == 0))
                        self._publish(*pending)
                        pending = None
                        continue
                    point = max(self._boundary + 1, -(-done // n))
                    if end is not None and point * n > end:
                        if done < end:             # frames past the last point: no point there
                            await _bounded(b.inputs.advance(end - done))
                        break
                    if point * n > done:
                        await _bounded(b.inputs.advance(point * n - done, hold_last=True))
                    pending = (point, await _bounded(self._at_point(point)))
                except (asyncio.CancelledError, EpisodeEnded):
                    raise
                except Exception as exc:
                    if pending is not None:        # the point was reached: its observation stands
                        reached, pending = pending, None
                        self._publish(*reached)
                    if end is not None and b.episode_frame >= end:
                        print(f"{self.spec.id}: failed after the last frame, not recovered: {exc!r}",
                              file=sys.stderr, flush=True)
                        break                      # nothing is left to play
                    retry = reload_failed = False
                    while True:                    # a recovery can fail too: retry while allowed
                        left = not reload_failed and self._left_game(exc)
                        # any first failure is recovered, MAX_RECOVERIES bounding the relaunches; a failed
                        # attempt drops its own session: only a crash (or a failed reload) is tried again
                        dead = crashed(exc) or not retry
                        cost = 0 if left else 1    # leaving the game is the agent's doing: its reload is free
                        if not (left or reload_failed or dead) or recoveries + cost > MAX_RECOVERIES:
                            raise exc              # the last failure
                        recoveries += cost
                        try:
                            await self._recover(exc, left)
                            break
                        except (asyncio.CancelledError, EpisodeEnded):
                            raise
                        except Exception as again:
                            exc, retry, reload_failed = again, True, left   # a reload that failed: relaunch
            if pending is not None:
                await b.settle_picture()
                self._publish(*pending)
        except (asyncio.CancelledError, EpisodeEnded):
            raise
        except Exception as exc:
            self.driver_error = f"{type(exc).__name__}: {exc}"
            print(f"{self.spec.id}: the driver stopped: {exc!r}", file=sys.stderr, flush=True)
        finally:
            if self._wall_end is None:         # the episode's own end (render_stats), not stop()'s
                self._wall_end = time.monotonic()
            with self._turn:
                self._driver_done = True
                self._turn.notify_all()

    async def _at_point(self, point: int) -> dict:
        """Grid point `point` has been reached (its frame has run; the steps due
        there are held back): apply the reply queued for it, or let the running
        program go on. Returns the observation's state."""
        b = self._browser
        with self._turn:
            self._boundary = point
            ticket = self._queued.pop(point, None)
            for stale in sorted(p for p in self._queued if p < point):   # skipped by a recovery
                ticket = self._queued.pop(stale)
                self._want = max(self._want, point)
        if b.off_game():
            self._current = ticket
            raise OffGame(f"the page navigated off the game, to {b.page.url}")
        frame = b.episode_frame
        if ticket is None:
            await b.inputs._lock_apply_due()
        else:
            self._current = ticket
            tool, error = ticket["tool"], ticket["error"]
            if error is None:
                result = await b.inputs.start_at_point(tool, ticket["params"])
                error = result.get("error")
            else:
                result = {}
                await b.inputs._lock_apply_due()
            self._collect_drops()
            stats = self.cadence_stats
            stats["replies"] += 1
            stats["refused"] += error is not None
            stats["skipped"] += tool == "skip" and error is None
            stats["replaced"] += "replaced" in result
            outcome = {"tool": tool, "ok": error is None, "error": error,
                       "received_frame": ticket["received_frame"], "run_frame": ticket["run_frame"],
                       "wall_latency_s": ticket["wall_latency_s"], "frame": frame,
                       **({"replaced": result["replaced"]} if "replaced" in result else {})}
            self._resolve(ticket, outcome)
        self._collect_drops()
        return self._decision_state()

    def _collect_drops(self) -> None:
        drops = self._browser.inputs.drops
        if drops:
            self._drops.extend(drops)
            self.cadence_stats["dropped"] += len(drops)
            drops.clear()

    def _resolve(self, ticket: dict, outcome: dict) -> None:
        """A reply has taken effect: it is the next last_action (with the
        programs lost since the previous reply), and handle_tool returns."""
        if len(self._drops) > self._agent_mark:   # every drop the agent has not seen yet
            outcome = {**outcome, "dropped": self._drops[self._agent_mark:]}
        self._drop_mark = len(self._drops)
        if ticket.get("notice"):
            outcome = {**outcome, "notice": ticket["notice"]}
        self._last_action = outcome
        self._current = None
        with self._turn:
            ticket["result"] = dict(outcome)
            self._turn.notify_all()

    def _left_game(self, exc: Exception) -> bool:
        """The page left the game (a link, a navigation), as opposed to a
        browser that died; known by the exception's type first, so a URL with
        "crash" in it is still a page that left."""
        return isinstance(exc, OffGame) or (not crashed(exc) and self._browser.off_game())   # needs a live page

    async def _recover(self, exc: Exception, left: bool) -> None:
        """A page that left the game is loaded again, a dead browser is
        relaunched; either way the game restarts from its start, on the same
        grid, and the running program is lost: reported to the agent with a
        fixed reason (the error, which can name the game's files, goes to
        stderr). Counted before it runs, so a recovery cut short shows too."""
        b = self._browser
        tool = b.inputs.at_stake() if b.inputs._lprog is not None else b.inputs.lost
        b.inputs.lost = tool                   # kept should this recovery fail and be retried
        ticket = self._current
        with self._turn:                       # the game restarts: time the next reply by frames only
            self._handed_at = None
        kind, code = ("reloads", "reload") if left else ("relaunches", "relaunch")
        reason = DROPPED[code]
        self.cadence_stats[kind] += 1
        print(f"{self.spec.id}: {reason}: {exc!r}", file=sys.stderr, flush=True)
        if len(self._relaunch_reasons) < REASONS_KEPT:   # reloads are unbounded: the first ones
            self._relaunch_reasons.append(f"{code}: {repr(exc)[:200]}")
        await (b.reload_game() if left else b.recover())
        b.inputs.lost = None                   # reported now: a later reload must not report it again
        with self._turn:                       # an observation handed out during it: frames only too
            self._handed_at = None
        self._current = None
        self._collect_drops()
        lost = ticket is not None and ticket.get("result") is None    # the reply never took effect
        if lost and ticket["tool"] != "skip" and ticket["error"] is None:
            tool = ticket["tool"]              # its program never ran: it is what was lost
        self._drops.append({"tool": tool, "code": code, "reason": reason})
        self.cadence_stats["dropped"] += 1
        if lost:                               # the next observation is the next grid point
            n = ls.CADENCE
            point = max(self._boundary + 1, -(-b.episode_frame // n))
            with self._turn:
                self._want = max(self._want, point)
            self._resolve(ticket, {"tool": ticket["tool"], "ok": ticket["error"] is None,
                                   "error": ticket["error"], "received_frame": ticket["received_frame"],
                                   "run_frame": ticket["run_frame"],
                                   "wall_latency_s": ticket["wall_latency_s"], "frame": point * n})

    def _decision_state(self) -> dict:
        """What an observation reports, as of the grid point."""
        b = self._browser
        now = b.elapsed()
        last = dict(self._last_action)
        if len(self._drops) > self._drop_mark:     # lost since the last reply: reported until the next
            last["dropped"] = [*last.get("dropped", []), *self._drops[self._drop_mark:]]
        return {"frame": b.frame, "episode_frame": b.episode_frame, "elapsed": now,
                "held": b.held(), "program": b.inputs.program(b._vstart),
                "program_left": b.program_left(), "last_action": last,
                "remaining": None if self._budget_s is None else round(max(0.0, self._budget_s - now), 2),
                "drops_shown": len(self._drops)}

    def _publish(self, point: int, state: dict) -> None:
        b, n = self._browser, ls.CADENCE
        with self._turn:
            seen = self._handed_frame
        pictures = b.frame_pictures(n, upto=state["frame"])
        image = pictures[-1][2] if pictures else (b.last_frame() or (0, b""))[1]
        # the frames since the observation handed out last, before these: the kept ones, spread
        first, last = seen + 1, state["episode_frame"] - n
        kept = b.frame_pictures(last - seen, upto=state["frame"] - n) if last >= first else []
        history = pick_history(kept, first, last)
        obs = Observation(image, round(state["elapsed"], 2), self._info(state["remaining"]),
                          [(round(t, 3), jpeg) for _, t, jpeg in pictures], state["held"],
                          round(state["program_left"], 2), state["last_action"],
                          state["episode_frame"], state["program"],
                          [(round(t, 3), jpeg) for _, t, jpeg in history])
        with self._turn:
            self._published[point] = obs
            self._shown_drops[point] = state["drops_shown"]
            wanted = self._want if self._want > self._handed else None
            for old in [p for p in self._published if p < point and p != wanted]:
                del self._published[old]
                self._shown_drops.pop(old, None)
            self._turn.notify_all()

    def _next_observation(self) -> Observation:
        """The observation of the grid point the last reply took effect at, or
        the next one not yet handed out, waiting for it. Once the game
        has ended, only a point at its end (the driver publishes it last), else
        the last frame."""
        with self._turn:
            while True:
                nxt = max(self._handed + 1, self._want)
                ended = self.is_terminal()
                end = None if self._budget_s is None else ls.frames(self._budget_s)
                ready = [p for p in self._published if p >= nxt
                         and not (ended and (end is None or self._published[p].frame < end))]
                if ready:
                    point = min(ready)
                    obs = self._published[point]
                    seen = self._handed_frame          # history: only frames not handed out before
                    if obs.history and round(obs.history[0][0] * ls.FPS) <= seen:
                        obs = dataclasses.replace(obs, history=[
                            (t, jpeg) for t, jpeg in obs.history if round(t * ls.FPS) > seen])
                    self._handed, self._handed_frame = point, obs.frame
                    self._handed_drops = self._shown_drops.get(point, self._handed_drops)
                    self._browser.handed = obs.frame   # the ring keeps only later frames
                    # D2': the reply to it is timed from now, from the frames run now
                    # (frames first: a frame running in between then errs toward the frame rule)
                    run = self._browser.episode_frame
                    self._handed_at, self._handed_run = self._now(), run
                    for old in [p for p in self._published if p <= point]:
                        del self._published[old]
                        self._shown_drops.pop(old, None)
                    return obs
                if self._driver_done or self._stopped:
                    return self._ended_observation()
                self._turn.wait(1.0)

    @property
    def picture_stats(self) -> dict:
        return dict(getattr(self._browser, "picture_stats", {}))

    def _queue_action(self, tool: str, params: Any, notice: str | None = None,
                      seen: bool = True) -> dict[str, Any]:
        """Check the reply now, for everything that does not depend on
        the held state; it takes effect at the first grid point after the frame
        it counts as received at (D2', counted_frame), where the rest is checked.
        Returns the verdict there."""
        received_at = self._now()             # first: waiting for a lock is not the agent's time
        b = self._browser
        error = None
        try:
            if params is None:
                params = {}
            params = validate(tool, params, *self.spec.viewport)   # what agents can check themselves
        except Exception as exc:
            error = str(exc)
        with self._turn:
            if self.is_terminal():
                return {"ok": False, "error": "episode is stopped"}
            if self._queued:                   # a reply per observation: the gateway is one serial loop
                return {"ok": False, "error": "a reply is already waiting for its grid point; "
                        "take the next observation first"}
            # read with _boundary: the driver may not have processed a point whose frame
            # has just run, and must not have processed one past these frames
            run = b.episode_frame
            latency = None if self._handed_at is None else received_at - self._handed_at
            counted = counted_frame(run, None if latency is None else self._handed_run, latency, ls.FPS)
            point = effect_point(counted, self._boundary, ls.CADENCE)
            lag, key = self.cadence_stats["lag"], str(point - self._handed)
            lag[key] = lag.get(key, 0) + 1
            if counted // ls.CADENCE > run // ls.CADENCE:
                self.cadence_stats["behind"] += 1
            ticket = {"tool": tool, "params": params, "error": error, "received_frame": counted,
                      "run_frame": run,
                      "wall_latency_s": None if latency is None else round(latency, 3),
                      "notice": notice, "result": None}
            if seen:                           # the drops its observation reported reached the agent
                self._agent_mark = max(self._agent_mark, self._handed_drops)
            self._queued[point] = ticket
            self._want = max(self._want, point)
            self._turn.notify_all()
            while ticket["result"] is None:
                if self._driver_done or self._stopped:
                    return {"ok": False, "error": "episode is stopped"}
                self._turn.wait(1.0)
            return ticket["result"]

    def get_score(self) -> float | None:
        """[0,1] from the run's best validated reading of the game's own state.

        None while nothing trustworthy can be read; 0.0 until something is
        earned (a menu/setup/loading poll does not erase it); frozen at stop().
        Only readings completed before or at the deadline earn credit (the game
        stands still on its last frame).
        """
        with self._lock:
            if self._stopped:
                return self._final
            if not self.reader:
                return None
            reading = self._run(self._browser.read())
            self.reading = reading
            self._note_failures(reading)
            self._note_lost(reading)
            if reading.get("reason") == ADMIN_MODE:
                self._tampered = True
            if reading["state"] == "unavailable" or self._tampered:
                return None
            if self._counts():
                self._merge(reading)
            if self._best is None:
                return 0.0
            return self._normalized(self._best)

    @property
    def best_value(self) -> float | None:
        """Trusted raw run aggregate, including readings before browser recovery."""
        with self._best_lock:
            return self._best

    def _merge(self, reading: dict[str, Any]) -> None:
        # A page-side best survives menu/setup/loading, but only when its
        # aggregation agrees with the trusted reader.
        value = reading.get("best_value")
        if value is not None and reading.get("best_aggregation") != self.reader.aggregation:
            value = None
        if value is None and reading["metric_valid"]:
            value = reading["value"]
        if value is not None:
            pick = min if self.reader.aggregation == "min" else max
            with self._best_lock:
                self._best = value if self._best is None else pick(self._best, value)

    def _note_failures(self, reading: dict[str, Any]) -> None:
        """A reading after the page's reader failed carries how many readings failed
        (they earned nothing) and the first reason: say so once on stderr and keep
        the largest count a page reported for the record."""
        details = reading.get("details")
        count = details.get("observer_failures") if isinstance(details, dict) else None
        if not (isinstance(count, (int, float)) and not isinstance(count, bool) and count > 0):
            return
        first = details.get("first_observer_failure")
        with self._best_lock:
            known = self.observer_failures
            if known is None:
                self.observer_failures = {"count": count, "first": first}
            else:
                known["count"] = max(known["count"], count)
        if known is None:
            reason = first.get("reason") if isinstance(first, dict) else first
            print(f"{self.spec.id}: the score reader lost the game state ({reason}); "
                  "later readings still count", file=sys.stderr, flush=True)

    def _note_lost(self, reading: dict[str, Any]) -> None:
        """A reader that goes from a readable state to unavailable has lost the game
        state, maybe to the end (the score then stays the run's best so far): keep the
        last such loss for the record (game seconds, reason, how many so far) and say
        the first once on stderr. A readable reading re-arms it; a run that starts
        unavailable (no state yet) has lost nothing."""
        lost = reading.get("state") == "unavailable"
        with self._best_lock:
            was, self._readable = self._readable, not lost
            if not (lost and was):
                return
            count = 1 + (self.reader_lost or {}).get("count", 0)
            self.reader_lost = record = {"at_s": round(self._browser.elapsed(), 1),
                                         "reason": str(reading.get("reason"))[:200], "count": count}
        if count == 1:
            print(f"{self.spec.id}: the score reader lost the game state at {record['at_s']:g} s "
                  f"({record['reason']}); the best so far stands", file=sys.stderr, flush=True)

    async def _sample(self) -> None:
        """Merge a reading every SAMPLE_S. A relaunched page starts its own best
        over, so without this a run's best before a crash is kept only if a
        caller happened to poll get_score(); play after the deadline never counts."""
        while True:
            await asyncio.sleep(SAMPLE_S)
            reading = await self._browser.peek()
            if reading is not None:
                self._note_failures(reading)
                self._note_lost(reading)
                if reading.get("reason") == ADMIN_MODE:
                    self._tampered = True
            if reading is not None and not self._stopping and (
                    self._counts()):
                self._merge(reading)
                self._note_sample(reading)

    def _note_sample(self, reading: dict[str, Any]) -> None:
        """What a counted sample adds to render_stats: the game seconds since the
        last one count toward the state that one read, and the run's best so far (raw,
        None before any) stands for its game minute; a minute with no sample keeps the last."""
        now, last = self._browser.elapsed(), self._sampled
        if last is not None:
            self._state_s[last[0]] = self._state_s.get(last[0], 0.0) + max(0.0, now - last[1])
        self._sampled = (reading["state"], now)
        minute, kept = int(now // 60), self._best_by_minute
        if self._budget_s is not None:             # a reading at the deadline is the last minute's
            minute = min(minute, max(0, math.ceil(self._budget_s / 60) - 1))
        kept.extend([kept[-1] if kept else None] * (minute + 1 - len(kept)))
        kept[minute] = self.best_value

    def _counts(self) -> bool:
        """Whether a reading taken now earns credit: before or at the deadline,
        where the game stands still on its last frame."""
        return self._budget_s is None or self._browser.elapsed() <= self._budget_s

    def _normalized(self, value: float) -> float:
        sc = self.spec.scoring
        return normalize(value, sc["reference"], sc["direction"], floor_of(sc))

    def is_terminal(self) -> bool:
        return self._stopped or self._driver_done or (
            self._budget_s is not None and self._browser.elapsed() >= self._budget_s)

    @property
    def render_stats(self) -> dict[str, Any] | None:
        """How fast the machine ran this game. speed is game seconds
        per wall second of the episode (1.0: real time); wall_capped_s the game
        seconds reached if the wall-clock allowance ended the episode; state_s
        the game seconds spent in each reader state, from the score sampler;
        observer_failures and reader_lost the score reader's failures;
        relaunch_reasons the first 20 recovery attempts' kind and error (cadence_stats
        counts them all), hangs how many of those followed a hang; best_by_minute
        the raw best at each game minute."""
        t0 = getattr(self, "_episode_t0", None)
        if t0 is None:
            return None
        end = self._wall_end if self._wall_end is not None else time.monotonic()
        game_s = self._browser.elapsed()
        wall = max(1e-9, end - t0)
        with self._best_lock:                  # the readings update these (_note_failures, _note_lost)
            failures, lost = _plain(self.observer_failures), _plain(self.reader_lost)
        reasons = list(self._relaunch_reasons)
        return {"load_s": round(self.load_s, 1), "episode_wall_s": round(wall, 1),
                "game_s": round(game_s, 2), "speed": round(game_s / wall, 3),
                "wall_s": self.wall_s, "wall_capped_s": self.wall_capped,
                "input_timeouts": self._browser.inputs.input_timeouts,   # moves and wheel turns not confirmed
                "state_s": {state: round(s, 1) for state, s in list(self._state_s.items())},
                "observer_failures": failures, "reader_lost": lost,
                "hangs": sum("no frames ran within" in r or "did not finish within" in r for r in reasons),
                "relaunch_reasons": reasons, "best_by_minute": list(self._best_by_minute),
                **getattr(self._browser, "environment", {}), **_host()}

    def _wall_cap(self) -> None:
        """The wall-clock allowance has run out before the budget in
        game time (a machine too slow for the game): end the episode where the
        game stands. A game at its budget whose driver has not finished is
        stopped too, but nothing was capped."""
        if self._stopped or self._driver_done:
            return
        if not self.is_terminal():
            self.wall_capped = round(self._browser.elapsed(), 2)
            print(f"{self.spec.id}: the wall-clock allowance ({self.wall_s:g} s) ran out at "
                  f"{self.wall_capped:g} s of game time", file=sys.stderr, flush=True)
        if self._wall_end is None:
            self._wall_end = time.monotonic()
        self._browser.halt = True             # frames still to run are not run
        self.stop()

    async def _driver_ended(self) -> None:
        """stop(): wait for the driver task itself (its cancelled future returns at once)."""
        task = self._driver_task
        if task is not None:
            await asyncio.wait({task})
            if not task.cancelled():
                task.exception()               # retrieved: halt ends it with EpisodeEnded

    def stop(self) -> None:
        """End the episode: freeze the score, flush the recording, close.

        Validate the final state, then release controls, so letting go of a
        held key or button cannot score, even though a reading at the deadline
        still counts. A read completed after the deadline cannot
        change the last trusted aggregate; progress since its last successful
        sample may therefore be missed.

        A final read that fails (renderer gone, a state the reader cannot
        follow) does not erase what was read: the score stays the run's best
        valid reading, None only if there never was one or any reading found
        the game tampered with (admin mode), even a page relaunched since.
        """
        if threading.current_thread() is self._loop_thread:
            raise RuntimeError("synchronous Game calls cannot run on the Game loop thread")
        if self._wall_end is None:
            self._wall_end = time.monotonic()
        with self._lock:
            if self._stopped:
                return
            self._stopping = True
            if self._sampler is not None:
                self._sampler.cancel()
            if self._driver is not None:
                # halt first: a cancel the driver loses (Python 3.11's wait_for, _shots_after)
                # still ends it at its next frame; then wait for the task, not its future
                self._browser.halt = True
                self._driver.cancel()
                try:
                    self._run_locked(self._driver_ended(), 10)
                except BaseException:
                    pass
            if self.wall_capped is not None:   # a frame may have finished after the cap was read
                self.wall_capped = round(self._browser.elapsed(), 2)
            with self._turn:
                self._driver_done = True
                self._turn.notify_all()
            try:
                self._final = self.get_score()
                if self._tampered:             # admin mode at any reading, even a relaunched page's
                    self._final = None
                elif self._final is None and self._best is not None:
                    self._final = self._normalized(self._best)
            except Exception:                  # never leave the browser open over a score
                try:
                    self._final = (self._normalized(self._best)
                                   if self._best is not None and not self._tampered else None)
                except Exception as exc:       # a best that cannot be normalized has no score
                    self._final = None
                    print(f"{self.spec.id}: no score: {exc}", file=sys.stderr, flush=True)
            try:                               # after the final read: letting go cannot score
                self._run(self._browser.release())
            except Exception:
                pass
            try:
                self.video = self._run(self._browser.close())
            except Exception:
                self.video = None
            self._stopped = True
            if self._deadline_timer is not None:
                self._deadline_timer.cancel()
            # Keep shutdown inside the command lock: every stop caller waits
            # for the same completed teardown, and no submission can race
            # with loop closure. Browser work and its concurrent future have
            # settled before stopping run_forever; close only after it exits.
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join()
            self._loop.close()
            # once, last: what the evaluation service's own line for the game lacks (none for a clean run)
            stats, late, reasons = self.cadence_stats, self.picture_stats.get("late", 0), self._relaunch_reasons
            parts = [f"{k} {stats[k]}" for k in ("relaunches", "reloads") if stats[k]]
            parts += [f"reasons [{'; '.join(reasons)}]"] * bool(reasons)
            parts += [f"reader lost {self.reader_lost}"] * bool(self.reader_lost) + [f"late pictures {late}"] * bool(late)
            if parts:
                lag = [f"lag {stats['lag']}"] * bool(stats["lag"])
                print(f"{self.spec.id}: episode record: {', '.join(parts + lag)}", file=sys.stderr, flush=True)

    @property
    def elapsed_s(self) -> float:
        return round(self._browser.elapsed(), 2)

    @property
    def video_start_s(self) -> float:
        """Episode time at which the recording begins (for replay overlays)."""
        return round(self._browser.video_start_s, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True, help="a games.json id, e.g. off_line")
    ap.add_argument("--agent", default="random",
                    help="a built-in agent name or a path to an agent.py")
    ap.add_argument("--minutes", type=protocol.minutes_arg, default=None, help="default: the game's own")
    ap.add_argument("--video-dir", default=None, help="where to save the recording")
    args = ap.parse_args()
    if (error := unknown_games([args.game], load_games())) is not None:
        sys.exit(error)
    # Load the agent before the game's clock starts, as the evaluation service
    # does; its prints go to stderr so stdout carries only the result line.
    session = AgentSession(args.agent)
    try:
        agent = session.ready()
    except (AgentError, AgentTimeout) as exc:
        print(getattr(exc, "traceback", "") or "", file=sys.stderr)
        sys.exit(f"the agent failed to load: {exc}")
    game = Game(args.game, video_dir=args.video_dir)
    steps = frames = 0
    report: dict[str, Any] = {}
    action_errors = []
    status = "ok"
    try:
        from .runner import _end_frame, _notice, _turn   # the runner's turn logic, without its gateway
        end = _end_frame(args.game, args.minutes)
        game.initialize({"minutes": args.minutes} if args.minutes else {})
        tools = game.tools()
        while not game.is_terminal():          # Game stays here; the agent runs separately
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            observed = time.monotonic()
            frames += len(obs.frames)
            if obs.info.get("remaining_s") == 0.0:
                break                          # the episode has ended
            if end is not None and obs.frame is not None and obs.frame + ls.CADENCE > end:
                continue                       # no grid point is left: wait for the end (its last frames run)
            action, cause, seen, agent = _turn(session, agent, obs, tools, observed + DECISION_LIMIT_S, report)
            if action is None:
                break
            result = game.handle_tool(action.tool, action.params, _notice(cause, action), seen)
            steps += 1
            if not result.get("ok"):
                error = result.get("error")
                if error != "episode is stopped":
                    action_errors.append({"step": steps, "tool": action.tool, "error": error})
                    if status == "ok":
                        status = "action_error"
    finally:
        session.close()
        game.stop()
    reading = {k: game.reading.get(k) for k in ("state", "value", "best_value", "reason")
               if game.reading and game.reading.get(k) is not None}
    status = report.pop("status", None) or status   # decision_timeout, agent_error: labels, not ends
    if game.driver_error:                     # the game failed under the agent: a crash
        report["driver_error"] = game.driver_error
        status = "error"
    print(json.dumps({"game": args.game, "agent": args.agent, "steps": steps,
                      "status": status,
                      # the first few refusals and how many there were in all
                      "action_errors": action_errors[:5], "action_error_count": len(action_errors),
                      "frames_seen": frames, "score": game.get_score(),
                      "reading": reading, "video": game.video,
                      **({"observer_failures": game.observer_failures} if game.observer_failures else {}),
                      "video_start_s": game.video_start_s, **report}))
    if status != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
