"""Gateway for the Generalist Gaming Agent (GGA) competition.

Drives the evaluation games in real time using the GGA game harness. Every game
in the host registry is evaluated: its `public` games score on the public
leaderboard and its `private` games on the private one.
0. Wait until the competitor's agent answers a readiness check, so loading it
   never runs on a game's clock
1. For each game: initialize Chromium with the game's bundled assets
2. Run an observation-action loop, sending frames to the competitor's
   agent via Hearth's gRPC relay and executing returned actions
3. Stop the game, then read its score from game state (pinned readers, never pixels)
4. Yield one row per game; BaseGateway.run validates the rows and writes the submission
If a call to the agent fails (a missed deadline, a dead server), that game
ends and the agent is brought back before the next one starts. A game that
crashes on our side (the game or its browser, never the agent) is played once
more and scores 0 if it crashes again, as the host's DEPLOYMENT.md requires.

The gateway is trusted: it owns the browser, clock, recording, and scoring.
The competitor's agent is untrusted: it sees only observations and returns actions.

Scoring: per-game scores are normalized to [0, 1] by the GGA scoring rules,
then aggregated as the unweighted mean across all games.
"""

import contextlib
import enum
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import kaggle_evaluation.core.templates
from kaggle_evaluation.core.base_gateway import (
    SEED_SALT_ENV_VAR,
    GatewayRuntimeError,
    GatewayRuntimeErrorType,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The GGA harness is expected to be in the dataset mount alongside this file.
# During a Kaggle rerun the dataset is at /kaggle/input/<slug>/gga/;
# locally it can be pointed at the foundation-agent-challenge repo.
GGA_ROOT_ENV = os.environ.get('GGA_ROOT')

# The agent API this gateway speaks (gga.protocol.API_VERSION). A harness that
# speaks another one is refused before game 1 rather than misbehaving in it.
# API 1.2: the game runs by itself in lockstep (20 fps) on a fixed grid, a grid
# point every 4 frames (200 ms), while the agent decides. A reply takes effect
# at the first grid point after the frame it counts as received at (the frames
# run when it arrives, or, if the game renders slower than real time, the frames
# a full-speed game would have run since the observation was handed out,
# whichever is later), and the agent's next observation is that grid point. game.handle_tool() blocks until
# the reply has taken effect there and returns the verdict at that point.
API_VERSION = '1.3'

# Per-decision deadline: the same 90 s as the host's agent worker
# (gga.agent_worker.DECISION_LIMIT_S, same environment variable). The relay
# enforces it on every call after the first; a decision that misses it ends that
# game, which keeps its best score so far. The wait for the reply's grid point
# happens in handle_tool(), outside this limit. Games run for 10 minutes and do
# not stop while the agent thinks, so even 30 s of thinking is a long time.
DECISION_LIMIT_S = int(os.environ.get('GGA_DECISION_LIMIT_S', '90'))

# After a decision misses its deadline, how long to wait for the agent to
# answer a readiness check before the next game. The Hearth server runs one
# call at a time, so the late decision is still running there and anything
# sent meanwhile queues behind it; this gives it time to finish off the clock.
AGENT_DRAIN_S = int(os.environ.get('GGA_AGENT_DRAIN_S', '300'))

# Restarting a stuck agent's container is only attempted with at least this
# much of the total budget left: up to 5 min for the reset, up to 75 min for the
# fresh agent to connect and load (the relay's first-call limits), and one game.
RESET_MIN_BUDGET_S = int(os.environ.get('GGA_RESET_MIN_BUDGET_S', str(95 * 60)))

# Games to run. "all" means every game in games.json.
# Can be overridden to a comma-separated list for testing.
GAMES_OVERRIDE = os.environ.get('GGA_GAMES')

# The evaluation order. Each game's position is fixed by a salted hash of its id:
# - it depends only on which games are mounted, never on the registry's key
#   order, and adding or removing a game never moves the others relative to
#   each other, so scores stay comparable across registry edits;
# - it names nothing: this file ships in the participant dataset (the gateway
#   runner discovers it there when the notebook is saved), so a written-down list
#   of all 32 games would publish the evaluation set;
# - it is arbitrary with respect to the names, so a game's identity cannot be
#   inferred from its position, which alphabetical order would allow.
#
# Changing ORDER_SALT reorders every game; do not change it mid-competition.
ORDER_SALT = 'gga-order-v1'

# Episode length override (minutes). None = use each game's own default.
MINUTES_OVERRIDE = os.environ.get('GGA_MINUTES')

# Wall-clock budget for the whole run, checked before each game starts: a game
# that starts inside it still runs to the end of its slice, so a run can overrun
# it by up to one slice (plus recovery). Leaves that much, and the time to write
# the submission, before the 9-hour Kaggle notebook timeout.
TOTAL_TIMEOUT_S = int(os.environ.get('GGA_TOTAL_TIMEOUT_S', str(8 * 3600)))  # 8 hours

# Per-game wall-clock cap (seconds). If a single game exceeds this, it is
# stopped and scored with whatever progress was made, so that one wedged
# game cannot consume the budget the remaining games need.
# 0 = derive the cap from the game's own episode length (see _game_cap_s).
PER_GAME_CAP_S = int(os.environ.get('GGA_PER_GAME_CAP_S', '0'))

# Slack added to a game's own episode length when deriving its cap. Covers
# Chromium startup, the start policy, a 15 s load hold off the episode clock,
# a machine rendering the episode slower than real time (the harness ends the
# episode where it stands 30 s before the slice runs out, gga.game.STOP_RESERVE_S)
# and a bounded stop() that reads the score and closes.
# A game that has burned its episode length plus this much is not
# going to finish. At 240 s the 32 ten-minute games reserve 32 x 840 s = 7.47 h,
# inside the 7.92 h left after TOTAL_RESERVE_S (see _reserve_slices).
PER_GAME_SLACK_S = int(os.environ.get('GGA_PER_GAME_SLACK_S', '240'))

# Held back from the total budget when reserving per-game slices. Covers
# gateway startup, the final aggregation and writing the submission file.
TOTAL_RESERVE_S = int(os.environ.get('GGA_TOTAL_RESERVE_S', '300'))

# Seeds the games' own randomness. gga.browser seeds every page's Math.random and
# crypto streams from GGA_SEED, read once per GameBrowser -- that is, once per
# Game -- so _run_single_game exports a per-game value before building one.
# Without it every game would get the harness's public default seed. Seeding
# fixes what a game generates, not its score: the game keeps running while the
# agent thinks, so input timing still differs from run to run. Some games pin
# native engine seeds that do not follow GGA_SEED at all (the harness's DESIGN.md).
#
# The salt lets organizers rotate the seeds between phases without touching
# code: GGA_SEED_SALT, else the Hearth-wide salt the runner exports (the runner's
# SEED_SALT), else a literal fallback, which is public since this file ships in
# the participant dataset. Read when each seed is derived, never at import: the
# runner exports its salt in its last cell, after its preflight has already
# imported this module.
DEFAULT_SEED_SALT = 'gga-v1'

# What the gateway plays when the agent gives it nothing usable: the harness's
# fallback action (gga.protocol.fallback_action, API 1.2), `skip`. It changes
# nothing at its grid point: the running program plays on, and the harness's
# watchdog releases the program's last state at most 10 s after it ends, so a
# failed turn cannot leave a key stuck.
FALLBACK_TOOL = 'skip'


def _game_seed(game_id: str) -> int:
    """Stable 32-bit PRNG seed for one game (see DEFAULT_SEED_SALT for the salt).

    crc32 rather than hash(): hash() is randomized per process by PYTHONHASHSEED,
    which would defeat the entire point. Deriving per game rather than using one
    global seed keeps the games independent -- a single seed would hand every
    game the same random stream.
    """
    salt = os.environ.get('GGA_SEED_SALT') or os.environ.get(SEED_SALT_ENV_VAR) or DEFAULT_SEED_SALT
    return zlib.crc32(f'{salt}:{game_id}'.encode()) & 0xFFFFFFFF


def _evaluation_order(game_ids: Iterable[str]) -> list[str]:
    """The games in the order they are played; see ORDER_SALT."""
    return sorted(game_ids, key=lambda game_id: hashlib.sha256(f'{ORDER_SALT}:{game_id}'.encode()).hexdigest())


def _leaderboard_score(raw: float | None) -> float:
    """A game's leaderboard score: Game.get_score() clamped to [0, 1], with None or NaN as 0.

    get_score() has ALREADY applied the organizer normalization (it calls
    gga.scoring.normalize itself). Normalizing a second time is not a no-op: for
    maximize games it divides by the reference again (on a game whose reference
    is 781, a perfect run scored 1/781) and for minimize games it inverts the
    ranking. Clamp only.
    """
    if raw is None or math.isnan(raw):
        return 0.0
    return min(1.0, max(0.0, float(raw)))


def _crashed(result: dict[str, Any]) -> bool:
    """Whether an episode ended because the game or its browser failed.

    Agent faults (a missed deadline, a dead server) are never a crash: replaying
    them would let an agent buy itself a second attempt.
    """
    return result['status'] != 'ok' and 'agent_error' not in result


def _skipped(game_id: str, reason: str) -> dict[str, Any]:
    """The result of a game the run did not reach; it scores 0."""
    return {'game_id': game_id, 'score': None, 'steps': 0, 'elapsed_s': 0.0, 'status': f'skipped: {reason}', 'state': None, 'normalized_score': 0.0}


def _parse_action(response: Any) -> tuple[str, dict[str, Any]]:
    """The tool and params of the agent's reply; anything unusable is `skip` (FALLBACK_TOOL).

    Unusable: a reply that is not a dict, or one without a tool name (a string).
    Params that are not a dict become {}. The harness checks both against the
    tool schemas before acting on them (an unknown name is refused there, and
    the agent sees why), so this only guards the shape.
    """
    if not isinstance(response, dict):
        return FALLBACK_TOOL, {}
    tool = response.get('tool')
    if not isinstance(tool, str):
        return FALLBACK_TOOL, {}
    params = response.get('params')
    return tool, dict(params) if isinstance(params, dict) else {}


def _container_reset_enabled() -> bool:
    """Whether Kaggle will restart the agent's container on request.

    Hearth offers it only in a rerun, and only to competitions on the
    ops-hearth-container-reset-competition-ids flag, which shows up as the
    reset signal directory (see BaseGateway.reset_inference_server).
    """
    from kaggle_evaluation.core import base_gateway

    return base_gateway.IS_RERUN and base_gateway._RESET_SIGNAL_DIR.is_dir()


def _find_gga_root() -> Path:
    """Locate the GGA harness root directory."""
    if GGA_ROOT_ENV:
        root = Path(GGA_ROOT_ENV)
        if root.is_dir():
            return root
        raise GatewayRuntimeError(
            GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
            f'GGA_ROOT={GGA_ROOT_ENV} is not a directory',
        )
    # On Kaggle reruns the dataset is mounted under /kaggle/input/.
    # Search for a directory containing games.json. rglob order is not
    # defined, so collect every candidate and fail loudly on ambiguity
    # rather than silently evaluating whichever registry came back first
    # (mounting the participant dataset alongside the real one would otherwise
    # score the competition on its sample games).
    for candidate in [
        Path('/kaggle/input'),
        Path(__file__).resolve().parent,
    ]:
        roots = sorted({gj.parent for gj in candidate.rglob('games.json') if (gj.parent / 'gga').is_dir()})
        if len(roots) > 1:
            raise GatewayRuntimeError(
                GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
                f'Ambiguous GGA harness roots under {candidate}: {roots}. Set GGA_ROOT to the intended one.',
            )
        if roots:
            return roots[0]
    raise GatewayRuntimeError(
        GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
        'Cannot locate GGA harness root (directory containing games.json and gga/). Set GGA_ROOT or ensure the dataset is mounted.',
    )


def _import_gga(gga_root: Path):
    """Put the GGA harness first on sys.path, import it, and check it speaks API_VERSION.

    First, not merely present. Every dataset build carries a package of its own
    named `gga` -- kaggle_evaluation/gga/, home of the inference server -- and
    gateway discovery puts kaggle_evaluation/ itself at the front of sys.path
    to import this module. With the harness root anywhere behind it, `import
    gga` finds that package and the run dies on `gga.game` before game 1.
    """
    root_str = str(gga_root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)

    # A `gga` imported before this point is cached and would win regardless of
    # sys.path. It must be the harness itself.
    harness = (gga_root / 'gga').resolve()
    loaded = sys.modules.get('gga')
    loaded_file = getattr(loaded, '__file__', None)
    if loaded is not None and (loaded_file is None or Path(loaded_file).resolve().parent != harness):
        raise GatewayRuntimeError(
            GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
            f'A different `gga` package ({loaded_file}) is already imported and would shadow the GGA harness at {harness}.',
        )

    # These imports are deferred because the GGA code is in the dataset,
    # not in the gateway's own package.
    from gga import protocol

    if protocol.API_VERSION != API_VERSION:
        raise GatewayRuntimeError(
            GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
            f'The GGA harness at {gga_root} speaks agent API {protocol.API_VERSION}; this gateway needs {API_VERSION}. '
            'Rebuild the dataset from a matching harness.',
        )

    from gga.game import Game
    from gga.spec import load_games

    return Game, load_games


_PLAIN_SCALARS = (str, int, float, bool, bytes)


def _plain(value: Any) -> Any:
    """A deep copy of `value` in plain types only: what the relay carries and the agent expects.

    dict (str keys), list (from a list or a tuple), str, int, float, bool, None,
    bytes. An enum member becomes its value, a numpy scalar its Python value, a
    subclass of a plain type the plain type; anything else becomes its str().
    serialize() would send an enum or a dataclass as a rebuildable object the
    inference server refuses, and anything it cannot carry would fail the run
    (see _observation_request), so nothing but plain values may reach it.
    """
    if value is None or type(value) in _PLAIN_SCALARS:
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, enum.Enum):
        return _plain(value.value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    for kind in (int, float, str, bytes):
        if isinstance(value, kind):
            return kind(value)
    return str(value)


def _frame_list(frames) -> list[tuple[float, bytes]]:
    """A frame strip, (elapsed_s, jpeg) tuples, in plain types."""
    return [(float(t), bytes(jpeg)) for t, jpeg in frames or []]


def _serialize_observation(obs, game_id: str | None = None, published: bool = False) -> dict[str, Any]:
    """Convert an Observation to a dict for gRPC transport.

    Raw bytes (JPEG frames) are sent as-is — Hearth's serialization
    supports bytes natively with no base64 overhead. Every other value is
    copied into plain types (_plain).

    Identifying metadata (title, game_id, genre) is forwarded only for the
    published sample games (games.json `published`). Every other game, whichever
    leaderboard it scores on, has it stripped from obs.info to prevent leakage
    via participant logs.
    """
    # Sanitize info: only pass non-identifying fields to the participant.
    raw_info = obs.info or {}
    safe_info = {
        'width': raw_info.get('width'),
        'height': raw_info.get('height'),
        # The organizers' per-game brief. It describes objective and controls
        # without naming the game, so it is safe for private games and is the
        # only instruction an agent gets about what it is looking at.
        'description': raw_info.get('description'),
        'controls': raw_info.get('controls'),
        'remaining_s': raw_info.get('remaining_s'),
        # The clock and the limits (API 1.2), the same for every game: frames
        # per second, frames between grid points, frames a program's last
        # state stays held after it ends, keys held at once, steps per sequence.
        'fps': raw_info.get('fps'),
        'grid_frames': raw_info.get('grid_frames'),
        'watchdog_frames': raw_info.get('watchdog_frames'),
        'max_keys': raw_info.get('max_keys'),
        'max_steps': raw_info.get('max_steps'),
    }
    # Name the game only if participants already have it (games.json `published`, the
    # same rule as gga.game.Game._info), so agents can use a game-specific strategy at
    # no cost to secrecy.
    if published:
        safe_info['title'] = raw_info.get('title')
        safe_info['genre'] = raw_info.get('genre')
        safe_info['game_id'] = game_id

    return {
        'image': bytes(obs.image),
        'elapsed_s': float(obs.elapsed_s),
        'info': _plain(safe_info),
        # The frames since the previous grid point, oldest first, the last one `image`.
        'frames': _frame_list(obs.frames),
        # {'keys', 'buttons', 'pointer'}: what is down after the reply's inputs.
        'held': _plain(obs.held or {}),
        'program_left_s': float(obs.program_left_s or 0.0),
        # How the previous reply went: tool, ok, error (ok false when refused,
        # at arrival or at its grid point), received_frame (the frame it counted
        # as received at), run_frame (the frames run), wall_latency_s (handout to
        # reply), frame (the grid frame it took effect at), and replaced /
        # dropped when they apply.
        # The only way an agent learns its action was refused or lost.
        'last_action': _plain(obs.last_action or {}),
        # The episode frame this observation shows: the grid point the reply took effect at.
        'frame': None if obs.frame is None else int(obs.frame),
        # The running program from the step held now, in episode frames.
        'program': _plain(obs.program or []),
        # Up to 8 frames evenly spread since the agent's previous observation, before `frames`.
        'history': _frame_list(obs.history),
    }


def _serialize_tools(tools) -> list[dict[str, Any]]:
    """Convert ToolSpec list to dicts for gRPC transport."""
    return [{'name': t.name, 'description': t.description, 'parameters': t.parameters} for t in tools]


class GGAGateway(kaggle_evaluation.core.templates.GameGateway):
    """Hearth gateway for the Generalist Gaming Agent.

    Runs each game in the mounted registry sequentially, driving the
    competitor's agent through the observation-action loop. The gateway owns the browser,
    the clock, the recording, and the scoring; the agent sees only
    observations and returns actions. Each game yields one (game_id, score) row,
    which BaseGateway.run validates and writes to submission.parquet.
    """

    def __init__(self, competition_data_folder: str | Path | None = None, file_share_dir: str | None = None):
        super().__init__(competition_data_folder=competition_data_folder, file_share_dir=file_share_dir)
        self.row_id_column_name = 'game_id'
        self.target_column_name = 'score'
        self.set_response_timeout_seconds(DECISION_LIMIT_S)

        # Locate and import the GGA harness.
        self._gga_root = _find_gga_root()
        self._Game, self._load_games = _import_gga(self._gga_root)

        # Load game registry.
        self._games = self._load_games()
        print(f'[GGA Gateway] Loaded {len(self._games)} games from {self._gga_root}')

    def _select_games(self) -> list[str]:
        """Return the game IDs to run this evaluation, in the order to run them.

        Every game the bundle mounts, in _evaluation_order: it depends only on
        which games are mounted, never on the registry's key order, and adding
        a game does not move the others relative to each other. See ORDER_SALT
        for why that matters.
        """
        if GAMES_OVERRIDE and GAMES_OVERRIDE != 'all':
            selected = [g.strip() for g in GAMES_OVERRIDE.split(',')]
            unknown = set(selected) - set(self._games)
            if unknown:
                raise GatewayRuntimeError(
                    GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
                    f'Unknown games in GGA_GAMES: {unknown}',
                )
            return selected

        return _evaluation_order(self._games)

    def _game_cap_s(self, spec) -> float:
        """Wall-clock cap for one game.

        GGA_PER_GAME_CAP_S overrides it; otherwise the cap is the game's own
        episode length plus slack. Without a derived cap the first game in the
        order is handed the entire remaining budget, so a game that wedges in
        its start policy starves every game after it -- the exact failure the
        cap exists to prevent.
        """
        if PER_GAME_CAP_S > 0:
            return float(PER_GAME_CAP_S)
        minutes = float(MINUTES_OVERRIDE) if MINUTES_OVERRIDE else spec.minutes
        return minutes * 60.0 + PER_GAME_SLACK_S

    def _reserve_slices(self, game_ids: list[str]) -> dict[str, float]:
        """Reserve each game's wall-clock slice before the run starts.

        Every game's deadline is fixed up front from its own episode length, never
        from what the preceding games left behind: drawing every game from one
        shared pool would let a slow game early in the order shorten every game
        after it, so the same submission could score differently on a rerun.
        Leftovers are not redistributed, for the same reason.

        If the slices do not all fit the usable budget, every one is scaled down
        proportionally, so each game still gets a defined share instead of the
        tail being starved. With the 32 ten-minute games they fit: 7.47 h
        against 7.92 h usable (see PER_GAME_SLACK_S).
        """
        caps = {game_id: self._game_cap_s(self._games[game_id]) for game_id in game_ids}
        total = sum(caps.values())
        usable = TOTAL_TIMEOUT_S - TOTAL_RESERVE_S
        if total <= usable or total <= 0:
            return caps
        scale = usable / total
        print(f'[GGA Gateway] Reserved slices ({total:.0f}s) exceed the usable budget ({usable:.0f}s); scaling every game by {scale:.3f}.')
        return {game_id: cap * scale for game_id, cap in caps.items()}

    def _run_single_game(self, game_id: str, deadline_s: float | None = None) -> dict[str, Any]:
        """Play one episode of `game_id` and return its result.

        The score is read only after game.stop(). The harness freezes it there and
        falls back to the run's best valid reading, whereas a live get_score()
        returns None whenever the reading at that instant is unavailable, so a game
        that ended early (a missed decision deadline, the per-game cap, a crash)
        would lose what it had earned.

        A failure ends the episode and is recorded rather than raised: an agent
        fault (the relay's GatewayRuntimeError) sets `agent_error`, and anything
        else is a crash of the game or its browser (see _crashed). The exception is
        GATEWAY_RAISED_EXCEPTION, a fault on our side, which fails the run.

        Args:
            deadline_s: If set, the game is stopped after this many wall-clock
                seconds regardless of the game's own terminal condition.

        Returns:
            Dict with keys: game_id, score, steps, elapsed_s, status, state, seed,
            action_errors and dropped, plus agent_error and first_action_error when
            they apply.
        """
        spec = self._games[game_id]
        minutes = float(MINUTES_OVERRIDE) if MINUTES_OVERRIDE else spec.minutes
        seed = _game_seed(game_id)
        result: dict[str, Any] = {
            'game_id': game_id,
            'score': None,
            'steps': 0,
            'elapsed_s': 0.0,
            'status': 'error',
            'state': None,
            'seed': seed,
            'action_errors': 0,
            'dropped': 0,
        }

        # Must be exported before Game() builds its browser, which reads it once.
        # GGA_BASELINE_SEED is its old alias; a stale value that disagrees would make
        # the harness refuse to start the game.
        os.environ['GGA_SEED'] = str(seed)
        os.environ.pop('GGA_BASELINE_SEED', None)

        game = self._Game(game_id)
        game_t0 = time.monotonic()
        try:
            # Initialize: loads the bundle, starts Chromium, runs start policy.
            # The slice is the game's wall-clock allowance, from here on, load and stop
            # included: on a machine too slow to render the whole episode in it, the
            # harness ends the episode where the game stands shortly before the slice
            # runs out (and reports it in render_stats), instead of this loop cutting it.
            game.initialize({'minutes': minutes, **({'wall_s': deadline_s} if deadline_s else {})})
            self._play_episode(game, game_id, spec.published, deadline_s, game_t0, result)
            result['status'] = 'ok'
        except GatewayRuntimeError as exc:
            if exc.error_type is GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION:
                raise
            result['status'] = f'error: {exc.error_type.name}'
            result['agent_error'] = exc.error_type.name
            print(f'[GGA][{game_id}] The call to the agent failed ({exc.error_type.name}); the game ends here.')
        except Exception as exc:  # noqa: BLE001 - a crashed game is recorded and replayed once (_play_game); it must not abort the run
            result['status'] = f'error: {exc}'
            print(f'[GGA][{game_id}] Episode error:\n{"".join(traceback.format_exception(exc))}')
        finally:
            self._stop_and_score(game, game_id, result)
        return result

    def _play_episode(self, game, game_id: str, published: bool, deadline_s: float | None, game_t0: float, result: dict[str, Any]) -> None:
        """The observation-action loop, until the episode ends or its slice runs out.

        Each turn: the observation of the grid point the previous reply took effect
        at (the first: grid point 1), the agent's reply, and handle_tool(), which
        returns once that reply has taken effect at the first grid point after the
        frame it counts as received at (the frames run, or on a slow render the
        frames a full-speed game would have run), with the verdict there.

        Raises RuntimeError if the harness's cadence driver stopped with an error it
        could not recover from (Game.driver_error): the game failed under the agent,
        a crash that _play_game replays, as the host runner does. Checked only once
        the loop has ended by itself, so an error raised inside it, the relay's
        GatewayRuntimeError above all, always propagates unchanged.
        """
        tools = _serialize_tools(game.tools())
        while not game.is_terminal():
            if deadline_s and (time.monotonic() - game_t0) >= deadline_s:
                print(f'[GGA][{game_id}] Per-game wall-clock cap ({deadline_s:.0f}s) reached, stopping.')
                break
            try:
                obs = game.get_observation()
            except RuntimeError:
                # The harness stops the episode itself when its time is up; landing
                # between is_terminal() above and this call, get_observation() raises
                # gga.protocol.EpisodeEnded (a RuntimeError) if the episode never
                # produced a frame. The episode ended rather than failed (unless the
                # driver failed, checked below).
                if game.is_terminal():
                    break
                raise
            if game.is_terminal():
                # An observation that crossed the deadline is the episode's last
                # frame (remaining_s 0). Sending it to the agent would only spend up
                # to a decision deadline on an action the harness then refuses.
                break

            request = self._observation_request(_serialize_observation(obs, game_id=game_id, published=published), tools)
            # A failed call raises the relay's GatewayRuntimeError, which ends the game
            # (see _run_single_game). An exception in the agent's own code never gets
            # here: the inference server answers it with skip.
            tool_name, tool_params = _parse_action(self.predict(request))
            # Blocks until the reply's grid point; outside the relay's decision deadline.
            action_result = game.handle_tool(tool_name, tool_params)
            result['steps'] += 1
            if not action_result.get('ok', False):
                self._record_refusal(game_id, result, tool_name, action_result.get('error'))
            if action_result.get('dropped'):
                # The harness lost a program (a failed input, a browser relaunch, a
                # reload) and reported it; not a refusal, and not the agent's fault.
                result['dropped'] += 1

        driver_error = getattr(game, 'driver_error', None)
        if driver_error:
            raise RuntimeError(f'the game failed: {driver_error}')

    def _observation_request(self, obs_dict: dict[str, Any], tools: list[dict[str, Any]]):
        """The relay request for one turn, serialized here rather than inside predict().

        Anything the relay refuses to carry is a bug on our side. Serialized inside
        predict(), it would surface as an exception indistinguishable from the
        agent's, so it is raised as GATEWAY_RAISED_EXCEPTION instead, which fails the
        run. predict() sends a pre-serialized request without serializing it again.
        """
        try:
            return self.client.serialize_request('predict', {'observation': obs_dict, 'tools': tools})
        except Exception as exc:
            raise GatewayRuntimeError(
                GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION,
                f'Cannot serialize the observation for the agent: {exc}',
            ) from exc

    @staticmethod
    def _record_refusal(game_id: str, result: dict[str, Any], tool_name: str, error: Any) -> None:
        """Count an action the harness refused, and log only the first of each game.

        handle_tool()'s return is the single source: it returns the verdict at the
        reply's grid point, so it covers refusals on arrival (the schemas) and at
        the grid point (the held-state limits) alike, the same verdict the agent
        sees in its next obs.last_action. A refusal that only says the episode is
        over is not the agent's error, the same rule as the host runner's
        action_errors.
        """
        if error == 'episode is stopped' or str(error).startswith('the episode deadline ('):
            return
        result['action_errors'] += 1
        if result['action_errors'] == 1:
            result['first_action_error'] = {'step': result['steps'], 'tool': tool_name, 'error': error}
            print(f'[GGA][{game_id}] Action refused (the first in this game, at step {result["steps"]}): {error}')

    @staticmethod
    def _stop_and_score(game, game_id: str, result: dict[str, Any]) -> None:
        """Stop the game, then record the score the harness froze and its final state."""
        # Before stop(): the episode clock keeps running through it.
        with contextlib.suppress(Exception):
            result['elapsed_s'] = game.elapsed_s
        try:
            game.stop()
        except Exception as exc:  # noqa: BLE001 - cleanup must never mask the episode's own outcome
            print(f'[GGA][{game_id}] stop() failed: {exc!r}')
        try:
            result['score'] = game.get_score()
        except Exception as exc:  # noqa: BLE001 - a game that cannot report a score scores 0
            print(f'[GGA][{game_id}] Score read failed: {exc!r}')
        # game.reading may be None if the game has no reader.
        if game.reading is not None:
            result['state'] = game.reading.get('state')
        # What makes a game's score vary between runs of the same agent: the
        # wall-time cap cutting the episode short (game seconds reached), reply
        # timing (the cadence counters) and pictures that arrived late.
        for key, attr in (
            ('wall_capped_s', 'wall_capped'),
            ('cadence_stats', 'cadence_stats'),
            ('picture_stats', 'picture_stats'),
            ('render_stats', 'render_stats'),
        ):
            with contextlib.suppress(Exception):
                value = getattr(game, attr, None)
                if value is not None:
                    result[key] = dict(value) if isinstance(value, dict) else value

    def _play_game(self, game_id: str, deadline_s: float, run_t0: float) -> dict[str, Any]:
        """One game, played once more if it crashed; a second crash scores 0 (host DEPLOYMENT.md).

        The replay gets the same slice and seed, and only if it fits in what is
        left of the run's budget; otherwise the crashed attempt stands.
        """
        result = self._run_single_game(game_id, deadline_s=deadline_s)
        if _crashed(result):
            budget_left = TOTAL_TIMEOUT_S - (time.monotonic() - run_t0)
            if budget_left < deadline_s:
                result['replay'] = f'skipped: {budget_left:.0f}s of budget left, a replay needs {deadline_s:.0f}s'
                print(f'[GGA][{game_id}] The game crashed, but there is no budget left to play it again.')
            else:
                print(f'[GGA][{game_id}] The game crashed ({result["status"]}); playing it once more.')
                first_attempt = {'status': result['status'], 'score': result['score']}
                result = self._run_single_game(game_id, deadline_s=deadline_s)
                result['first_attempt'] = first_attempt
                if _crashed(result):
                    result['score'] = 0.0
                    result['crashed_twice'] = True
        result['normalized_score'] = _leaderboard_score(result['score'])
        return result

    def _wait_for_agent(self, deadline_s: float | None = None) -> None:
        """Block until the agent server answers a readiness check.

        The check ({'ping': True}) is answered by GGAInferenceServer without
        calling the agent. The first call to a server gets the relay's
        first-call limits: 15 min for the server to start listening, 60 min to
        answer. GGAInferenceServer builds the Agent before it starts listening,
        so the agent's load has to fit the first window, and the check answers
        at once after it. Either way this happens before any game's clock
        starts. Later checks wait up to deadline_s instead of the per-decision
        deadline, which is restored afterwards.

        Raises the relay's GatewayRuntimeError if the agent does not answer.
        """
        if deadline_s is not None:
            self.set_response_timeout_seconds(max(1, int(deadline_s)))
        try:
            self.predict({'ping': True})
        finally:
            if deadline_s is not None:
                self.set_response_timeout_seconds(DECISION_LIMIT_S)

    def _recover_agent(self, budget_left_s: float) -> bool:
        """Get an agent whose call just failed answering again before the next game.

        The Hearth server runs one call at a time. A decision that blew its
        deadline is still running there, and every later call would queue
        behind it and time out too, so one stuck step would zero every
        remaining game. First give it AGENT_DRAIN_S to finish: the readiness
        check returns as soon as the server is free. If it is still stuck and
        the competition allows container resets, restart the agent's container
        and wait for it to load again -- the host harness respawns its agent
        process the same way. All of this is off any game's clock and counts
        toward TOTAL_TIMEOUT_S.

        Returns False only if a restarted agent never became ready; the
        remaining games are then not played. A restart Kaggle itself never
        completes (GATEWAY_RAISED_EXCEPTION) is not the participant's fault and
        fails the run instead.
        """
        try:
            self._wait_for_agent(deadline_s=min(AGENT_DRAIN_S, budget_left_s))
            print('[GGA Gateway] Agent answering again.')
            return True
        except GatewayRuntimeError as exc:
            print(f'[GGA Gateway] Agent still not answering after up to {AGENT_DRAIN_S}s ({exc.error_type.name}).')
        if not _container_reset_enabled():
            print('[GGA Gateway] Container reset is not enabled for this competition; continuing with the agent as it is.')
            return True
        if budget_left_s < RESET_MIN_BUDGET_S:
            print(f'[GGA Gateway] Only {budget_left_s:.0f}s of budget left, too little to restart the agent; continuing with it as it is.')
            return True
        print('[GGA Gateway] Restarting the agent container...')
        try:
            self.reset_inference_server()
            # reset_inference_server builds a fresh client with the relay's
            # default 60-minute deadline; put the per-decision one back. The
            # fresh client's first call still gets the first-call limits.
            self.set_response_timeout_seconds(DECISION_LIMIT_S)
            self._wait_for_agent()
        except GatewayRuntimeError as exc:
            if exc.error_type is GatewayRuntimeErrorType.GATEWAY_RAISED_EXCEPTION:
                raise
            print(f'[GGA Gateway] The restarted agent never became ready ({exc.error_type.name}).')
            return False
        print('[GGA Gateway] Agent restarted and ready.')
        return True

    def generate_game_results(self) -> Iterator[tuple[pl.Series, pl.DataFrame]]:
        """Play every game and yield its row, (score, game_id), as it finishes.

        BaseGateway.run validates each row as it arrives and writes the
        submission; games the run does not reach are yielded with a score of 0.
        """
        run_t0 = time.monotonic()
        game_ids = self._select_games()
        slices = self._reserve_slices(game_ids)
        print(f'\n{"#" * 60}')
        print(f'[GGA Gateway] Starting evaluation: {len(game_ids)} games')
        print(f'[GGA Gateway] Total timeout: {TOTAL_TIMEOUT_S}s ({TOTAL_TIMEOUT_S / 3600:.1f}h)')
        print(f'[GGA Gateway] Reserved: {sum(slices.values()):.0f}s across {len(slices)} guaranteed slices')
        print(f'{"#" * 60}\n')

        # Wait for the agent before game 1's clock starts: the host requires the
        # agent to be loaded before the first episode (DEPLOYMENT.md), and
        # game.initialize() starts the clock. An agent that never answers fails
        # the run here with the relay's error, instead of being scored as 32
        # idle games after hours of waiting. The wait counts toward
        # TOTAL_TIMEOUT_S.
        print('[GGA Gateway] Waiting for the agent to be ready...')
        ready_t0 = time.monotonic()
        self._wait_for_agent()
        print(f'[GGA Gateway] Agent ready after {time.monotonic() - ready_t0:.0f}s.')

        results: list[dict[str, Any]] = []
        stop_reason: str | None = None
        for idx, game_id in enumerate(game_ids):
            elapsed = time.monotonic() - run_t0
            if stop_reason is None and elapsed >= TOTAL_TIMEOUT_S:
                stop_reason = 'total timeout'
                print(f'\n[GGA Gateway] Total timeout ({TOTAL_TIMEOUT_S}s) reached after {idx} games.')
                print(f'[GGA Gateway] Remaining {len(game_ids) - idx} games scored as 0 ({stop_reason}).')
            if stop_reason is not None:
                result = _skipped(game_id, stop_reason)
            else:
                self._log_game_start(idx, len(game_ids), game_id, TOTAL_TIMEOUT_S - elapsed)
                game_t0 = time.monotonic()
                result = self._play_game(game_id, slices[game_id], run_t0)
                self._log_game_end(result, time.monotonic() - game_t0)
                # A failed call to the agent ended this game. Make sure the agent is
                # answering before the next game's clock starts.
                budget_left = TOTAL_TIMEOUT_S - (time.monotonic() - run_t0)
                if result.get('agent_error') and idx + 1 < len(game_ids) and not self._recover_agent(budget_left):
                    stop_reason = 'agent unavailable'
                    print(f'[GGA Gateway] Remaining {len(game_ids) - idx - 1} games scored as 0 ({stop_reason}).')
            results.append(result)
            yield (
                pl.Series(self.target_column_name, [result['normalized_score']], dtype=pl.Float64),
                pl.DataFrame({self.row_id_column_name: [game_id]}),
            )

        self._write_run_details(results, time.monotonic() - run_t0)

    def _log_game_start(self, idx: int, total: int, game_id: str, budget_left_s: float) -> None:
        spec = self._games[game_id]
        print(f'\n{"=" * 60}')
        print(f'[GGA] Game {idx + 1}/{total}: {game_id} ({spec.title})')
        print(f'[GGA]   Genre: {spec.genre}, Split: {spec.split}')
        print(f'[GGA]   Budget remaining: {budget_left_s:.0f}s ({budget_left_s / 60:.1f}m)')
        print(f'{"=" * 60}')

    @staticmethod
    def _log_game_end(result: dict[str, Any], game_elapsed_s: float) -> None:
        game_id = result['game_id']
        print(f'[GGA][{game_id}] Finished in {game_elapsed_s:.1f}s')
        print(f'[GGA][{game_id}]   Status: {result["status"]}')
        print(f'[GGA][{game_id}]   Steps: {result["steps"]} ({result.get("action_errors", 0)} refused, {result.get("dropped", 0)} dropped)')
        print(f'[GGA][{game_id}]   Raw score: {result["score"]}')
        print(f'[GGA][{game_id}]   Normalized: {result["normalized_score"]:.4f}')
        print(f'[GGA][{game_id}]   State: {result.get("state")}')
        render = result.get('render_stats') or {}
        if render:
            print(
                f'[GGA][{game_id}]   Game time {render.get("game_s")} s at {render.get("speed")}x real time'
                + (f'; the wall-clock allowance ran out at {render["wall_capped_s"]} s' if render.get('wall_capped_s') is not None else '')
            )

    @staticmethod
    def _write_run_details(results: list[dict[str, Any]], total_elapsed_s: float) -> None:
        """Log the summary and keep the per-game details next to the submission.

        The mean is for the log only; the metric scores each leaderboard half.
        Deliberately not named submission*: the metric orchestrator globs
        'submission*' in its input directory and raises on more than one match.
        """
        per_game_scores = {result['game_id']: result['normalized_score'] for result in results}
        mean_score = statistics.fmean(per_game_scores.values()) if per_game_scores else 0.0
        print(f'\n{"#" * 60}')
        print('[GGA Gateway] Evaluation complete')
        print(f'[GGA Gateway]   Total time: {total_elapsed_s:.1f}s ({total_elapsed_s / 60:.1f}m)')
        print(f'[GGA Gateway]   Mean score: {mean_score:.4f}')
        print(f'{"#" * 60}\n')
        with open('gga_run_details.json', 'w') as f:
            json.dump({'per_game_scores': per_game_scores, 'per_game_results': results, 'mean_score': mean_score}, f, indent=2, default=str)


if __name__ == '__main__':
    # Spelled `os.getenv` rather than `os.environ.get` on purpose: tests/hearth/test_deployed.py
    # greps deployed gateways for this exact call to prove they have a rerun entry point.
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        gateway = GGAGateway()
        gateway.run()
    else:
        print('Skipping run — not a competition rerun.')
