"""Inference server for the Generalist Gaming Agent (GGA) competition.

Wraps the competitor's agent (submission/agent.py) and handles the
observation-action protocol:
1. Receives observation + tools from the gateway via Hearth's gRPC relay
2. Reconstructs the Observation and ToolSpec objects
3. Calls agent.step(obs, tools) -> Action
4. Returns the action as a dict to the gateway

It also answers the gateway's readiness check ({"ping": True}) without calling
the agent, which is how the gateway waits for a loaded agent before game 1's
clock starts.

Competitors submit a single file (agent.py) containing:
    class Agent:
        def step(self, obs: Observation, tools: list[ToolSpec]) -> Action: ...

One Agent instance plays every game of the run in sequence (the harness's
API 1.2 contract): a new game shows as obs.elapsed_s starting again near 0.
The game keeps running while the agent decides, on a fixed grid (a grid point
every 4 frames, 200 ms at 20 fps): a reply takes effect at the first grid point
after the frame the game has reached when it arrives (or, if the game renders
slower than real time, the frame a full-speed game would have reached since the
observation), and the next observation is that grid point.

The agent may use a local model server (e.g. vLLM) accessible on localhost.
No internet access is available.
"""

import dataclasses
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import kaggle_evaluation.core.templates

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Where to find the competitor's agent.py
DEFAULT_SUBMISSION_DIR = Path('/kaggle/working')
AGENT_FILE_NAME = 'agent.py'
AGENT_MODULE_NAME = 'gga_submission_agent'
AGENT_CLASS_NAME = 'Agent'

# GGA harness root (same dataset mount as the gateway).
GGA_ROOT_ENV = os.environ.get('GGA_ROOT')


def _find_gga_root() -> Path:
    """Locate the GGA harness root: GGA_ROOT, else the dataset root this file ships in.

    The dataset builder puts this file at <dataset>/kaggle_evaluation/gga/, two levels
    below the harness at <dataset>/gga/, so no search is needed -- a search of
    /kaggle/input would walk every attached model dataset, inside the 15-minute
    startup window. Elsewhere (the repo, a copy of this file) set GGA_ROOT.
    """
    root = Path(GGA_ROOT_ENV) if GGA_ROOT_ENV else Path(__file__).resolve().parents[2]
    if not (root / 'gga' / 'protocol.py').is_file():
        raise FileNotFoundError(f'No GGA harness at {root} (expected gga/protocol.py there). Set GGA_ROOT to the harness root.')
    return root


def _ensure_gga_importable() -> None:
    """Put the GGA harness first on sys.path so `from gga.protocol import ...` works.

    First, not merely present: this module lives in kaggle_evaluation/gga/, a
    package that is also named `gga`, and would shadow the harness if
    kaggle_evaluation/ ever came earlier on sys.path.
    """
    root_str = str(_find_gga_root())
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)


_ensure_gga_importable()

from gga import protocol
from gga.protocol import Observation, ToolSpec

# The agent API this server speaks, the same as the gateway's. A harness that
# speaks another one is refused at startup: rebuilt from a stale harness, every
# turn would fail to reconstruct and silently fall back to skip.
API_VERSION = '1.3'
if protocol.API_VERSION != API_VERSION:
    raise RuntimeError(
        f'[GGA InferenceServer] The GGA harness at {_find_gga_root()} speaks agent API {protocol.API_VERSION}; '
        f'this inference server needs {API_VERSION}. Rebuild the dataset from a matching harness.'
    )

# ---------------------------------------------------------------------------
# Agent loading
# ---------------------------------------------------------------------------

_agent: Any = None


def _load_agent(submission_dir: Path | None = None) -> Any:
    """Load the competitor's Agent class from agent.py."""
    if submission_dir is None:
        submission_dir = DEFAULT_SUBMISSION_DIR
    agent_path = submission_dir / AGENT_FILE_NAME
    if not agent_path.exists():
        raise FileNotFoundError(f'Submission must contain {AGENT_FILE_NAME} at {submission_dir}')

    spec = importlib.util.spec_from_file_location(AGENT_MODULE_NAME, str(agent_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load module from {agent_path}')

    # Ensure submission directory is on sys.path so multi-file submissions
    # with relative imports work correctly.
    submission_dir_str = str(submission_dir)
    if submission_dir_str not in sys.path:
        sys.path.insert(0, submission_dir_str)

    module = importlib.util.module_from_spec(spec)
    sys.modules[AGENT_MODULE_NAME] = module
    spec.loader.exec_module(module)

    if not hasattr(module, AGENT_CLASS_NAME):
        raise AttributeError(f"{AGENT_FILE_NAME} must define a class named '{AGENT_CLASS_NAME}'")

    agent_cls = getattr(module, AGENT_CLASS_NAME)
    return agent_cls()


# Observation fields that hold frame strips, (elapsed_s, jpeg) pairs.
_FRAME_FIELDS = ('frames', 'history')


def _reconstruct_observation(obs_dict: dict[str, Any]) -> Observation:
    """Reconstruct an Observation from the dict sent over gRPC.

    Built from the fields Observation declares (dataclasses.fields), so a field
    the harness adds cannot be forgotten here: one the gateway did not send, or
    sent as None where the field holds a list or dict, gets the field's default.
    Only image and elapsed_s have none and are required. Frame strips (frames,
    history) arrive as tuples or lists and become (elapsed_s, jpeg) tuples.
    """
    values: dict[str, Any] = {}
    for field in dataclasses.fields(Observation):
        value = obs_dict.get(field.name)
        if value is None and field.default_factory is not dataclasses.MISSING:
            value = field.default_factory()  # a list or dict field: missing or None is empty
        elif field.name not in obs_dict:
            if field.default is dataclasses.MISSING:
                raise KeyError(f'the observation has no {field.name!r}')
            value = field.default
        if field.name in _FRAME_FIELDS:
            value = [(t, jpeg) for t, jpeg in (value or ())]
        values[field.name] = value
    return Observation(**values)


def _reconstruct_tools(tools_dicts: list[dict[str, Any]]) -> list[ToolSpec]:
    """Reconstruct ToolSpec objects from dicts sent over gRPC."""
    return [
        ToolSpec(
            name=t['name'],
            description=t['description'],
            parameters=t['parameters'],
        )
        for t in tools_dicts
    ]


# ---------------------------------------------------------------------------
# Predict endpoint
# ---------------------------------------------------------------------------


def _string_keys(value: object, where: str) -> None:
    """Refuse non-string dict keys anywhere in an action.

    json.dumps would quietly turn {1: ...} into {"1": ...}; Hearth's relay
    refuses it outright. Same rule as the host's agent worker.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f'{where} has a non-string key {key!r}; dict keys must be strings')
            _string_keys(item, f'{where}[{key!r}]')
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _string_keys(item, f'{where}[{i}]')


def _action_reply(action: Any) -> dict[str, Any]:
    """The reply for one action, refusing anything the relay or harness cannot carry.

    The host's agent worker (gga/agent_worker.py, _action_reply) holds every
    action to these rules: params and meta are dicts of JSON values with
    string keys. Here it matters more than there: Hearth serializes the reply
    *after* predict() returns, outside the error handling below, and a reply it
    cannot serialize ends the whole game instead of costing one turn. The JSON
    round trip also turns tuples and other JSON-compatible containers into the
    plain types the harness expects.
    """
    params = action.params
    meta = getattr(action, 'meta', None)
    meta = {} if meta is None else meta
    if not isinstance(params, dict) or not isinstance(meta, dict):
        raise TypeError('Action.params and Action.meta must be dicts')
    _string_keys(params, 'Action.params')
    _string_keys(meta, 'Action.meta')
    try:
        return json.loads(json.dumps({'tool': str(action.tool), 'params': params, 'meta': meta}))
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f'Action.params and Action.meta may hold only JSON values (str, int, float, bool, None, lists, dicts with str keys): {exc}'
        ) from None


def predict(request: dict[str, Any]) -> dict[str, Any]:
    """Handle one observation-action turn.

    Receives:
        {"observation": {...}, "tools": [...]}

    Returns:
        {"tool": "click", "params": {"x": 100, "y": 200}, "meta": {...}}

    A readiness check, {"ping": True}, is answered with {"ready": True}
    without calling the agent. The gateway sends one before game 1's clock
    starts, and again after the agent missed a deadline.
    """
    if _agent is None:
        raise RuntimeError('[GGA InferenceServer] Agent not loaded. Ensure GGAInferenceServer.__init__() ran successfully.')

    if request.get('ping'):
        return {'ready': True}

    try:
        obs = _reconstruct_observation(request['observation'])
        tools = _reconstruct_tools(request['tools'])
        action = _agent.step(obs, tools)
        return _action_reply(action)
    except Exception as exc:  # noqa: BLE001 - the participant's agent is untrusted; any failure degrades to skip rather than killing the server
        error_str = traceback.format_exc()
        print(f'[GGA InferenceServer] Agent error:\n{error_str}')
        # The harness's fallback action (gga.protocol.fallback_action, API 1.2):
        # skip, so the running program plays on; the harness's watchdog releases
        # its last state at most 10 s after it ends.
        return {'tool': 'skip', 'params': {}, 'meta': {'error': str(exc)}}


# ---------------------------------------------------------------------------
# Server class
# ---------------------------------------------------------------------------


class GGAInferenceServer(kaggle_evaluation.core.templates.InferenceServer):
    """Inference server that wraps the competitor's GGA agent."""

    def __init__(self):
        super().__init__(predict)
        # Eagerly load the agent at startup, before the gRPC server begins
        # accepting requests. The gateway's readiness check before game 1 then
        # returns only once the agent is loaded, so loading never runs on a
        # game's clock.
        global _agent
        _agent = _load_agent()
        print(f'[GGA InferenceServer] Loaded agent: {_agent.__class__.__name__}')

    def run_local_gateway(self, competition_data_folder=None, file_share_dir=None, *args, **kwargs) -> None:
        """Off a rerun, emit a placeholder submission so the notebook version can be submitted.

        Kaggle gates submission on the *selected notebook version's* recorded
        output files: if the version did not write the competition's
        RequiredSubmissionFilename, the Submit dialog refuses it and no rerun is
        ever created. So every submittable notebook must produce
        submission.parquet during its ordinary "Save & Run All", not only during
        the rerun.

        The base class would satisfy that by running a local copy of the
        gateway. GGA cannot: the user container ships no Chromium and mounts no
        games -- the gateway runs in its own container, with its own dataset.
        We therefore write a placeholder, the same way ARC3 does in
        archived_deployments/arc3_test_99991/arc3_inference_server.py.

        Nothing here reaches the leaderboard. Kaggle re-runs the notebook and
        takes the submission file from *that* run, where the real gateway writes
        real per-game scores. This file exists only to make the version
        submittable, so its rows are deliberately placeholders: the evaluated
        game ids must not appear in a participant-visible file.
        """
        import polars as pl

        out_dir = DEFAULT_SUBMISSION_DIR if DEFAULT_SUBMISSION_DIR.is_dir() else Path('.')
        out_path = out_dir / 'submission.parquet'
        pl.DataFrame({'game_id': ['placeholder'], 'score': [0.0]}).write_parquet(out_path)
        print(
            f'[GGA InferenceServer] Not a rerun; wrote placeholder {out_path} so this '
            'notebook version can be submitted. The scored submission is written by the '
            'gateway during the competition rerun.'
        )
