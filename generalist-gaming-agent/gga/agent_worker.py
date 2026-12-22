"""The agent in its own spawned process; the parent enforces the deadlines.

The agent is loaded (imports and constructor) before a game's clock starts,
the way the evaluation service loads it before its first observation, and a
load failure is reported with its traceback at once. A decision that passes
DECISION_LIMIT_S, the evaluation service's per-call deadline (where it ends the
game), keeps running while the runner plays skip in its place (busy()); its late
answer is discarded, and only a decision still running at the episode's end is
killed. The agent's stdout and stderr go to a log file, never into
the harness's own output. IPC runs off the caller thread so even a blocked
pipe cannot hold the runner past a deadline. This supervises execution; it is
not a sandbox. The agent keeps the real clock, as in the evaluation service.
"""
from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from .protocol import Action, Agent, Observation, ToolSpec


def _seconds(name: str, default: float) -> float:
    """A limit from the environment. A value that is not a positive number of
    seconds warns on stderr and keeps the default: a bad setting never stops a run."""
    raw = os.environ.get(name) or None
    try:
        value = default if raw is None else float(raw)
    except ValueError:
        value = 0.0
    if 0 < value <= threading.TIMEOUT_MAX:          # False for nan; inf is above what a wait accepts
        return value
    print(f"{name}={raw!r} is not a positive number of seconds: using {default:g}", file=sys.stderr, flush=True)
    return default


# The evaluation service waits at most this long for one decision (its gRPC
# deadline: a 30 s action timeout plus 60 s) and ends the game when it passes;
# locally the runner plays skip in its place and the game runs on.
DECISION_LIMIT_S = _seconds("GGA_DECISION_LIMIT_S", 90.0)
# It gives a submission 15 minutes to load before the first observation.
LOAD_LIMIT_S = _seconds("GGA_AGENT_LOAD_LIMIT_S", 900.0)
TRACEBACK_CHARS = 4000


class AgentTimeout(TimeoutError):
    """The agent did not answer before its deadline."""


class AgentError(RuntimeError):
    def __init__(self, error_class: str, message: str, traceback: str = ""):
        super().__init__(f"{error_class}: {message}")
        self.error_class = error_class
        self.traceback = traceback


class AgentLoadError(AgentError):
    """Importing or constructing the agent failed; every game would fail the same way."""


class AgentBusy(AgentError):
    """A decision that passed its deadline is still running (see busy())."""


class UnusableReply(TypeError):
    """step() returned something the harness cannot send as an action."""


def _error_reply(exc: BaseException) -> str:
    return json.dumps({"error_class": type(exc).__name__, "error": str(exc),
                       "traceback": traceback.format_exc()[-TRACEBACK_CHARS:]})


def _string_keys(value: object, where: str) -> None:
    """JSON would quietly turn {1: ...} into {"1": ...}; the evaluation service's
    transport refuses it, so refuse it here too."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise UnusableReply(f"{where} has a non-string key {key!r}; dict keys must be strings")
            _string_keys(item, f"{where}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _string_keys(item, f"{where}[{i}]")


def _action_reply(action: object) -> str:
    if not isinstance(action, Action):
        raise UnusableReply(f"step() returned {type(action).__name__}, not an Action")
    if not isinstance(action.params, dict) or not isinstance(action.meta, dict):
        raise UnusableReply("Action.params and Action.meta must be dicts")
    _string_keys(action.params, "Action.params")
    _string_keys(action.meta, "Action.meta")
    try:
        return json.dumps({"action": {"tool": str(action.tool), "params": action.params,
                                      "meta": action.meta}})
    except (TypeError, ValueError) as exc:
        raise UnusableReply("Action.params and Action.meta may hold only JSON values (str, int, "
                            f"float, bool, None, lists, dicts with str keys): {exc}") from None


def _redirect_output(log_path: str | None) -> None:
    """The agent's prints go to its log (or to stderr), never into the
    runner's stdout, which carries the harness's own results."""
    sys.stdout.flush()
    sys.stderr.flush()
    if log_path:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    else:
        os.dup2(2, 1)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass


def _die_with_runner() -> None:
    """A runner killed outright (SIGKILL, the OOM killer) cannot reach this process group,
    which setsid took out of its own: the group goes with it, a stalled decision and any
    server the agent started in this group included; one the agent put in a session of its
    own (start_new_session, setsid) is not in the group and stays."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os.killpg(0, signal.SIGKILL)),
                         name="gga-runner-watch", daemon=True).start()


def load_agent(name: str) -> Agent:
    """An agent.py file by path or, in the repository, a built-in baseline by name
    (agents/, which the participant dataset does not ship)."""
    path = Path(name)
    if path.suffix != ".py":
        try:
            import agents
        except ImportError:
            raise ValueError(f"unknown agent {name!r}: the built-in baselines are in the repository's "
                             "agents/; pass a path to an agent.py") from None
        return agents.load(name)
    if not path.is_file():
        raise FileNotFoundError(f"no agent file at {path.resolve()}")
    # Its folder is importable, as in the evaluation service, so helper
    # modules next to agent.py import by name.
    folder = str(path.resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location("submission_agent", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["submission_agent"] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Agent"):
        raise AttributeError(f"{path} must define a class named 'Agent'")
    return module.Agent()


def _serve(connection, agent_name: str, log_path: str | None) -> None:
    try:
        # Establish the group before importing any agent code, including its
        # constructor. Ordinary subprocesses and grandchildren inherit it.
        if os.name == "posix":
            os.setsid()
            _die_with_runner()
        _redirect_output(log_path)
        try:
            agent = load_agent(agent_name)
        except Exception as exc:
            connection.send_bytes(_error_reply(exc).encode())
            return
        connection.send_bytes(b'{"ready": true}')
        while True:
            obs, tools = connection.recv()
            try:
                reply = _action_reply(agent.step(obs, tools))
            except Exception as exc:
                reply = _error_reply(exc)
            connection.send_bytes(reply.encode())
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        connection.close()


class AgentWorker:
    """One agent process: loaded on construction, then one decision per step()."""

    def __init__(self, agent_name: str, *, log_path: str | None = None,
                 load_limit_s: float | None = None):
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(target=_serve, args=(child, agent_name, log_path),
                                        name="gga-agent")
        self._closed = False
        self._exchange_thread: threading.Thread | None = None
        self._inflight: queue.Queue | None = None     # a decision abandoned at the episode's end
        try:
            self._process.start()
        except BaseException:
            self._connection.close()
            raise
        finally:
            child.close()
        try:
            self._await_ready(LOAD_LIMIT_S if load_limit_s is None else load_limit_s)
        except BaseException:             # Ctrl-C or SIGTERM during the load: nothing else holds this worker
            self.close()
            raise

    def _exchange(self, request) -> queue.Queue:
        result = queue.Queue(maxsize=1)

        def exchange():
            try:
                if request is not None:
                    self._connection.send(request)
                result.put((self._connection.recv_bytes(), None))
            except Exception as exc:
                result.put((None, exc))

        self._exchange_thread = threading.Thread(target=exchange, name="gga-agent-ipc", daemon=True)
        self._exchange_thread.start()
        return result

    def _exited(self, error: BaseException, doing: str) -> AgentError:
        self._process.join(timeout=1)
        code = self._process.exitcode       # read before close() releases the process
        self.close()
        cls = AgentLoadError if doing == "loading" else AgentError
        return cls(type(error).__name__, f"agent process exited while {doing} (exit code {code})")

    def _await_ready(self, limit_s: float) -> None:
        try:
            body, error = self._exchange(None).get(timeout=max(0.0, limit_s))
        except queue.Empty:
            self.close()
            raise AgentTimeout(f"the agent did not load within {limit_s:g} s") from None
        self._exchange_thread.join()
        if error is not None:
            raise self._exited(error, "loading")
        reply = json.loads(body)
        if "error" in reply:
            self.close()
            raise AgentLoadError(reply["error_class"], reply["error"], reply.get("traceback", ""))

    def step(self, obs: Observation, tools: list[ToolSpec], *,
             deadline: float | None = None, kill: bool = True) -> Action:
        """One decision. Past `deadline` it raises AgentTimeout; with kill=False
        the process is kept and its late answer is discarded by busy() or settle()."""
        if self._inflight is not None:
            raise AgentBusy("AgentBusy", "a decision that passed its deadline is still running")
        if self._closed:
            raise AgentError("RuntimeError", "agent worker is closed")
        if deadline is not None and time.monotonic() >= deadline:
            raise AgentTimeout("the deadline passed before the agent was asked")
        result = self._exchange((obs, tools))
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            body, error = result.get(timeout=timeout)
        except queue.Empty:
            if kill:
                self.close()
            else:
                self._inflight = result
            raise AgentTimeout("the agent did not answer before its deadline") from None
        self._exchange_thread.join()
        if error is not None:
            raise self._exited(error, "deciding")
        reply = json.loads(body)
        if "error" in reply:
            raise AgentError(reply["error_class"], reply["error"], reply.get("traceback", ""))
        return Action(**reply["action"])

    def busy(self, wait_s: float = 0.0) -> bool:
        """True while a decision that passed its deadline still runs (the game runs
        on meanwhile). Waits up to wait_s for its answer, which is discarded; a
        process that died meanwhile is closed, for the caller to start again.
        Never kills a live agent."""
        if self._inflight is None:
            return False
        try:
            _, error = self._inflight.get(timeout=max(0.0, wait_s))
        except queue.Empty:
            return True
        self._inflight = None
        self._exchange_thread.join()
        if error is not None:
            self.close()
        return False

    def settle(self, timeout_s: float) -> bool:
        """Wait for a decision abandoned at an episode's end and discard it, as
        the evaluation service does before its next game; kill the process if
        it takes longer than timeout_s. True when the agent is free again."""
        if self._inflight is None:
            return not self._closed
        try:
            self._inflight.get(timeout=max(0.0, timeout_s))
        except queue.Empty:
            self.close()
            return False
        finally:
            self._inflight = None
        self._exchange_thread.join()
        return not self._closed

    @property
    def closed(self) -> bool:
        """The agent process is gone (it died or was killed)."""
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._inflight = None
        self._signal_group(signal.SIGTERM)
        if self._process.is_alive():
            self._process.terminate()
        self._process.join(timeout=0.25)
        # Always kill the group, even if the agent exited first: descendants
        # can outlive it, ignore SIGTERM, and keep the IPC pipe open.
        self._signal_group(signal.SIGKILL)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=1)
        self._connection.close()
        if self._exchange_thread is not None:
            self._exchange_thread.join(timeout=0.25)
        if not self._process.is_alive():
            self._process.close()

    def _signal_group(self, sig: int) -> None:
        if os.name == "posix":
            try:
                os.killpg(self._process.pid, sig)
            except ProcessLookupError:
                # Startup may not have reached setsid yet; close() also
                # terminates the worker directly in that case.
                pass


class AgentSession:
    """The agent for a run of games, like the evaluation service's single
    Agent: one process kept from game to game, loaded before the first game's
    clock starts, respawned (and counted) only after it died or was killed."""

    def __init__(self, agent_name: str, log_path: str | None = None):
        self.name = agent_name
        self.log_path = log_path
        self.worker: AgentWorker | None = None
        self.restarts = 0

    def ready(self) -> AgentWorker:
        if self.worker is None or self.worker.closed:
            if self.worker is not None:
                self.restarts += 1
            self.worker = None
            self.worker = AgentWorker(self.name, log_path=self.log_path)
        return self.worker

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()
