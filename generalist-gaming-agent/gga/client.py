"""Minimal HTTP client for the gateway (stdlib only, so agents need no deps)."""
from __future__ import annotations

import base64
import json
import urllib.request
from typing import Any

from .protocol import Action, EpisodeEnded, Observation, ToolSpec


class GatewayClient:
    # The default timeout outlasts one in-episode Chromium crash recovery
    # (screenshot timeout + relaunch + reload) so the runner does not abandon
    # an episode the gateway is busy saving.
    def __init__(self, base_url: str, timeout_s: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(self, path: str, payload: dict | None = None, *,
                 timeout_s: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        timeout = self.timeout_s if timeout_s is None else timeout_s
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:      # 400s still carry a JSON body
            body = err.read()
            try:
                return json.loads(body)
            except ValueError:                     # preserve non-JSON server errors for the caller
                return {"ok": False, "error": f"HTTP {err.code}: {body[:200]!r}"}

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self._request("/health", timeout_s=timeout_s)

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(**t) for t in self._request("/tools")]

    def observe(self) -> Observation:
        raw = self._request("/observation")
        if raw.get("code") == "episode_ended":
            raise EpisodeEnded(raw.get("error", "episode is stopped"))
        if raw.get("ok") is False:
            raise RuntimeError(raw.get("error", "observation failed"))
        strip = lambda key: [(f["elapsed_s"], base64.b64decode(f["image_b64"])) for f in raw.get(key) or []]
        return Observation(image=base64.b64decode(raw["image_b64"]),
                           elapsed_s=raw["elapsed_s"], info=raw["info"], frames=strip("frames"),
                           held=raw.get("held", {}), program_left_s=raw.get("program_left_s", 0.0),
                           last_action=raw.get("last_action", {}), frame=raw.get("frame"),
                           program=raw.get("program") or [], history=strip("history"))

    # /action returns once the reply has taken effect, which on a very slow render can
    # be minutes after a long decision: never sooner than the episode can end.
    ACT_TIMEOUT_S = 3600.0

    def act(self, action: Action, notice: str | None = None, seen: bool = True) -> dict[str, Any]:
        """It returns once the reply has taken effect at its grid point.
        `notice` and `seen`: see gga.game.Game.handle_tool."""
        body = {"tool": action.tool, "params": action.params,
                **({"notice": notice} if notice else {}), **({} if seen else {"unseen": True})}
        return self._request("/action", body, timeout_s=max(self.timeout_s, self.ACT_TIMEOUT_S))

    def stop(self) -> dict[str, Any]:
        return self._request("/stop", {})
