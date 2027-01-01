"""Submission entry point (agent2 / "Atlas"). The evaluation builds Agent() once for all 32 games.

Atlas = Kestrel v12 (proven start step, restarts, coach/actor, kernels, sample solvers) + measured arms.
If Atlas cannot be imported, plain Kestrel v12 plays; if that fails too, an agent that always skips.
Configuration: kestrel_config.json (Kestrel), atlas_config.json / $ATLAS_SET (Atlas), both next to this file.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from atlas.core import AtlasAgent as Agent  # noqa: E402,F401
except Exception as _e:  # noqa: BLE001
    print("[agent2] Atlas import failed, falling back to Kestrel v12:", repr(_e)[:300], flush=True)
    try:
        from kestrel.core import KestrelAgent as Agent  # noqa: E402,F401
    except Exception as _e2:  # noqa: BLE001
        print("[agent2] Kestrel import failed too:", repr(_e2)[:300], flush=True)
        from gga.protocol import Action

        class Agent:  # type: ignore[no-redef]
            def step(self, obs, tools):
                return Action("skip", {})
