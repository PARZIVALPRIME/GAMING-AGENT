"""Idle baseline: skip forever. Defines the floor (doing nothing scores 0)."""
from gga.protocol import Action
class Agent:
    def step(self, obs, tools):
        return Action("skip", {})
