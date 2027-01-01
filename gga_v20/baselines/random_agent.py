"""Random baseline: random key holds and clicks (seeded)."""
import random
from gga.protocol import Action

KEYS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "z", "x", "w", "a", "s", "d"]


class Agent:
    def __init__(self):
        self.r = random.Random(0)

    def step(self, obs, tools):
        w, h = obs.info["width"], obs.info["height"]
        u = self.r.random()
        if u < 0.45:
            return Action("press_key", {"key": self.r.choice(KEYS), "hold_ms": self.r.choice([100, 200, 400])})
        if u < 0.75:
            return Action("click", {"x": self.r.randrange(w), "y": self.r.randrange(h)})
        if u < 0.85:
            return Action("click", {"x": w // 2, "y": h // 2})
        return Action("skip", {})
