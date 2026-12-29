"""Checks for ledger.candidates / ScoreTrack / Ledger (the 28 Dec review's module, delivered with v18).
CPU only; needs nothing but the module.   cd kestrel && python runs/check_scoretrack.py

The core.py hooks of 28 Dec are NOT ported to the v18 tree; v18 uses candidates() and ScoreTrack as the filter
behind the model's score reads (v18_architecture.md B5.2). Ledger.decide is kept for reference only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent" / "kestrel"))
from ledger import Ledger, ScoreTrack, candidates                      # noqa: E402

cases = {"1,250": [1250], "$350": [350], "**1250**": [1250], "~1200": [1200], "1250/2000": [1250, 2000],
         "12m": [12, 12e6], "12 m": [12, 12e6], "1.2K": [1200], "3M": [3e6], "1.5m": [1.5e6], "1:23": [83],
         "40 mph": [40], "HI 600 155": [155, 600], "600 155": [600, 155], "Score: 71": [71],
         "BEST 300  12": [12, 300], "?": [], "": [], "-5": [-5], "10-20": [10, 20], "00155": [155]}
for text, want in cases.items():
    assert candidates(text) == [float(w) for w in want], (text, candidates(text), want)
print(f"1. candidates: {len(cases)} formats; two numbers are never glued ('600 155' -> {candidates('600 155')})")

tr = ScoreTrack()
replies = ["12", "35", "71", "110", "155", "600 14", "600 37", "600 54", "600 65", "600 109", "600 118", "600 155",
           "600 162", "600 205", "600 20", "600 35", "600 50", "600 70", "600 90"]
for i, raw in enumerate(replies):
    tr.add(float(i), candidates(raw))
true_gain = (155 - 12) + (205 - 14) + (90 - 20)
print(f"2. best score beside the live score: accepted max {max(v for _, v in tr.vals):g}, gain {tr.gain(-1):g} "
      f"(true {true_gain}; the old parser reads 600155)")
assert max(v for _, v in tr.vals) <= 205 and 0.4 * true_gain <= tr.gain(-1) <= true_gain

tr = ScoreTrack()
for i, v in enumerate([1240, 1250, 1260, 1260, 125, 1270, 1280, 1280]):
    tr.add(float(i), [v])
assert tr.gain(-1) <= 40 and 125 not in [v for _, v in tr.vals]
tr = ScoreTrack()
for i, v in enumerate([100, 200, 300, 400, 0, 0, 50, 100, 150, 150]):
    tr.add(float(i), [v])
assert len(tr.resets) == 1 and tr.best == 300
tr = ScoreTrack()
for i, v in enumerate([3, 3, 3, 3, 3, 3]):
    tr.add(float(i), [v])
assert not tr.trusted()
print("3. a one-off misread adds no gain; a fall back to 0 is a new attempt, not a loss; a fixed number is not trusted")

L, tr = Ledger(), ScoreTrack()
L.open("A", None, "coach", 0.0)
v = 0.0
for t in range(1, 41):
    v += 10
    tr.add(float(t), [v])
assert L.decide(40.0, 500, tr, True, True)[0] == "challenger"
print("4. Ledger.decide runs (reference only: v18 replaces its rule, see B4)")
print("all scoretrack checks passed")
