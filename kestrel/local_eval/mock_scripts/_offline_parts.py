"""Hand-written stand-in controllers for the Off Line sample game, used by the mock coach scripts.

They are TEST FIXTURES for the code around the model (sandbox, hand-over, tournament). A real coach
writes its own controllers; nothing here is in the submission and nothing here says how well the real
model plays. GOOD dodges the orange squares and returns to the line; the BAD ones leave the line.
"""
HEAD = """SCREEN: a vertical line with falling squares; a square at the bottom is the player
STATE: playing
SCORE: ?
LEARNED: the arrow keys move the square; orange squares hurt; blue squares heal; off the line the health drains
PLAN: {plan}
MODE: live
ACT: wait 100
KERNEL: none
CODE:
```python
{code}
```"""

GOOD = '''def control(s):
    p = s.me()
    if p is None:
        low = [b for b in s.find('blue') if b.y > 780 and b.w > 30]
        p = low[0] if low else None
    if p is None:
        return 'hold ArrowLeft 50; hold ArrowRight 50'
    lane = s.col('green', 0, 700) or 500
    foes = [o for o in s.find('orange') if 0 < p.y + 40 - o.y < 460]
    def blocked(x):
        for o in foes:
            if abs(o.x - x) < (o.w + p.w) / 2 + 14:
                return True
        return False
    options = [lane] + [lane + d for d in (-75, 75, -130, 130, -190, 190)]
    free = [x for x in options if not blocked(x)] or options
    target = {pick}
    dx = target - p.x
    if abs(dx) < 10:
        return 'wait 50'
    ms = max(50, min(200, int(abs(dx) / 23.0) * 50))
    return 'hold ' + ('ArrowRight' if dx > 0 else 'ArrowLeft') + ' ' + str(ms)'''

GOOD_PLAIN = GOOD.replace("{pick}", "free[0]")
GOOD_LAMBDA = GOOD.replace("{pick}", "min(free, key=lambda x: (x != lane, abs(x - p.x)))")
BAD_LEFT = "def control(s):\n    return 'hold ArrowLeft'"
BAD_RIGHT = "def control(s):\n    return 'hold ArrowRight'"
BAD_WIGGLE = "def control(s):\n    return 'hold ArrowLeft 150; hold ArrowRight 50'"
BAD_STILL = "def control(s):\n    s.mem['n'] = s.mem.get('n', 0) + 1\n    return 'hold ArrowRight 100' if s.mem['n'] % 3 else 'hold ArrowLeft 50'"


def block(code: str, plan: str) -> str:
    return HEAD.format(plan=plan, code=code)
