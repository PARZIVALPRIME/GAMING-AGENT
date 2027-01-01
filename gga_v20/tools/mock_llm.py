#!/usr/bin/env python3
"""A stand-in model server for plumbing tests (OpenAI-compatible, no model). From kestrel/local_eval, plus the
Atlas score-reader prompt.

It answers /health, /v1/models and /v1/chat/completions with scripted coach replies chosen by
keywords in the brief, after an artificial delay. It exists to test everything AROUND the model
without a GPU: request format, background threading, reply parsing, kernel binding, controller
sandbox + trial, turn mode, staleness rules. It says nothing about how well a real model plays:
the off_line reply below is an oracle binding (what a perfect coach would say).

    python local_eval/mock_llm.py --port 8001 --delay 3
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

START = time.time()

REPLIES = [
    ("green line", """SCREEN: a vertical line with falling squares; the player is the blue square at the bottom
STATE: playing
SCORE: ?
LEARNED: left/right arrows move the blue square; orange squares hurt; blue squares heal; stay on the line
PLAN: stay on the line, step aside for orange squares, come straight back
MODE: live
ACT: hold ArrowLeft 50
KERNEL: {"type":"field","player":"blue","bad":["orange"],"good":["blue"],"path":"green","keys":{"left":"ArrowLeft","right":"ArrowRight"}}
CODE: none"""),
    ("turn-based dungeon", """SCREEN: a dungeon grid
STATE: playing
SCORE: 1
LEARNED: one tap is one step
PLAN: explore to the right and down, look for stairs
MODE: turns
ACT: tap ArrowRight 2; tap ArrowDown
KERNEL: none
CODE: none"""),
    ("rival ships", """SCREEN: space, my green ship, red enemies
STATE: playing
SCORE: 0
LEARNED: mouse aims, holding the button fires
PLAN: keep firing at the nearest red ship while circling
MODE: live
ACT: hold w+Mouse 500 300
KERNEL: none
CODE:
```python
def control(s):
    foes = s.find('red')
    p = s.me()
    px, py = (p.x, p.y) if p else (500, 500)
    if not foes:
        return 'hold w+Mouse 500 300'
    f = s.nearest(foes, px, py)
    x, y = s.lead(f)
    key = 'a' if int(s.t) % 4 < 2 else 'd'
    return f'hold {key}+Mouse {x} {y}'
```"""),
    ("fly a bird through gaps", """SCREEN: a bird and green pipes
STATE: playing
SCORE: 0
LEARNED: space flaps
PLAN: keep the bird in the gaps
MODE: live
ACT: tap Space
KERNEL: {"type":"jump","mode":"flap","key":"Space","player":"orange"}
CODE: none"""),
    ("falling blocks: rotate", """SCREEN: a tetris well
STATE: playing
SCORE: 0
LEARNED: arrows move, up rotates
PLAN: place pieces flat
MODE: live
ACT: wait 200
KERNEL: {"type":"blocks","box":[486,46,913,951],"cols":10,"rows":20}
CODE: none"""),
    ("a dinosaur runs", """SCREEN: a dinosaur running, cacti ahead
STATE: playing
SCORE: 0
LEARNED: space jumps
PLAN: jump over cacti
MODE: live
ACT: tap Space
KERNEL: {"type":"jump","mode":"runner","key":"Space"}
CODE: none"""),
    ("slide numbered tiles", """SCREEN: a 4x4 board of numbered tiles
STATE: playing
SCORE: 0
LEARNED: arrows slide the tiles
PLAN: merge tiles into a corner
MODE: live
ACT: tap ArrowLeft
KERNEL: {"type":"merge","box":[15,200,985,755]}
CODE: none"""),
    ("table tennis against the computer", """SCREEN: pong, my paddle on the left
STATE: playing
SCORE: 0
LEARNED: q up, a down
PLAN: return the ball
MODE: live
ACT: tap 1
KERNEL: {"type":"paddle","side":"left","keys":{"minus":"q","plus":"a"},"launch":"1"}
CODE: none"""),
    ("bounce a ball off your paddle", """SCREEN: bricks above, paddle below
STATE: playing
SCORE: 0
LEARNED: arrows move the paddle, space launches
PLAN: keep the ball in play
MODE: live
ACT: tap Space
KERNEL: {"type":"paddle","side":"bottom","keys":{"minus":"ArrowLeft","plus":"ArrowRight"},"launch":"Space"}
CODE: none"""),
]
DEFAULT = """SCREEN: unknown
STATE: playing
SCORE: ?
LEARNED: nothing yet
PLAN: try the controls
MODE: live
ACT: click 500 500
OBJECTS: player 450 450 520 520; enemy 100 100 160 160; coin 700 200 740 240; wall 0 900 999 999; button 800 800 900 860; rock 300 600 360 660
KERNEL: none
CODE: none"""


class H(BaseHTTPRequestHandler):
    delay = 2.0

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"ok": True, "data": [{"id": "mock"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        system = json.dumps(req.get("messages", [])[:1]).lower()
        if "you read numbers off game screens" in system:      # the score sensor: a number that grows with time
            time.sleep(0.3)
            self._send({"choices": [{"message": {"content": str(int((time.time() - START) * 3))}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 4}})
            return
        last = json.dumps(req.get("messages", [])[-1:]).lower()
        if "reply with that number only" in last:               # Atlas score reader: a number that grows with time
            time.sleep(0.3)
            self._send({"choices": [{"message": {"content": str(int((time.time() - START) * 3))}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 4}})
            return
        text = json.dumps(req.get("messages", [])[-1:]).lower()
        images = text.count("image_url")
        reply = next((r for k, r in REPLIES if k in text), DEFAULT)
        if "score_box:" in system:
            reply += "\nSCORE_BOX: 10 10 300 80"
        time.sleep(self.delay)
        self._send({"choices": [{"message": {"content": reply, "reasoning_content": "(mock)"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1000 + 800 * images, "completion_tokens": 200}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--delay", type=float, default=2.0)
    a = ap.parse_args()
    H.delay = a.delay
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
