"""Stand-in coach: every reply carries the same working controller, written the way the real model was
recorded writing them (with a lambda). Shows what the sandbox does with it. Off Line only."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from _offline_parts import GOOD_LAMBDA, block


def reply(req):
    if req["kind"] == "actor":
        return "wait 100", 0.4
    return block(GOOD_LAMBDA, "stay on the line, step aside for orange squares"), 9.0
