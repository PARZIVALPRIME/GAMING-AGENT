"""Stand-in coach that rewrites its controller on every reply, as the real model was recorded doing:
the first one works, the later ones do not. Shows what hand-over and the survival tournament do. Off Line only."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from _offline_parts import BAD_LEFT, BAD_RIGHT, BAD_STILL, BAD_WIGGLE, GOOD_PLAIN, block

LATER = [BAD_LEFT, BAD_WIGGLE, BAD_RIGHT, BAD_STILL]


def reply(req):
    if req["kind"] == "actor":
        return "wait 100", 0.4
    if req["n"] == 0:
        return block(GOOD_PLAIN, "stay on the line, step aside for orange squares"), 9.0
    return block(LATER[(req["n"] - 1) % len(LATER)], "try another way of steering"), 9.0
