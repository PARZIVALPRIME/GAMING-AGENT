"""Submission entry point: the evaluation loads this file and builds Agent() once for all games.

All logic lives in the kestrel/ package next to this file; configuration in kestrel_config.json
(or $KESTREL_CONFIG / $KESTREL_SET). See kestrel/core.py.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from kestrel.core import KestrelAgent as Agent  # noqa: E402,F401
