"""Run local_eval/run_eval.py on Windows: patches the two POSIX-only spots and uses the
installed Google Chrome (Playwright channel "chrome") instead of the Linux Chromium in kit/.

    python local_eval/winrun.py --harness ..\\generalist-gaming-agent --agent agent\\agent.py --games off_line --minutes 1 --blind
"""
import os
import runpy
import signal
import sys
from pathlib import Path

if not hasattr(signal, "SIGKILL"):
    signal.SIGKILL = signal.SIGTERM
if not hasattr(os, "getloadavg"):
    os.getloadavg = lambda: (0.0, 0.0, 0.0)

CHANNEL = os.environ.get("GGA_CHROME_CHANNEL", "chrome")


def _patch_playwright():
    from playwright.async_api._generated import BrowserType
    orig = BrowserType.launch

    async def launch(self, *a, **kw):
        kw.setdefault("channel", CHANNEL)
        return await orig(self, *a, **kw)

    BrowserType.launch = launch


_patch_playwright()
here = Path(__file__).resolve().parent
if "--browsers" not in sys.argv:
    sys.argv += ["--browsers", str(here / "_nobrowsers")]
sys.argv[0] = str(here / "run_eval.py")
runpy.run_path(str(here / "run_eval.py"), run_name="__main__")
