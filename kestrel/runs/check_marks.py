"""v19 marks check: screenshot a few practice/gym games in local Chrome, run marks.find/draw, save PNGs.

    python runs/check_marks.py   (writes runs/marks_out/<game>.png and prints mark counts)
"""
import functools
import http.server
import json
import sys
import threading
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))
sys.path.insert(0, str(HERE.parent.parent / "generalist-gaming-agent"))
from kestrel import marks, simple  # noqa: E402

ROOT = Path.home() / "gga_data" / "practice"
GAMES = sys.argv[1:] or ["klondike", "a_dark_room", "fair_mines", "black_hole_square", "canvas_td", "g2048",
                          "progress_knight", "elematter"]
OUT = HERE / "marks_out"
OUT.mkdir(exist_ok=True)


def main():
    meta = json.loads((ROOT / "games.json").read_text(encoding="utf-8"))["games"]
    assets = ROOT / "assets"
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(assets))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    from playwright.sync_api import sync_playwright
    fails = 0
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome")
        for gid in GAMES:
            if gid not in meta:
                print(gid, "not in practice set")
                continue
            page = br.new_page(viewport={"width": 1280, "height": 720})
            page.goto(f"http://127.0.0.1:{port}/{meta[gid]['entry']}")
            time.sleep(4)
            page.mouse.click(640, 360)
            time.sleep(2)
            img = Image.open(BytesIO(page.screenshot()))
            t0 = time.time()
            m = marks.find(img, 40)
            ms = (time.time() - t0) * 1000
            marks.draw(img, m).save(OUT / f"{gid}.png")
            plan, bad = marks.resolve("click #1; drag #2 #3; clicks #1 4; click #99", m)
            print(f"{gid}: {len(m)} marks in {ms:.0f} ms; resolve -> {plan!r} (dropped {bad})")
            if len(m) >= 3 and (bad != 1 or "#" in plan):
                fails += 1
            page.close()
        br.close()
    srv.shutdown()
    f = simple.parse("PLAN: click #2\nLOOP: click #1")
    assert f["LOOP_XY"] is None and f["PLAN"] == "click #2"
    print("FAIL" if fails else "OK")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
