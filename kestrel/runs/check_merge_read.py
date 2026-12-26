"""Offline check of MergeKernel.read() on saved frames: which looks fail and why."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from kestrel import vis  # noqa: E402
from kestrel.kernels import S  # noqa: E402
from kestrel.merge import MergeKernel  # noqa: E402

d = Path(sys.argv[1])
k = MergeKernel({"box": [15, 200, 985, 755]}, {})
fails = 0
for f in sorted(d.glob("*.jpg")):
    cur = vis.decode(f.read_bytes())
    x0, y0, x1, y1 = vis.content_box(cur)
    s = S()
    s.update(cur[y0:y1, x0:x1], None, 3, 0.0, [], (0.0, 0.0), 5)
    x, y, r, b = k.box
    pts = [[s.pixel(x + (col + u) * (r - x) / 4, y + (row + v) * (b - y) / 4)
            for u, v in ((.27, .26), (.72, .27), (.27, .74))] for row in range(4) for col in range(4)]
    rgb = np.median(pts, axis=1).astype(np.int32)
    dist = ((rgb[:, None, :] - k.colors) ** 2).sum(axis=2)
    tiles = dist.argmin(axis=1)
    worst = int(dist.min(axis=1).argmax())
    if k.read(s) is None:
        fails += 1
        print(f.name, "FAIL worst cell", worst, "rgb", rgb[worst].tolist(), "dist", int(dist.min(axis=1).max() ** .5),
              "tiles", tiles.tolist(), "box", (x0, y0, x1, y1))
print("fails", fails)
