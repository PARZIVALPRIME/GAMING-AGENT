import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'agent')
from kestrel import vis
from kestrel.kernels import S
from kestrel.merge import MergeKernel, COLORS
k = MergeKernel({"box": [15, 200, 985, 755]}, {})
for name in sys.argv[1:]:
    cur = vis.decode(Path(name).read_bytes())
    x0, y0, x1, y1 = vis.content_box(cur)
    s = S(); s.update(cur[y0:y1, x0:x1], None, 3, 0.0, [], (0.0, 0.0), 5)
    x, y, r, b = k.box
    pts = ((.2, .2), (.8, .2), (.2, .8), (.8, .8), (.5, .17), (.5, .83))
    rgb = np.median([[s.pixel(x + (c + u) * (r - x) / 4, y + (w + v) * (b - y) / 4) for u, v in pts] for w in range(4) for c in range(4)], axis=1)
    d = ((rgb[:, None, :] - np.asarray(COLORS)) ** 2).sum(2) ** .5
    print(name, [2 ** int(t) if t else 0 for t in d.argmin(1)], 'margin', [round(float(np.sort(r)[1] - np.sort(r)[0])) for r in d])
    print('  rgb', [tuple(int(v) for v in c) for c in rgb[12:]])
