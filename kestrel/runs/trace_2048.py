import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, 'agent')
from kestrel import vis
from kestrel.kernels import S
from kestrel.merge import MergeKernel
k = MergeKernel({"box": [15, 200, 985, 755]}, {})
d = Path(sys.argv[1]); L = {x['n']: x for x in json.load(open(d / 'log.json'))}
a, b = int(sys.argv[2]), int(sys.argv[3])
for i in range(a, b):
    cur = vis.decode((d / f'{i:04d}.jpg').read_bytes())
    x0, y0, x1, y1 = vis.content_box(cur)
    s = S(); s.update(cur[y0:y1, x0:x1], None, 3, 0.0, [], (0.0, 0.0), 5)
    t = k.read(s)
    rows = '|'.join(' '.join(f'{2**v if v else 0:>4}' for v in t[r*4:r*4+4]) for r in range(4)) if t else 'NONE'
    print(i, L.get(i, {}).get('cmd', ''), rows)
