import sys
sys.path.insert(0, 'agent'); sys.path.insert(0, r'..\generalist-gaming-agent')
from kestrel.core import KestrelAgent, Game
from kestrel.kernels import CycleKernel
from kestrel.coach import Coach
a = KestrelAgent(); a.cfg['use_ctl_hold'] = True
a.g = Game({'description': 'Score points.', 'controls': 'Arrows.'}, a.cfg, (1600, 1000))
g = a.g; g.t = 60.0
a._install(CycleKernel({'keys': ['ArrowLeft']}, a.cfg), 'coach'); g.ctl_since = 20.0
g.scores = [(25.0, 10.0), (40.0, 30.0), (55.0, 50.0)]
new = CycleKernel({'keys': ['ArrowRight']}, a.cfg)
a._offer(new); print('rising -> kept:', g.ctl.keys, 'note:', bool(g.hold_note))
g.scores = [(25.0, 50.0), (40.0, 50.0), (55.0, 50.0)]
a._offer(new); print('flat -> replaced:', g.ctl.keys)
c = Coach(a.cfg); print('prompt has blocks:', '"type":"blocks"' in c.system, 'jump:', '"type":"jump"' in c.system)
