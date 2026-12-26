import sys

import numpy as np

sys.path.insert(0, 'agent'); sys.path.insert(0, r'..\generalist-gaming-agent')
from kestrel.core import KestrelAgent, Game
from kestrel.merge import MergeKernel
from kestrel.kernels import CycleKernel, make_kernel

a = KestrelAgent()
a.cfg.update(use_kernel_stick=True, use_ctl_hold=True)
a.g = g = Game({'description': 'Slide tiles.', 'controls': 'Arrow keys.'}, a.cfg, (1600, 1000))
g.t, g.sig, g.view = 30.0, np.zeros((16, 16), np.float32), np.zeros((10, 10, 3), np.uint8)
mk = MergeKernel({'box': [100, 100, 900, 900]}, a.cfg)
a._install(mk, 'coach')


class Obs:
    info, frame = {}, 0


def reply(**f):
    f.setdefault('STATE', 'playing')
    f.setdefault('SCORE_NUM', None)
    a.coach.poll = lambda: {'fields': f, 'raw': '', 'error': None, 'took_s': 1.0,
                            'meta': {'t': g.t, 'why': 'routine', 'sig': g.sig, 'game': a.games}}
    a._poll_coach(Obs())


reply(MODE='turns', ACT='tap ArrowLeft', KERNEL='none', CODE='none')
print('healthy merge, MODE turns ->', g.mode, type(g.ctl).__name__)
reply(MODE='live', KERNEL='none', CODE='def control(s):\n    return "tap ArrowUp"')
print('healthy merge, new CODE ->', type(g.ctl).__name__, '| note:', bool(g.hold_note))
mk.misses = 5
reply(MODE='turns', ACT='tap ArrowLeft', KERNEL='none', CODE='none')
print('unreadable merge, MODE turns ->', g.mode)
a.cfg['use_kernel_stick'] = False
g.mode = 'live'
a._install(MergeKernel({'box': [100, 100, 900, 900]}, a.cfg), 'coach')
reply(MODE='turns', ACT='tap ArrowLeft', KERNEL='none', CODE='none')
print('switch off, MODE turns ->', g.mode)
print('paddle kernel:', make_kernel({'type': 'paddle', 'side': 'bottom'}, a.cfg).describe())
