# v21 METER REPORT: the model's score readings and the model-free counter signal against the game's own reader.
# Reads the per-step logs of this lab (meta.rd = [t, value, mode] from Atlas, truth from the harness) and prints one row per run.
import glob, json
from collections import Counter
from pathlib import Path

def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs)
    for k, i in enumerate(order): r[i] = float(k)
    return r

def _rho(a, b):
    if len(a) < 5 or len(set(a)) < 2 or len(set(b)) < 2: return None
    ra, rb = _rank(a), _rank(b); ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return round(num / den, 2) if den else None

METER = []
for f in sorted(glob.glob('/kaggle/working/lab_runs/*/*/*_r*.jsonl')):
    tag, game = f.split('/')[-3], f.split('/')[-2]
    rows = []
    for line in open(f, errors='replace'):
        try: rows.append(json.loads(line))
        except Exception: pass
    truth = [(r['t'], r['truth']['value']) for r in rows if isinstance(r.get('truth'), dict) and isinstance(r['truth'].get('value'), (int, float))]
    metas = [(r['t'], r['meta']) for r in rows if isinstance(r.get('meta'), dict)]
    def at(t, tol=2.0):
        if not truth: return None
        b = min(truth, key=lambda x: abs(x[0] - t))
        return b[1] if abs(b[0] - t) <= tol else None
    stat = {}
    for _, m in metas:
        rd = m.get('rd')
        if not (isinstance(rd, list) and len(rd) >= 3): continue
        tv = at(rd[0])
        if tv is None: continue
        s = stat.setdefault(rd[2], [0, 0, 0])
        s[0] += 1; s[1] += int(rd[1] == tv); s[2] += int(abs(rd[1] - tv) <= max(1.0, 0.05 * abs(tv)))
    hud = [(t, m['hud']) for t, m in metas if isinstance(m.get('hud'), (int, float))]
    dh, dt = [], []
    if hud and truth:
        end = hud[-1][0]; w = 0.0
        while w + 10 <= end:
            h0 = min(hud, key=lambda x: abs(x[0] - w))[1]; h1 = min(hud, key=lambda x: abs(x[0] - w - 10))[1]
            a, b = at(w, 3.0), at(w + 10, 3.0)
            if a is not None and b is not None: dh.append(h1 - h0); dt.append(max(0.0, b - a))
            w += 10
    who = Counter(m.get('atlas') for _, m in metas if m.get('atlas'))
    row = {'tag': tag, 'game': game, 'truth_n': len(truth), 'truth_last': truth[-1][1] if truth else None,
           'whole': stat.get('w'), 'crop': stat.get('c'), 'hud_events': hud[-1][1] if hud else None, 'hud_rho': _rho(dh, dt),
           'who': who.most_common(4), 'p95_ms': (sorted(r.get('think_ms', 0) for r in rows)[int(len(rows) * 0.95)] if rows else None)}
    METER.append(row)
print(f"{'arm':6s} {'game':20s} {'truth':>8s} | whole frame n/exact/5% | cut-out n/exact/5% | hud ev  rho | p95ms | who played")
for r in METER:
    f3 = lambda s: '   -  ' if not s else f"{s[0]:3d}/{s[1]:3d}/{s[2]:3d}"
    print(f"{r['tag'][:6]:6s} {r['game'][:20]:20s} {str(r['truth_last'])[:8]:>8s} | {f3(r['whole']):>22s} | {f3(r['crop']):>18s} | "
          f"{str(r['hud_events']):>5s} {str(r['hud_rho']):>5s} | {str(r['p95_ms'])[:5]:>5s} | {r['who']}")
tot = {}
for r in METER:
    for k in ('whole', 'crop'):
        if r[k]:
            t = tot.setdefault(k, [0, 0, 0]); t[0] += r[k][0]; t[1] += r[k][1]; t[2] += r[k][2]
print('TOTAL readings (n, exact, within 5%):', tot)
Path('/kaggle/working/meter_report.json').write_text(json.dumps(METER, indent=1))
print('METER_JSON', json.dumps(METER))
for tag_dir in sorted(Path('/kaggle/working/lab_runs').glob('*/*/agent.log')):
    lines = [l for l in tag_dir.read_text(errors='replace').splitlines() if 'atlas' in l]
    print('=====', tag_dir.parent.parent.name, tag_dir.parent.name, len(lines), 'atlas lines')
    for l in lines[:30]: print('   ', l[:190])
