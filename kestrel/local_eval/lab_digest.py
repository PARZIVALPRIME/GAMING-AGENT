"""Digest of a downloaded lab output folder (kaggle kernels output -> DIR): per arm and game the score, the coach's
reply times and modes, queue plans, controllers and errors.

    python local_eval/lab_digest.py DIR
"""
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
paired = sorted(root.rglob("paired.jsonl"))
rows = [json.loads(l) for p in paired for l in p.read_text().splitlines() if l.strip()]
by = defaultdict(dict)
for r in rows:
    by[r["game"]][r["tag"]] = r
tags = sorted({r["tag"] for r in rows})
print(f"{'game':20s}" + "".join(f"{t:>10s}" for t in tags))
for g, d in by.items():
    print(f"{g:20s}" + "".join(f"{(d[t]['score'] if t in d and d[t]['score'] is not None else float('nan')):>10.3f}" for t in tags))
for t in tags:
    s = [by[g][t]["score"] for g in by if t in by[g] and by[g][t]["score"] is not None]
    print(f"{'MEAN ' + t:20s}{statistics.mean(s) if s else float('nan'):>10.3f}  (n={len(s)})")
if len(tags) == 2:
    a, b = tags
    diffs = [by[g][b]["score"] - by[g][a]["score"] for g in by if a in by[g] and b in by[g]
             and by[g][a]["score"] is not None and by[g][b]["score"] is not None]
    if diffs:
        sd = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
        print(f"paired {b}-{a}: mean {statistics.mean(diffs):+.3f}, sd {sd:.3f}, n {len(diffs)}, "
              f"wins {sum(d > 0 for d in diffs)}/{len(diffs)}")

for log in sorted(root.rglob("agent.log")):
    if log.parent.name in tags:
        continue                                   # per-arm merged logs; read the per-game ones
    lines = log.read_text(errors="replace").splitlines()
    coach = [l for l in lines if "coach (" in l and "s, age" in l]
    took = [float(l.split("coach (")[1].split("s,")[0]) for l in coach]
    modes = Counter(re.search(r"MODE=(\w+)", l).group(1) for l in coach if re.search(r"MODE=(\w+)", l))
    states = Counter(re.search(r"STATE=(\w+)", l).group(1) for l in coach if re.search(r"STATE=(\w+)", l))
    q = [l for l in lines if "queue:" in l]
    ctl = [l for l in lines if "controller:" in l]
    err = [l for l in lines if "error" in l.lower() or "rejected" in l]
    start = [l for l in lines if "start:" in l][:2]
    print(f"\n--- {log.parent.parent.name}/{log.parent.name}: coach {len(took)} replies, p50 "
          f"{statistics.median(took) if took else float('nan'):.1f}s; modes {dict(modes)}; states {dict(states)}; "
          f"queue plans {len(q)}; controllers {len(ctl)}; errors {len(err)}")
    for l in start + coach[:3] + ctl[:3] + err[:3]:
        print("   ", l[-200:])
