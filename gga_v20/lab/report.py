"""Side-by-side table of lab runs: python lab/report.py name=path.jsonl name2=path2.jsonl"""
import json, sys
runs = {}
for a in sys.argv[1:]:
    n, p = a.split("=", 1)
    runs[n] = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); runs[n][r["game"]] = r
games = sorted({g for r in runs.values() for g in r})
print(f"{'game':26s}" + "".join(f"{n[:16]:>18s}" for n in runs))
tot = {n: [] for n in runs}
for g in games:
    row = f"{g:26s}"
    for n, r in runs.items():
        x = r.get(g)
        if not x: row += f"{'-':>18s}"; continue
        sc = x.get("score"); raw = x.get("raw_best")
        row += f"{(str(raw)[:8] + ' ' + ('' if sc is None else format(sc, '.2f'))):>18s}"
        if sc is not None: tot[n].append((g, sc))
    print(row)
common = set.intersection(*[{g for g, _ in v} for v in tot.values()]) if tot else set()
print(f"{'MEAN (common scored, n=%d)' % len(common):26s}" + "".join(f"{(sum(s for g, s in tot[n] if g in common) / max(1, len(common))):>18.3f}" for n in runs))
