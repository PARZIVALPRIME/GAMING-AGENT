#!/usr/bin/env python3
"""Compare two configurations from run_eval.py results, honestly.

    python local_eval/compare.py runs/A/results.json runs/B/results.json [more B-side files ...] --base N

Pairs episodes by (game, repeat) - the same seed on both sides - and reports, per game and overall,
the mean difference, a bootstrap 95% interval over the paired differences, and the run-to-run sd of
each side. A difference whose interval includes 0 is NOT a measured gain; neither is one smaller
than the within-configuration sd. With fewer than ~6 pairs per game the interval is only indicative.
"""
import json
import random
import statistics
import sys


def load(paths):
    eps = {}
    for p in paths:
        for e in json.load(open(p))["episodes"]:
            if e.get("score") is not None:
                eps.setdefault((e["game"], e["repeat"]), []).append(e["score"])
    return {k: statistics.fmean(v) for k, v in eps.items()}


def boot(d, n=4000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        sys.exit(__doc__)
    a, b = load(args[:1]), load(args[1:])
    keys = sorted(set(a) & set(b))
    if not keys:
        sys.exit("no (game, repeat) pair in common")
    games = sorted({k[0] for k in keys})
    print(f"{'game':24s} {'A':>7s} {'B':>7s} {'B-A':>8s}   95% interval      sdA    sdB   pairs")
    per_game = []
    for g in games + ["ALL (mean of game means)"]:
        ks = [k for k in keys if k[0] == g] if not g.startswith("ALL") else keys
        if g.startswith("ALL"):
            d = per_game
            ma = statistics.fmean(statistics.fmean(a[k] for k in keys if k[0] == x) for x in games)
            mb = statistics.fmean(statistics.fmean(b[k] for k in keys if k[0] == x) for x in games)
            sa = sb = float("nan")
        else:
            d = [b[k] - a[k] for k in ks]
            ma, mb = statistics.fmean(a[k] for k in ks), statistics.fmean(b[k] for k in ks)
            sa = statistics.stdev([a[k] for k in ks]) if len(ks) > 1 else float("nan")
            sb = statistics.stdev([b[k] for k in ks]) if len(ks) > 1 else float("nan")
            per_game.append(statistics.fmean(d))
        lo, hi = boot(d) if len(d) > 1 else (float("nan"), float("nan"))
        verdict = "" if not (lo == lo) else ("  gain" if lo > 0 else "  loss" if hi < 0 else "  not shown")
        print(f"{g:24s} {ma:7.3f} {mb:7.3f} {mb - ma:+8.3f}   [{lo:+.3f}, {hi:+.3f}]  {sa:6.3f} {sb:6.3f}  {len(d):3d}{verdict}")


if __name__ == "__main__":
    main()
