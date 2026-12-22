"""Trusted scoring: raw metric -> [0,1] per game -> mean over the games.

The raw metric is the run's best reading of the game's own state
(gga.game.Game.get_score, via gga.state); this module owns the organizer
normalization rule, the aggregation, and the solution.csv layout.

    python -m gga.scoring --run runs/<stamp>_<agent>   # per-game table and the mean per split
    python -m gga.scoring --run runs/<a> ... --against runs/<b> ...   # two configurations, paired by game
    python -m gga.scoring --solution solution.csv      # write the answer-key sheet (organizers)
    python -m gga.scoring --idle runs/<a> ...          # per-game minimum raw score of clean idle episodes
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import statistics
import sys
from pathlib import Path

from .spec import DIRECTIONS, UNASSIGNED, load_games


def warn_provisional_reference(spec) -> None:
    """Warn organizers once at episode/export startup, never on each score read."""
    scoring = spec.scoring or {}
    if scoring.get("provisional"):
        logging.getLogger(__name__).warning(
            "%s: normalization uses a provisional/guessed reference (%s). "
            "This is not a calibrated human baseline; configure it after measuring the human run. %s",
            spec.id, scoring.get("reference"),
            scoring.get("reference_basis", scoring.get("reference_provenance", "")))


def _episode(path: Path) -> dict:
    """An episode.json, or an unscored one if the run was killed while writing it."""
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {"status": "unreadable episode.json", "steps": 0}


def _steps(path: Path) -> list[dict]:
    """A steps.jsonl's records; a line cut short (disk full, a killed run) is skipped."""
    steps = []
    for line in path.read_text().splitlines():
        try:
            steps.append(json.loads(line))
        except ValueError:
            pass
    return steps


def normalize(value: float, reference: float, direction: str = "maximize",
              floor: float | None = None) -> float:
    """The organizer rule. maximize: (value - floor) / (reference - floor),
    floor defaulting to 0; minimize (lap times): reference / value. Clamped."""
    if not all(math.isfinite(v) for v in (value, reference)):
        raise ValueError("non-finite metric must not become a score")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, not {direction!r}")
    if direction == "minimize":
        frac = reference / value if value > 0 else 0.0
    else:
        floor = floor or 0.0
        if reference <= floor:
            raise ValueError("reference must exceed floor")
        frac = (value - floor) / (reference - floor)
    return min(1.0, max(0.0, frac))


def floor_of(scoring: dict) -> float | None:
    """The normalization floor: the organizer floor, raised to scoring.idle (the lowest raw
    score of the idle agent, which presses nothing), so doing nothing earns 0."""
    floors = [f for f in (scoring.get("floor"), scoring.get("idle")) if f is not None]
    return max(floors) if floors else None


def idle_floors(roots: list[Path]) -> dict[str, float]:
    """Per game, the lowest raw best over clean idle episodes (an episode without a reading
    counts 0): the values for games.json scoring.idle. Clean: the idle agent, status ok, the
    game's own length, not wall-capped; any other episode is left out, with a warning.
    Minimize metrics have no idle floor."""
    floors = {}
    for spec in load_games().values():
        if (spec.scoring or {}).get("direction") == "minimize":
            continue
        runs = [root / spec.id / "episode.json" for root in roots]
        if not (runs and all(r.exists() for r in runs)):
            continue
        clean = []
        for run, meta in ((r, _episode(r)) for r in runs):
            if (meta.get("agent"), meta.get("status"), meta.get("wall_capped_s")) == ("idle", "ok", None) \
                    and meta.get("minutes") in (None, spec.minutes):
                clean.append(meta.get("raw_best") or 0)
            else:
                print(f"warning: {run} is left out: not a clean idle episode (agent {meta.get('agent')}, "
                      f"status {meta.get('status')}, minutes {meta.get('minutes')}, wall-capped at "
                      f"{meta.get('wall_capped_s')})", file=sys.stderr)
        if clean:
            floors[spec.id] = min(clean)
    return floors


def aggregate(per_game: dict[str, float]) -> float:
    """The leaderboard score: unweighted mean over the games."""
    return statistics.fmean(per_game.values())


def write_solution_csv(out: Path) -> None:
    """The answer-key sheet: one row per game of a split with its normalization rule."""
    rows = sorted((s for s in load_games().values() if s.assigned), key=lambda s: (s.split, s.id))
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "Usage", "metric", "direction", "reference", "floor"])
        for s in rows:
            warn_provisional_reference(s)
            sc = s.scoring or {}
            floor = floor_of(sc)
            w.writerow([s.id, s.split.title(), sc.get("metric", ""), sc.get("direction", ""),
                        sc.get("reference", ""), "" if floor is None else floor])


def caveats(meta: dict, steps: list[dict], minutes: float | None) -> list[str]:
    """Besides its status, why an episode may not be a full, clean one played as the
    evaluation plays it (episode.json, steps.jsonl, the game's own minutes). The table
    lists them beside the score; they never change it."""
    if meta.get("status") == "not run":
        return []
    rs, cs, out = meta.get("render_stats") or {}, meta.get("cadence_stats") or {}, []
    if meta.get("wall_capped_s") is not None:
        out.append(f"wall-capped at {meta['wall_capped_s']:.0f}s")
    if (rs.get("speed") or 1) < 0.9:
        out.append(f"speed {rs['speed']:.2f}")
    if meta.get("minutes") not in (None, minutes):
        out.append(f"{meta['minutes']:g} min")
    out += [f"{k} {cs[k]}" for k in ("relaunches", "reloads") if cs.get(k)]
    out += [k.replace("_", " ") for k in ("first_attempt", "agent_restarts", "decision_timeouts") if meta.get(k)]
    if steps:
        fallback = sum(bool((s.get("meta") or {}).get("fallback")) for s in steps) / len(steps)
        states = [s["state"] for s in steps if s.get("state")]          # the polled reader states
        off = sum(st != "playing" for st in states) / len(states) if states else 0
        out += [f"fallback {fallback:.0%}"] * (fallback >= 0.05) + [f"not playing {off:.0%}"] * (off >= 0.25)
    return out


def summarize_run(root: Path) -> tuple[list[dict], dict[str, float]]:
    """One row per game of a sweep directory and the mean per split.
    A game without an episode, or with no score, counts as 0 (the leaderboard rule). Scores are
    recomputed from each episode's raw best with the current games.json, so a later reference or
    idle floor applies to finished runs.
    Unassigned games appear only when the sweep ran them, and never enter "all"; a
    sweep of the unassigned games alone reports no competition rows at all."""
    specs = sorted(load_games().values(), key=lambda s: (s.split, s.id))
    competition = any((root / s.id).is_dir() for s in specs if s.assigned)
    rows = []
    for spec in specs:
        if not (root / spec.id).is_dir() and not (spec.assigned and competition):
            continue
        episode = root / spec.id / "episode.json"
        meta = _episode(episode) if episode.exists() else {"status": "not run", "steps": 0}
        steps = []
        log = root / spec.id / "steps.jsonl"
        if log.exists():
            steps = _steps(log)
        first = next((s["elapsed_s"] for s in steps if (s.get("score") or 0) > 0), None)
        raw, sc = meta.get("raw_best"), spec.scoring or {}
        score = (normalize(raw, sc["reference"], sc.get("direction", "maximize"), floor_of(sc))
                 if raw is not None and sc else meta.get("score"))
        rows.append({"game": spec.id, "split": spec.split, "status": meta.get("status", "?"),
                     "steps": meta.get("steps", 0), "score": score,
                     "first_score_s": first, "reading": meta.get("reading"),
                     "caveats": caveats(meta, steps, spec.minutes)})
    means = {split: aggregate({r["game"]: r["score"] or 0.0 for r in rows if r["split"] == split})
             for split in sorted({r["split"] for r in rows})}
    if competition:
        means["all"] = aggregate({r["game"]: r["score"] or 0.0 for r in rows if r["split"] != UNASSIGNED})
    return rows, means


def scores_of(path: Path) -> dict[str, float]:
    """One run's scores for the games it played: a runner directory, or a gateway's
    gga_run_details.json (a game skipped for lack of time was not played)."""
    if path.suffix == ".json":
        return {r["game_id"]: r.get("normalized_score") or 0.0 for r in json.loads(path.read_text())["per_game_results"]
                if not str(r.get("status")).startswith("skipped")}
    return {r["game"]: r["score"] or 0.0 for r in summarize_run(path)[0]
            if r["split"] != UNASSIGNED and r["status"] != "not run"}


def t975(df: int) -> float:
    """Student's t 0.975 quantile, by its Cornish-Fisher expansion (Abramowitz and Stegun
    26.7.5): within 0.3% of the exact value from 4 degrees of freedom, 0.01% from 10."""
    z = 1.959963985
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def compare(runs: list[Path], against: list[Path]) -> None:
    """Two configurations, paired by game: per game, each side's mean over its runs that
    played it; over the games both sides played, the mean difference with a 95% t interval
    (n - 1 degrees of freedom, from 5 games) and the games better, worse and equal. With
    repeats, each side's run means over those games show its own spread."""
    sides = [[scores_of(p) for p in side] for side in (runs, against)]
    played = [set().union(*side) for side in sides]
    games = sorted(played[0] & played[1])
    if unpaired := sorted(played[0] ^ played[1]):
        print(f"left out, played by one side only: {', '.join(unpaired)}")
    if not games:
        sys.exit("the two sides played no game in common")
    a, b = ([statistics.fmean(s[g] for s in side if g in s) for g in games] for side in sides)
    d = [round(x - y, 9) for x, y in zip(a, b)]      # (0.2 + 0.4) / 2 against 0.3 is equal
    n, mean = len(d), statistics.fmean(d)
    line = f"{n} games: {statistics.fmean(a):.4f} against {statistics.fmean(b):.4f}, difference {mean:+.4f}"
    if n >= 5:
        half = t975(n - 1) * statistics.stdev(d) / math.sqrt(n)
        line += f", 95% interval over games [{mean - half:+.4f}, {mean + half:+.4f}]"
    print(line + f"; better in {sum(x > 0 for x in d)}, worse in {sum(x < 0 for x in d)}, "
          f"equal in {sum(x == 0 for x in d)}")
    for name, side in zip(("--run", "--against"), sides):
        if len(side) > 1:                      # what one configuration does against itself
            print(f"{name}: run means " + ", ".join(   # "-": a run that played none of these games
                f"{statistics.fmean(v):.4f}" if (v := [s[g] for g in games if g in s]) else "-" for s in side))


def run_error(root: Path) -> str | None:
    """Why `root` is not a run directory, with a hint at the right one."""
    if not root.is_dir():
        return f"{root} is not a directory"
    if (root / "episode.json").exists():
        return f"{root} is one game's directory; pass its parent, {root.parent}"
    if not any((d / "episode.json").exists() for d in root.iterdir() if d.is_dir()):
        nested = sorted(p.parent.parent for p in root.glob("*/*/episode.json"))
        hint = f"; did you mean {nested[0]}?" if nested else ""
        return f"no game results (<game>/episode.json) under {root}{hint}"
    return None


def print_run(root: Path) -> None:
    rows, means = summarize_run(root)
    print(f"{'game':32s} {'split':8s} {'status':12s} {'steps':>5s} {'score':>6s} {'first>0':>8s}")
    for r in rows:
        score = "-" if r["score"] is None else f"{r['score']:.3f}"
        first = "-" if r["first_score_s"] is None else f"{r['first_score_s']:.0f}s"
        print(f"{r['game']:32s} {r['split']:8s} {r['status'][:12]:12s} {r['steps']:5d} {score:>6s} {first:>8s}"
              + (f"  {', '.join(r['caveats'])}" if r["caveats"] else ""))
    for split, mean in means.items():
        print(f"mean {split}: {mean:.4f}")
    unplayed = sum(r["status"] == "not run" for r in rows)
    if unplayed:
        print(f"({unplayed} of {len(rows)} games were not run; they count as 0 in these means, "
              "as on the leaderboard)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, nargs="+", help="a run directory, runs/<stamp>_<agent>; "
                       "with --against, one or more run directories or gga_run_details.json files")
    group.add_argument("--solution", type=Path, help="write the answer-key CSV here")
    group.add_argument("--idle", type=Path, nargs="+", help="idle-agent run directories")
    ap.add_argument("--against", type=Path, nargs="+", help="runs of a second configuration, paired by game")
    args = ap.parse_args()
    if args.against and args.run is None or args.run is not None and len(args.run) > 1 and not args.against:
        ap.error("--against compares with --run's runs; without it, --run takes one directory")
    if args.against:
        for path in args.run + args.against:   # a mistyped path is named, not a traceback or "no game in common"
            if not (path.suffix == ".json" and path.is_file()) and (error := run_error(path)) is not None:
                sys.exit(error)
        compare(args.run, args.against)
    elif args.run is not None:
        if (error := run_error(args.run[0])) is not None:
            sys.exit(error)
        print_run(args.run[0])
    elif args.idle is not None:
        print(json.dumps(idle_floors(args.idle), indent=1))
    else:
        write_solution_csv(args.solution)


if __name__ == "__main__":
    main()
