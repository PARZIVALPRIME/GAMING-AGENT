"""Run one agent on many lab games in parallel worker processes; append one JSON line per game to --out.

    python lab/run_many.py --agent agent2/agent.py --games set:core --minutes 2 --out runs/a2.jsonl --jobs 4
Games already in --out are skipped (resume). --env K=V is set before the agent is imported.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = {
    # games that load, render and score in the browserless lab (see lab/README.md)
    "core": "brick_breaker,falling_blocks,sunset_racer,tower_guard,vector_rocks,bullet_storm,blast_13kb,bridge_the_gap,dive_and_pick,"
            "dodge_that_shit,glitched_15,goblin_tower,hyperspace,nine_lives,protect_the_base,ranger_down,roads,sciara_of_colors,"
            "terraform,unicorn_castle_defense,unicorns_trial,black_hole_square,puttlab,radius_raid,canvas_td",
    # never looked at while the arms and the bandit were designed (v21)
    "heldout": "pool_tetris,pool_asteroids,pool_breakout,pool_pacman,pool_pong,pool_racer,pool_platformer,pool_trex,falling_blocks,tower_guard,"
               "canvas_td,nine_lives,glitched_15,bridge_the_gap,terraform,unicorn_castle_defense,puttlab,paddle_duel",
    "report": "brick_breaker,vector_rocks,bullet_storm,blast_13kb,dive_and_pick,dodge_that_shit,goblin_tower,hyperspace,roads,sunset_racer,radius_raid,unicorns_trial",
    "eval": "brick_breaker,vector_rocks,bullet_storm,blast_13kb,dive_and_pick,dodge_that_shit,goblin_tower,hyperspace,roads,sunset_racer,radius_raid,unicorns_trial,canvas_td,paddle_duel,nine_lives,falling_blocks",
    "fast": "brick_breaker,falling_blocks,vector_rocks,bullet_storm,blast_13kb,dive_and_pick,dodge_that_shit,goblin_tower,hyperspace,nine_lives,radius_raid,canvas_td",
}


def _one(job):
    gid, agent_path, minutes, env, lag, dump, dump_every = job
    for k, v in env.items():
        os.environ[k] = v
    sys.path.insert(0, str(HERE))
    import lab
    if not os.environ.get('LAB_VERBOSE'):
        sys.stdout = open(os.devnull, 'w')
    try:
        reg = lab.registry()
        agent = lab.load_agent(agent_path)
        r = lab.play(reg[gid], agent, minutes, lag_points=lag, dump=(dump and str(Path(dump) / gid)), dump_every=dump_every)
    except Exception as e:
        r = dict(game=gid, raw_best=None, score=None, fatal=repr(e)[:400])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--games", default="set:core")
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--lag", type=int, default=0)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--dump")
    ap.add_argument("--dump-every", type=int, default=0)
    a = ap.parse_args()
    games = SETS[a.games[4:]].split(",") if a.games.startswith("set:") else a.games.split(",")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["game"] for l in out.read_text().splitlines() if l.strip()}
    env = dict(e.split("=", 1) for e in a.env)
    jobs = [(g, a.agent, a.minutes, env, a.lag, a.dump, a.dump_every) for g in games if g not in done]
    t0 = time.time()
    with mp.Pool(a.jobs, maxtasksperchild=1) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(_one, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            sc = r.get("score")
            print(f"{r['game']:26s} raw={r.get('raw_best')} score={'' if sc is None else round(sc, 3)} ontime={r.get('on_time')} "
                  f"p95={round(r.get('think_ms_p95') or 0)}ms exc={r.get('agent_exceptions')} {r.get('fatal', '')} {(r.get('errors') or [''])[0][:90]}", flush=True)
    print("wall", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
