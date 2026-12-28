"""Lab 7 read-out: did each v15 part work with the real model? Reads one arm's agent.log (and optionally a v14 arm's
log for the comparisons) and prints a pass/fail line per check.

    python runs/lab7_readout.py lab_runs/base/agent.log --v14 lab_runs/v14/agent.log \
        --games pool_adarkroom,pool_asteroids,...,off_line --turn blarglike --survival off_line

Games are named in the order they were played (the lab's POOL_GAMES); without --games they are 'game N'.
Every threshold is a constant at the top, so it can be argued with.
"""
from __future__ import annotations

import argparse
import re
import statistics as st
from collections import defaultdict

CARD_MAX_MEDIAN_S = 3.0        # card reply time
FIRST_LOOK_EXTRA_S = 3.0       # v15 first-look median may exceed v14's by at most this
LOOKS_GAMES_MIN = 0.7          # share of real-time games with a player box taught
LOOKS_WEAK_MAX = 0.25          # share of taught boxes with no colour of their own
LOOKS_RELEARN_MAX = 0.5        # relearned / (confirmed + relearned)
GATE_REJECT_MAX = 0.25         # dry-run rejections / coach replies with CODE
YOUNG_REFUSED_MAX = 3.0        # 'young' refusals per game
REVERT_MIN, REVERT_MAX = 0.10, 0.60   # judge reverts / verdicts
QUEUE_PLANS_MIN = 10           # plans in the turn-based game
QUEUE_MADE_MIN = 2.0           # mean moves made per plan
QUEUE_NOOP_MAX = 0.30          # plans stopped by 'changed nothing, twice'
SENSOR_MEDIAN_MAX_S = 0.30
COACH_SLOWDOWN_MAX = 1.20      # v15 median coach reply time / v14's


def split_games(path, names):
    games, cur = [], None
    for line in open(path, errors="replace"):
        if "=== game " in line:
            cur = {"name": names[len(games)] if len(games) < len(names) else line.split(":")[0].split()[-1],
                   "lines": []}
            games.append(cur)
        elif cur is not None:
            cur["lines"].append(line.rstrip("\n"))
    return games


def grab(lines, pat, cast=float):
    out = []
    for ln in lines:
        m = re.search(pat, ln)
        if m:
            out.append(cast(m.group(1)) if m.groups() else ln)
    return out


def verdict(ok, what, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {detail}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--v14")
    ap.add_argument("--games", default="")
    ap.add_argument("--turn", default="blarglike")
    ap.add_argument("--survival", default="off_line")
    a = ap.parse_args()
    names = [g for g in a.games.split(",") if g]
    games = split_games(a.log, names)
    turn = {g.strip() for g in a.turn.split(",")}
    surv = {g.strip() for g in a.survival.split(",")}
    realtime = [g for g in games if g["name"] not in turn]
    ok_all = True

    # ---- card
    took = [t for g in games for t in grab(g["lines"], r"card \(([0-9.]+)s\)")]
    none = sum(bool(grab(g["lines"], r"card: none", str)) for g in games)
    ok_all &= verdict(len(took) >= len(games) - 1 and (not took or st.median(took) <= CARD_MAX_MEDIAN_S),
                      "card filled", f"{len(took)}/{len(games)} games, {none} 'card: none', "
                      f"median {st.median(took) if took else float('nan'):.1f} s")
    wrong_tb = [g["name"] for g in realtime if any("(turn-based)" in ln for ln in grab(g["lines"], r"card \(", str))]
    ok_all &= verdict(not wrong_tb, "card turn_based only where turn-based", f"real-time games called turn-based: {wrong_tb}")
    for g in games:
        if g["name"] in surv:
            c = " ".join(grab(g["lines"], r"card \(", str))
            ok_all &= verdict("time survived" in c, f"card survival on {g['name']}", c[:120] or "no card")

    # ---- first look latency
    fl = [t for g in games for t in grab(g["lines"], r"coach \(([0-9.]+)s, age [0-9.]+s, first look")]
    if a.v14:
        fl14 = [t for g in split_games(a.v14, names) for t in grab(g["lines"], r"coach \(([0-9.]+)s, age [0-9.]+s, first look")]
        if fl and fl14:
            ok_all &= verdict(st.median(fl) <= st.median(fl14) + FIRST_LOOK_EXTRA_S, "first look not slower",
                              f"v15 median {st.median(fl):.1f} s vs v14 {st.median(fl14):.1f} s")
        ct = [t for g in games for t in grab(g["lines"], r"coach \(([0-9.]+)s, age")]
        ct14 = [t for g in split_games(a.v14, names) for t in grab(g["lines"], r"coach \(([0-9.]+)s, age")]
        if ct and ct14:
            ok_all &= verdict(st.median(ct) <= COACH_SLOWDOWN_MAX * st.median(ct14), "coach replies not slower",
                              f"v15 median {st.median(ct):.1f} s vs v14 {st.median(ct14):.1f} s")

    # ---- looks
    with_player = [g["name"] for g in realtime if grab(g["lines"], r"looks: player ", str)]
    taught = [ln for g in games for ln in grab(g["lines"], r"looks: ", str)]
    weak = sum("weak" in ln for ln in taught)
    conf = sum(" confirmed" in ln for ln in taught)
    rel = sum(" relearned" in ln for ln in taught)
    ok_all &= verdict(len(with_player) >= LOOKS_GAMES_MIN * len(realtime), "looks: player boxed",
                      f"{len(with_player)}/{len(realtime)} real-time games")
    ok_all &= verdict(not taught or weak / len(taught) <= LOOKS_WEAK_MAX, "looks: boxes on the thing",
                      f"{weak}/{len(taught)} weak (box missed the sprite or no colour of its own)")
    ok_all &= verdict(conf + rel == 0 or rel / (conf + rel) <= LOOKS_RELEARN_MAX, "looks: tracker agrees with coach",
                      f"confirmed {conf}, relearned {rel}")
    found = [float(x) for g in games for x in grab(g["lines"], r"looks: found player ([0-9.]+)%")]
    if found:   # needs the per-30-s 'looks: found' log line proposed in the review
        ok_all &= verdict(sum(f >= 60 for f in found) >= 0.5 * len(found), "looks: player found while playing",
                          f"median {st.median(found):.0f}% of steps")

    # ---- code gate
    code_replies = sum(ln.count("CODE=yes") for g in games for ln in g["lines"])
    dry = sum(bool(re.search(r"code rejected: .*(dry run|frame from)", ln)) for g in games for ln in g["lines"])
    young = sum("code gate: new CODE refused" in ln for g in games for ln in g["lines"])
    ok_all &= verdict(code_replies == 0 or dry / code_replies <= GATE_REJECT_MAX, "code gate: rejection rate",
                      f"{dry} dry-run rejections / {code_replies} CODE replies")
    ok_all &= verdict(young / max(1, len(games)) <= YOUNG_REFUSED_MAX, "code gate: young refusals",
                      f"{young} in {len(games)} games")
    stopped = sum("controller stopped:" in ln for g in games for ln in g["lines"])
    if a.v14:
        stopped14 = sum("controller stopped:" in ln for g in split_games(a.v14, names) for ln in g["lines"])
        ok_all &= verdict(stopped <= 0.5 * max(1, stopped14), "code gate: fewer crashing controllers",
                          f"'controller stopped' v15 {stopped} vs v14 {stopped14}")

    # ---- judge
    keep = sum("judge: the new controller stays" in ln for g in games for ln in g["lines"])
    back = sum("back to it" in ln for g in games for ln in g["lines"])
    n = keep + back
    ok_all &= verdict(n > 0 and REVERT_MIN <= back / n <= REVERT_MAX, "judge: verdict mix",
                      f"{keep} kept, {back} reverted")
    lost = 0
    for g in games:
        L = g["lines"]
        for i, ln in enumerate(L):
            if "back to it" in ln:
                ctl = [j for j in range(i + 1, min(len(L), i + 4)) if L[j].startswith("[kestrel] controller:")]
                lost += len(ctl) >= 2          # the revert's own install, then the waiting one at once
    ok_all &= verdict(lost == 0, "judge: the winner plays after a revert", f"{lost} reverts replaced at once")
    in_surv = [g["name"] for g in games if g["name"] in surv and grab(g["lines"], r"judge: ", str)]
    ok_all &= verdict(not in_surv, "judge stays out of survival games", f"judge lines in {in_surv}")
    bypass = 0
    for g in games:
        L = g["lines"]
        for i, ln in enumerate(L):
            if "takes over at the next restart" in ln and i + 1 < len(L) and L[i + 1].startswith("[kestrel] controller:"):
                bypass += 1
    ok_all &= verdict(bypass == 0, "survival deferral honoured", f"{bypass} deferred controllers installed at once")

    # ---- move queue
    for g in games:
        plans = grab(g["lines"], r"queue: (\d+) moves:", int)
        ends = grab(g["lines"], r"queue: (\d+) of \d+ moves made", int)
        noop = sum("changed nothing, twice" in ln for ln in g["lines"])
        if g["name"] in turn:
            ok_all &= verdict(len(plans) >= QUEUE_PLANS_MIN and (not ends or st.mean(ends) >= QUEUE_MADE_MIN)
                              and (not plans or noop / len(plans) <= QUEUE_NOOP_MAX), f"queue on {g['name']}",
                              f"{len(plans)} plans, mean made {st.mean(ends) if ends else 0:.1f}, {noop} no-op stops")
        elif plans:
            ok_all &= verdict(False, f"queue in real-time game {g['name']}", f"{len(plans)} plans")

    # ---- load
    sens = [t for g in games for t in grab(g["lines"], r"sensor: .* at \d+s \(([0-9.]+)s;")]
    if sens:
        ok_all &= verdict(st.median(sens) <= SENSOR_MEDIAN_MAX_S, "sensor latency", f"median {st.median(sens):.2f} s")
    errs = sum("step error" in ln for g in games for ln in g["lines"])
    ok_all &= verdict(errs == 0, "no step errors", f"{errs}")
    print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
