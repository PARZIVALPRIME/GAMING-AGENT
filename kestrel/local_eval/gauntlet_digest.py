#!/usr/bin/env python3
"""Process numbers of the robustness gauntlet from a lab's output (v19).

    python local_eval/gauntlet_digest.py results_<n>/lab_runs [--json out.json]

Reads lab_runs/<arm>/<game>/<game>_r0.jsonl (written by run_eval.py; `truth` rows need --truth-every, i.e.
make_lab.py --truth N), results.json and agent.log. Per arm and game:
  first_play_s      first decision whose harness state is 'playing'
  live_starts       start/restart inputs (meta why 'start') sent after the game had been in play >= 3 s
  reentry_s         terminal -> playing times
  loading_inputs    inputs sent while the harness said 'loading'
  moves_min         inputs per minute while playing (all lanes)
  noop_per100       inputs refused as known no-ops per 100 inputs
  score_wrong       accepted score readings (meta bx.sc) not equal to any harness value of the last 10 s,
                    of all accepted readings (only where the harness value is a number)
  on_time, late     from results.json; step_errors from agent.log
Without truth rows only the action-side numbers are filled.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def digest_game(jsonl: Path) -> dict:
    rows = [json.loads(line) for line in jsonl.read_text(errors="replace").splitlines() if line.strip()]
    state, value = None, None
    hist = []                       # (t, value) of harness readings
    first_play = None
    run = 0.0
    live_starts, reentry, t_over, loading_inputs = 0, [], None, 0
    seq_play, play_s, noops, inputs = 0, 0.0, 0, 0
    acc_n = acc_wrong = 0
    last_sc = None
    have_truth = False
    prev_t = None
    for r in rows:
        t = float(r.get("t") or 0.0)
        dt = 0.2 if prev_t is None else max(0.0, min(1.0, t - prev_t))
        prev_t = t
        tr = r.get("truth")
        if isinstance(tr, dict) and "state" in tr:
            have_truth = True
            state, value = tr.get("state"), tr.get("value")
            if isinstance(value, (int, float)):
                hist.append((t, float(value)))
                hist = [h for h in hist if t - h[0] <= 10.0]
        meta = r.get("meta") or {}
        why = meta.get("why")
        sent = r.get("tool") == "sequence"
        inputs += sent
        noops += why == "known no-op"
        if state == "playing":
            run += dt
            play_s += dt
            seq_play += sent
            if first_play is None:
                first_play = t
        else:
            run = 0.0
        if sent and why == "start" and run >= 3.0:
            live_starts += 1
        if sent and state == "loading":
            loading_inputs += 1
        if state == "terminal" and t_over is None:
            t_over = t
        elif state == "playing" and t_over is not None:
            reentry.append(round(t - t_over, 1))
            t_over = None
        sc = (meta.get("bx") or {}).get("sc")
        if sc is not None and sc != last_sc and hist:
            last_sc = sc
            acc_n += 1
            if not any(abs(float(sc) - v) <= max(1e-6, 0.005 * abs(v)) for _, v in hist):
                acc_wrong += 1
    return {"truth": have_truth, "first_play_s": first_play, "live_starts": live_starts, "reentry_s": reentry,
            "loading_inputs": loading_inputs, "moves_min": round(60.0 * seq_play / play_s, 1) if play_s else None,
            "noop_per100": round(100.0 * noops / inputs, 1) if inputs else 0.0,
            "score_wrong": f"{acc_wrong}/{acc_n}", "score_wrong_n": acc_wrong, "score_n": acc_n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lab_runs")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    root = Path(a.lab_runs)
    out = {}
    for arm in sorted(p for p in root.iterdir() if p.is_dir()):
        for gdir in sorted(p for p in arm.iterdir() if p.is_dir()):
            for jl in sorted(gdir.glob("*_r*.jsonl")):
                d = digest_game(jl)
                try:
                    res = json.loads((gdir / "results.json").read_text())
                    ep = res["episodes"][0]
                    d.update(score=ep.get("score"), raw=ep.get("raw_best"), on_time=ep.get("on_time"),
                             think_p95=ep.get("think_ms_p95"), think_max=ep.get("think_ms_max"), status=ep.get("status"))
                except Exception:  # noqa: BLE001
                    pass
                log = gdir / "agent.log"
                d["step_errors"] = log.read_text(errors="replace").count("step error") if log.is_file() else None
                out[f"{arm.name}/{gdir.name}"] = d
    for k, d in out.items():
        print(f"{k:40s} play {d['first_play_s']}s live-starts {d['live_starts']} reentry {d['reentry_s'][:5]} "
              f"loading {d['loading_inputs']} moves/min {d['moves_min']} noop/100 {d['noop_per100']} score-wrong "
              f"{d['score_wrong']} score {d.get('score')} on-time {d.get('on_time')} p95 {d.get('think_p95')}ms "
              f"max {d.get('think_max')}ms errors {d['step_errors']}")
    arms = sorted({k.split("/")[0] for k in out})
    for arm in arms:
        ds = [d for k, d in out.items() if k.startswith(arm + "/")]
        fp = [d["first_play_s"] for d in ds if d["first_play_s"] is not None]
        re_ = [x for d in ds for x in d["reentry_s"]]
        sw = sum(d["score_wrong_n"] for d in ds), sum(d["score_n"] for d in ds)
        print(f"== {arm}: games {len(ds)}; first play median {statistics.median(fp) if fp else None}s worst "
              f"{max(fp) if fp else None}s; live start inputs {sum(d['live_starts'] for d in ds)}; re-entry median "
              f"{statistics.median(re_) if re_ else None}s; loading inputs {sum(d['loading_inputs'] for d in ds)}; "
              f"score readings wrong {sw[0]}/{sw[1]}; step errors {sum(d['step_errors'] or 0 for d in ds)}; on-time min "
              f"{min((d.get('on_time') or 0) for d in ds)}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
