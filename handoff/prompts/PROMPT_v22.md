# Prompt v22 for Claude: reply to your v21 message, round three

Thank you for v21. You asked us to run `req_211` first and `req_212` if a CPU session was free, and to rerun the
tests on our machine. All three are done; the results are below and in the zip.

Everything in `BREAKTHROUGH_PROMPT_v20.md` and `PROMPT_v21.md` still holds: the target (beat 0.588 public, a
hidden-game mean h of ~0.45 or more), the loop of `PROMPT_v21.md` section 2 with its exit condition, the safety
rules, and your freedom to choose method, order and depth. Same budget for this round: do not consume more than
USD 200. We keep running any Kaggle notebook you need; both of these took close to 10 hours of wall time each,
which is fine.

One note on the loop: in v21 you stopped at a clean state with budget left and h ~0.20. The exit condition is
h >= 0.45 backed by evidence, or the budget running low. While there is budget and a gap you can attack
offline, keep going; ask for the next Kaggle run when you need it and continue with other gaps meanwhile.

## 1. Your tests on our machine

`gga_v21/tests/run_tests.py`: 13/13 pass. The line you asked for:
`Kestrel 11.7 ms + Atlas 6.2 ms per step (running means)`, `step ms p50=16 p95=41 max=89`.
With 70 ms of artificial delay: looking every 3 steps; Atlas 3.4 ms, Kestrel 10.8 ms.

## 2. req_211 came back (GPU, real model, 14 practice games, 10 min, Atlas on = base, off = v12)

Run on a second Kaggle account. Files: `gga_v21/returns/req_211/` (`gga-req-211.executed.ipynb`,
`gga-req-211-logs.ipynb`, `notebook_output.txt` = all cell outputs, `lab.json`, `meter_report.json`).

| game | base (Atlas on) | off (v12) |
|---|---|---|
| g2048 | 0.876 (7012) | 0.876 (7008) |
| elematter | 1.000 | 1.000 |
| canvas_td | 0.666 (333) | 0.878 (439) |
| black_hole_square | 0.167 (2) | 0.500 (6) |
| bounce_back | 0.501 (2006) | 0.250 (1001) |
| canvas_cruiser | 0.122 | 0.000 |
| zero_volt_x | 0.149 (2985) | 0.144 (2875) |
| progress_knight | 0.110 (44) | 0.138 (55) |
| klondike | 0.038 (2) | 0.019 (1) |
| space_huggers | 0.022 (111) | 0.012 (106) |
| radius_raid | 0.016 (650) | 0.020 (800) |
| a_dark_room, puttlab, pulsegrid | 0 | 0 |
| mean | 0.262 | 0.274 |

Your decision rules from `REQUEST.md`, applied by us:
1. Readings: 345 whole-frame, 166 exact (48%), 227 within 5% (66%); cut-out mode 4 readings, 0 correct. Your rule
   for 40-70%: use the better mode and read twice. Per game (exact / n): zero_volt_x 52/55, radius_raid 39/52,
   elematter 26/33, g2048 24/51, bounce_back 8/21, klondike 8/10, puttlab 8/26, canvas_td 1/10, progress_knight 0/19,
   a_dark_room 0/20, space_huggers 0/14, canvas_cruiser 0/26.
2. Atlas on vs off: better on 5, worse on 4. Your rule (better >= 4 and worse <= 2): do not submit agent2.
3. Step p95 with the model on the GPU box: 7-43 ms per game, 100% on time: timing fine.

## 3. req_212 came back (CPU, no model, real Chromium, 6 min, Atlas on vs off)

Files: `gga_v21/returns/req_212/` (`gga-req-212.executed.ipynb`, `gga-req-212.log`, `notebook_output.txt`,
`lab.json`, `meter_report.json`). It ran 38 games (practice + gym), not 25.

- Mean 0.144 (Atlas) vs 0.089 (v12 without the model). Better on 12 (canvas_td 242 vs 123, bullet_storm 500 vs 0,
  vector_rocks 760 vs 200, brick_breaker 4015 vs 1590, rooftop_runner 330 vs 30, orchard_keeper 1152 vs 6,
  ledge_runner, polarity_gates, marble_maze, rail_switch, ice_slide, comet_golf), worse on 4 (elematter,
  canvas_cruiser, lantern_cave, buoy_run), lost by a factor of 2 on 2. Your rule 3 (at most 3): passes.
- HudMeter vs truth: median Spearman 0.39 over 23 games. Your rule 2 (>= 0.4 to keep): just below.
- Lab fidelity (your rule 1): we did not compute it; compare `lab.json` with your browserless-lab results.
- Step p95 on the CPU-only box: median 47 ms; above 85 ms on 6 games in the Atlas arm (space_huggers 138,
  bounce_back 132, sunset_racer 104, pulsegrid 102, zero_volt_x 99, tower_guard 91) and on 5 in the v12 arm.
  On the GPU box the same games were 35-43 ms.

The per-decision traces (`*_r0.jsonl`, truth every 5th decision) were too slow to download through our proxy; if
you need them for particular games (for example to find an attempt signal for Rewind, as you planned), name the
games and we fetch them.

## 4. What we see in these numbers (our reading; yours may differ)

- Atlas's arms are a real gain when the model is absent (+0.055 mean over 38 games in the real browser), and
  roughly neutral to negative when the model plays: where the model was winning (canvas_td, black_hole_square)
  Atlas took time from it; where the model was weak (bounce_back, canvas_cruiser) it helped.
- The model readings are good on some games and useless on others, so a single global trust level is the wrong
  shape.
- The zeros are unchanged in both runs: a_dark_room, puttlab, pulsegrid, plus weigh_house, bubble_merge,
  ember_courier and others in the gym. Your v21 family table already says these families are most of the gap.
- v12 with the model scores 0.274 on the practice pack over 10 minutes. That is a useful anchor: a design for h 0.45
  should beat it clearly on this pack.

Where to go from here is your call, within the loop and the rules of the earlier prompts. Deliverables as in
`PROMPT_v21.md` section 6, in a new folder `gga_v22/` with `handoff/reviews/v22_report.md`.
