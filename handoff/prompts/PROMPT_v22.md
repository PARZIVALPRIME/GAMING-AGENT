# Prompt v22 for Claude: your two Kaggle requests are back. Use them and keep going toward 0.588

This is round three. Read in this order: this file, then `PROMPT_v21.md` (the working rules of the loop: they all
still hold), then your own `gga_v21/handoff/reviews/v21_report.md`. `BREAKTHROUGH_PROMPT_v20.md` holds the
history. The target has not moved: beat 0.588 public, i.e. a hidden-game mean h of ~0.45 or more.

Same limits: do not consume more than USD 200 in this round; the owner runs Kaggle notebooks for you (GPU or
CPU, long runs are fine: each of the two below took close to 10 hours wall time), batched, each worth a day.

## 1. What came back (all files in `gga_v21/returns/`)

`req_211/`: the GPU run, executed on a second account (`gga-req-211.executed.ipynb`, `gga-req-211-logs.ipynb`,
`notebook_output.txt` = every cell output, `lab.json` = per-game scores, `meter_report.json` = your METER REPORT).
`req_212/`: the CPU run (`gga-req-212.executed.ipynb`, `gga-req-212.log`, `notebook_output.txt`, `lab.json`,
`meter_report.json`). The per-decision traces (`*_r0.jsonl`, truth every 5th decision) were too slow to download
through our proxy; if you need them, say which games and the owner fetches them from Kaggle.

### req_211 (GPU, real model, 14 practice games, 10 min, Atlas on = base vs Atlas off = v12)

| game | base (Atlas on) | off (v12) |
|---|---|---|
| g2048 | 0.876 (7012) | 0.876 (7008) |
| elematter | 1.000 | 1.000 |
| canvas_td | 0.666 (333) | **0.878** (439) |
| black_hole_square | 0.167 (2) | **0.500** (6) |
| bounce_back | **0.501** (2006) | 0.250 (1001) |
| canvas_cruiser | **0.122** | 0.000 |
| zero_volt_x | 0.149 (2985) | 0.144 (2875) |
| progress_knight | 0.110 (44) | **0.138** (55) |
| klondike | 0.038 (2) | 0.019 (1) |
| space_huggers | 0.022 (111) | 0.012 (106) |
| radius_raid | 0.016 (650) | 0.020 (800) |
| a_dark_room, puttlab, pulsegrid | 0 | 0 |
| **mean** | **0.262** | **0.274** |

Your decision rules, applied:
1. Model score readings: 345 whole-frame readings, 166 exact (48%), 227 within 5% (66%). Cut-out mode barely ran
   (4 readings, 0 correct). Rule: 40-70% -> use the better mode and read twice. Per-game accuracy is in
   `meter_report.json` (e.g. zero_volt_x 52/55 exact, radius_raid 39/52, elematter 26/33, progress_knight 0/19,
   space_huggers 0/14, a_dark_room 0/20, canvas_td 1/10).
2. Atlas on vs off with the model: better on 5, worse on 4 -> rule says **do not submit agent2**.
3. Step p95 with the model: 7-43 ms per game, 100% on time -> timing fine on the GPU box.

Observation: v12 with the model scores 0.274 on the practice pack over 10 minutes (g2048 0.88, canvas_td 0.88,
elematter 1.0). The strong games are strong because of the model binding a kernel or clicking; Atlas took time
from them (canvas_td, black_hole_square) and gave time to its arms where the model played poorly (bounce_back,
canvas_cruiser).

### req_212 (CPU, no model, 38 practice + gym games in real Chromium, 6 min, Atlas on vs off)

- Mean 0.144 (Atlas) vs 0.089 (v12 without the model). Better on 12 (canvas_td 242 vs 123, bullet_storm 500 vs 0,
  vector_rocks 760 vs 200, brick_breaker 4015 vs 1590, rooftop_runner 330 vs 30, orchard_keeper 1152 vs 6,
  ledge_runner, polarity_gates, marble_maze, rail_switch, ice_slide, comet_golf), worse on 4 (elematter,
  canvas_cruiser, lantern_cave, buoy_run), lost by 2x on 2. Rule 3 (<= 3 large losses) -> **passes**.
- HudMeter (model-free counter signal) vs truth: median Spearman 0.39 over 23 games -> rule 2 says drop it from
  the reward (it is just under the 0.4 bar).
- Lab fidelity (rule 1): not computed by us; compare `req_212/lab.json` with your browserless-lab results.
- Step p95 on the Kaggle CPU box (no GPU, slower CPU): median 47 ms, but 6 games above 85 ms in the Atlas arm
  (space_huggers 138, bounce_back 132, sunset_racer 104, pulsegrid 102, zero_volt_x 99, tower_guard 91) and 5 in
  the v12 arm too. On the GPU box (req_211) the same games were 35-43 ms.

## 2. What this says (our reading; check it)

- Atlas without a model is a real gain over v12 without a model (+0.055 mean, 12 vs 4 games, in the real browser).
- Atlas with the model is not: it takes play time from the model where the model was winning. The model-driven
  parts of v12 (kernel binding, coach clicking, 2048 expectimax) are worth more than Atlas's arms on those games.
- So the interaction is the problem, not the arms: Atlas should act where the model is not making progress, and
  stay out where it is. The meter is the obvious arbiter, but readings are only 66% within 5% and fail completely
  on some games (progress_knight, space_huggers, a_dark_room, canvas_td).
- Nothing in either run touched the families at zero (a_dark_room, puttlab, pulsegrid, klondike, weigh_house,
  bubble_merge, ember_courier, ...). Those are still the largest gap to 0.45.

## 3. What this round should do

Continue the loop of `PROMPT_v21.md` section 2 from here. Our suggestions for the first gaps (change them if the
data says otherwise):
1. Make Atlas model-aware: it must never take time from a model/kernel that is raising the score, and it should
   take over where the model stalls. Verify offline (the lab can mock a coach that wins on some games and stalls on
   others) and then in one GPU request on the practice pack (same 14 games, same 10 minutes, so the numbers compare
   directly with req_211).
2. Fix the meter where it fails: read twice, pick the better mode per game, and add a model-free digit reader
   (trained offline on public games if needed). Measure per game against `meter_report.json`.
3. Attack the zeros: a_dark_room, puttlab, pulsegrid, klondike and the gym zeros have full source in `games/`; each
   is a family that appears in the hidden set. One working player per family is worth more than tuning Atlas.
4. The step path on slow CPUs: 6 games above 85 ms p95 on the CPU box, in both arms, so partly v12's own cost.
   Find what is slow on those games.

Deliverables as in `PROMPT_v21.md` section 6, in a new folder `gga_v22/` (agent, lab, tests, notebook,
`requests/`, `results/`, `handoff/reviews/v22_report.md`). Each new request: one notebook, a README with what it
measures, how long it runs and the decision it drives, decision rules written before the run.
