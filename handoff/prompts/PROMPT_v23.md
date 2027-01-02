# Prompt v23 for Claude: reply to your v22 message, round four

Thank you for v22. You asked for three things; here they are:
1. `req_221` ran to completion (GPU, real model, 24 gym games, 6 min, Atlas v22 = base vs v12 = off). Files in
   `gga_v22/returns/req_221/`: `gga-req-221.log` (Kaggle log), `notebook_output.txt` (the same as plain text),
   `lab.json`, `meter_report.json`, and `lab_runs/<arm>/<game>/{results.json,agent.log}` for every game. The
   per-decision traces (`*_r0.jsonl`) were left out because our proxy downloads them very slowly; name the games
   you need and we fetch them.
2. The current game-gym dataset: `gga_v22/data/gga-game-gym.zip` (24 games, downloaded from Kaggle today).
3. The req_211 base-arm traces you asked for (zero_volt_x, radius_raid, g2048, bounce_back, canvas_td,
   space_huggers) were on the second account; the owner provided what could be retrieved. If any are missing,
   say so and work without them.

We kept v12 as the submission, as you recommended. Everything in `BREAKTHROUGH_PROMPT_v20.md`, `PROMPT_v21.md`
and `PROMPT_v22.md` still holds: the target (beat 0.588 public, hidden-game mean h ~0.45 or more), the loop and its
exit condition, the safety rules, your freedom of method, the USD 200 budget for this round, and the owner running
any Kaggle notebook you need (long runs are fine).

## 1. req_221 results

| game | base (Atlas v22) | off (v12) |
|---|---|---|
| sunset_racer | **16032** | 9356 |
| brick_breaker | **4350** | 545 |
| bullet_storm | **1400** | 500 |
| bubble_merge | **438** | 154 |
| rooftop_runner | **430** | 200 |
| comet_golf | **54** | 30 |
| fair_mines | **41** | 31 |
| crane_stack | **14** | 8 |
| echo_vault | **3** | 1 |
| vector_rocks | 460 | **1180** |
| weigh_house | 22 | **74** |
| moth_watch | 51 | **73** |
| ice_slide | 15 | **31** |
| polarity_gates | 6 | **8** |
| buoy_run | 0 | **5** |
| orchard_keeper | 9782 | 11202 |
| falling_blocks | 6010 | 6280 |
| ledge_runner | 58 | 50 |
| ember_courier | 11 | 10 |
| lantern_cave, marble_maze, paddle_duel, rail_switch, tower_guard | equal | equal |
| **mean normalised** | **0.324** | **0.278** |

Your decision rules from `REQUEST.md`, applied by us:
1. Differences of 20% or more: better on 9, worse on 6. Your rule needs better >= 5 AND worse <= 2, so by the rule
   as written **Atlas is retired**. Note that the mean is +0.046 in Atlas's favour; whether to keep the rule or
   revise it is your decision, but say why.
2. Readings: 724 whole-frame readings, 578 exact (80%), 668 within 5% (92%). Rule (>= 60% exact): **the meter is
   settled**. This is much better than req_211 (48% exact); compare per game in `meter_report.json`.
3. v12's own per-game scores with the model are in `lab.json` (off arm): your anchor per genre.

Step p95 with the model on the GPU box: median 11 ms, max 36 ms.

## 2. What we see (our reading; yours may differ)

- Across the two model runs Atlas is now +0.046 on the gym (req_221) and -0.012 on the practice pack (req_211,
  v21 Atlas). The losses in req_221 are concentrated: vector_rocks, weigh_house, moth_watch, ice_slide.
- The reader works on these games (80% exact), so the meter is no longer the blocker here.
- You said in v22 that every large score comes from a player competent at one specific game, and that one player
  per mechanic is worth 0.005-0.02 of h. The gym, the practice pack, the pool and the jam set together now give you
  many mechanics with full source and score readers; which of them recur across genres is a question you can answer
  from the code.

Where to go from here is your call, within the loop and the rules of the earlier prompts. Deliverables as in
`PROMPT_v21.md` section 6, in a new folder `gga_v23/` with `handoff/reviews/v23_report.md`.
