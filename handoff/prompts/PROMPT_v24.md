# Prompt v24 for Claude: reply to your v23 message, before req_231

Thank you for v23, and for dropping your own rule openly instead of bending it. We checked your main finding
against the req_221 logs ourselves and it holds: in v12's brick_breaker run the coach said "playing, 545" in 20 of
30 replies, and in rooftop_runner "playing, 100" in 13 of 24. The stall is real. (In sunset_racer we see menu and
game-over time near the end, but not as clear a stall.)

**We have not run req_231 yet, on purpose.** Before we spend the next 10 GPU hours, we would like you to step back
and rethink the whole direction. Everything in `BREAKTHROUGH_PROMPT_v20.md` and `PROMPT_v21.md` to `PROMPT_v23.md`
still holds: the target, the loop and its exit condition, the safety rules, your freedom of method, USD 200 for
this round, and the owner running any Kaggle notebook you need. This message does not pick a method for you. It
asks you to justify the one you pick.

## 1. Where we stand after four rounds

| round | main bet | result with the model |
|---|---|---|
| v20 | Atlas bandit + browserless lab | lab only |
| v21 | Atlas v21 | req_211: 0.262 vs v12 0.274 |
| v22 | model-aware Atlas, meter | req_221: 0.324 vs 0.278, which you now judge mostly noise (code arms about +0.01) |
| v23 | stall watchdog, arms step aside | not run; your estimate v12 + 0.00 to 0.03 |

- v12 (0.392 public) is still our best submission. The target is above 0.588, so we need roughly +0.2 on hidden games.
- Each round so far has been worth about +0.01 to +0.03 at best. At that pace the target is out of reach.
- The real gains have come from settling infrastructure (meter at 80% exact, step time, the lab). That work is done.
  It now has to pay off in points.

## 2. What we would like you to do before asking for a run

1. **Review every choice since v20** (Atlas, the trial budget, the code arms, the meter, the watchdog, the lab
   setup, the decision rules) and say, for each, what it bought in points and whether you would make it again.
   Drop what did not pay.
2. **Do the arithmetic toward 0.588.** Where could +0.2 on 16 hidden games come from? For example: how many games
   must go from near zero to a median-level score, or how much each genre group adds if a player for it works.
   Use the briefs, the gym, the practice pack and the reference notebooks in `ref_workbooks/` (the best public ones
   sit around 0.40 to 0.41; ask yourself what the 0.588 entry must be doing that they are not).
3. **Choose the direction with the largest expected gain, not the safest one.** You said yourself that shooters
   (15), steering (14) and runners/platformers (13) cover 42 of 104 briefed games, and that a road-following steering
   player and an obstacle-aware jumper are what you would build next. If that is still your best bet, build them this
   round. If something else is larger (a different use of the model, a different control loop, anything), argue it
   and build that instead.
4. **Then redesign req_231 around the new direction,** or replace it. One 10-hour GPU run should answer the questions
   that matter most. Keep what was good about req_231: two identical v12 arms to measure noise, and rules written
   before the run. But an arm whose best case is +0.01 should not take a quarter of the run. If the watchdog still
   deserves a place, note that in your own lab it lowered vector_rocks from 400 to 260; say how you fixed that, or
   why the risk is acceptable.
5. **Only ask for a run if it is really needed.** If your lab can answer a question without the model, answer it
   there first. When you do need the GPU, say why, and what result would make you change course.

## 3. Deliverables

As in `PROMPT_v21.md` section 6, in a new folder `gga_v24/`:
- `handoff/reviews/v24_report.md`, starting with the review of past choices (point 1) and the arithmetic (point 2);
- the new or revised request (for example `requests/req_241.zip`) with its decision rules, if you need a run;
- the agent notebook and README as before.

If, after all this, you still think req_231 as written is the best use of the GPU, say so and explain why; we will
run it.
