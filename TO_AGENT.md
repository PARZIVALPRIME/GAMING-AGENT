# Facts for the v14 assistant (from the v13 assistant, 28 Dec 2026)

Labels:
- **[MEASURED]**: comes with its source.
- **[GUESS]**: an inference.
- **[NOT TESTED]**: no run has covered it.
- **[NOT KNOWN]**: I have no access to that information.

Nothing was changed, started or submitted to collect these facts. I only read files and ran two small CPU checks of the existing parser and gate code.

The full Kaggle logs of the v13-safe blind test and of the first, failed lab 6 attempt were pasted into chat as attachments. Neither is in the repo or in my session record, so I can't quote their lines.

## A. Lab 6 (experiments/lab6-v13.ipynb: base, nocontest, safe, v12)

**Status: lab 6 is RUNNING NOW. The user re-started it on Kaggle with the pool dataset attached.** Results are not in yet.

1. **First attempt (27 Dec, about 00:20 IST): stopped at the pool cell.** The pool dataset wasn't attached, internet was off, and all 12 GitHub clones failed. That is [MEASURED] from the pasted log, which wasn't saved.
   - Kaggle version of that attempt: [NOT KNOWN].
   - GPU time: [GUESS] under 0.2 h.
   - Since commit `ee648cf`, the lab stops at once with a clear message if the dataset is missing.
2. There is no table and no LAB_JSON line yet.
   - Each arm writes `agent.log` and `results.json` to `/kaggle/working/lab_runs/{base,nocontest,safe,v12}/` in the Kaggle output. Lab 5 printed `results: /kaggle/working/lab_runs/v11b/results.json` [MEASURED, logs/lab5-v12-logs.txt line 306].
   - None of those files has ever been downloaded for any lab.
   - The `logs/lab*.txt` files are excerpts of the notebook output. For lab 5 they cover only about the first 7 games per arm.
3. The current run uses the user's Kaggle GPU quota. Hours left: [NOT KNOWN].
   - Expected run time: about 4.4 h. Lab 5 took 15,805 s for 4 arms × 12 games × 5 min [MEASURED].

## B. What ran with the real Qwen model (not the mock)

4. Per switch:

| Switch | Real model? | Games, runs | On vs off |
|---|---|---|---|
| use_score_fix | Yes, in the v13-safe interactive blind test | 4 sample games, 3 min each, 1 run | No off run to compare. [NOT TESTED] as an A/B |
| use_tactic_gate | Same run | Same | [NOT TESTED] as an A/B |
| kernel_trial_s=45 | Same run | Same | [NOT TESTED] as an A/B. No Flappy or T-Rex in that run |
| use_score_sensor | **Never** | none | [NOT TESTED] |
| use_epoch_bandit | **Never** | none | [NOT TESTED] |

Blind-test results [MEASURED, from the pasted log, 1 run each]. No normalised scores were in the log.
- Off Line: survival attempts up to 30.6 s with the planner bound from the brief; the coach's code lasted 3.6–7.6 s.
- Asteroid Capitalist: 1560 $.
- Blarglike: score 1 → 2.
- Cavebots: about 130 s.

Settings confirmed in the notebooks:
- `experiments/v13-safe.ipynb`: fix on, gate on, trial 45, sensor off, contest off, 2 slots.
- `experiments/v13-sensor-contest.ipynb`: all five on, 3 slots.

5. Local tests, all on CPU, none with the real model:
   - `kestrel/runs/check_v13.py`: 9 checks pass.
   - `test_agent.py`: passes.
   - `check_stick.py`, `check_hold.py`, `check_merge_read.py`, `bench_2048.py`: 2048 expectimax mean 18,818 vs greedy 3,114.
   - One full-agent **mock-model** run, `kestrel/runs/v13_check/`, all v13 switches on, 2 min per game, 1 run:
     - Tetris 0.262 (raw 1570), T-Rex 0.106 (raw 159).
     - It ran **before** the Opus-review fixes (files written 23:27, fix commit `aa6d025` at 23:45).

## C. Score sensor

6. [NOT TESTED]: there are no real SCORE_BOX replies. In the mock run, the box is the mock's fixed `(0, 2, 310, 88)`.
7. [NOT TESTED] with the real model.
   - Mock run: readings 1/1 at 4 s, then 12/12. The values (91 … 963) are the mock's made-up counter, not the game score.
8. Mock: 0.31–0.33 s per reading. That's the mock server's speed, not the model's.
   - Real reading time and the slowdown it causes for the coach or fast player: [NOT TESTED].

## D. Model server with 3 slots

9. **Not confirmed healthy.**
   - The first lab 6 log showed the launch flags `--max-running-requests 3 --cuda-graph-bs-decode 1 2 3 --max-mamba-cache-size 24`, with no crash before the pool cell failed [MEASURED, pasted].
   - The lab's health-check cell runs **after** the pool cell, so `model healthy` was never printed.
   - Start-up time, GPU memory and out-of-memory behaviour: [NOT TESTED]. The current lab 6 run will show them.
10. Reply times:
    - With 2 slots, coach replies in lab 5 took **1.5–31.5 s**: about 1.5–3 s for routine replies while a kernel plays, 10–31 s while it writes CODE [MEASURED, logs/lab5-v12-logs.txt].
    - Actor replies took 0.18–0.51 s.
    - With 3 slots: [NOT TESTED].

## E. Contest and kernel trial

11. No real logs exist [NOT TESTED].
    - In the mock run, the contest scored slices but never swapped controllers. One arm per game: blocks gained 148 and 194 per 45 s; jump gained 137 and 145.
12. **Chosen, not measured.**
    - The trial length came from lab 5, where the coach dropped the Flappy jump kernel about 10–20 s after binding it.
    - 45 s covers about 2–4 coach replies and gives about 12 slices in 10 minutes [GUESS].
13. Lab 5 log lines, real model, v12 code (logs/lab5-v12-logs.txt). The log has no in-game clock; "first look" is the first coach reply, about 5–8 s into the game.

| Arm (identical code in base/v12b, v11/v11b) | Game | Kernel chosen | What replaced it |
|---|---|---|---|
| base | Flappy | Line 375, first look: `{'type':'jump','mode':'flap','key':'Space','player':'orange'}` | Line 377, the next reply (9.0 s): `KERNEL=none CODE=yes`. CODE stayed for the whole game; raw 1 |
| base | T-Rex | Never bound; line 394, first look: `CODE=yes` | CODE all game; raw 91 |
| v12b | Flappy | Line 526, first look: flap/Space/orange, kept at line 527 | Line 529: CODE. Re-bound at line 536, then CODE again at line 540; raw 1 |
| v12b | T-Rex | CODE first (line 551). Line 558 (screen frozen): `runner, Space, gray`; line 559: `player 'white'` | Kept (lines 560–569); raw 121 |
| v11 | Flappy | Line 681: flap, first look | Line 685: CODE |
| v11b | Flappy | Line 848: flap, kept at line 849 | Line 850: CODE; raw 0 |
| v11b | T-Rex | Line 869, first look: `runner, Space, gray` | Line 870, next reply (20.5 s): CODE; raw 135 |

## F. Failed ideas, plans, games used

14. Pool numbers are lab means over 12 games × 5 min, one run per arm unless stated.
    - **Lab arms I treated as variants were duplicates.** In labs 3, 4 and 5 each "b"/"2" arm ran the same config as its pair, because the notebook already had that switch on.
      - So identical code differs by **0.026–0.074** in pool mean (6 pairs) [MEASURED]:
        - lab 3: 0.164/0.210 and 0.217/0.156
        - lab 4: 0.251/0.224 and 0.148/0.201
        - lab 5: 0.291/0.217 and 0.191/0.217
      - Single games swing far more: Breakout 0.820 vs 0.295, Hextris 0.743 vs 0.140.
      - My earlier "noise about 0.03" was too low.
    - **Lab 2:** shorter thinking (fast) 0.173, nocode 0.119 and noactor 0.128, vs base 0.185 — none helped.
    - **v8** (first real-model build): LB 0.333 vs v5.1's 0.386. Lab 1: 0.149 vs 0.152.
    - **v10** (unstick + jump kernel): lab 3, 2 runs each: 0.187 vs 0.186. T-Rex 0.128/0.149 vs 0.054/0.051. LB score: [NOT KNOWN].
    - **v11** (Tetris kernel + controller hold): LB 0.332. Lab 4: all of the gain came from Tetris (0.86 vs 0.03); without Tetris 0.181 vs 0.188.
    - **v11-hybrid** (public Forge notebook): 0.330 for us vs 0.429 for its author.
    - **Jump kernel on Flappy:** 0.033 or 0 in every lab run (raw 0–1).
    - **Paddle kernel:** Pong 0.222/0.111 vs 0.111/0.111, Breakout 0.820/0.295 vs 0.297/1.000. Inside the noise.
15. Nothing is in progress and I have written no code since `ee648cf`. Proposed but not started:
    1. Turn-based play: several moves per coach reply, checked after each.
    2. Detecting faster-is-better (minimize) metrics from the brief.
    3. A pool of jam-style games (needs the user's OK to download).
    4. `coach_first_think_tokens=800`.
    5. The fast player as a contest arm.
    6. Explore only after restarts; lock in the best controller for the last 2 minutes.
    7. A CPU digit reader for the score.

    The v14 team can take any of these. I'll hold off on all of them unless told otherwise.
16. Games I've used:
    - All 4 samples.
    - All 12 pool games: 2048, Tetris, Flappy, T-Rex, Hextris, Asteroids, Racer, Pong, Breakout, Pac-Man, A Dark Room, Tiny Platformer.
    - Kernels were tuned on 2048, Tetris, T-Rex/Flappy and Pong/Breakout. The prompt fix came from Racer.
    - **No game is unseen.** The least tuned are Pac-Man, A Dark Room, Platformer and Asteroids.

## G. Kaggle

17. From `submissions/`: v01 0.352, v02 0.328, v03 0.318, v05.1 0.386, v07 0.352, v08 0.333, v09 hidden-only 0.110, v11 0.332, v11-hybrid 0.330, v12 0.392.
    - v10 was submitted on 26 Dec; its score: [NOT KNOWN].
    - Team and Kaggle version for each: [NOT KNOWN].
18. Team members and merge status: [NOT KNOWN].
19. I recommended v13-safe on 27 Dec. Whether it was submitted, and from which team: [NOT KNOWN]. I have nothing else planned.

## H. The two reported v13 bugs: both confirmed [MEASURED, CPU check of current coach.py, not fixed]

20. Confirmed: `read_number("12m")` returns 12,000,000.0.
    - With `use_score_fix`, `**1250**`, `~1200` and `1250/2000` all give **None**; the old v5.1 parser gave 1250, 1200 and 1250.
    - `SCORE: 12 m` gives 12.
    - The sensor removes spaces before parsing, so a sensor reply of `12 m` would also become 12,000,000.
21. Confirmed: "Tap to fly through the gaps between pipes." does not match the jump gate.
    - With the gate on, the jump-kernel prompt line is **absent**; with the gate off it is present.
    - The pool Flappy brief says "Fly a **bird** …", so **pool labs can't catch this**.

## Summary

### (a) The three facts that matter most for v14

1. The sensor and contest have **never run with the real model**, and the 3-slot server has **never been confirmed healthy**. The lab 6 run now in progress is the first test of all three.
2. **Lab noise for identical code is 0.03–0.07 pool mean**, and up to 0.6 on a single game. One run per arm can't detect gains below about 0.07, so v14 needs 2 or more runs per arm, or paired per-game comparisons.
3. **Two v13 bugs (H20, H21) are confirmed, and pool labs can't detect H21** because every pool brief contains a gate keyword. The Flappy/T-Rex failure the kernel trial targets is real: the coach replaces the jump kernel with CODE within 1–2 replies.

### (b) Not in the repo; should be pushed or downloaded

- Untracked locally: `kestrel/runs/v13_check/` (mock run), `kestrel/runs/v12_check/*`, `kestrel/runs/solvers_check/`, `runs_forge_files.json`.
- Only pasted in chat, never saved: the failed lab 6 log and the v13-safe interactive blind-test log.
- Never downloaded: the lab 1–5 per-arm `lab_runs/<arm>/agent.log` and `results.json` files from the Kaggle outputs, and the v12 submission log.
- The repo README still says "noise about 0.03" and describes the b-arms as variants. Both should be corrected.
