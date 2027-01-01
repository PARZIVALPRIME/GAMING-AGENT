# v21 report: the gap is not closed, and this round shows where it is

Nothing here was run on Kaggle or with the model. "Measured" means measured in the browserless lab
(`lab/`, no model in any arm, 4-minute episodes, one run per game; the lab is repeatable).

## 0. Where this round ends

1. **The exit condition is not met.** My estimate of the hidden-game mean stays at about **0.20 (range 0.15 to
   0.24)**. I stopped at a clean state: 13 offline tests pass, the notebook builds and checks, two Kaggle
   requests are ready to run.
2. **Two ideas I expected to help did not, and the lab says why.**
   - Replay search ("Rewind", the determinism idea): the mechanism works on a toy game and replays were
     frame-identical on a real one (pool_pacman: 12 of 12 replays matched). But in 18 games it almost never
     saw a complete attempt, because nothing tells the agent reliably when an attempt starts and ends. It is in
     the code, unit-tested, and **off**.
   - The code arms do not carry over to other families. On games I had not looked at before (Pac-Man, Outrun
     racer, Tetris, Pong), Atlas with the true score as its meter scored the same as v12. Its gains are in
     shooters, dodgers and jumpers, as the v20 table assumed, and nowhere else.
3. **What did improve:** on the same 1600x1000 stream Atlas now adds about 4 ms to a step where v20 added about
   10 (whole agent: p50 14 → 8 ms, p95 23 → 15 ms in my sandbox), with a guard that makes it look less often on
   a slow CPU; every reply now
   carries the meter state in `Action.meta`, so a Kaggle lab can score the model's readings against the game's
   own reader with the tooling you already have; readings can be taken from a cut-out of the counter cells.
4. **The next number that matters is still the same one:** how often the model reads the score correctly.
   `requests/req_211` measures it and the Atlas on/off effect in one GPU run. Please run it before anything else.

## 1. Family table

Shares are my estimate for 28 hidden games. "Now" is calibrated to your measured hidden mean (0.147).
"Lab" is what the browserless lab shows for Atlas with a perfect meter against v12, both without a model, as
better / equal / worse counts over the games of that family that ran.

| Family | Share | Now | Target for 0.45 | With agent2 v21 | Lab, perfect meter vs v12 | Mechanism that would reach the target |
|---|---|---|---|---|---|---|
| Shooters, arena action | 20% | 0.10 | 0.45 | 0.22 | 4 / 0 / 2 (bullet_storm 0 → 550, vector_rocks 400 → 1300, radius_raid 350 → 760, pool_asteroids 200 → 1300; unicorns_trial 746 → 583, blast_13kb 5 → 2) | Aim with lead and dodge predicted motion, as the sample-game solver does for one game |
| Dodge, survive, runner, flappy | 15% | 0.20 | 0.55 | 0.28 | 3 / 1 / 0 (goblin_tower 30 → 1160, hyperspace 13 → 20, dive_and_pick 4 → 13) | Obstacle-aware timing; replay search once attempts can be delimited |
| Racing, driving | 8% | 0.15 | 0.50 | 0.20 | 1 / 2 / 0 (sunset_racer 761 → 863; pool_racer and roads equal) | Road-following from pixels |
| Platformers with levels | 12% | 0.05 | 0.35 | 0.07 | not measured (pool_platformer did not finish) | Navigation; replay search fits fixed levels best |
| Strategy, tower defence, clicker, idle | 15% | 0.30 | 0.60 | 0.33 | not measurable here (DOM games) | Systematic purchase order with the score as feedback |
| Turn-based puzzles, cards, board | 15% | 0.15 | 0.50 | 0.15 | 1 / 1 / 1, all within 10% (tetris 190 → 200, falling_blocks 180 → 160, pacman equal) | Read the state with the model, plan on the CPU |
| Roguelike, exploration | 10% | 0.03 | 0.30 | 0.03 | none in the lab | Grid reader plus explorer |
| Physics, sports, rhythm, paddle | 5% | 0.10 | 0.40 | 0.10 | 0 / 1 / 1 (brick_breaker 6825 → 2385, pong equal) | Paddle kernel bound by the model (as in v12) |
| **Weighted h** | | **0.14** | **0.47** | **0.19 to 0.20** | 9 / 5 / 4 over 18 games | |

The "with agent2" column is lower than v20's in racing, platformers and physics, because the held-out games
showed no gain there. It assumes the score reading works on about 60% of real-time games; without it use "now".

The gap to 0.45 by family, in points of h: shooters 0.05, dodge 0.04, platformers 0.03, strategy 0.04,
turn-based 0.05, roguelike 0.03, racing 0.02, physics 0.02. No single family closes it; five of them need a
real player each.

## 2. Lab results, 18 games (raw best score, 4 minutes, no model)

| Game | Set | v12 | Atlas, true score as meter | Atlas, model-free |
|---|---|---|---|---|
| bullet_storm | tuned | 0 | 550 | 150 (v20) |
| vector_rocks | tuned | 400 | 1300 | 1100 (v20) |
| radius_raid | tuned | 350 | 760 | 385 (v20) |
| unicorns_trial | tuned | 746 | 583 | 994 (v20) |
| blast_13kb | tuned | 5 | 2 | 5 (v20) |
| goblin_tower | tuned | 30 | 1160 | 60 (v20) |
| hyperspace | tuned | 13 | 20 | 6 (v20) |
| dive_and_pick | tuned | 4 | 13 | 5 (v20) |
| dodge_that_shit | tuned | 2.5 | 2.5 | 2.5 (v20) |
| sunset_racer | tuned | 761 | 863 | 774 (v20) |
| roads | tuned | 0 | 0 | 0 (v20) |
| brick_breaker | tuned | 6825 | 2385 | 2320 (v20) |
| pool_asteroids | held out, but the same game as vector_rocks | 200 | 1300 | |
| pool_pacman | held out | 100 | 100 | 200 |
| pool_racer | held out | 2265 | 2265 | |
| pool_tetris | held out | 190 | 200 | 190 |
| falling_blocks | held out (same game as pool_tetris) | 180 | 160 | |
| pool_pong | held out | 1 | 1 | 1 |

- Perfect meter against v12: better on 9, equal on 5, worse on 4. Share of the better raw score, mean over the
  17 games where anyone scored: v12 0.69, Atlas 0.91. On the held-out games that are not copies of a tuned game
  (Pac-Man, racer, Tetris in two builds, Pong) every result is equal or within about 10%: no gain.
- 0 agent exceptions in these runs; at least 99.7% of replies within 150 ms with four games on four cores.
- "tuned" = the 12 games I looked at while designing arms and the bandit. "(v20)" = the model-free column is
  the v20 run; I did not rerun it on the tuned set after the v21 changes.
- v21 true-score values are from the final code except that nine tuned games were run just before the last
  change (the grey-difference threshold 20 → 12); bullet_storm, radius_raid and unicorns_trial were rerun after it.
- Not finished inside the session's time limits and therefore not in the table: pool_platformer, tower_guard,
  canvas_td, nine_lives. Excluded as lab artefacts: pool_trex (no collisions in the lab: 3749 for any agent),
  pool_breakout (its sound library is missing, the score never moves). The prompt asked for 30+ games; I have
  18 with both arms. The lab now also hosts the pool classics (`GGA_POOL_PY`, `games/gga_pool_src.zip`).
- One run per game. Differences between runs of different code versions on the same game are large
  (bullet_storm 1250 in v20, 550 in v21, for changes that should not matter), so a single game is weak
  evidence either way; the counts over games are what I would rely on.

Files: `results/*.jsonl`. Commands: `lab/run_many.py --agent agent2/agent.py --games <ids> --minutes 4`, with
`KESTREL_SET=use_llm=false` and `ATLAS_SET=enabled=false` (v12), `ATLAS_SET=oracle=true,slot_s=8,exploit_s=30`
(true score), `ATLAS_SET=slot_s=8,exploit_s=30` (model-free).

## 3. Meter accuracy

- **Model score readings: not measured.** This needs the GPU. `req_211` measures it per game, for whole-frame
  and cut-out readings, with decision rules written in advance.
- **Model-free counter signal (HudMeter)**, from v20: Spearman 0.29 to 0.64 with the true gain per slot on 8 of
  10 games, it named the truly best arm on 3 of 12. Enough for a fallback, not for a meter. `req_212` measures
  it on real Chromium renderings of 25 games.
- I did not build a digit reader. A reader trained on public games is the obvious next instrument if `req_211`
  shows the model reads badly; the cut-out that `HudMeter.box()` produces is its input.

## 4. Replay search (Rewind): what was built and why it is off

Built (`atlas/rewind.py`): record the base arm's inputs per attempt; after a death replay the best attempt up
to 0.8 to 8 s before the death, play another arm's pattern for a short window, let the base arm continue; keep
the attempt if it lived longer; compare screens during the replay and switch off after two replays that do not
match. It keeps its slot across game overs.

Measured with Rewind on (true-score meter, 18 games):

| Outcome | Games |
|---|---|
| No complete attempt inside Rewind's slots | 16 of 18 |
| Attempts seen, replays matched, no longer attempt found | pool_pacman: 15 attempts, 12 of 12 replays frame-identical, best stayed at 6 s |
| Attempts seen, too few to tell | brick_breaker: 2 attempts, 1 replay matched |

So determinism inside a page holds at least for Pac-Man here, which is encouraging, but the arm starves: it
depends on Kestrel's start step to see a game over, and that only fires on a still screen or a remembered one.
Many of these games restart by themselves, keep animating, or simply do not end within a slot. With Rewind on,
the tuned set got worse on balance (it spent 30 s slots doing what its base arm does), so the default is off.

What it needs before it is worth another try: an attempt signal. Two candidates, both measurable in `req_211`'s
logs without new runs: the score reading dropping back to its starting value, and the coach's STATE line,
each compared with the reader's `terminal` state that the harness logs next to every fifth decision.

## 5. Step time

Your machine: p50 46 ms, p95 83 ms for v20. Same synthetic 1600x1000 stream, same session, in my sandbox
(two runs each, `v12 alone` is the same agent with Atlas disabled):

| Build | v12 alone, p50 / p95 | With Atlas, p50 / p95 | Atlas adds (p50) |
|---|---|---|---|
| v20 | 4.3 / 11.0 and 3.8 / 8.4 ms | 13.4 / 23.6 and 15.2 / 23.3 ms | 9 to 11 ms |
| v21 | 3.6 / 8.9 and 3.8 / 9.1 ms | 7.7 / 14.4 and 7.9 / 15.2 ms | about 4 ms |

If your machine scales the same way (it was about 3.4 times slower on v20), v21 should come out near p50 27 ms
and p95 50 ms there. That is an extrapolation; please rerun the test. Kestrel's own part is the exact v12 code
and I did not touch it; your logs show v12 alone at p50 28 ms on Kaggle in real games.

- One grey JPEG decode at reduced size per step feeds everything Atlas looks at.
- Guard: when the running mean of a step exceeds `budget_ms` (60), Atlas looks every second step, above 75 ms
  every third. Tested with 70 ms of artificial delay per step: it drops to every third step, replies stay
  valid, no errors.
- The test now prints the split ("Kestrel x ms + Atlas y ms"). Please send that line from your machine.

## 6. What is verified, and what is not

Verified here: 13 offline tests (`tests/run_tests.py`; new: Rewind on a toy deterministic game and on a
non-repeatable one, slow-CPU guard with meta and settings through `KESTREL_SET`); the notebook check
(`kestrel/` and `solvers/` byte-identical to the scored v12 notebook, v12 config and server cells unchanged,
serve cell last); both request notebooks were built with your own `make_request.py` and `make_lab.py`, every
code cell parses, and I checked that they contain the Atlas files, the two arms, truth logging every fifth
decision, and no serve or pre-flight cell.

Not verified: anything on Kaggle (the notebook, the two requests, start-up time); the model's readings; the
cut-out reading mode (built, never run against a model); Atlas with the coach and actor active; lab fidelity
against Chromium; the restart probe in isolation; 10-minute episodes (all lab runs are 4 minutes).

## 7. Risks for a first real submission of agent2

1. Readings wrong or missing: Atlas runs model-free, about level with v12 on average in the lab, with one
   large loss (brick_breaker). Bounded: screening at most 35% of a game, Kestrel keeps 75% afterwards.
2. Atlas takes play time from a model that was doing well: the same bound applies; the level term in the
   reward reduces it. `req_211` arm "off" against "base" is the direct test.
3. One extra 12-token request every 10 to 15 s on a two-slot server: effect on coach and actor latency unknown.
4. A slow CPU: the guard is tested only with artificial delay.
My recommendation is unchanged from v20: do not submit agent2 before `req_211` is back. `ATLAS_CONFIG["enabled"]
= False` in the notebook gives plain v12.

## 8. Requests (in `requests/`)

| Request | Kind | Length | Measures | Decision it drives |
|---|---|---|---|---|
| `req_211` | GPU, practice pack, 14 games × 2 arms × 10 min | about 5.5 h | Reading accuracy (whole frame and cut-out) against the readers; Atlas on vs off with the model; step p95 on Kaggle | Submit agent2 with readings, without, or not at all |
| `req_212` | CPU, practice + gym, 25 games × 2 arms × 6 min | about 6 h | Lab fidelity against Chromium; the counter signal on real renderings; Atlas without readings vs v12 on DOM and turn-based games too | Whether lab numbers can be trusted per game; whether the fallback meter stays |

Each folder has the notebook, `kernel-metadata.json`, `REQUEST.md` with the decision rules written before the
run, and a README. The last cell of each prints a METER REPORT table and the Atlas log lines, so the notebook
log alone is enough to answer the questions.

## 9. The next three steps

1. Run `req_211` (and `req_212` if a CPU session is free). With the logs I can compute reading accuracy, the
   on/off effect, and how well a score reset or the coach's STATE marks a game over.
2. If a game over can be marked within about a second: turn Rewind on with that signal and assign arms per
   attempt instead of per time slot (this is also the fix for the brick_breaker loss). Both are already
   structured for it.
3. Start on the flat 40%: one CPU planner on a state the model reads (the smallest useful case is a grid
   game), measured on the practice pack's turn-based games through a request, since the browserless lab
   cannot host them. I would ask for a frame-and-truth collection run for those games first.

## 10. Files

```
gga_v21/
  agent2/                 agent.py, kestrel/ (exact v12), atlas/ (arms, core, llm, rewind), solvers/
  agent2_submission.ipynb built notebook (not run on Kaggle); Rewind off, readings on, whole-frame
  build_notebook.py       --base <v12 notebook> --out ... --check [--set key=value]
  lab/                    as v20, plus the pool classics and the agent's end-of-game summary in each result row
  tests/run_tests.py      13 offline tests
  requests/               req_211 (GPU), req_212 (CPU), meter_report_cell.py
  results/                every lab run quoted here (v20's and v21's)
```
