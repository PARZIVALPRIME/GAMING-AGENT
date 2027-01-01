# v20: what I found, what I built, what it is worth

Scope of this work: one session in a sandbox with **no network, no browser and no GPU**. Nothing here was run
on Kaggle or with the model. Everything marked "measured" was measured in the browserless lab described in
section 3; everything else is labelled as an estimate or as unverified.

## 0. The answer in short

1. **0.588 is not supported by anything I could verify, and this delivery does not reach it.** My honest
   prediction for agent2 is a hidden-game mean h of about **0.20 (range 0.16 to 0.25)** against about 0.15 to
   0.19 today. On today's public board that is around the bronze-to-silver line (0.37 to 0.40 at h = 0.20),
   and just under gold only at the top of the range. It is not first place.
2. **The missing piece in every earlier version is a meter, not a player.** With the true score as the meter,
   a simple bandit over cheap code players beat Kestrel v12 (no model) on 7 of 12 real games, by large
   factors on four of them (bullet_storm 0 → 1250, goblin_tower 30 → 1160, vector_rocks 400 → 1300,
   radius_raid 350 → 780). With only a model-free meter the same agent is about level with v12 on average
   (7 small wins, 2 large losses). So the score-deciding question for the next GPU run is one number: **how
   often does the model read the score correctly from a screenshot.** Measure that first.
3. **You now have an offline lab that runs real games without Chromium or a GPU**, deterministically, at 2 to
   10 times real time per core. Runs are repeatable (two builds that should behave the same gave identical raw
   scores on 11 of 12 games), so a comparison is decided by the games, not by run-to-run noise. This is what
   was missing when decisions were made on labs with 0.03 to 0.07 noise.
4. agent2 is built so that it cannot do worse than v12 by crashing: it is the exact v12 source (byte-identical
   to the scored 0.392 notebook, checked by the builder) plus a layer that only acts during live play and
   hands back to v12 on any error. It can still do worse than v12 by spending play time on arms that do not
   pay; the lab shows where (brick_breaker), and section 6 says how that is bounded.

## 1. Diagnosis: where the points are lost

From `logs/` (70 scored lab episodes, 3 to 5 minutes each, digested from every `results.json` and `agent.log`):

| Loss class | Games (raw best, normalised) | What the log shows |
|---|---|---|
| No strategy: the model or its controller plays, the score does not move | space_huggers (100 = floor, 0.00, 5 runs), bounce_back (0, 3 runs), zero_volt_x (600, 0.03), radius_raid (275 to 605, 0.01), bullet_storm (0), a_dark_room (0), pulsegrid (0) | STATE=playing in 11 to 30 coach looks per run, a controller installed ("controller: code" 7 to 29 times), same advice repeated (on space_huggers 9 of the first 10 coach replies say "hold ArrowRight+Z", with or without ArrowUp) and no score change. Nothing in the loop notices that the plan does not pay. |
| Precision: the model knows what to do and cannot click or drag it | klondike (0 to 3 cards of 52), blarglike without its solver (1 to 4 of 902), puttlab (0 holes), black_hole_square (1 of 12) | klondike: 20 to 44 coach looks per run, all "playing", no controller, 0 to 3 cards. |
| Rate: points accrue linearly and the run ends | g2048 (536 → 4624 over 5 min, about 1000 per minute), canvas_td (212 of 500 at 5 min), progress_knight (24 to 31 of 400) | Not a failure. 3 to 5 minute labs understate these by a factor of 2 to 3; at 10 minutes 2048 is near its cap. |
| Solved by code | elematter 1.00, fair_mines 0.48 to 0.55, g2048 0.58 to 0.65 (5 min) | A code player is in charge. |
| Menu / restart | bounce_back (7 of 10 coach looks say "menu" in one run), vector_rocks in my lab (game over screen keeps moving, so "frozen screen" never fires and nobody presses Space again) | The start step is good at leaving still screens. It is blind to game-over screens that animate. |

Process observations: the runs were 99 to 100% on time (think p50 about 28 ms), so reply latency of the
step path is not where points go. Your own table in 4b says the same thing from the other side: where
code plays the score is 0.35 to 1.0, where the model plays it is 0 to 0.1.

What a different architecture can recover: the first class (no strategy) is the largest and is exactly where
measuring helps, because an arm that does not pay is dropped within 10 seconds instead of being repeated for
10 minutes. The second class (precision) needs real solvers with model perception; this delivery does not
address it. The menu class is partly addressed (restart probe when the score stands still, section 4).

## 2. The score function, and what it implies

- Score is the best value of the run, deaths cost only time, and (lab observation) in most of these games the
  score restarts with each attempt. So the objective is the best single attempt, not the sum. A policy that
  gains fast and dies ranks below one that gains slowly and lives. I got this wrong in the first version of
  the bandit (reward = gain per second) and the lab showed it: brick_breaker 315. Adding the level reached
  to the reward gave 2385 there and raised four other games (bullet_storm 550 → 1250, goblin_tower 880 → 1160,
  hyperspace 8 → 20, vector_rocks 1140 → 1300).
- The harness runs every game on a virtual clock at 20 animation frames per second. A game written for 60 fps
  with per-frame physics runs at one third speed in game time, so 200 ms of reply delay is only about 4 of its
  frames. Fixed input patterns sent as `sequence` programs are immune to reply latency altogether.
- The jam pack's own calibration is a hint about the hidden set: on 33 of 54 js13k games random play or a
  fixed pattern ("hold Space", "alternate left/right", "fire at centre") scores above idle, and on 8 of them a
  fixed pattern beats random. Small jam games often pay for a simple, correct input pattern. Nobody can know which pattern in advance; a meter
  can find it in the first minutes.

I could not determine how 0.588 was reached. The candidates I considered: a large library of per-game solvers
for games recognised at run time; a much stronger perception-plus-solver stack for turn-based games; or
information about the hidden games obtained through repeated submissions. The last one would conflict with
rule C.4.b as I read it (no information from hand labelling or human prediction of test data), so I did not
design for it. I am not a lawyer; check with the host before relying on anything in that direction.

## 3. The lab (new): real games, no browser, no GPU

`lab/` runs an HTML5 game inside Node (a `vm` context, a small DOM, a software Canvas 2D, the harness's virtual
clock and seeded `Math.random`) and drives it from Python with the harness's own code for tool expansion and
validation (`gga.inputs.Inputs.steps`, `schedule`, `gga.protocol.validate`). Readers are the packs' own
(`readers.json`, `extra_games.py`), injected the same way the harness does.

Verified: about 25 of the 79 pack games load, render and report a reader state (list in `lab/run_many.py`,
set `core`); the 12 used in section 5 are those where at least one agent scored. Runs are repeatable: v12
and v12plus-with-switches-off gave identical raw scores on 11 of 12 games. Speed after optimisation: 3 to
33 ms per game frame.

Limits, so nobody over-reads the numbers:
- It is not Chromium. No anti-aliasing, one font (DejaVu), HTML elements drawn as a plain list of text and
  buttons. WebGL games and DOM-heavy games (2048, A Dark Room, Klondike, Progress Knight, Space Huggers,
  Zero Volt X, Canvas Cruiser) do not run faithfully and are not in the set.
- The evaluation runs below used a 960x600 viewport for 1600x1000 games and pictured only the grid frame
  (`obs.frames` has one entry). Agent timing was tested separately at 1600x1000.
- The jam references are the best of random and fixed agents, so jam-normalised scores saturate at 1.0 and mean
  nothing. I report raw scores and each agent's share of the best raw score per game.
- No model in any arm. "K" below is Kestrel v12 without its coach and actor (explorer, brief-bound kernel,
  start step). On Kaggle K is stronger.

## 4. The architecture: arms + meter + bandit (agent2, "Atlas")

```
step(obs):  Kestrel v12 decides an action as always (start step, restarts, coach, actor, kernels, solvers)
            Atlas: if live play and nothing specialised is running
                       the current slot's arm decides instead (or K keeps its action)
                   meter: score readings + counter-like cells + novelty + deaths  ->  reward of the slot
                   bandit: next slot goes to the arm with the best measured reward
```

- **Arms** (`atlas/arms.py`): K, plus up to 6 code players built from the brief's controls and ranked by family
  words. Motifs (fire while zigzagging / orbiting / spinning, run and jump at two periods, accelerate and
  wiggle, drag waves, click patterns) run as `sequence` programs; reactive arms (aim at what moves and hold
  fire, click what moves, sweep clicks) look at frame-difference blobs once per grid point. Pause keys are
  never sent (tested).
- **Meter** (`atlas/core.py`, `atlas/llm.py`): (a) score readings: the coach's own SCORE lines plus one extra
  12-token, no-thinking request at each slot boundary, off the step path, with a guard against a single wild
  misread; (b) `HudMeter`, model-free: cells that sit still, change, and sit still again with new content,
  repeatedly, which is what a score display does and a passing sprite or a scrolling background does not;
  (c) screen novelty and deaths. Reward with readings: 0.55 gain rate + 0.30 level reached + 0.15 model-free.
- **Bandit**: K gets the first two slots, then each arm one 10 s slot with K again after every third;
  screening ends at 35% of the episode at the latest; then UCB with 40 s slots. Without a single measured
  score gain, K keeps 75% of the time in unbroken blocks. In the last fifth the best measured arm plays, and
  a code arm must beat K by 15% to take it.
- **Restart probe**: if the score stands still under every arm for 25 s of play, Kestrel's start step is run
  again with the brief's restart inputs (at most 8 times, 40 s apart). This is for game-over screens that
  keep moving.
- **Stand-down rules**: menus and start screens, turn-based briefs and turn mode, sample games (solvers;
  these two are covered by a test), and while Kestrel runs its Tetris, 2048 or paddle kernel. Any exception in Atlas returns
  Kestrel's action; after 25 errors Atlas stays out for good.

Why this is not another layer on the old recipe: earlier layers changed what the model is told. This one
changes who decides what continues to play, from the model's opinion to a measurement, and it gives code
players a way into every game without anyone having to classify the game correctly.

## 5. What I measured

12 real games, 4 minutes each, same seeds, no model in any arm, lab settings `slot_s=8, exploit_s=30`.
Raw best score per game (files in `results/`):

| Game | v12, no model | Atlas, model-free meter | Atlas, true score as meter | Readings once per ~8 s |
|---|---|---|---|---|
| bullet_storm (gym; scripted bot: 1200 in 10 min) | 0 | 150 | **1250** | 500 |
| goblin_tower | 30 | 60 | **1160** | 60 |
| vector_rocks (scripted bot: 4940 in 10 min) | 400 | 1100 | **1300** | 1820 |
| radius_raid | 350 | 385 | **780** | |
| hyperspace | 13 | 6 | **20** | |
| dive_and_pick | 4 | 5 | **13** | |
| sunset_racer | 761 | 774 | **863** | |
| unicorns_trial | 746 | **994** | 700 | |
| blast_13kb | **5** | **5** | 2 | |
| brick_breaker | **6825** | 2320 | 2385 | 2235 |
| dodge_that_shit | 2.5 | 2.5 | 2.5 | |
| roads | 0 | 0 | 0 | |
| Share of the best raw score, mean over the 11 games where anyone scored | 0.58 | 0.585 | **0.86** | |
| Better / equal / worse than v12 | | 7 / 3 / 2 | 7 / 2 / 3 | |

Reading it:
- The true-score column is what the bandit can do with a perfect meter. It is not reachable on Kaggle as is;
  it shows that the mechanism works when the instrument does.
- The model-free column is what agent2 does if the model server never answers. On average level with v12,
  with one large loss (brick_breaker, where v12's explorer happens to keep one long attempt alive and Atlas
  cuts it up) and one small one.
- The last column drops 97.5% of the true readings at random, which is sparser and worse aligned than the
  planned one reading per slot boundary, but perfectly accurate. Two games kept most of the gain, goblin_tower
  lost all of it. Reading density and alignment matter; this is a second thing to measure on the GPU.
- `HudMeter` against the truth, per slot (Spearman, `results/slots_hud_vs_truth.jsonl`): positive on 8 of the 10
  games where it can be computed, 0.29 to 0.64, median about 0.5; it picked the truly best arm on 3 of 12
  games. Useful as a fallback and as 15% of the reward, not as the meter.
- Robustness in the 40 episodes of the table: 0 agent exceptions, 0 refused actions, at least 97.6% of
  replies within 150 ms with four games (each a Node and a Python process) sharing four cores. Single-process timing at 1600x1000: p50 13 ms, p95 19 ms per step for the whole
  agent (`tests/run_tests.py`, `test_full_loop_and_timing`).

What these numbers do not show: anything about the model, about Chromium rendering, about the hidden games,
or about 10-minute episodes (exploitation gets 6.5 minutes there instead of about 2.5 here, which should help).
Twelve games, one run each; the lab is deterministic, so there is no run-to-run noise in the table, but there
is game-selection noise: a different dozen would give different counts.

## 6. Prediction, family by family

Shares are my estimate for 28 hidden games over 10 genres, from the four sample genres and the three practice
packs. "Now" is calibrated so that the weighted sum matches your measured hidden mean (0.147). "With agent2"
assumes the score reading works on roughly 60% of real-time games; if it does not, use the "now" column.

| Family | Share | Now | With agent2 | Why |
|---|---|---|---|---|
| Shooters, arena action | 20% | 0.10 | 0.22 | Largest lab gains are here (fire + movement motifs, aim at movers). Human references for shooters are high, so 0.2 to 0.3 is the realistic ceiling for pattern play. |
| Dodge, survive, runner, flappy, lane | 15% | 0.20 | 0.28 | Score grows with time alive; period and pattern search pays (goblin_tower). No obstacle-aware play yet. |
| Racing, driving | 8% | 0.15 | 0.22 | Accelerate-and-steer motifs give small, reliable gains (sunset_racer +13%). |
| Platformers with levels | 12% | 0.05 | 0.08 | Run-and-jump patterns get early points only. Levels need real navigation. |
| Strategy, tower defence, clicker, idle | 15% | 0.30 | 0.34 | Already the best family by fast clicking; click arms add a little. Not measurable in my lab (DOM games). |
| Turn-based puzzles, cards, board | 15% | 0.15 | 0.15 | Atlas stands down. Unchanged. |
| Roguelike, exploration | 10% | 0.03 | 0.03 | Unchanged. |
| Physics, sports, rhythm | 5% | 0.10 | 0.12 | Drag and timing motifs only. |
| **Weighted h** | | **0.14** | **0.20** | range 0.16 (meter fails) to 0.25 (meter works, exploitation helps at 10 min) |

Public board equivalent with the four samples at 3.5 to 4.0 in total: 0.37 to 0.40 at h = 0.20, 0.41 to 0.44
at h = 0.25. The board moves by about 0.02 per submission of the same code, so one submission cannot confirm
or refute this.

What would be needed for h = 0.45, in my judgement: the three families that stay flat in this table (40% of
the games) must move, which means solvers that plan on a state read by the model (cards, grids, sliding and
logic puzzles, grid roguelikes), and obstacle-aware real-time players (runner, platformer, racer) instead of
patterns. Each of those is a measured project of its own; the lab and the bandit are the frame they fit into,
since a new player is just another arm and is kept only where it pays.

## 7. Pre-mortem: if agent2 scores 0.36, the three likely reasons

1. **The score readings are wrong or missing** (most likely). Then Atlas is in its model-free mode: about v12,
   minus the screening time. Bounded by design: screening is at most 35% of a game, K keeps 75% afterwards.
2. **Arms cut up attempts that the model was building** (brick_breaker pattern). Bounded by the same shares and
   by the level term in the reward, but real. Fix if seen: assign arms per attempt instead of per time slot.
3. **The extra score request competes for the two server slots.** One 12-token request per 10 s; if both slots
   are busy it waits up to 6 s and is dropped. I could not measure the effect on coach and actor latency.

## 8. What was verified, how, and what was not

Verified here:
- Tool expansion, program replacement, watchdog and validation in the lab use the harness's own functions.
- 11 offline tests pass (`tests/run_tests.py`): control parsing, every arm of 8 briefs sends only valid actions
  and no pause key, mover detection, HudMeter (counter yes, sprite and scrolling background no), number
  parsing, score reader against a local mock server (background, outlier guard, dead server), bandit
  simulation (finds the paying arm with 60% of readings dropped, does not starve K, K-biased when blind), the
  full agent on a 1600x1000 stream across two games with a refused reply and a reload, Atlas failure falling
  back to Kestrel, turn-based and sample games untouched, notebook build.
- The notebook builder's check: `kestrel/` and `solvers/` cells are byte-identical to the scored v12
  notebook; config and model-server cells are the v12 cells unchanged; the serve cell is last and unchanged.
- The lab results of section 5.

Not verified (nobody could run it here):
- The notebook on Kaggle: start-up time, the pre-flight cells, the scored rerun. The server cells are v12's
  and start-up work is unchanged, so I expect the same timing, but it has not been run.
- Score-reading accuracy and latency with the real model. This decides most of the gain.
- Any interaction between Atlas overriding inputs and the coach's view of the game (the coach still sees the
  screen and may describe what an arm did as its own plan's effect).
- Behaviour on WebGL, DOM and large-viewport games, and on all four sample games (the solvers are untouched,
  and a test confirms Atlas stays out when `game_id` is present).
- `tools/mock_llm.py` (Kestrel's mock server plus the score prompt) was extended but the full agent was not
  run against it in the lab; the score reader itself was tested against an in-process mock.
- The restart probe is implemented and ran inside the lab episodes, but I did not isolate its effect.
- Reply lag: the lab can delay every reply by whole grid points (`--lag`), but I did not run that comparison.

## 9. Recommended order of work (each step has a number that decides the next)

1. **Commit run of `agent2_submission.ipynb`** (no submission): both pre-flight cells must pass.
2. **Meter lab on GPU, before any leaderboard submission**: 8 to 10 practice games, log every score reading
   next to the reader's value. Decision: if fewer than about 70% of readings are within 5% of the truth,
   improve the read (crop to the HUD region, two reads and agree) before anything else.
3. **A/B on the practice pack with the model**: `ATLAS_CONFIG["enabled"]` True vs False, 10 minutes, same
   games, two runs each. The lab says the effect is large where it exists, so it should be visible per game.
4. Then the board, and only then new arms. New arms and the per-attempt bandit can be developed and measured in
   the offline lab in minutes.

## 10. Kill list

| Drop | Why |
|---|---|
| The v14 to v19 line: card, judge, ledger, looks, marks, simple, turnq, xgraph, wm, basics, move queue, patient lane, the ten v14 behaviour switches | Each measured neutral or negative (your section 4); the three scored builds of that line are the three lowest. agent2 uses the exact v12 source. |
| `metric.py` score sensor and the 45 s controller contest (v13) | Same idea as the meter, but tied to a box the coach had to mark; shipped off. Replaced by whole-frame reads at slot boundaries plus the model-free fallback. |
| The five v12+ switches (contract, reflect, memory, objects, endgame) | Unscored, lab difference within noise. Not in agent2. |
| A third server slot | Only the worst submission used it. |
| Thinking-budget and prompt tuning as a way to score | Flat in your labs and in 78 public submissions. |
| Binding the paddle kernel from the brief without the model | Tried here: 240 to 1055 on brick_breaker against 6825 for v12's explorer. Left in the code, off by default. |
| Deciding anything from one 12-game GPU lab or one submission | Use the offline lab for code changes, the GPU for the meter and the model. |

## 11. Files

```
gga_v20/
  agent2/                 agent.py, kestrel/ (exact v12), atlas/ (arms.py, core.py, llm.py), solvers/, kestrel_config.json
  agent2_submission.ipynb built notebook (not run on Kaggle)
  build_notebook.py       --base <v12 notebook> --out ... --check
  lab/                    labhost.js, dom.js, canvas2d.js, lab.py, run_many.py, report.py
  tests/run_tests.py      11 offline tests
  tools/mock_llm.py       stand-in model server
  baselines/              random agent
  results/                the lab runs behind section 5
  README.md               how to run each of these
```
