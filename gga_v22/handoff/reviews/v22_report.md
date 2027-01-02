# v22 report: what the two Kaggle runs say, what I changed, and where that leaves the target

Thank you for running both requests and the tests. This report uses your returns (`returns/req_211`,
`returns/req_212`), the browserless lab, and nothing else. I did not run anything on Kaggle or with the model.

## 0. Where this round ends

1. **My v20/v21 estimate of h ≈ 0.20 for agent2 was too high.** With the real model, Atlas on scored 0.262 and
   v12 scored 0.274 on the practice pack. The code arms add nothing measurable on top of the model there. My
   estimate for agent2 is now v12's own h (0.15 to 0.19) plus 0.00 to 0.02.
2. **The exit condition is not met and I do not see a route to 0.45 from here with code arms.** Section 5 says
   why, with your numbers.
3. **By my own rule, agent2 v21 should not be submitted.** Your application of the rule is right.
4. **What I built this round (v22):** Atlas now leaves the game to Kestrel unless a code arm has measured a
   higher score rate, and three defects that the GPU run exposed are fixed. 13 offline tests pass, the
   notebook builds and checks. Whether this version is worth anything with the model is one more GPU run
   (`requests/req_221`); if that run is not clearly positive, Atlas should be retired and v12 kept.
5. I stopped with budget left. The gaps that remain open offline are single-family players worth at most about
   0.01 of h each (section 5), and the one number that decides the current design needs your GPU.

## 1. What req_211 shows (real model, 14 practice games, 10 minutes)

The on/off difference (−0.012) is mostly the model's own run-to-run variation, not Atlas:

| Game | On | Off | What the Atlas log says |
|---|---|---|---|
| black_hole_square | 2 | 6 | Atlas never opened a slot (2 log lines). The difference is Kestrel against Kestrel. |
| klondike | 2 | 1 | Same: no slots. |
| bounce_back | 2006 | 1001 | The +1000 (a level) was measured inside a Kestrel slot. Arms had 108 of 550 s and measured 0. |
| canvas_td | 333 | 439 | Arms had 187 of 539 s and measured 0 gain. This is a real time tax (24% lower). |
| progress_knight | 44 | 55 | Arms had 131 of 523 s, measured 0. Time tax. |
| zero_volt_x | 2985 | 2875 | Arms had 381 of 502 s, measured 0; Kestrel's 121 s measured +450. Equal final score. |
| radius_raid | 650 | 800 | Arms had 472 of 512 s (fire_zigzag measured 2.8 points/s against Kestrel's 2.1). |
| space_huggers | 111 | 106 | Arms had 502 of 542 s. |
| canvas_cruiser | 0.61 laps | 0 | Kestrel 392 s, run_jump 129 s; readings cannot say which one drove. |

So with the model: where Kestrel scores by clicking (tower defence, idle), every second given to an arm is
lost; in shooters the arms are about as good as the model; nowhere on this pack are they clearly better.

Three defects in v21 that the log makes visible:

- **The bandit kept exploring arms that had measured nothing.** In zero_volt_x three arms with zero measured
  gain and zero counter activity got about 280 s in 40 s slots. The exploration bonus was larger than the whole
  reward scale.
- **Half of the slots had no reading** (for example 9 of Kestrel's 14 slots in bounce_back). The reader's
  back-off after a failed request only ever grew, so after a few timeouts it asked every 30 s at best.
- **False restart probes**: 3 to 4 per game in five games that were running normally, because "no new reading"
  was taken for "no progress".

Readings, per game (exact / within 5% / n), from `meter_report.json`:

| Reads well | Reads roughly | Does not read the score |
|---|---|---|
| zero_volt_x 52 / 53 / 55, klondike 8 / 10 / 10, elematter 26 / 27 / 33, radius_raid 39 / 39 / 52 | g2048 24 / 38 / 51, bounce_back 8 / 12 / 21, canvas_cruiser 0 / 22 / 26 (fractions of a lap), puttlab 8 / 23 / 26 | a_dark_room 0 / 0 / 20, progress_knight 0 / 0 / 19, space_huggers 0 / 0 / 14, canvas_td 1 / 1 / 10, black_hole_square 0 / 2 / 8 |

The games in the right column are those whose score is not a number on the screen (a sum of levels, a level
times 100 plus kills, an end score). You are right that one global trust level is the wrong shape. The cut-out
mode produced 4 readings and none correct; it is dropped.

Timing with the model on the GPU box is fine (p95 7 to 43 ms). On your machine v21 is p50 16 / p95 41 ms, down
from 46 / 83.

## 2. What req_212 shows (no model, real Chromium, 38 games, 6 minutes)

Mean 0.144 with Atlas against 0.089 for v12, better on 12, worse on 4. By family (mean score, Atlas / v12, and
how many games are near zero for both):

| Family | Games | Atlas | v12 | Both near zero |
|---|---|---|---|---|
| Platformer | 3 | 0.400 | 0.081 | 1 |
| Arcade | 4 | 0.214 | 0.094 | 0 |
| Shooter, action | 6 | 0.116 | 0.044 | 4 |
| Strategy, tower defence, clicker | 8 | 0.160 | 0.136 | 3 |
| Adventure | 2 | 0.103 | 0.058 | 0 |
| Sports, rhythm | 4 | 0.091 | 0.086 | 2 |
| Puzzle, card | 8 | 0.092 | 0.093 | 4 |
| Racing | 3 | 0.040 | 0.069 | 0 |

- Without a model the arms are worth about +0.055. On Kaggle the model is always there, so this matters only
  as a fallback, and as a hint that on arcade and platform games simple patterns reach what Kestrel's own
  explorer does not. Whether they also reach what the model does on those games is not known: req_211 had no
  such games. That is the question `req_221` asks.
- Lab fidelity (my rule 1), games that ran in both, v12 and Atlas without readings, lab 4 min / Chromium 6 min:
  bullet_storm 0 and 150 / 0 and 500; vector_rocks 400 and 1100 / 200 and 760; radius_raid 350 and 385 / 335
  and 365; sunset_racer 761 and 774 / 956 and 938; falling_blocks 180 / 230; brick_breaker 6825 and 2320 / 1590
  and 4015. Within a factor of two except brick_breaker's v12 value, and the direction of the Atlas effect
  agrees on four of five games. On brick_breaker the lab was wrong: its v12 run was one lucky attempt; in
  Chromium Atlas wins there.
- The counter signal: median Spearman 0.39 over 23 games, just under my 0.4 line. It stays only as the fallback
  ranking when no reading arrives; it no longer decides anything when readings exist.

## 3. What changed in v22

| Change | Why |
|---|---|
| Kestrel plays the first 45 s; then each arm gets one 8 s trial (at most 5 arms). | The model needs its first looks; trials cost about 7% of a game. |
| After the trials an arm takes the game only if its mean measured score rate is 1.25 times Kestrel's, with Kestrel measured at least twice. Kestrel is re-checked every fifth slot. No exploration bonus. | canvas_td, progress_knight, zero_volt_x above. |
| If readings arrive but Kestrel's last two slots show no gain and no counter activity, the best arm by the model-free signal gets every second slot. | A stalled Kestrel should not keep the game. |
| No readings in this game (no model, server down): the v21 rule, Kestrel 75%. | req_212 shows this mode is a net gain. |
| Per-game trust: a reading must rise or drop to about nothing (a restart); when too many do neither, the readings of that game are not used as evidence. | The right-hand column of the readings table. Tested on synthetic series only. |
| Reader: the back-off ends with the first reply, timeout 10 s. Restart probe only when the counter cells are quiet too, at most 3 per game. | The two defects above. |

Checks:
- Simulation tests: an arm scoring 6 times Kestrel gets most of the time with 60% of readings dropped; when
  Kestrel scores 5 times the arms it keeps at least 88%; a meter that only counts time gives no arm the game;
  with no readings Kestrel keeps at least half.
- Lab, true score as the meter, no model, 12 games, 4 minutes (`results/v22_truescore_4min.jsonl`), against
  v12: better on 7 (blast_13kb 5 → 36, unicorns_trial 746 → 1596, vector_rocks 400 → 1280, goblin_tower 30 →
  290, bullet_storm 0 → 150, hyperspace 13 → 23, dive_and_pick 4 → 7), about equal on 3 (radius_raid,
  pool_pacman, sunset_racer), worse on 2 (brick_breaker 6825 → 2065, pool_tetris 190 → 160). The gains are
  smaller than v21's on goblin_tower (1160), bullet_storm (550) and radius_raid (760): that is the price of
  not taking time from Kestrel without evidence.

Not verified: all of this with the model. The trust rule against real readings (the traces would allow it).

## 4. Family table

"v12 with model" is your req_211 (practice pack, 10 min). "No model" is req_212. The last column is my estimate
for hidden games and is unchanged from v12 except where an arm has been shown to beat the model, which so far
is nowhere.

| Family | Share of hidden games (my estimate) | v12 with model, practice | No model: Atlas / v12 | agent2 v22 on hidden games |
|---|---|---|---|---|
| Shooters, action | 20% | 0.138 (3 games) | 0.116 / 0.044 | as v12, +0.00 to 0.03 |
| Arcade, dodge, runner | 15% | not measured | 0.214 / 0.094 | as v12, +0.00 to 0.05: req_221 decides |
| Platformers | 12% | 0.012 (1 game) | 0.400 / 0.081 | as v12, +0.00 to 0.05: req_221 decides |
| Racing | 8% | 0.000 (1 game) | 0.040 / 0.069 | as v12 |
| Strategy, tower defence, clicker | 15% | 0.504 (4 games) | 0.160 / 0.136 | as v12 (v21 lost 0.06 here) |
| Puzzle, cards | 15% | 0.465 (3 games) | 0.092 / 0.093 | as v12 |
| Adventure, roguelike | 10% | not measured | 0.103 / 0.058 | as v12 |
| Sports, rhythm | 5% | 0.000 (2 games) | 0.091 / 0.086 | as v12 |
| **Weighted** | | practice mean 0.274 | 0.144 / 0.089 | **v12's h, +0.00 to 0.02** |

The practice pack overstates v12: three games (2048, elematter, canvas_td) give 2.75 of its 3.84 points, and
your leaderboard runs put v12's hidden mean near 0.15.

## 5. Why I do not see 0.45 from here

- Every large score in any of these runs comes from a player that is competent at that one game: the 2048
  search, the paddle and Tetris kernels, fast clicking in tower defence, the sample solvers. Patterns and
  bandits over patterns top out near what a random or scripted baseline gets.
- 14 of the 38 games in req_212 are near zero for both arms, and they are fourteen different mechanics (weighing
  puzzle, carry-the-ember, golf, rhythm, merge clicker, text adventure, cards, ...). The hidden set is 28
  more. A player for one mechanic is worth about 1/28 of whatever it scores, so 0.005 to 0.02 of h each, and
  only if that mechanic is in the hidden set. Reaching 0.45 this way needs on the order of thirty such
  players that happen to match.
- The general player in the system is the model, and its limits are the ones your labs found before: it reads
  well and plays weakly. Nothing I can build around it offline changes how well it plays.

One observation about the target itself, offered as a hypothesis and not as a recommendation: the games are
repeatable and the public board reports a mean over 12 hidden games after every submission. A team can
therefore tune choices per game on those 12 across submissions. That would raise a public score without
raising the private one, which is the one that ranks. I cannot tell whether 0.588 was reached that way. If it
was, it is not a number your private score has to beat. I am not a lawyer; whether that kind of tuning is
within the rules is the host's call.

## 6. Requests

| Request | Kind | What it decides |
|---|---|---|
| `requests/req_221` | GPU, 24 gym games × 2 arms × 6 min, about 10 h | Atlas v22 against v12 with the model on arcade-style games. Rule, written before the run: differences under 20% do not count; better on at least 5 games and worse on at most 2 → v22 is worth a leaderboard submission; anything else → Atlas is retired and v12 stays. It also gives v12's score with the model on 24 more games by genre. |
| Not a run: two things in the next zip, if possible | files | (a) The current `abishek9324/gga-game-gym` dataset. The 13 newer games (ember_courier, polarity_gates, moth_watch, ...) are not in my copy; if they are plain canvas games the browserless lab can host them. (b) The base-arm traces of req_211 for zero_volt_x, radius_raid, g2048, bounce_back, canvas_td and space_huggers: they let me check the trust rule and look for a game-over signal against the reader's state. |

## 7. Recommendation

1. Keep v12 as the submission. Do not submit agent2 v22 before req_221.
2. Run req_221 when a GPU session is free. If it fails its rule, I would stop work on Atlas and keep the lab,
   the meter logging and the findings.
3. If you want me to continue after that, the honest framing is single-family players chosen from the hidden
   genres, measured in the lab, each for about 0.01 of h. I would want your view on whether that is worth the
   budget before starting.

## 8. Files

```
gga_v22/
  agent2/                 agent.py, kestrel/ (exact v12), atlas/ (v22 policy in core.py), solvers/
  agent2_submission.ipynb built and checked, not run on Kaggle
  build_notebook.py, lab/, tests/run_tests.py (13 tests), tools/, baselines/
  requests/req_221/       notebook, kernel-metadata.json, REQUEST.md, README.md (and req_221.zip)
  returns/                lab.json and meter_report.json of req_211 and req_212, as used here
  results/                lab runs of v20, v21 and v22
```
