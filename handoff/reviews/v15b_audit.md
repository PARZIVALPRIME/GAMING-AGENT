# v15b audit: can it reach 0.450, and what is missing?

**Scope.** I read the following:
- `README.md`, `TO_AGENT.md`, and the scoring and protocol code in `harness/gga` (`scoring.py`, `game.py`, `protocol.py`).
- The v15b changes to `judge.py`, `core.py`, `looks.py`, `kernels.py`, `card.py` and `cfg.py`, diffed line by line against the v15 I reviewed this morning.
- The lab 6 table and the lab 5 and lab 6 logs.
- `notebooks/lab7-v15.ipynb`.
- The public study `ref_workbooks/gga-18-versions-...`.

I also used two public sources:
- the benchmark's own per-game results for 22 frontier-model runs on the 32 games (`generalistgaming.org/data/results.json`);
- the current public leaderboard.

I re-ran `check_v15.py` and `check_v15_breaks.py`, and wrote one new file, `runs/check_v15b_audit.py`.

**Evidence tags.**
- **MEASURED:** I ran it, or it is a number from a named file.
- **GUESS:** inference.
- **NOT TESTED:** no run covers it.

---

## A. Honest verdict

**Can v15, after tuning, reach a hidden mean of 0.27 (public 0.45)? No. I put it below 5%.**

1. **The plateau is real and v15 is inside it.**
   - The public study ran 63 submissions of this design family: mean 0.360, sd 0.019 [MEASURED, `ref_workbooks/gga-18-versions-...`]. Public 0.45 is 4.7 sd above that mean.
   - If 60 submissions only drew from that distribution, the expected best would be **0.404** [MEASURED, simulation].
   - v15's new parts have mostly been tried there already:
     - **looks** is the study's B19: 7 jam games better, 1 tied, 2 worse, but a ratio of 0.99 once more B2 runs were counted.
     - The **code gate** is close to B18 ("the model tests controllers on a recording"): 0.396 / 0.372 / 0.353 / 0.352, mean 0.368.
     - The **judge** is close to B13 (controller ledger, 0.349) and our own `ctl_hold` (lab 4: no gain).
     - The study also found **"more controller time: not better"** (128 vs 119 run pairs).

   So the expected v15 public score is 0.35–0.38 [GUESS, from those rows].

2. **v15 aims at the games that carry the least score.**
   - In the benchmark's per-game table (22 frontier runs, 32 games), **64–82% of every model's total comes from 9 of the 32 games** [MEASURED, `analysis/benchmark_concentration.py`].
   - On the other 23 games, even GPT-6.2 Astra (medium) averages 0.142, and mid-tier models 0.05–0.09.
   - v15's work goes almost all into real-time controllers: looks, skills, the code gate and the judge. Those games sit in the low-scoring 23. Suppose v15 raised them from 0.07 to 0.10, which no family variant has shown. That is +0.02 on the hidden mean [GUESS].
   - Only the move queue and the card aim at the 9 games that score.

3. **What the target means in model terms** [GUESS: the mapping assumes the Kaggle human reference is about 0.70 of the benchmark's "optimal in 10 minutes" scale; the benchmark's human player scores 0.701 there].

   | Kaggle hidden mean | Benchmark scale | Comparable model in a generic harness |
   |---|---|---|
   | 0.17 (us today) | ≈ 0.12 | Claude Haiku 5.5 (0.137), GPT-6 Luna (0.117), Gemini 4 Hydrogen low (0.122) |
   | **0.27 (target)** | **≈ 0.19** | **Claude Sonnet 5.5 high (0.208), Gemini 4 Carbon (0.197), DeepSeek V4.1 Flash high (0.177)** |
   | ≈ 0.47 | 0.33 | GPT-6.2 Astra medium |

   - In the per-game data, mid-tier models get about 75–80% of their score from about 9 games, at about 0.55 average there.
   - On the 16 private games that is about 4.5 games that matter [GUESS, 9/32 × 16].
   - Hidden 0.27 = 4.3 game-units. That is roughly **0.75 on the ~4.5 "playable-when-slow" games + 0.09 on the other ~11.5**.
   - Our 0.17 (2.7 units) fits roughly **0.4 on the playable games + 0.08 on the rest** [GUESS].
   - **The gap is almost entirely in the few games a patient model can play.** Those are turn-based, puzzle, idle, management and menu-driven games, where a frontier model with 10–30 s per decision still scores over 0.5.

4. **Our agent is weak exactly there.**
   - Blarglike, the one turn-based sample, played blind: **score 2 against a reference of 902**, about one coach move every 3–10 s [MEASURED, prompt facts].
   - A Dark Room (idle): 0.05–0.26 [MEASURED, lab table].
   - 2048 needed a hand-written kernel to pass 0.42 [MEASURED].

**What kind of agent could reach it.** One that treats the game classes differently and puts its effort where the points are:

- **(a) A patient-player lane** for games whose screen waits for input. It would use:
  - one long-thinking model loop with a persistent conversation (prefix cache);
  - the full-resolution game crop, plus a text diff of what changed;
  - multi-move plans played by the move queue with settle checks;
  - restarts used as free retries;
  - no CODE, no controllers, no judge.

  That is the Duck/ARC-AGI-3 recipe. The current #1 (Daniel Franzen, 0.588) runs the **same model** with that serving stack [MEASURED: public leaderboard; the study credits him for the "play through a Python tool" idea]. His harness details for this competition are not public [NOT KNOWN].
- **(b) Cheap CPU loops** for idle and clicker games, plus a key probe.
- **(c) Only "beat the floor" behaviour on the fast real-time games**, where nobody scores much.

The 0.45 band is crowded: **49 teams were at ≥ 0.443** on the public board when I read it. So it is reachable with the available model, and the family plateau is a harness limit, not a model limit [GUESS, strongly suggested]. Some of those public scores may include public-split overfitting [GUESS]. Final rank comes from the private 16, so build for game classes, not for the public 12.

**Realistic forecast if you follow plan D:**
- hidden 0.20–0.25, public 0.40–0.44, in 2 weeks;
- 0.27 / 0.45 by March only if the patient lane lifts the playable games to about 0.7 [GUESS].

---

## B. Issues still in the code

All tested on the v15b zip. `check_v15.py` passes, and `check_v15_breaks.py` gives 20 "fixed" + 3 "by design", as you said [MEASURED].

**The honest summary: the bugs left are worth at most about 0.02 of hidden mean in total.** They are not why you are at 0.17. Fix them cheaply (the patch below covers four) and move on.

| # | Issue | Code | Tag | Damage to the hidden mean (GUESS) |
|---|---|---|---|---|
| N5 | **The judge throttles adaptation:** with new coach CODE every 20 s, only **8 of 30** controllers ever play (5 of 30 with no score readings); the rest are replaced while waiting | `core._judge_tick`: a trial runs `judge_trial_s` 40 s with evidence, up to 2× without (`played >= 2 * trial_s`), then `g.judge_rest_until = g.t + trial_s`; `_judge_offer` overwrites `g.ctl_next` | MEASURED (sim) | 0–0.01. It could also help, by stopping churn; unknown sign |
| N3 | **Ranks by the mean, while the harness keeps the best:** arm attempts [3, 3, 30, 3] (mark 9.75) lose to [12, 12, 12, 12] (mark 12), though after 30 the steady arm can add nothing. The docstring says "mean of its best two", the code takes the mean of all | `judge.Judge.mark`: `vals = vals[-6:]; return sum(vals) / len(vals)`; `worse_arm` the same | MEASURED | 0–0.005 |
| N1 | **Minimize games reward dying:** an attempt's value is its last timer reading, so a crash at 10 s marks better than a 60 s finish | `judge.attempt_over`: `val = -self.att_vals[-1][1]` | MEASURED | 0–0.006 (0–2 minimize games) |
| N4 | **Broken controllers ping-pong:** after a crash, `judge.best` may return a controller already stopped (its `errors` is still ≥ 3), so it is stopped again on the next step; two broken arms swap **8 times in 12 steps** and nothing plays until the next coach CODE | `core._decide`: `best = g.judge.best(g.t, exclude={g.ctl_key})` then `self._install(*g.judge_ctls[best])` | MEASURED | 0–0.004 |
| N2 | **Fast-growing scores are never accepted:** a score more than 2× the last reading is held as "odd" against a median that never moves; idle/clicker growth 5 → 11800 gives **1 of 10 accepted**. The judge then has no evidence and keeps the newest controller (v14 behaviour) | `judge.reading`: `odd = ... abs(v) > 5 * max(abs(med), 2.0)` with `_close` (within 3, or 2×) | MEASURED | about 0; it disables the judge where it might help |
| N6 | Two rising misreads in a row are accepted (100, 110, 120, 5000, 9000 → best 9000). This was there before v15b; the fix keeps it unchanged | `judge.reading` / `_close` | MEASURED | about 0 for the judge; matters only if the best reading is reported to the coach |
| N7 | The code gate dry-runs on the last 4 recorded frames with no phase filter. Just after a respawn they can be death or menu frames, so a controller that crashes when the player is missing is rejected, though it would work in play | `core._dry_run`: `g.rec[-4:]`; `_perceive` appends to `g.rec` in every phase | GUESS (by reading) | 0–0.003 |
| N8 | The 3-slot server with card + sensor + coach + actor has **never run with the real model**. Coach latency under load is unknown | `coach.Sensor`, MAXREQ 3 | NOT TESTED | 0–0.01 |
| S1 | An empty skill reply keeps the last hold. You kept this on purpose, with evidence (1 vs 3 coins) | `core._send` | MEASURED earlier | accepted |

**Patch (switch `use_judge_fix2`, default off): fixes N1–N4.** Files: `patch/use_judge_fix2.diff`, plus patched `judge.py`, `core.py` and `cfg.py`, with CRLF kept.
- **N1:** in minimize games no attempt values are recorded, so the judge abstains (the newest controller plays).
- **N2:** a rising pair above the median and at most 20× the pending reading is accepted.
- **N3:** attempt marks and trial verdicts use the mean of the best two.
- **N4:** stopped controllers are excluded from `best`.

What I measured:
- `python runs/check_v15b_audit.py`: N1–N5 CONFIRMED. With `--fix`, N1–N4 are fixed and N5 is still reported (it is a design choice).
- The misread filter is unchanged with the fix on: T-Rex 600155, first-reading 600155 and the small "50" are all still dropped.
- `check_v15.py` passes with the switch off and on.

**N5 is your call.** If you keep the judge, set the rest period to 0 when the incumbent has no mark. Otherwise the judge mostly just delays the coach.

---

## C. What we are missing (ranked by expected hidden gain per day)

The gains are GUESSes, reasoned from section A: about 4.5 of 16 private games are "playable when slow", and they carry about 75% of any agent's score.

| Rank | Piece | Concretely | Why it works on unseen games | Hidden gain | Days | Test without a submission |
|---|---|---|---|---|---|---|
| 1 | **Practice pool that predicts the hidden games** | Kaggle dataset `alexchilton/gga-open-jam-games-test-set` (used by the study). Tag each game *slow* or *real-time* with the pixel test in `core._turns_check`. Lab tables per class | Enabler: the classic pool has 1 slow game (A Dark Room) and 3 kernel-specific games, so it cannot see the gains that matter | 0 directly; it makes every other row measurable | 1 | Lab: per-class means; identical-code noise per class |
| 2 | **Patient-player lane** | New `patient.py`; route from `core._decide` when the screen waits for input (`_turns_check` vote, card optional). Each turn: full-res game crop (up to 1024 px), a CPU text diff ("changed: region x,y; numbers 12→15"), persistent notes, the last plan and its outcome. Thinking up to 6000 tokens (it may use the 90 s step limit; nothing moves). Reply = up to 8 moves (keys / clicks at 0–999), played by `turnq.py` with settle checks. Free restarts: the game's own reset counts as an undo. With 3 slots, ask 2 plans in parallel and play the one whose first move the model ranks higher (or agreement) | Unseen turn-based, puzzle, menu and strategy games all share "the screen waits". Frontier models score over 0.5 on those in a generic harness | **+0.03 to +0.08** | 5 | Jam-pool slow subset, 2 runs per arm, paired by game; Blarglike blind (from 2 points to > 100) |
| 3 | **Clicker/idle loop on CPU** | `clicker.py`: a mouse-agency probe (click each salient blob once; keep those that change a number or region) → spam the best target at 10–20 Hz via `sequence`; the coach names "buy" targets every 20–30 s, clicked when lit. On only when the screen is mostly static and clicks change numbers | Idle and incremental jam games are common; a casual human clicks slowly; CPU clicking can beat the floor and often the human [GUESS] | +0.01 to +0.03 | 2 | A Dark Room + 2 jam idle games; clicks/min and raw score vs v14 |
| 4 | **Best-of-run play** | In per-attempt games keep the record attempt's score-vs-time curve. Abandon (restart) an attempt that is more than 40% behind the record pace after 50% of the record's length; rank arms by their top two (fix N3), not the mean. In the last 90 s, play only the arm with the highest best | The harness keeps the BEST reading (`scoring.py`: "the run's best reading"). Variance helps, and attempts that cannot set a record are wasted | +0.005 to +0.02 | 2 | Simulation: arms with given mean and sd; then Off Line / T-Rex lab: best per run |
| 5 | **Key/agency probe at the start** | `probe.py`: once play begins, 2–3 s of 100 ms taps for each candidate key (brief keys first, then arrows, WASD, Space). Record which region moves and in which direction, and pass it to the coach and actor as text ("ArrowLeft moves the blue ship left 14 px/tap; Space: no visible effect") | Every game; it removes the main early guess. The study found `s.me` never found the player in 22 requests | +0.005 to +0.015 | 1.5 | Jam pool: share of first coach replies that name the right keys; time to the first score rise |
| 6 | Grid/text map for grid games | Inside (2): cluster tiles to an ASCII map if a regular grid is found; BFS `goto` exists (`nav.py`, `use_nav` off) | Many jam puzzles and roguelikes are grids | +0.005 to +0.02 (overlaps with 2) | 2 | Blarglike + 2 jam grid games |
| 7 | CPU digit reader taught by the sensor | Template-match the digits seen in the SCORE_BOX crop once the sensor has read it 3 times | Frees one server slot and gives a 5 Hz score; it only feeds the judge and best-of-run logic | 0 to +0.005 | 2 | Accuracy against sensor readings on lab logs |
| 8 | Death memory | Already in the study as REFLECT (B2, 86 notes, no separable gain) | — | about 0 | 1 | — |
| 9 | Fast no-thinking perception reply | Covered by the actor plus the card; the study's faster actor gained nothing (11 / 1 / 12) | — | about 0 | — | — |
| 10 | Second or smaller model | Rejected: the 125B W4A16 model plus cache leaves little room on 96 GB, and every listed alternative scores ≤ 0.32 public | — | negative | 3+ | — |
| 11 | Explore early, exploit late | Subsumed by (4): with best-of-run scoring, "exploit" only helps if it can beat the record | — | in (4) | — | — |

Two clarifications:
- **Determinism and replay (`use_replay`) is already built and off.** In-game restarts keep the page's random stream running, so the same course comes back only in designed-level games [GUESS, from `browser.py`: `Math.random` is seeded per page load, and the agent cannot reload the page]. Keep it off except as part of (4) on survival games.
- **The `sequence` tool and the 90 s limit:** both pay off only in (2) and (3). That is multi-move plans, and long thinking where the game waits. In real-time games a long think simply plays nothing.

---

## D. Plan to 0.450 (29 Dec – 11 Jan; 1 submission and at most 1 lab per day)

**Rules.**
- **Lab keep/drop rule:** identical code differs by 0.03–0.07 in lab mean, so compare **paired by game**, on the class the change targets.
- **Keep a change only if both hold:**
  1. its log metric shows the mechanism worked (section E);
  2. on its target class it wins at least 70% of game pairs, with a mean gain of at least +0.08, over 2 runs per arm, and the other class loses less than 0.03.
- **Leaderboard:** a single submission cannot rank changes (sd 0.019–0.025). Use submissions as replicates. The SE of the difference between two 3-run means is 0.016, so a candidate replaces the incumbent only if its mean over 3 submissions beats the incumbent's mean by **≥ 0.035**. The incumbent's mean is v12/v13/v14-family 0.352 over 10 runs.
- Re-submitting the current best on idle days is not wasted: it tightens its mean and gives you a choice of two final picks.

| Day | Build | Lab | Submit |
|---|---|---|---|
| 29 Dec | Turn on `use_judge_fix2`; set rest to 0 when the incumbent has no mark (N5); add the jam dataset to the lab notebook | **Lab 7 as changed in E** | v15b + fix2 (a full 32-game run of the 3-slot server: timing, crashes, `decision_timeout` = 0) |
| 30 Dec | Slow/real-time tagging of the jam pool; per-class lab table | Jam pool: v14 × 2 (noise per class) | v15b + fix2 again (replicate) |
| 31 Dec – 4 Jan | **Patient lane** (C2): routing, prompt, diff text, plan → move queue, parallel plans | Daily: patient on/off on the slow subset × 2 | One per day: the best build so far, only once it passes the lab rule; otherwise replicate the incumbent |
| 5 – 6 Jan | Clicker loop (C3) + key probe (C5) | Idle subset, then all jam games | Candidate if the lab rule passes |
| 7 – 8 Jan | Best-of-run play (C4) | Survival + per-attempt subset | — |
| 9 – 11 Jan | Freeze; 3 submissions of the candidate | One full jam lab, candidate vs incumbent × 2 | 3 × candidate |

**Expected result:** hidden 0.20–0.25, public 0.40–0.44 [GUESS]. If the patient lane does not move the slow subset by +0.15 by 4 January, **0.45 is not reachable by March with this team's rate**. Then plan for about 0.40 public and spend the rest on reliability (no zeros: menus, starts, timeouts).

**Final 2 picks:** the two highest multi-run means, **from different lanes or architectures**, so their private scores are less correlated. With per-submission sd of about 0.02, a pair at correlation 0.5 adds about +0.01 expected over one pick [GUESS].

---

## E. Lab 7: is it the right next GPU run?

**Mostly no.** The arms are fine for a mechanics check. The games and one arm are wrong.

1. **Games.** Seven of the 8 pool games are classic real-time games (Flappy, T-Rex, Pac-Man, Asteroids, Racer, Platformer, Hextris). They are the class that carries little score, and the class v15 already fails to separate.
   - **Replace** with 8 jam games from `alexchilton/gga-open-jam-games-test-set`: at least 4 that wait for input, 2 idle or menu-heavy, and 2 real-time.
   - **Keep** Blarglike, Asteroid Capitalist and Off Line blind.
   - 5 minutes per game is fine.
2. **Arms.**
   - Drop `v15b` (= `use_card=true`, already on, so it duplicates base).
   - Drop `nojudge` (the judge's effect is far below what the lab can see).
   - Run **v15b+fix2, v14, v15b+fix2 again, v14 again**: 4 arms × 11 games × 5 min ≈ 3.7 h of games plus start-up.
3. **What to read.** Use `local_eval/lab7_readout.py`, plus these greps on each arm's `agent.log`:

| Part | Grep | Pass |
|---|---|---|
| Card | `card (` | parsed in ≥ 10 of 11 games, `took_s` ≤ 5 s median |
| Card turn check | `turn-based confirmed` / `NOT confirmed` | confirmed on Blarglike and every waiting jam game; **never** confirmed on a real-time game |
| Looks | `looks: found` | player ≥ 60% in at least half the games where the coach gave OBJECTS |
| Skills | `controller: code uses` | at least 30% of coach controllers use `s.see/all/toward/away/steer` |
| Code gate | `crashed on .* (dry run)` against all `controller:` lines | rejections ≤ 20% of coach CODE |
| Judge | `judge: back to it` against `judge: the new controller stays` | reverts ≤ 1/3 of verdicts; no `controller stopped` followed by the same key within 1 s (N4) |
| Move queue | `queue` / turnq report lines | Blarglike: ≥ 4 moves per coach reply on average, and raw score > 20 |
| Load | first coach reply time; `decision_timeout` | median first reply ≤ 18.5 s (lab 6: 16.5); timeouts = 0; step errors = 0 |

4. **Decision from lab 7.**
   - If every mechanism passes and v15b+fix2 is not more than 0.03 below v14 on the paired mean, keep v15b+fix2 as the base layer for real-time games.
   - Do **not** expect a score gain from it, and do not spend more days on real-time controller machinery. The next GPU hours go to the patient lane.

---

### Files
- `v15b_audit.md`: this report.
- `runs/check_v15b_audit.py` and `runs/check_v15b_audit_output.txt`: checks N1–N5, run with the fix switch off and on.
- `patch/use_judge_fix2.diff`, plus patched `judge.py`, `core.py` and `cfg.py`: default off, CRLF kept.
- `analysis/benchmark_concentration.py`: per-game concentration from the benchmark's published `results.json` (22 runs).
