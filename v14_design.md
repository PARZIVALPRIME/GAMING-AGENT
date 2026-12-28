# GGA v14: how to score on games nobody has seen

Labels: **[M]** measured (file:line), **[G]** guess, **[NT]** not tested. Line numbers in `logs/lab6-v13.log` are the log's own line counter.

---

## 1. Diagnosis: why hidden ≈ 0.17–0.19 and not ≈ 0.45

**Reason 1: on games with no matching kernel, the agent scores about what it scores on hidden games. Our pool score comes from kernels that never fire on jam games.**
- Lab 6, the 8 pool games without a fitting kernel (not 2048, Tetris, Breakout or Pong) average 0.138 / 0.109 / 0.162 / 0.128 (base / nocontest / safe / v12; mean 0.134) [M, lab6 lines 74–96, 130–305]. The v9 hidden-only run gave about 0.147 [M, README]. These match.
- Every pool gain since lab 3 came from a kernel on its own game: Tetris 0.03→0.86 and 2048 0.42→0.71 [M]. v11's +0.06 in the pool became an LB of 0.332, below v5.1's 0.386.
- **What we are wrong about:** the pool mean is not a proxy for hidden games. Only its kernel-free subset is (≈0.13).

**Reason 2: the model plays when it should plan, and what it writes is thrown away.**
- In the 9 non-board games across the 4 lab 6 arms, **464 of 785 coach replies (59%) shipped new CODE** [M, lab6 game headers, e.g. line 547 "coach replies 40, with new CODE 34"].
  - Working kernels get replaced. Pong: the paddle kernel is bound at the first look (line 495), then CODE follows at lines 498–511.
  - Flappy CODE scores 0 in every lab.
- First look takes a median of 16.5 s (4.6–31.5 s) [M, lines 326, 347, 371, 397, 424, 450, 473, 495, 514, 533, 549].
- **Turn-based play: one coach move per 3–10 s** (Blarglike 2 against 902) [M, TO_AGENT B4].
  - When the coach chains moves, `act.compile_ops` plays a `tap` as 2 frames down and 1 up, so the presses land **150 ms apart**. A game that "ignores presses while a step is still animating" drops them [M, act.py compile_ops].
  - Simulated with a 300 ms step animation: 3 of 6 presses land [M, runs/check_move_queue.py §3].
- Idle/clicker: A Dark Room raw 55, about 0.055 [M, line 94].

**Reason 3: we select controllers without a signal we can trust, and partly for the wrong objective.**
- The harness score is the **best reading of the whole episode**: max, or min for minimize games [M, harness/gga/scoring.py docstring; game.py `_merge` picks max/min]. So a death costs only time, and only the best attempt counts.
- The v13 contest ranks arms by score gained per 45 s. In a game whose score resets every attempt (T-Rex), that rate means nothing. Misreads made it worse: "gained 600155 in 45s" (line 405) and "400109" (line 419) while true readings were 14–205.
- The survival tournament only turns on when the brief says the score is survival (`att_require_brief`, cfg.py).
- Without trustworthy selection, churn wins.

**Other things we have wrong**
- **Fact 2.3 is overstated.** `Math.random` is seeded **once per page load** (browser.py docstring, lines 20–27). An in-game restart (R, Play again) continues the same random stream, so procedurally generated content differs from attempt to attempt. Off Line repeats only because the organisers patched it to reseed on every attempt (games.json comment). Replay works for **hand-made levels only**.
  - Seeds are per game: `crc32(salt:game_id)` (gga_gateway.py `_game_seed`). The salt may be rotated between phases [M, comment at line 143].
- **The noise is larger than we plan for.** Another team submitted 18 versions of this same design 63 times and measured an LB sd of 0.019 and p = 0.79 between versions [M, ref_workbooks/gga-18-versions…]. On the hidden-12 mean that is sd ≈ 0.025, so one submission cannot rank changes smaller than ≈ 0.05.
- **1 lab per day ≈ 31 GPU-h per week.** That likely exceeds a 30 h weekly quota [G: check the quota]. Model-free parts can be tested on CPU at no GPU cost.

---

## 2. Target design

**Principle: the model writes the plan; the CPU plays every frame; the measured best attempt decides what stays.**

### Per game (t = 0–2 s, CPU + 1 text-only model call)
1. **Game card** from the brief, a no-image model call taking about 1–2 s [NT]. It returns:
   - the score: what it is, where it shows, per-attempt or cumulative, maximize or minimize, survival;
   - start and restart inputs;
   - control scheme: keys, mouse aim, click, turn-based;
   - policy family: one of the 9 below.

   It replaces the regex gates in brief.py, which miss "Tap to fly through the gaps between pipes" [M, H21].
2. A starter or menu layer: unchanged (keep).

### Per step (200 ms, CPU only, under 20 ms)
- The **incumbent policy** plays: a kernel, coach CODE, a generic arm, a replay, or a move queue.
- **Perception:**
  - frame delta and settle detection;
  - game-over or menu detection (screen signature returns to a known waiting screen);
  - agency (what moves when I press);
  - motion blobs.
- **Score track:** sensor readings go into a per-attempt series, with outlier rejection and reset detection. Output: each attempt's best, and the episode's best.

### Per model reply (thinking off: 0.2–0.6 s; thinking on: 3–30 s)
- **Real-time games:** the coach can propose one challenger (a kernel binding or CODE) **at most every 30 s**.
  - The challenger is dry-run on the last 8 history frames before it is installed (no crash, outputs inputs) [NT].
  - It plays whole attempts. It replaces the incumbent only if its best attempt beats the incumbent's on the score track.
- **Turn/grid games:** the coach returns **a plan of up to 8 moves**. The CPU move queue plays each move on a settled screen and stops if a move does nothing or the screen changes. Then the coach is asked again with a report. **(Code delivered, section 6.)**

### Per attempt (restart)
- Attempt = the stretch between two waiting screens.
- Log for each attempt: who played it, its best score, and its length.
- Per-attempt games: the best attempt wins. Cycle other arms 25% of the time until 8 minutes, then exploit only.
- Fixed-level games (the signature at the start of each attempt repeats): replay the best attempt's trace up to shortly before it died, then explore (`use_replay`, already built).
- Cumulative games: never restart on purpose.

### Genre map

| Genre | CPU per step | Model | Arm portfolio |
|---|---|---|---|
| Action / shooter | agency + nearest-blob aim; fire held | binds keys and colours; CODE challenger | field, hold-fire-sweep, CODE |
| Platformer | jump kernel (runner); replay on fixed levels | route plan | replay + explore |
| Puzzle / grid | **move queue**, settle detection | plans of up to 8 moves | – |
| Turn-based roguelike | **move queue**; `goto` (nav) | plans; goals such as stairs | – |
| Racing / dodge | field kernel (good/bad colours) | binds colours | field, planner, CODE |
| Strategy / tower defence | click macros by `sequence` | build orders every 10–20 s | – |
| Idle / clicker | `clicks X Y 30` at 10 Hz by `sequence` | buy and upgrade list | – |
| Rhythm / one-button | `sequence` with frame-exact presses | sets timing | jump/flap |
| Menus / setup | starter; learned exits | first look only | – |

---

## 3. Ideas ranked by expected hidden gain per day

Gains are on the hidden mean. All gain figures are **[G]**, reasoned from the evidence shown.

| # | Idea | Days | Gain | Per day |
|---|---|---|---|---|
| 1 | **Move queue for turn/grid games** (`turnq.py`, code below) | 1 (done) + 0.5 test | +0.02–0.05 | ~0.03 |
| 2 | **Score track + incumbent rule** (replaces the epoch bandit and ctl_hold) | 2 | +0.02–0.04 | ~0.015 |
| 3 | **Game card from the brief** (LLM, text-only) | 1.5 | +0.01–0.03 | ~0.013 |
| 4 | **CODE contract:** ≤1 challenger per 30 s, dry-run on history frames, replaces only on measured win | 1.5 | +0.01–0.03 | ~0.013 |
| 5 | **Opening/fallback portfolio** of model-free arms (beat the floor) | 2 | +0.01–0.04 | ~0.012 |
| 6 | **Hidden-like bench:** 4 sample games blind + 10 jam games | 2.5 | 0 directly; avoids wrong keeps | – |
| 7 | **Replay (Go-Explore)** on fixed-level games (`use_replay`, built) | 0.5 | +0–0.02 | ~0.02, low confidence |
| 8 | Hygiene: parser bugs (H20), flappy gate (H21), `coach_first_think_tokens=800` | 0.5 | +0–0.01 | – |

**Rejected**
- **More classic kernels:** the hidden games are jam games, not clones [G].
- **Rate-based contest tuning:** it optimizes the wrong objective (Reason 3).
- **Model swap or a second vision model:** startup is already at 510 s of a 900 s limit [M, line 70]; there is no evidence of better perception; it would cost about 1 week.
- **Shorter thinking:** lab 2 measured no gain [M].

### Details

**1. Move queue.**
- What it is: an ACT with several moves in turns mode becomes a queue. Each move is pressed after the screen settles, then checked:
  - no change → one retry, then stop;
  - the signature jumps → stop;
  - when the queue ends, the coach is asked at once with "YOUR LAST MOVE LIST: 5 of 6 made; stopped: …".
- Why it generalises: it uses only frame differences. Any game that waits for input benefits, and samples show the genre exists (Blarglike).
- Gain reasoning: if 4–5 of the 16 private games are turn or grid games [G] and moves per minute rise 3–6×, each goes from about 0.05 to about 0.15–0.25.
- Risks:
  - A camera that follows the player shifts the whole screen on each move, so the queue may stop after every move. That falls back to v13 behaviour, no loss.
  - Constant animation: handled by the ambient floor.
  - About 1 s per move: `mq_settle_steps` can be tuned.
- Tests without a submission:
  - `runs/check_move_queue.py`: whole-agent simulation, goals 6 → 12 in 180 s [M].
  - Blarglike blind on CPU with the stand-in coach.
  - A lab arm on the 4 sample games blind (Blarglike raw score).

**2. Score track + incumbent rule.**
- What it is: a new `scoretrack.py`:
  - readings are split into attempts (a reset is a fall below 20% of the attempt's best, confirmed twice);
  - a reading must be confirmed twice before it can exceed 5× the running best;
  - each arm's statistic = the best of its attempts for per-attempt scores, gain per minute for cumulative ones (taken from the game card).
- `_epoch_*` in core.py are replaced by `_arm_close(attempt)`.
- The incumbent is replaced only by a challenger whose best attempt beats it.
- Gain: it turns the measured −0.02 of the contest into a positive, and stops the 59% CODE churn from destroying working play.
- Test: replay lab 6 sensor sequences (T-Rex lines 402–421) offline, with no false gains above 2× the real readings; then a lab A/B.

**3. Game card.** One text request at t = 0 returns JSON:

`{score:{what, per_attempt, direction, survival}, start:[…], restart:[…], keys:{…}, mouse:…, turn_based:…, family:…}`

- It gates the prompt tactics, turn mode, the tournament and restart behaviour.
- Test: the 4 sample briefs, the 12 pool briefs and 20 jam briefs written by hand; compare with the hand labels on CPU (mock or real model).

**4. CODE contract.**
- A `CodeController` is dry-run on `obs.history` frames before install. It is rejected if it raises an error or returns nothing on more than 50% of them.
- Each new CODE is a challenger under rule 2.
- At most 1 CODE install per 30 s; the coach is told why.

**5. Opening portfolio.** During the first-look wait (median 16.5 s) and whenever no controller plays, cycle model-free arms by attempt:
- the brief's action key mashed by `sequence`;
- hold fire plus sweeping arrows;
- click-spam on the salient blob;
- field-dodge.

Test: CPU only, sample games and pool, readers present, no GPU.

**6. Bench.**
- Today, at zero development cost: the 4 sample games played blind are jam games with readers. Score them in every lab.
- Then add 10 open-source jam games (Godot web, Phaser, Ebitengine, GameMaker HTML5) with a JS-global reader each.
- Report two numbers: the **kernel-free subset** and the **jam subset**. Never the pool mean alone.

---

## 4. Plan: next 2 weeks (1 submission per day, ~1 lab per day)

**Decision rule**
- Keep a change only if:
  1. a paired per-game lab comparison (`python -m gga.scoring --run A --against B`) on the **hidden-like subset** (kernel-free pool + sample-4 blind + jam games) gives Δ ≥ +0.03 over **2 runs per arm**;
  2. no game drops by more than 0.3 in both runs;
  3. the LB is used only as a veto: drop the change if the LB falls more than 0.05 below the running mean of the base.
- Never act on one LB number (sd ≈ 0.019).

| Day | Build | Lab (4 arms) | Submit |
|---|---|---|---|
| 1 (29 Dec) | queue on; hygiene fixes (H20, H21) | base vs queue ×2, incl. sample-4 blind | v13-safe + hygiene (re-baseline) |
| 2 | sample-4 blind in lab notebook | – (CPU: Blarglike stand-in) | v13-safe + queue |
| 3–4 | score track | replay lab 6 sequences on CPU; lab: track vs bandit ×2 | repeat of best |
| 5–6 | game card | brief-label test on CPU; lab A/B ×2 | winner so far |
| 7–8 | CODE contract | lab A/B ×2 | winner so far |
| 9–10 | opening portfolio (CPU-tuned) | lab A/B ×2 | winner |
| 11–12 | jam bench (10 games, readers) | re-baseline all kept changes on the jam bench | winner ×2 (variance estimate) |
| 13–14 | replay test on fixed-level jam games | A/B | winner |

**Submission strategy (to 1 March)**
- About 60 submissions. Spend about 70% on repeats of the current best, so its LB mean is known to ±0.01. Spend about 30% on candidates that pass the lab rule.
- **Final 2:** pick the two configurations with the best *hidden-like lab mean* whose LB means are within noise of the top. If one config clearly leads, select **two runs of it**: the better of 2 independent private draws adds about +0.011 (σ/√π) [G].

---

## 5. What to delete (complexity without measured value)

- **Epoch bandit and contest** (`use_epoch_bandit`, `_epoch_*`, `_BANDIT_LINE`): measured −0.02 to −0.05 in lab 6. Replaced by idea 2.
- **`use_ctl_hold` / `ctl_hold_max`:** equal in lab 4. Subsumed by the incumbent rule.
- **Off-by-default experiments never shown to help:** `use_fast_turns`, `use_turn_recovery`, `use_live_review`, `use_v6_scoring`, `use_free_code_prompt`, `use_compound_agency`, `use_probe_pulses`, `use_colour_lock` (cfg.py marks them unverified or negative). Delete the code paths; 39 `use_` switches become about 25.
- **Freeze, don't extend:** the paddle, merge and blocks kernels (tactic-gated, zero cost when off). The sample solvers stay: they make the LB readable (LB × 16 − 4).

---

## 6. Code: move queue (`use_move_queue`, default off)

Files (in `move_queue_patch/`, unified diff `move_queue.diff`):

**New**
- `agent/kestrel/turnq.py`: `split_moves()` and `MoveQueue` (CPU, a few µs per step).

**Changed**
- `core.py`:
  - `Game` fields;
  - `_poll_coach`: a multi-move turns ACT becomes a queue; a newer plan, a walk or leaving turns aborts it;
  - `_decide`: the queue plays first in turns mode;
  - `_maybe_ask`: no question while it plays, ask at once when it ends;
  - `_coach_text`: "YOUR LAST MOVE LIST";
  - new `_mq_step`.
- `coach.py`: `_TURNS_QUEUE` replaces the turn line **only when the switch is on**.
- `cfg.py`: `use_move_queue` plus 6 parameters.
- `build_notebook.py`: `turnq` added to `MODULES`.

**New test:** `runs/check_move_queue.py`.

**Verified [M]:**
- check_move_queue: all checks pass.
  - Timed chain 3 of 6 presses land; queue 6 of 6.
  - Wall stops after one retry.
  - A blinking HUD does not stall the queue.
  - A new screen stops it.
  - Whole agent, stand-in coach, 180 s: **goals 6 → 12**; presses ignored 39 → 0; coach asked 28 → 18 times.
- With the switch off, behaviour and prompt are unchanged: `check_v13.py` parity check 1 and `test_agent.py` both pass.
- `build_notebook.py --check` passes.

**Not tested [NT]:** the real model (does it list several moves?), and real turn-based games (Blarglike on CPU with the harness first).

**To enable in a lab arm:** `use_move_queue=true`. Tune `mq_settle_steps` (2 → 1 halves the time per move if the game's animations are short).
