# v15 red-team review: where it will score lower than v14

**Scope.** I read `card.py`, `looks.py`, `judge.py` and `turnq.py`, the new paths in `core.py`, the skills on `kernels.S`, and the prompt changes in `coach.py`. I also read `notebooks/lab7-v15.ipynb` and `runs/v15_smoke/agent.log`.

**Evidence tags.**
- **MEASURED** = reproduced on CPU with `runs/check_v15_breaks.py` (new; 23 checks, 21 confirmed), or seen in a log line.
- **GUESS** = my estimate. Damage figures are all GUESS.
- **NOT TESTED** = needs the real model.

**The one-line verdict.** As built, v15 is more likely to lose 0.03–0.14 of hidden mean (GUESS; about 0.02–0.11 on the public LB) than to gain. The losses come from:
- a card flag that can silence real-time games;
- a judge that credits the wrong controller and never protects the winner;
- a survival-tournament bypass that already shows in the smoke log;
- skills that keep the last key held;
- step stalls on every new CODE.

All of these are cheap to fix. **Fix F1–F5 before spending 4.4 GPU-hours on lab 7**; otherwise the lab measures known bugs.

How to reproduce:
```
cd agent_src/kestrel
PYTHONPATH=../../harness python runs/check_v15_breaks.py   # prints CONFIRMED per failure; after a fix: "fixed"
PYTHONPATH=../../harness python runs/check_v15.py          # the team's own checks still pass (unchanged code)
```

---

## A. Failure list, ranked by expected damage

Damage = games affected (of 16) × loss per game ÷ 16. All damage figures are GUESS, assuming:
- the hidden genre mix is 3 action/shooter, 2 platformer, 2 racing/dodge, 2 puzzle/grid, 2 turn-based, 2 strategy/TD, 2 idle/clicker and 1 one-button game;
- a typical v14 hidden-game score is about 0.17.

| # | Failure | Games | Loss/game | Hidden-mean damage | Evidence |
|---|---|---|---|---|---|
| F1 | Card says `turn_based` on a real-time game | 1–2 | 0.10–0.20 | 0.006–0.025 | code MEASURED (C1); model behaviour NOT TESTED |
| F2 | Judge: late credit, no-evidence reverts, one attempt vs best-of-many, winner never protected | 6–9 | 0.01–0.04 | 0.004–0.023 | MEASURED J1, J6, J7, J8, J11 |
| F3 | Skills: `''` keeps the last hold, refreshed for ever | 4–6 | 0.02–0.05 | 0.005–0.019 | MEASURED S1 |
| F4 | Judge bypasses the survival tournament's deferral | 2–3 | 0.03–0.10 | 0.004–0.019 | MEASURED J9 + smoke log lines 18–19, 22 |
| F5 | Step stalls: code gate 0.4–2.2 s per new CODE; looks traced inside controllers | 5–7 | 0.01–0.03 | 0.003–0.013 | MEASURED L5 |
| F6 | Judge mode flips on one drop; spending in cumulative games reverts better earners | 2–4 | 0.02–0.05 | 0.003–0.013 | MEASURED J4, J5 |
| F7 | Card reorders start/restart; drops the repeated `@button` tries | 0–1 | 0.10–0.20 | 0–0.013 | MEASURED C2, C3 |
| F8 | Looks: off-target box → never found; parser formats; only `player` seeds `me()` | 3–5 | 0.01–0.03 | 0.002–0.009 | MEASURED L1, L4; real boxes NOT TESTED |
| F9 | Extra output tokens (OBJECTS) and the t=0 card call | 8–16 | 0–0.005 | 0–0.005 | NOT TESTED |
| F10 | Young-code lock keeps a useless controller for 30 s | 3–6 | 0.003–0.01 | 0.001–0.004 | MEASURED Y1 |
| | **Total** | | | **0.027–0.141** | |

The detail for each failure follows, ordered by rank.

### F1. A real-time game called turn-based by the card (Card)

**Scenario.** The game is a real-time puzzle (match-3 with a timer, Hextris-like, physics puzzle) or a tower defence game. The model fills `turn_based: true`. The card prompt itself primes this: `card.py` CARD_SYSTEM line 24 says *"true if nothing happens until the player acts (**puzzles**, board/card games, roguelikes…)"*.

**Code path.** `core._card_tick` line 1808 sets `b.turn_based = True`. Then:
- `_decide` line 452 returns `("", "turns")` until the first coach reply (median 16.5 s, lab 6);
- `_brief_kernel` line 1140 `... or b.turn_based ...` never binds the brief-bound planner;
- `_maybe_act` stops the actor;
- the coach prompt now says `GAME CARD ... (turn-based)` (`_coach_text`). This nudges MODE to turns, where controllers never run (`_decide` turns branch), and the move queue plays a real-time game at one move per settle (up to 2 s).

**Evidence.** MEASURED (C1: `_decide` returns `('', 'turns')`). How often the model says this is NOT TESTED.

**Fix.**
1. Never take `turn_based` from text alone. Apply it only when pixels confirm it: after the starter has left the menu, no input for 1.5 s, and `g.delta < 0.004` on ≥ 6 of 8 steps (the game is still while we do nothing).
2. Reword the card prompt: "true only if NOTHING on screen moves or counts down while the player does nothing; puzzles with a timer or falling pieces are false".
3. Keep the card's `(turn-based)` out of `_coach_text` until it is confirmed.

**CPU test.**
- A synthetic game with a falling sprite, plus a stub card saying `turn_based: true` → `g.brief.turn_based` must stay False and `_decide` must not return `"turns"`.
- A static grid game with the same card → True.

### F2. The judge credits the wrong arm and does not protect the winner (Judge)

Five separate holes. Together they make the judge a "40 s each for the latest CODE" queue with noisy reverts.

**(a) Late credit.** MEASURED J1: a reading taken at t=15 while A played is credited to B (`B best=480, n=1`).
- `_poll_coach` line 1529 appends `(r["meta"]["t"], SCORE_NUM)`. That is the screenshot time, 10–31 s old.
- Line 1610 `self._offer(new_ctl)` then installs the new controller from the same reply.
- `_judge_tick` feeds the reading to `Judge.reading`, which credits `self.arms.get(self.key)` (judge.py line 65): the arm playing **now**, not at `t`.
- With 59% of replies carrying CODE, most new arms start with the old arm's score.

**Fix.** `Judge.play` appends `(t, key)` to a timeline. `reading(t, v)` credits the arm that played at `t`; readings older than the current arm's start go to the earlier arm, or are dropped.

**Test.** J1 must print "fixed": B's `n == 0`, A's best is 480.

**(b) No evidence = "worse".** MEASURED J11, J6.
- `_judge_tick` line 1847: `worse = m_old is not None and m_old > 0 and (m_new is None or m_new < keep * m_old)`.
- `mark()` is None when `n < 2`, or (rate mode) when there were < 15 s of play.
- J11: B, twice as good, read once by the coach in its 40 s trial → reverted.
- J6: in attempt mode the trial ends at `attempts > att0` (line 1841). B, installed 2 s before A's attempt died, got one reading → verdict → reverted.

**Fix.**
- `m_new is None` → extend the trial, up to 2 × `judge_trial_s`, and never call it worse.
- Count only attempts that **started** under the new arm: record `att_start_t ≥ install t`.

**Tests.** J11 and J6 must print "fixed".

**(c) One attempt against best-of-many.** MEASURED J7, Monte Carlo with exponential attempt scores. A challenger 1.5× better in mean is kept only **30%** of the time against an incumbent's best of 5 attempts.
- Code: `Judge.mark` returns `a["best"]`, a lifetime max.

**Fix.** Use the same statistic for both arms: the mean of the best 2 of the last 6 attempts (as `_fitness` does for the survival tournament), with ≥ 2 attempts for the challenger.

**Test.** J7: keep rate ≥ 70% for a 1.5× better challenger, and ≤ 20% for an equal one.

**(d) The winner never plays.** MEASURED J8: after B's trial, C (waiting) plays and A got 0 s.
- After a verdict, the same tick runs line 1855 `if g.judge_trial is None and g.ctl_next is not None ...: self._judge_offer(ctl)`.
- So a reverted-to incumbent is replaced at once by the waiting controller.
- With CODE on 59% of replies, something is nearly always waiting. v14's `ctl_hold` (protect a rising controller) is bypassed under the judge (`_offer` returns into `_judge_offer` first).

**Fix.** `g.judge_rest_until = g.t + judge_trial_s` after every verdict. Offer nothing before then; the incumbent plays at least 50% of the time.

**Test.** J8: A plays ≥ 40 s after the revert.

**(e) Misread filter gaps.** MEASURED J2, J3.
- judge.py line 52 `if med is not None and abs(med) > 10 and ...`. A misread as the **first** reading is never filtered: J2, best = 600155 for the rest of the game, so that arm wins every comparison.
- Scores ≤ 10 are never filtered: J3, a one-off 50 among 3–6 counts.

**Fix.** Accept a reading only when the next one agrees (within 2×, or the same digit count). Drop the `> 10` guard; use `max(1, …)`.

**Tests.** J2, J3.

### F3. Skills keep the last key held (Skills)

**Scenario.** A dodge, shooter or collect game, with a controller built on the prompt's own example `s.steer(s.see('coin'), s.all('enemy'))`. When no threat is near and no coin is seen, `steer` returns `''`.

**Code path.**
- `kernels.S._hold_dir` line 255 returns `''` when inside the dead zone.
- `away()` returns `''` when nothing is within the radius.
- `core._send` line 1926: an empty `cmd` keeps the open hold, and line 1932 re-sends it every `hold_refresh_s`.
- So the player keeps fleeing into a wall, or overshoots the target and oscillates.

**Evidence.** MEASURED S1: `''` after `hold ArrowLeft` → a `sequence` re-sending ArrowLeft.

**Fix.** Skills return **timed** holds (`hold K 250`, which `act.compile_ops` ends released). "Nothing applies" becomes `wait 50`, which compiles to an empty step = release (MEASURED).

**Test.** S1 → the action after `''` must not hold ArrowLeft.

**Also:**
- S2 MEASURED: with no movement keys in the brief, `_hold_dir` line 243 falls back to arrows. In a mouse-only game `toward()` holds ArrowRight. Fix: if `card.mouse` is aim/click/drag, return `move X Y` toward the target; else `''`.
- S3 MEASURED: `both("hold ArrowLeft","hold ArrowRight+Space","tap Space")` → `hold ArrowLeft+ArrowRight+Space`. Opposite keys are held together and the `tap` is silently dropped (line 304). Fix: the first argument wins per axis; a `tap` is appended as `; tap K`.

### F4. The survival tournament is bypassed (Judge × `_att_on`)

**Code path.**
- `_offer` defers a new controller to the next restart in survival games (`g.ctl_next = (ctl, first)`).
- `_judge_tick` line 1855 sees `ctl_next` with **no `_att_on()` guard** and calls `_judge_offer`, which installs it mid-attempt and starts a judge trial.

**Evidence.**
- MEASURED J9: deferred → installed after one tick, and a trial started.
- Also in `runs/v15_smoke/agent.log`, Off Line:
  - line 18 "tournament: the new controller takes over at the next restart";
  - line 19 "controller: field …" (immediately);
  - line 22 "judge: the new controller stays (147.0 vs None)".

**Wider reach.** The card makes this worse: `card.survival=True` sets `b.survival` (line 1810). That switches on `_att_on` **and** makes `_sensor_ok` trust the sensor without the coach's agreement (line 884 `(g.sense_agree or g.brief.survival)`). The model may say survival for any "survive as long as you can" game whose score is points.

**Fix.**
- Add `and not self._att_on()` to line 1855.
- Card survival sets a separate flag for `_att_on` only. Sensor trust stays on agreement.

**Test.** J9 must print "fixed".

### F5. Step stalls (Code gate, Looks)

**Code path.**
- `_try` → `_dry_run` (line 1757) runs on the **step path**: 3 trial calls + 8 recorded frames, each up to `MAX_CALL_S = 1.0` (kernels.py line 1918).
- Looks called inside a coach controller run under `sys.settrace` (`kernels._limited`), so every Python call in looks/vis is traced.

**Evidence.** MEASURED L5, on a 400×250 view with 6 named kinds:
- looks take 6.9 ms untraced but **72 ms (max 83)** inside a controller, against an 85 ms step budget;
- one gated CODE holds the step for **401 ms** (2.2 s on a noisy frame);
- `CodeController.slow` is counted (line 2075) and never used.
- Deepcopy of Looks: 0.5 ms (MEASURED, not the problem).

**Consequence.** CODE comes on 59% of replies, so a fast game gets a 0.4–2 s blind spot roughly every 20–30 s.

**Fix.**
1. Pre-compute `looks.all(k)` for every kind in `_perceive`, outside the tracer: about 7 ms, then cache hits.
2. Dry-run 4 frames with a 150 ms total cap. On the cap, stop and accept; do not reject.
3. Report `slow` to the coach.

**Test.** L5: traced step < 20 ms and the gate stall < 150 ms.

### F6. Wrong judge mode in cumulative games (Judge)

**Code path.**
- judge.py line 61: one reading below 30% of the previous → `attempt_over`.
- Line 87 `return "attempt" if self.resets >= 1 else "rate"`: one reset decides the mode for the rest of the game.

**Evidence.**
- MEASURED J4: 1000, 1100, 1250, **250** (a dropped digit), 1300 → attempt mode for good.
- MEASURED J5: money 600, then a purchase → 20. A new controller earning 12/s (A earned 10/s) reaches 500 in its trial. It is judged against A's peak of 600 and reverted.
- Idle, tower-defence and strategy games spend score-like currency all the time.

**Fix.**
- When the card has `per_attempt`, use it.
- Otherwise require 2 resets, each confirmed by a waiting screen (`_attempt_end`), not by a reading drop.
- In rate mode, count rises only (already done) and ignore drops.

**Tests.** J4, J5.

**Minimize games (J10, MEASURED).** A running timer makes `best` = the smallest reading = the start of an attempt (`fast` −0.5 vs `slow` −10; the finish times were 31 s vs 75 s). All marks are ≤ 0, so `worse` never fires: the judge is inert, not harmful. Fix: in min games, an attempt's value is the last reading before `attempt_over`, or turn the judge off for `direction == "min"`.

### F7. Card start/restart reorder (Card)

**Code path.** core.py lines 1815–1817:
- `rest = [s for s in … if s not in card["start"]]` removes **every** `@button`. MEASURED C3: `['tap Space','tap Enter','@button','click 500 500','@button','@button']` → `['@button','tap Space','tap Enter','click 500 500']`. Only one button candidate is tried instead of three.
- `b.restart = [card…] + list(b.restart)` puts the card's guess before the brief's own restart. MEASURED C2: `['click 500 500','tap r']`. The card call is text-only, so any `click X Y` it returns is invented.

**Fix.**
- Insert card entries **after** the brief's own, and keep the duplicates.
- Drop `click X Y` from card start/restart; keep only keys and `@button`.

**Tests.** C2, C3.

### F8. Looks finds nothing (Looks)

**Off-target box.** MEASURED L4: an 8 px sprite with a box shifted 8 px → `weak=True` → found 0/29. `looks._locate` line 169 `if look.weak: return []`, although the module docstring says weak kinds are "found by place and template only". VLM boxes on small sprites are often off by a sprite width (GUESS; real boxes NOT TESTED).

Fix:
- before learning, snap the box to the most distinct blob inside a 1.5× enlarged box;
- for weak kinds, search the 12×12 template in a window around the last place.

**Parser.** MEASURED L1, 5 of 6 plausible formats lost or misread:
- `player [590,640,650,700]` → nothing;
- `player x0=590 …` → nothing;
- `player at 590,640 to 650,700` → nothing;
- `the player 590 …` → name `the_player`;
- `player: 590 640 60 60` (x y w h) → box (60,60,590,640), a 53%-wide box that the 0.4 area limit accepts.

Fix:
- accept brackets and `x0=`;
- strip articles;
- read w/h when the second pair is smaller than the first;
- show one exact example line in `_OBJECTS`.

**Name mismatch.** `kernels.S.me` line 217 falls back to `self.looks.see("player")` only. `_coach_text` line 1471 asks the coach to box the card's names ("Still to box in OBJECTS: frog, car"). If the coach follows the card, `me()` is never seeded. Fix: alias the first OBJECTS name (or `card.objects[0]`) to `player`.

**Same palette and decorations.** Not reproduced: L2 57/59 and L3 54/59 frames found. The tracker is fine there.

**Your own check 7.** At its end it prints `player: not found; enemy: not found; coin: not found`. Add a found-rate log (see C) before trusting looks.

### F9. Load (NOT TESTED)

- MAXREQ is 3 (`CFG["MAXREQ"]`). At t=0 the card, coach and actor fit. The sensor starts only after the first SCORE_BOX. So no 4th-lane queue (GUESS from code).
- Costs:
  - the card's prefill runs next to the first look;
  - OBJECTS adds about 60 output tokens per reply.
- Expected effect: +0.3–1 s per reply (GUESS).
- The first coach request is sent in the same step as the card request (`_step` order: `_card_tick`, then `_maybe_ask`). So **the first look never sees the card**: smoke log line 7 (card) prints before line 8 (first look, age 3.2 s).
- Measure all of this in lab 7 (C, checks 2 and 8).

### F10. Young-code lock (Code gate)

**Code path.** `_poll_coach` line 1574 refuses new CODE for 30 s when the controller in play has `errors == 0`. A controller that returns `''` every step qualifies.

**Evidence.** MEASURED Y1.

**Side effect.** A judge revert re-installs with `origin="coach"`, which resets `code_t`. The reverted controller becomes "young" again.

**Fix.**
- Require that the controller sent a non-empty command on ≥ 50% of its steps.
- Do not reset `code_t` on a revert.

**Move queue (no regression found).**
- In camera-follow games, each move jumps the 16×16 signature, so the queue stops after one move and asks the coach. That is v14's one-move-per-reply, no worse (GUESS).
- It only touches real-time games through F1.

---

## B. Bugs (quoted)

| # | File:function, line | Line | What is wrong |
|---|---|---|---|
| B1 | core.py `_judge_tick` 1855 | `if g.judge_trial is None and g.ctl_next is not None and not (j.record_run() and …):` | no `_att_on()` guard: survival deferral bypassed (F4) |
| B2 | core.py `_poll_coach` 1529 + 1610; judge.py `reading` 65 | `g.scores.append((r["meta"]["t"], …))` … `self._offer(new_ctl)`; `a = self.arms.get(self.key)` | reading credited to the arm playing at arrival, not at `t` (F2a) |
| B3 | core.py `_judge_tick` 1847 | `worse = … (m_new is None or m_new < keep * m_old)` | no evidence counts as worse; `m_old > 0` never true in min games |
| B4 | core.py `_judge_tick` 1855 (after a verdict) | same line | the waiting controller is installed in the verdict's own tick (F2d) |
| B5 | judge.py `reading` 52 | `if med is not None and abs(med) > 10 and …` | first reading and scores ≤ 10 unfiltered |
| B6 | judge.py `reading` 61, `mode` 87 | `abs(v) < 0.3 * abs(prev) … self.attempt_over(t)`; `return "attempt" if self.resets >= 1` | one unconfirmed drop sets the mode for good |
| B7 | judge.py `mark` | `return a["best"]` | lifetime max vs a one-attempt challenger (F2c) |
| B8 | core.py `_judge_tick` 1841 | `j.arms.get(new, {}).get("attempts", 0) > att0` | counts an attempt the new arm did not start |
| B9 | looks.py `_locate` 169 | `if look.weak: return []` | contradicts the module docstring; weak kinds are never found |
| B10 | looks.py `_NAME_RE` | name `[A-Za-z_][A-Za-z0-9_\- ]{0,24}?` then 4 numbers | brackets and `x0=` lost; `the player` → `the_player`; x y w h read as corners |
| B11 | kernels.py `S.me` 217 | `self.looks.see("player")` | only the literal name `player` seeds the tracker |
| B12 | kernels.py `S._hold_dir` 243, 255 | `k = self.keys or {…arrows…}`; `… if keys else ""` | arrows in mouse games; `''` = keep the hold (F3) |
| B13 | kernels.py `S.both` 304 | `if not c.startswith("hold "): continue` | taps dropped; opposite keys merged |
| B14 | core.py `_card_tick` 1815–1817 | `rest = [s for s … if s not in card["start"]]`; `b.restart = [card…] + …` | `@button` repeats removed; card before brief |
| B15 | core.py `_card_tick` 1808, 1810 | `b.turn_based = True`, `b.survival = True` | also switches off the brief planner and actor (1140) and changes sensor trust (884) |
| B16 | core.py `_card_tick` | `g.card_asked = True` before any reply | a single failed card call (timeout, 503 at warm-up) is never retried |
| B17 | kernels.py `CodeController._call` 2075 | `self.slow += 1` | counted, never read |
| B18 | core.py `_dry_run` | `out = ctl.step(probe)` on old frames | the controller's module-level state (e.g. `last = {}`) carries stale-frame values into live play (GUESS; no case seen) |

**Checked and fine.**
- State is reset per game: `Game` holds looks, judge, card and rec, and `Card.new_game` bumps the generation.
- The card thread sets `_busy=False` under the lock.
- The deepcopy is cheap.
- The judge's `play()` is idempotent per key.

---

## C. Lab 7 review

**Is it the right test?** It is right as a mechanism check with the real model. It is wrong as a decision test.
- **Arms:** base = v15, v14, v15b (= v15: `use_card=true` is already on) and v14b. The v14 arms switch off all six new parts **and** the sensor, which matches the v14 notebook (`use_score_sensor: False`). Good.
- **Power:** identical code differs by 0.03–0.07 in pool mean. With 2 runs per side, only a mean difference ≥ about 0.07 is visible. The expected v15 effect is smaller than that (GUESS). **Decide from the log checks below and a per-game paired sign test, not from the mean.**
- **Run it after F1–F5.** As is, it will measure F1–F5. The smoke log already shows F4.
- **Attribution:** all-on vs all-off cannot tell which part hurt. Better arms (same 4.4 GPU-hours):
  - **A** v15-fixed;
  - **B** v15-fixed with `use_judge=false`;
  - **C** v14;
  - **D** v15-fixed again (the noise pair).
- **Game coverage:**
  - Good: Asteroid Capitalist (cumulative with spending: tests F6), Off Line (survival: tests F4), Blarglike (queue).
  - Missing: a minimize-metric game, a real-time puzzle (tests F1: Hextris is in the pool, so read its card line), and a second turn-based game.
  - 5 minutes understates the judge's late-game value; acceptable.

**Read-out.** `runs/lab7_readout.py <arm>/agent.log --v14 <v14>/agent.log --games <POOL_GAMES in order> --turn blarglike --survival off_line` prints PASS/FAIL. On the smoke log it already flags F4 (MEASURED).

| # | Part | Grep (log text the code writes) | Pass | Fail |
|---|---|---|---|---|
| 1 | Card | `card \(([0-9.]+)s\)` and `card: none` | card in ≥ 10/11 games, median ≤ 3 s | any real-time game with `(turn-based)`; Off Line without `time survived` |
| 2 | First look | `coach \(([0-9.]+)s, age .*first look` | v15 median ≤ v14 + 3 s | more |
| 3 | Looks | `looks: player .* learned\|confirmed\|relearned`, `weak` | player boxed in ≥ 70% of real-time games; weak ≤ 25%; relearned ≤ 50% of re-boxes | below |
| 3b | Looks found-rate | **add** a log line every 30 s: `looks: found player NN% enemy NN%` (steps while playing) | player ≥ 60% in ≥ half the games | below: skills are blind |
| 4 | Skills | **add** to `_install`: `controller: code uses s.toward,s.see …` (regex on the source) | ≥ 30% of coach CODE uses a skill or `s.see/s.all` | < 10%: the prompt part is dead weight |
| 5 | Code gate | `code rejected: .*dry run\|frame from`, `code gate: new CODE refused`, `controller stopped:` | dry-run rejections ≤ 25% of `CODE=yes`; ≤ 3 young refusals per game; `controller stopped` ≤ 0.5× the v14 arm | above |
| 6 | Judge | `judge: the new controller stays`, `back to it` | reverts 10–60% of verdicts; no `back to it` followed by 2 `controller:` lines in 3 lines; no `judge:` line in Off Line | 0 verdicts (inert) or > 60% reverts (frozen) |
| 7 | Survival | `takes over at the next restart` followed by `controller:` | 0 | ≥ 1 (F4) |
| 8 | Queue | `queue: N moves:`, `queue: N of M moves made`, `changed nothing, twice` | Blarglike ≥ 10 plans, ≥ 2 moves made per plan, ≤ 30% no-op stops | any `queue:` in a real-time game |
| 9 | Load | `sensor: .* \(([0-9.]+)s;`, `coach \(([0-9.]+)s, age` | sensor median ≤ 0.30 s (lab 6: 0.14–0.17); coach median ≤ 1.2× v14 | above |
| 10 | Safety | `step error` | 0 | any |

**Keep or drop each part (with ±0.05 noise).**
- Keep a part if its mechanism rows pass, **and** in the paired games it touches (e.g. the judge in non-survival games with readings) v15 ≥ v14 in at least as many games as it is below.
- Drop or switch off a part whose mechanism fails, whatever the mean says.

---

## D. What a top-1% generalist would still have that v15 lacks

Only items that work on unseen games. Gains are GUESS (hidden mean); cost is in days.

| # | Piece | What, concretely | Gain | Cost |
|---|---|---|---|---|
| D1 | CPU score reader, self-taught | The sensor's own readings label glyph crops; a per-game digit template set reads the box every step on CPU. This gives the judge 5 readings/s instead of 1 per 10–30 s, with no lag, which fixes F2a/F2b at the root. | +0.01–0.03 | 2 |
| D2 | Key probe at t=0 | 3–5 s after start: tap each brief key (and arrows/WASD/Space if none) for 200 ms and measure what moves. That yields a key→direction map and the player by agency, before the coach. It fixes wrong or empty brief keys (S2) and gives `me()` without OBJECTS. | +0.01–0.02 | 1 |
| D3 | Fast perception reply | A no-thinking image call (1–2 s) that returns STATE, SCORE, SCORE_BOX and OBJECTS only. The thinking coach then does strategy. First useful boxes at about 2 s instead of 16.5 s; the coach's boxes stop costing tokens. | +0.01–0.02 | 1 |
| D4 | Generic policy bandit before the coach | 5–6 cheap policies: hold the action key; random walk with persistence; dodge everything moving; click new things; spam the main key; idle. 10 s each, ranked by score or survival. This beats the floor in games where the coach is slow or wrong. | +0.01–0.03 | 1–2 |
| D5 | Death memory | At each attempt end, store the last 2 s of frames plus the inputs. The coach gets "the last 3 deaths: player at X, touched red thing at Y", as text and a crop, so fixes target what ends attempts instead of rewriting. | +0.005–0.015 | 1 |
| D6 | Pixel check of turn-basedness and game-over | "Nothing moves while idle" (F1 fix), and "screen equal to a known waiting screen" — as CPU facts the card and coach are told, not asked. | protects F1 | 0.5 |
| D7 | Exploit share | The judge's winner plays ≥ 50% of the time; challengers get bounded trials (F2d fix, generalised to an explore budget). | protects F2 | 0.5 |

**Order of work.**
1. F1–F5 fixes, with `check_v15_breaks.py` turning green (1–2 days).
2. Lab 7 with the arms above.
3. D2 + D3 (2 days).
4. D1 (2 days).

v15 still has nothing that reads its own score without the model. Until it does (D1), every judge decision rests on 1–4 coach readings per trial, which is why F2 is structural and not just a set of bugs.
