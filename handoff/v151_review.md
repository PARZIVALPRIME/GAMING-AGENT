# v15.1 review: decide, diagnose, plan

Scope: `gga_handoff_v15_1.zip` (code at v15.1, `b866358`), `logs/lab7-v15-partial.log`, and the earlier audits. I ran every CPU check on one CPU. The new checks are in `runs/check_v151_review.py` (L2–L6) and `runs/check_v151_offline.py` (L1, plus a part-by-part ablation). Tags: **MEASURED** (I ran it), **GUESS**, **NOT TESTED**.

---

## A. Decision: option 2. Go back to v14 and stop building on v15.

**Submit v14 behaviour, which is the v15.1 code with every v15 switch off.** In `make_lab.py` this is the arm `v14`. `check_v15.py` checks that the prompt is unchanged when the switches are off (MEASURED: it passes). Build only two new things on top: the patient-player lane and the clicker loop (section D). Each must earn its place on its own class of games.

What happens to each v15 part:

| Part | Verdict | Reason |
|---|---|---|
| `use_looks` | **Off; delete from the roadmap** | The only v15 part that changes how the brief-bound planner plays in a survival game. In my simulation, v15 without looks matched v14 seed for seed. With looks: best −7%, mean attempt −15% (L1, MEASURED). It costs CPU per step, and the public study saw no gain from "looks" (B19). |
| `use_skills` | **Off; delete** | It only helps the coach's code, and nothing measured shows that code got better. It adds about 400 prompt tokens with looks (L5). |
| `use_code_gate` | **Off; delete** | It drops the coach's fixes instead of queueing them (L3) and rejects good controllers because of frames from a death screen (L6). Both MEASURED. |
| `use_judge` / `use_judge_fix2` | **Off. Keep the code, but use it only for "best-of-run" play late in the game (D3)** | It starves new controllers: 30 offered, 5–8 ever play (N5, MEASURED). The public study shows that controller selection does not move the board (B13). |
| `use_score_sensor` | **Off** | It uses a server slot about every 0.8 s in any game whose number keeps changing (L4). Nothing downstream that we keep uses it. |
| `use_card` | **Off for now; keep only `score.direction` and `turn_based` as inputs to the patient lane** | Its `gate_words` can switch on the one-button jump prompt in a steering game (L2). Its other effects are small. |
| `use_move_queue` | **Keep, off by default; it is part of the patient lane** | It is the only way to play several moves per coach reply. Blarglike was flat with it (0.006 vs 0.003), but the lane, not the queue on its own, is what gets tested. |

**Why this choice, in numbers**
- **The lab.** Over the 3 scored games, v15 averaged 0.093 and v14 0.196. v14 beat every v15 run on Asteroid Capitalist (v15 played it twice) and on Off Line (v15 played it once); Blarglike is tied at about 0. This is weak evidence (one run per arm; noise up to 0.6 on one game). But the prior points the same way: 63 public submissions of this design family have sd 0.019 and no version is measurably better. A layer of machinery that has shown no gain has to prove itself, and v15 has not.
- **The simulation.** In the one setting where I could isolate cause and effect (an Off-Line-like game, the coach sending no controllers), v15 is worse only because of looks.
- **v14 is also our best measured agent:** public 0.356, with sister builds at 0.374–0.392.

**Probability that this path reaches public 0.45 by 1 March: about 3–5% (GUESS).**
- 0.45 public means 0.267 on the hidden games. We are at about 0.18.
- What I think is reachable: hidden 0.20–0.23, so **public 0.40–0.42**, plus the luck of the better of two final picks.
- To get to 0.45, the slow-model-friendly games would have to go from about 0.4 to about 0.75. That is about 4.5 of the 16 private games: 4.5 × 0.35 / 16 = **+0.10 hidden**.
- That is the patient lane working close to human level on turn-based, puzzle, menu and idle games. Nothing on the real-time side can deliver it. The benchmark shows even the strongest models average ≤ 0.14 on the other 23 of 32 games (previous audit).

---

## B. Why v15 lost

**First, how much the lab can tell us.**
- Asteroid Capitalist: v14 0.363, v15 0.160 and 0.269.
- Off Line: v14 0.222, v15 0.114.

With per-game noise up to 0.6 between identical runs, neither gap is significant on its own (GUESS-level inference from MEASURED noise). Below is what in the code *can* produce such gaps, ranked by expected damage to the hidden mean.

| # | Mechanism | Games hurt | Evidence | CPU check |
|---|---|---|---|---|
| 1 | **The tracker took over the player position from the brief planner.** `kernels.S.me()`: when agency has no player, it returns the coach's box (`self.looks.see(player)`) and calls `seed_me()`. That sets `_me_xy`, and `_learn_agency()` returns early when `_me_xy is not None`, so agency stops looking until the tracker loses the blob (after 10 ghost looks). Every death calls `lose_me()` (`core._perceive`: `delta > 0.12`), so this repeats every attempt. The brief-bound `FieldKernel` (Off Line's best arm: 15–18 s attempts against 4 s for coach code) steers by that blob. | Survival and dodge games with a brief planner: about 2–3 of 16 | **MEASURED (simulation):** v14 best 125.2 / mean attempt 57.4. v15 116.0 / 48.5. v15 without looks 125.2 / 57.4, identical to v14 on all 6 seeds. v15 without the card 112.3 / 49.6, still bad. So looks is the cause. | `check_v151_offline.py --ablate` |
| 2 | **Lab 7 decisions were late (fixed in v15.1).** `looks._template_search` took about 130 ms per weak kind. | Every real-time game | MEASURED by the team (8% late, p95 150 ms on Asteroid) | `runs/prof_step.py` |
| 3 | **Fewer controllers play.** The judge makes new code wait for a trial or for the winner's turn, and a newer one replaces a waiting one (`core._judge_offer`; `_judge_tick` sets `judge_rest_until = t + 40`). Asteroid is not a survival game, so the judge is in charge there. v14 installs the newest at once. | Live games where the coach's code is the scorer: about 3–4 of 16 | MEASURED: N5, 30 offered, 5–8 play | `check_v15b_audit.py` N5 |
| 4 | **Young-code protection drops fixes.** In `core._poll_coach`, `young` → no `_offer`, nothing queued, and the coach is told "Reply CODE: keep". In survival games v14 would queue the fix for the next attempt. | Survival and live games | **MEASURED:** v14 keeps the new code queued; with the gate it is lost | `check_v151_review.py` L3 |
| 5 | **The dry run uses frames from a death screen.** `_perceive` records `g.rec` while `phase == "play"`, which still includes the 1–2.5 s of a game-over screen before the starter reacts. `_dry_run` uses `g.rec[-4:]`. Code that reads the scene (`s.find('green')[0]`) crashes on all 4 frames and is rejected. Coach asks are often triggered by game-over events, so this case is common. | Survival games with frequent deaths | **MEASURED:** accepted without the gate, rejected with it | L6 |
| 6 | **A bigger prompt and a shared server.** `build_system` grows from 6,349 to 8,004 characters (+~413 tokens per call), and the reply must also include `OBJECTS` and `SCORE_BOX`. The sensor asks about every 0.8 s whenever the number in the box changes (Off Line's counter changes every step), on 3 slots shared with the coach and the actor. Effect on the coach's reply time: **NOT TESTED.** Lab 7 logged no reply times. | All games | Size MEASURED (L5); latency GUESS: +1–3 s per reply | L5, L4 |
| 7 | **The card can switch on the jump kernel in a steering game.** `card.gate_words` with `family == "runner"` adds "runner jump" → `build_system` inserts `_JUMP_LINE` and `_RUNNER_JUMP` ("KERNEL jump at once"). Off Line's brief alone does not open them. Space is also Off Line's restart key. With `kernel_trial_s = 45` in the lab config, a kernel the coach binds is protected for 45 s. | Endless steering or dodging games the card calls "runner": about 1 of 16 | Mechanism MEASURED (L2). What family the real card gave Off Line is NOT TESTED. | L2 |
| 8 | **The sensor is trusted with no check in survival games.** `_sensor_ok()` accepts `sense_agree or brief.survival`, so any number that keeps changing in the coach's box (a timer, health) is believed. It feeds `g.scores`, `_tournament()` (before 2 attempts) and `_rising()`, which drives `_stick()`. | Survival games | MEASURED: true with `sense_agree = False` (L4); effect on play GUESS: small | L4 |

**Asteroid Capitalist beyond latency (GUESS, ranked):**
1. Items 3 and 4 together. Asteroid scores through the coach's aim-and-fire code, and v15 lets fewer of those controllers play and tells the coach to stop rewriting. The judge's "did worse, the earlier one plays again" note adds to this.
2. Item 1 in another form. v14's `FieldKernel` with `aim`/`fire: mouse` shoots "what moves and is not us". In a game where the camera follows the ship, agency finds no player, so the kernel stays put and shoots. With looks, the coach's "ship" box gives it a player, and it starts moving by its plan.
3. Item 6.

**Off Line (GUESS, ranked):** 1, then 5 and 4, then 7. Items 3 and 8 do not apply, because the attempt tournament is in charge in survival games.

**The tracker guard.**
- Switch `use_looks_seed_guard`, off by default: the coach's player box is used only once it moves the way the keys say. Otherwise `me()` gives v14's answer.
- Simulation result, MEASURED: best of run 126.7 (v14 125.2, v15 116.0). Mean attempt 51.5, still below v14's 57.4. With a wrong box the guard changes nothing (121.8 vs 123.7).
- So it repairs part of item 1, not all of it. **My advice is still to turn looks off, not to tune it.**

---

## C. Other issues, ranked by damage

| # | Where | Issue | Tag |
|---|---|---|---|
| C1 | `judge` + `core._judge_tick` / `_judge_offer` | N5 starvation still present. With `use_judge_fix2` the rest period is cleared only when *neither* arm has a mark (`m_new is None and m_old is None`). In scored games one mark is enough to block. A newer controller replaces a waiting one without ever playing. | MEASURED (N5) |
| C2 | `core._poll_coach` young gate vs `core._late_controller` | Inconsistent. A stale reply's code (`_late_controller` → `_try` → `_offer`) skips the young gate, but a fresh reply's code is refused. So a *staler* controller can replace a young one that a fresher one could not. | MEASURED by reading; GUESS on frequency |
| C3 | `core._dry_run` | Death-screen frames (L6). A frame filter on `g.frozen_s == 0` or `delta > 0.0015` would help, but the gate should be removed anyway. `deepcopy(g.looks)` plus up to 4 × `warm()` (12 ms budget each) runs on the step path, inside the 150 ms cap. That is about 1 late step per coach controller (~1% of decisions). | L6 MEASURED; cost GUESS |
| C4 | `looks.warm` stale budget | Kinds past the 12 ms budget get `_stale()` results: last matches moved by `look.v`. But `teach()` sets `look.v = (0, 0)`, so a stale enemy right after a new box does not move. Stale blobs are built without `rgb`, so their `name` is "black". If `S.me()` seeds from one, "black" joins `_me_names` (harmless only while `use_colour_lock` is off). With 6 kinds, any one kind can be stale for several steps in a row. | GUESS (from code) |
| C5 | `looks._locate` shape fallback | `mask.mean() > 0.25 and n0 < 0.05·size` → `_template_search` near `expect`. It returns at most one match, so `s.all('platform')` or `s.all('coin')` for a common-coloured kind loses every other instance. It also searches only near the expected position, so it fails under camera scroll. | GUESS (from code) |
| C6 | `core._card_tick` | `card["move"]` is applied after the brief kernel may already have been built (`_explore` builds it on the first call), so the effect depends on timing. `card["restart"]` is appended to `brief.restart` and to the unstick list without being checked against the screen. | GUESS |
| C7 | Lab tooling | Lab 7 ran each arm through all of its games before the next arm started, and the logs sit in `lab_runs/<tag>` until the end. A run stopped by hand loses the pairs and the logs. The jam loop passes `log_path`; the pool loop does not need to (`run_eval` writes `out/agent.log`). But nothing reached the cell output before the stop. | MEASURED (lab 7 lost them) |

---

## D. Better ideas, ranked (gain in hidden mean)

Lab capacity (MEASURED inputs, computed): per-game paired sd is about 0.17, so detecting a gain at 80% power needs:
- +0.03: 252 game pairs
- +0.08: 36 game pairs
- +0.10: 23 game pairs

A 4-hour lab with two arms at 5 minutes per game gives 24 pairs per day. **So only changes worth ≥ +0.08 on a targeted class can be decided in one lab.** Build only those.

| # | Idea | Concretely | Why it works on unseen games | Gain (hidden) and arithmetic | Cost | Test without a submission |
|---|---|---|---|---|---|---|
| D1 | **Patient player** for games that wait | `patient.py`. Turned on when `_turns_check` confirms that the screen waits. Short prompt with no CODE or KERNEL docs. Thinking on. ACT lists of up to 8 moves through `turnq.MoveQueue`. A running `RULES` memory carried between replies. All 3 server slots go to it (actor and sensor off). Slot 2 samples a second plan at temperature 0.7; when the two plans disagree on the first move, slot 3 is asked to choose. | A game that waits charges only clock time for slow thinking. Moves per minute is the limit today: about 1 move per 12–16 s reply. Benchmark: these games are a large part of what a slow model can score. | About 2.5 of 16 private games are turn-based or puzzle. Lifting them from about 0.30 to 0.55–0.70 → 2.5 × 0.25–0.40 / 16 = **+0.04 to +0.06** | 5 days | Lab on turn-based jam and practice-pack games: v14 vs v14+patient, ≥ 24 pairs. Keep if the class mean gains ≥ +0.10. |
| D2 | **Clicker / idle CPU loop** | `clicker.py`. When the card or brief says clicker, idle or incremental, or a click on a region raises the number in the coach's `SCORE_BOX`: click at 5–10 Hz with `clicks X Y N` sequences, and every 15 s click the button whose region changed most after earlier clicks (buy). | No model is needed in the loop. Idle games pay for clicks per minute, and the coach clicks about 4 times a minute. | About 1 of 16 games, 0.2 → 0.6 → **+0.025** | 3 days | CPU-only lab with `use_llm=false` on clicker jam games: several in parallel, no GPU |
| D3 | **Best-of-run play late** | From minute 7: play again the arm with the best attempt mark (`judge.best`, the judge used only here). New coach code waits. | The harness keeps the best reading, and a late new controller rarely beats an established one. | **+0.005 to +0.01** | 1 day | Simulation like `check_v151_offline` with a coach that writes controllers of random quality |
| D4 | **Key probe at t=0** | In the first 3 s, before the coach's first reply (16.5 s median): tap each brief key and the arrows, Space and Enter, and record `vis.change`. Feed "keys that did something" into the first coach ask and into `dead_keys`. | Generic, and saves the coach's first round trip on wrong keys. | **+0.005** | 1 day | CPU: existing smoke runs plus the jam set, blind |
| D5 | **Use the 90 s limit** | In patient mode, block on the reply instead of polling: the agent sends `wait`/`skip` while the model thinks. | Only where the game waits. Folded into D1. | in D1 | — | — |
| D6 | **Rejected** | A smaller second model (nothing measured shows that perception speed is our bottleneck; the score is), death memory (+<0.005), search over `sequence` for grid games (needs a simulator we do not have; D1 covers it), the CPU digit reader (useful only to a judge we are switching off). | | | | |

Total if D1–D4 all land: about +0.08 hidden → about 0.26 → public about 0.445. **Realistic** (half of each, given the noise): about +0.04 → public about 0.415.

---

## E. 14-day plan (from 29 Dec 2026)

**Rules**
- **Labs:** interleave games and arms with the new `make_lab.py --interleave` (ABBA order, a log digest printed after every run, scores appended to `paired.jsonl` as they come). Run the lab as a committed run ("Save & Run All") so a stop keeps the output.
- **Keep a change only if** it wins ≥ 70% of game pairs AND gains ≥ +0.08 on its target class, after ≥ 20 pairs. Otherwise drop it.
- **Leaderboard:** a single submission's sd is about 0.022, and the SE of a difference between two 3-submission means is 0.018. Promote a candidate only if its mean over 3 submissions beats the incumbent's by ≥ 0.035.
- **Practice games:** `alexchilton/gga-open-jam-games-test-set` (8 games already wired up in the notebook). Also consider the 14-game `teddybrown414/gga-practice-pack` (NOT TESTED by me). Split both by class: waits / real-time / idle.

| Day | Build (CPU) | Lab (about 4 h GPU) | Submit |
|---|---|---|---|
| 1 (29 Dec) | Freeze v14b = v15.1 with all v15 switches off. Wire `--interleave` into the lab. | v14b vs v15.1-all-on, 8 jam games + 3 samples blind, 3 min, interleaved: about 22 pairs. Purpose: settle "v15 lost" with real pairs and read coach reply times (B6). | v14b (baseline submission 1 of 3) |
| 2 | Start D1 (`patient.py`, prompt) | — (CPU smoke run) | v14b (2/3) |
| 3 | D1: queue and slot use | — | v14b (3/3) → baseline mean |
| 4 | D1 finished; D4 key probe | v14b vs v14b+patient, waiting jam/practice games only, 5 min, about 20 pairs | v14b+D4 if CPU-clean |
| 5 | D1 fixes from the logs | Repeat day 4 (to ≥ 40 pairs) | — |
| 6 | D2 clicker (CPU lab in parallel, no GPU) | Keep/drop D1 on the 40 pairs | v14b+D1 (if kept) |
| 7 | D2 | CPU only | v14b+D1 (2/3) |
| 8 | D3 best-of-run | v14b+D1 vs v14b+D1+D2 on idle and mixed games | v14b+D1 (3/3) → compare with baseline |
| 9 | Fixes | v14b+D1+D2 vs +D3, real-time games | v14b+D1+D2 |
| 10 | — | Full pool, best candidate vs v14b, interleaved | v14b+D1+D2 (2/3) |
| 11 | Clean-up; delete looks, skills, code gate and sensor from the submission path | — | (3/3) |
| 12 | — | Spare repeat of whichever verdict is closest | Candidate C |
| 13 | — | — | C (2/3) |
| 14 | Write down the 2 finals rule: the best 3-submission mean, plus v14b as the safe pick | — | C (3/3) |

**What to read in each lab log**
- `coach (Xs` gives reply time: p50 ≤ 18 s in every arm.
- `queue:` shows the number of moves played per reply: target ≥ 3 in patient games.
- `patient:` lines must appear only in games where the screen waits.
- `step error` must be 0.
- `on_time` in the summary must be ≥ 99%.

---

## F. Code in this package (all switches off by default)

- **`kernels.py` + `cfg.py`: `use_looks_seed_guard`.** `S.me()` takes the coach's player box only when `_moves_with_keys()` (the agency test) holds; otherwise it gives v14's answer (None until agency finds the player). `check_v15.py` and `check_looks.py` pass with it on and off (MEASURED).
- **`make_lab.py`: `--interleave`.** One `run_eval` per (arm, game) in ABBA order. It merges into the same `RESULTS` and `lab_runs/<tag>/agent.log` layout the later cells read, prints a digest per run, and appends to `paired.jsonl`. The generated cell parses (MEASURED); it has not run on Kaggle (NOT TESTED).
- **`runs/check_v151_review.py`:** L2–L6, 5 of 5 CONFIRMED.
- **`runs/check_v151_offline.py`:** the Off-Line-like whole-agent simulation and the ablation (`--ablate`, `--arm`).

The patch is `patch/v151_review.diff`. Originals are in the zip from the team; nothing else was changed.
