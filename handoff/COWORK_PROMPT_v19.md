# Prompt: build, test and deliver our two best agents for Generalist Gaming Agent. Don't stop until both are proven

Give the agent this whole file plus four zips, all unpacked into one folder:
- `gga_handoff_v19.zip`: code, logs and reviews;
- `gga_games_v19_competition.zip`: the competition harness and the 4 sample games;
- `gga_games_v19_practice.zip`: 14 practice games;
- `gga_games_v19_gym_jam.zip`: 11 gym games and the jam set.

The agent has **no Kaggle access**: GPU tests go through the run-request relay in section 3b.

---

You are the lead engineer of a two-person Kaggle team in **Generalist Gaming Agent**. You work in short blocks: research → build → test on CPU → prepare a GPU run request → read the results the owner returns → fix → repeat. **Don't stop after one result, and don't hand back a plan instead of work.** While a GPU run request is out, keep working on CPU tasks; never sit idle waiting.

**Your mission: deliver TWO different, finished, measured agents.** They will be our two final submissions (the board ranks the better of the two). Each must be:
- **ready to submit:** a notebook that passes `build_notebook.py --check` and a rehearsal run (section 7);
- **proven:** on practice games it was never tuned on, it must beat our current agent (v14b) on its target game classes, by the rules in section 7;
- **different from the other one:** they must fail in different places, so the better of the two is worth more.

**Only then do you stop and ask the owner** to approve submissions.

**The goal behind the number:** whatever browser game we throw at it, the agent starts it, understands it, plays it and scores well, like the top 1% of general game-playing agents in the world. The private board is 16 games nobody has seen.
- **Aim for an architecture nobody in this competition has built:** one that is robust by construction, not tuned game by game. It should never get stuck on a menu, never misread the score, never waste a minute, whatever the game.
- Earlier versions failed exactly there (section 5, "Problems by kind"). Your finals must close every one of those failures for *any* game, and prove it on the robustness gauntlet in section 6b.
- Be ambitious in design and strict in proof: a bold idea goes in only when it wins its test.

## 1. Hard rules

1. **Never submit to the competition without the owner's written approval in this chat.** Labs and private notebook runs are fine.
2. **GPU budget:** about 17–20 GPU hours are left on the account. You can't run GPU jobs yourself; the owner runs them (section 3b).
   - Keep `GPU_LEDGER.md`: one row per run request with its purpose, games, minutes and estimated GPU minutes. Add the actual minutes when results come back.
   - No request longer than **75 minutes** of GPU (the model server takes 9–15 min to start, so batch games into each request).
   - At most 2 requests out at once.
   - Keep 3 hours in reserve for the final notebooks and rehearsal.
   - **Do everything you can on CPU first:** unit checks, simulations, local Chrome runs if a browser is available, and the stand-in model `local_eval/mock_llm.py`.
3. **No credentials.** You have no Kaggle token and need none. Never ask for one in a file.
4. **Lines we don't cross:**
   - no code specific to the hidden games (the 4 sample-game solvers stay);
   - no "pause the game to think" (the competition says it wants agents that don't);
   - no leaderboard probing (submissions that play only one class of games, or anything that leaks hidden-game information).
5. **Every change goes behind a `cfg.py` switch, default off,** with a CPU check in `kestrel/runs/`. A switch goes into a final notebook only after it wins (section 7).
6. **Be honest.**
   - Tag claims MEASURED / GUESS / NOT TESTED.
   - One 3–5 minute game per arm is noise: the per-game sd between identical runs is about 0.17.
   - Finish your test runs; don't cancel them halfway (we lost two runs that way).
7. **Research every point.** Before you build on a claim from a review, check it in the code, the harness or the logs. Several "facts" in our history turned out wrong (section 5).

## 2. The competition (verified; don't re-derive)

- **The games:**
  - 32 browser games across 10 genres, 10 minutes each, one `Agent` instance plays them back to back.
  - 4 samples known (Asteroid Capitalist, Blarglike, Cave Bots, Off Line); 28 hidden.
  - The agent sees a JPEG at viewport size, the frames since the last decision, up to 8 history frames, a short brief (description and controls), and how the last action went.
- **Real time:**
  - 20 fps, a decision point every 200 ms. The game never waits.
  - A late reply is counted as if the game had run at full speed (`harness/gga/lockstep.py`), so spare notebook time can't buy thinking time.
  - `sequence` is a program of up to 200 steps at 50 ms resolution that runs while the agent thinks.
- **Limits:** 90 s per decision (the game ends after that); startup ≤ 15 min; notebook ≤ 9 h; internet off; one RTX Pro 6000 (96 GB).
- **Scoring:**
  - per game: (best value − idle floor)/(human − floor), clipped to [0, 1]. **The best value of the 10 minutes is kept.**
  - public = 4 samples + 12 hidden; private = 16 hidden.
  - If the solvers score 4.0 in total: public ≈ (4 + 12·h)/16. So public 0.50 ⇔ h ≈ 0.33, and #1's 0.588 ⇔ h ≈ 0.45.
  - **But the solver total is uncertain:** a public solver-only notebook implies 3.14 of 4. The only direct measure of our hidden mean is v9 (samples off): **h = 0.147**.
- **Restarts:** `Math.random` is seeded per page load, so an in-game restart is a new level.
- **Rules:** pretrained public models and data are allowed (any model that fits the GPU and loads within the 15-minute startup); up to 5 submissions per day, about 6 h to score.
- **Model we use:** Qwen3.8-Flash-Next (125B MoE, W4A16) on SGLang (dfranzen "pennyroyal" wheels) with an MTP drafter, 3 parallel slots, about 9 min to start. #1 (0.588) is said to use the same model and stack.
  - Reply times:

    | Call | Time |
    |---|---|
    | Thinking coach | 2–36 s (first reply median 16.5 s) |
    | No-think call | 0.15–0.5 s |

## 3. Setup (first block)

1. **Unzip all four files** into one folder.
   - Agent code: `kestrel/agent/kestrel/`.
   - Tools: `kestrel/local_eval/`. Checks: `kestrel/runs/`. Notebook builder: `kestrel/build_notebook.py`.
   - Reviews: `handoff/`. Logs: `logs/`.
   - From the game zips: the competition harness and the 4 sample games in `generalist-gaming-agent/`; the practice games in `gga_data/practice` (14 games, 12 genres, harness-native readers), `gga_data/gym` (11 games, 9 genres) and `gga_data/jam` (jam games with their own runner).
2. **Install what you can:** `pip install playwright==1.60.0 pillow numpy`, then `playwright install chromium`.
   - Without internet these may fail. Then work with what you have: the CPU checks, the simulations in `kestrel/runs/` (`check_v151_offline.py`, `check_xgraph.py`, `check_move_queue.py` and their kind), and new simulations you write for each component.
   - Record which tools you have in `GPU_LEDGER.md`.
3. **No downloads are needed;** everything is in the four zips. The browser kit (716 MB) is not included: use a local Chromium if you have one.
4. **CPU checks,** from `kestrel/` with `PYTHONPATH=../generalist-gaming-agent`:
   - `runs/check_v13.py`, `check_v15.py`, `check_move_queue.py`, `check_v151_review.py`, `check_v151_offline.py`, `check_xgraph.py`, `check_scoretrack.py`;
   - `local_eval/test_agent.py --harness ../generalist-gaming-agent`.
5. **Kaggle notebook settings, for your run requests** (`handoff/kaggle_templates/*.kernel-metadata.json`):
   - GPU on, internet off, `"machine_shape": "NvidiaRtxPro6000"`;
   - datasets `dfranzen/pennyroyal-v253`, `teddybrown414/gga-practice-pack`, `abishek9324/gga-game-gym`;
   - models `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1` and `dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1`;
   - competition `generalist-gaming-agent`.
   - Write `kernel-metadata.json` without a byte-order mark; give each request its own kernel `id` (`parzivalprime1/gga-req-<n>`).

## 3b. GPU run requests (the relay)

You can't reach Kaggle. The owner runs your GPU tests and returns the results.

**When you need a GPU test, write a folder `run_requests/req_<n>/` containing:**
1. `gga-req-<n>.ipynb`: the test notebook. Build it with `kestrel/local_eval/make_lab.py --interleave`: base notebook from `build_notebook.py`, arms as `--variant tag=key=value,...`, games from `--samples`/`--practice`/`--gym`, minutes per game.
2. `kernel-metadata.json`, from the template, with `id`, `title` and `code_file` set to this request.
3. `REQUEST.md`, at most 15 lines:
   - the question this run answers;
   - the arms;
   - the games and minutes;
   - estimated GPU minutes (about 10 for model start-up plus games × arms × minutes × 1.15);
   - the process numbers and score thresholds that decide keep or drop, written **before** the run.
4. A check that the notebook's cells compile. `build_notebook.py --check` must pass for the base.

**Then:**
- Zip the folder as `req_<n>.zip`, add a row to `GPU_LEDGER.md`, and tell the owner in chat: "Run request <n> ready: <one line>".
- **Keep working on CPU tasks while it runs.**
- The owner returns `results_<n>.zip`: the kernel output, with `lab_runs/` (per-game `agent.log`, `results.json`, `paired.jsonl`) and the notebook log.
- Read it with `kestrel/local_eval/lab_digest.py`, record the verdict in `GPU_LEDGER.md`, and continue.

## 4. What we have (read the code; this is the summary)

**v14b = our base agent** (`experiments/v14b.ipynb` = `build_notebook.py --set` with all v15 switches off).
- **The 200 ms CPU loop** (`core.py`, p50 about 18 ms on Kaggle):
  1. perceive;
  2. starter (leave title and game-over screens, remember which input left which screen);
  3. one player: coach-written Python controller (sandboxed), brief-bound kernel (field/dodge planner, jump, Tetris "blocks", 2048 "merge" with expectimax, paddle), the no-think actor, or an explorer;
  4. turn mode with a move queue;
  5. attempt tournament plus replay of the best attempt in survival games.
- **The coach** (`coach.py`): a thinking VLM every 8–20 s or on events. It answers SCREEN/STATE/SCORE/LEARNED/PLAN/MODE/ACT/KERNEL/CODE.

**Fixes made since our last submission (on, not yet in any submission):**
- **link ban:** a click that navigated off the game page bans that spot (2048 reloaded 4+ times a minute before);
- **2048 crash fix:** `_poll_coach` crashed on every coach reply while the merge kernel played (8–38 step errors per game).

**Built, off by default:**

| Switch or module | What it is | Tested |
|---|---|---|
| `use_patient` | short planning prompt for waiting games, 4k thinking, 12 queued moves | lost on Blarglike in a 4-min test |
| `use_xgraph` (`xgraph.py`, from v18) | experiment graph: what each input did on each settled screen; a proven no-op isn't sent a third time; the facts go into the prompt | CPU checks pass |
| `wm.py` (from v18) | verify rules-as-code against logged transitions, then search | CPU checks pass; not wired in |
| `ledger.py` (28 Dec review) | `candidates()`/`ScoreTrack`: a score filter that never joins two numbers | its `Ledger` hooks are not ported |
| `use_metric_lock` (`metric.py`, v16 review) | CPU score reader | **7/11 checks on our fonts:** 48 of 257 readings wrong on small fonts |
| `use_looks_seed_guard` | | v15 leftover |

**Our teammate's v16** (`notebooks/v16-0.352.ipynb`; its code lives only inside the notebook: extract it with `local_eval/extract_notebook.py`). It added 5 switches on top of v14:
- `use_long_memory`: the coach remembers minutes, not 3 replies;
- `use_ledger`: a table of every program tried with its result;
- `use_fresh_rise`;
- `use_cut_guard`: **a real bug fix**, a reply cut at the length limit no longer throws away the program in play;
- `use_honest_eyes`: a stricter player tracker that claims 61% → 10% wrong.

**It scored 0.352: exactly our mean.** Port `cut_guard`; test the others before trusting them.

**Lab tools (`kestrel/local_eval/`):**

| Purpose | Tool |
|---|---|
| Build a lab notebook from a submission notebook | `make_lab.py --base X.ipynb --out Y.ipynb --minutes M --games none --samples ids --practice ids/all --gym ids/all --interleave --variant tag=k=v,...` |
| Interleaved runs | ABBA order per game; `paired.jsonl` and per-game `agent.log` survive a stop |
| Summarise a lab | `lab_digest.py OUT` |
| Local runs | `winrun.py` (real Chrome); `practice_twin.py` builds a local practice harness; `pool.add_gym` adds gym games |
| Plumbing without a GPU | `mock_llm.py` |

## 5. Everything we know (MEASURED unless marked)

**Leaderboard** (public): v1 0.352 · v2 0.328 · v3 0.318 · v5.1 0.386 · v7 0.352 · v8 0.333 · v11 0.332 · v12 0.392 · v13 0.374 · v14 0.356 · **v16 0.352**.
- Mean about 0.352, sd about 0.023.
- A public study of 63 submissions of our design family: mean 0.360, sd 0.019, no version measurably better.
- **Conclusion: tuning this design doesn't move the score.**

**Labs and tests:**
- Identical code differs by 0.03–0.07 in mean and up to 0.6 on one game.
- Real gains came only from game-class kernels on their class: Tetris 0.03 → 0.86, 2048 0.42 → 0.71.
- **v15** (game card, object tracker, skills for coach code, code gate, judge) **lost**: 0.093 vs 0.196.
  - Causes: the tracker took over the planner's player position; the judge starved new code (8 of 30 controllers ever played); the gate dropped the coach's fixes; a slow tracker made 8% of decisions late.
- **Test 1** (`logs/testbed/r1_*`): v14b on practice games played blind, 3 min each, cancelled after 9 of 17 games. Mean 0.091:

  | Game | Score | What the log shows |
  |---|---|---|
  | asteroid_capitalist | 0.226 | |
  | blarglike | 0.001 | |
  | off_line | 0.133 | |
  | g2048 | 0.330 | |
  | black_hole_square | 0.083 | the coach calls this click puzzle a "menu" and sends drags |
  | radius_raid | 0.015 | |
  | zero_volt_x | 0.030 | |
  | space_huggers | 0.000 | the score reads 100 for 3 minutes |
  | bounce_back | 0.000 | STATE=menu in 7 of 10 replies, start inputs sent into a live game |

- **Test 2** (`logs/testbed/r2_*`): Blarglike, v14b 0.002 vs patient 0.000. The patient coach wandered (Up ×4, Left ×5, Right ×5, Down ×10). It can't plan on a tile map it only sees as pixels.
- **Local, no model:** klondike 0, a_dark_room 0, bubble_merge 0; fair_mines 0.16 (random clicks reveal cells).
- **Classic pool:** flappy 0 in every run; T-Rex 0.05–0.15; Hextris 0.74/0.14 (once called a menu); racer reads mph as the score; breakout 0.82/0.30; A Dark Room 0.05–0.26.
- **The published benchmark** (22 frontier runs × 32 games; `handoff/benchmark_concentration.py`):
  - 64–82% of every model's score comes from about 9 slow games: turn-based, puzzle, idle, menu. The best run scores 0.818 there, the median 0.64.
  - The 23 fast games: best 0.142, median 0.066.
  - **A plain look-think-act loop with a weaker model scores about 0.50 on the slow nine; we score about 0.13 on that kind of game.** The gap is our harness, not the model.

**Facts that turned out wrong in our history:**
- **"Code and actor each help"**: one run each, within noise.
- **"The score contest didn't help"**: never fairly tested. `coach.read_number` removes spaces, so "600 155" read as 600155 (confirmed in code).
- **"A restart replays the level"**: false, the random seed continues.
- **"Samples = 4.0"**: uncertain, see section 2.

**Problems by kind (solve each, for any game):**
1. **Getting into play:** menu and loading screens misread; re-entry after game over hangs (70–225 s once); clicks on links (fixed).
2. **The score:** SCORE=? in most real-time replies; mph, timers, lives or high score taken as the score; money spent vs earned; format bugs.
3. **Restarts:** restarting a live game; restart loops; 20–120 s to restart after a death.
4. **Controls:** the brief's keys vs the real ones; mouse vs keys; drags sent to click games; holds left on; the player not found on multi-colour sprites and scrolling views.
5. **The model in real time:**
   - first reply 7–27 s;
   - code rewritten in 59% of replies, dying in about 4 s;
   - kernels picked then dropped (Flappy) or never picked (T-Rex);
   - turn games get 1 move per 6–16 s; idle games 1 click per 20–30 s.
6. **Classes that score about 0:** platformers, scrolling shooters, rhythm, card, idle, physics/aim. Tower defence reaches only a few waves.
7. **Variance:** 0.82 one run, 0.30 the next on the same code.

**Reviews in `handoff/`** (read them; don't repeat what they settled):
- **`v15b_audit.md`:** where the points are; v15 is a dead end; patient lane, clicker loop, key probe.
- **`v151_review.md`:** why v15 lost; go back to v14b.
- **`v16_architecture.md`:**
  - lanes by tempo: patient, clicker, model-configured CPU robots, numbered marks for clicks;
  - basics as CPU services: score reader, screen memory, 3 s control probe, run manager;
  - its estimate: central h 0.33.
  - **Our objections:** no pause-step; the score reader isn't robust; the robots don't exist yet.
- **`v14_ledger_review.md`:**
  - the agent explores all game and never exploits, because it has no trusted score;
  - its fixes: a ledger, a coach contract (bind first, code only on request), a no-think tactician, a reflector after deaths, marks;
  - its code never arrived, except `ledger.py` via v18.
- **`v18_architecture.md`, the newest:** "build the solver while playing".
  - The CPU decides the tempo (wait / slow / fast), never the coach's STATE word.
  - Experiment graph (built). Board as text (`grid.py`, to build). The model writes the rules as code; `wm.py` checks them on logged moves, then searches.
  - A physics fit plus a sampling planner for fast games (not built; the long pole).
  - A progress proxy when the score is silent; priors carried across the 32 games of one run.
  - An arena with 20 s slices where every new arm plays within 30 s (built so it can't starve new players like v15's judge).
  - Its estimate: central h 0.29, stretch 0.48.

## 6. The two architectures to deliver (start here; change them if your evidence says so)

Both share the **basics layer**, built once and used by both:
- **tempo decided by the CPU** (WAIT / SLOW / FAST) from a no-input stillness test plus a 3 s control probe;
- **"in play" measured,** not taken from the coach's STATE word;
- **entry and restart** on the experiment graph plus the screen memo;
- **the score:** a model crop read filtered by `ScoreTrack`; `metric.py` only as a cache it checks;
- holds released on every switch;
- the link ban, the 2048 fix, v16's `cut_guard`.

**Final A, "Simple-first" (the bold one).**
- **WAIT and SLOW games:** one stateful model conversation per game. Each reply is a short action script (several moves or clicks) that the CPU carries out and checks, then the next screenshot goes back with what changed and the experiment graph's facts. Thinking is long when the game waits and short when it is slow; clicks go through numbered marks; idle games add a CPU click loop at 5–20 Hz while the model only chooses purchases.
- **FAST games:** v14b's reflex players (the field planner, the kernels bound by evidence), with code only on request.
- **No** tournaments, judge or bandit.
- **Why:** the benchmark says a plain loop gets about 0.50 on slow games and we get 0.13. This tests that thesis directly.

**Final B, "Solver-builder" (v18).**
- **WAIT:** board as text (`grid.py`), the patient planner on text, then the model writes the rules as code, `wm.py` verifies them, and the CPU searches.
- **SLOW:** clicker plus a build order.
- **FAST:** physics fit plus a sampling planner if it passes its tests, else v14b's reflexes; an arena with 20 s slices.

**Order of work:**
1. Basics.
2. **A/B race of Final A's slow-game lane against v14b** on waiting and slow practice games. This is decisive: it tells you which base to trust.
3. Finish A.
4. B's slow-game lane (`grid.py` + `wm.py`).
5. Fast games for both.
6. Rehearsals.

If a component fails its test, drop it and move on.

## 6b. The robustness gauntlet (every final must pass all of it)

These are the failures that cost us most, game after game. Build a **CPU test for each one**, run through the real agent loop: synthetic screens and stand-in games written in Python or small HTML pages played in local Chrome, plus recorded frames from `logs/testbed/*_r0.jsonl`. Then confirm the important ones on GPU practice games. **A final that fails any item is not done.**

**1. Menus and screens.** Universal; this was our worst problem.
- Title screens: "press any key", "click to start", a PLAY button among SETTINGS, CREDITS and QUIT (it must pick PLAY), a column of menu items, a difficulty or level select (take the first or easiest).
- Tutorials, dialogs and pop-ups with OK, Next, Continue or an ×; multi-page intros; a "name entry" or high-score entry box (type something short or skip).
- Loading screens and countdowns (wait; never press).
- Pause overlays: if the game is paused by accident, resume. Never press the pause key on purpose.
- Game-over and level-complete screens: restart or continue within 1.5 s, using the input that worked before.
- Links, ads, "more games" buttons: never leave the page (the link ban exists; extend it to anything that navigates).
- A game that looks like a menu but is the game itself (Black Hole Square, Hextris): don't send menu inputs into live play. Decide "in play" by what inputs do and whether the score moves, **never from the model's STATE word**.
- **Pass:** first play within 5 s median and 15 s worst on every practice game; 0 start or restart inputs sent during live play; re-entry after a game over under 3 s.

**2. Score.**
- The right number every time: current not best; earned not cash on hand; distance not speed; level or wave when that is the metric; timers to minimise. Numbers like "12m", "1,250/2,000", "x3" or "$1.2K" parsed right; never two numbers joined.
- Scores shown only on the game-over screen; a silent score (use a progress proxy).
- **Pass:** under 1% wrong accepted readings against the harness truth in `steps.jsonl` on every game that shows a number.

**3. Controls.**
- Find the real controls in the first seconds: keys vs WASD vs arrows, mouse aim, click, drag, hold, combos, one-button games.
- No drags to click games, no holds left on, no opposite keys pressed together.
- **Pass:** the probe's live inputs match what really changes the game in at least 90% of practice games.

**4. Time.**
- No decision late (on-time ≥ 99%); never a step over 85 ms of CPU.
- No model call on the 200 ms path. Something sensible plays from the first second, before any model reply arrives.

**5. Never stuck.**
- A watchdog: if the score and the screen have not changed for 20 s while "in play", change strategy (another input family, the menu routine, a restart if the score is per-attempt).
- If a whole game shows no progress for 60 s, try a different lane.

**6. Never crash.** 0 step errors over the rehearsal; every exception caught and logged with its traceback, and play continues.

**7. Coverage.**
- Every genre and input type plays something sensible: platformer, shooter (fixed, scrolling, mouse aim), racing, puzzle (grid, click, physics), card, idle/clicker, tower defence, simulation, rhythm, sports/aim, roguelike, maze, arcade, text/typing.
- **Pass:** above the idle floor on at least 80% of the 29 practice games.

## 7. How to decide (keep/drop) and when to stop

- **Split** the 29 practice + gym + sample games into **tuning** and **held-out**, stratified by class. Write the split into `GPU_LEDGER.md` in block 1. Run held-out games only at proofs.
- **Process numbers first** (often CPU-only, nearly deterministic): seconds to first play; restarts of a live game; repeated no-ops per 100 inputs; moves per minute in waiting games; clicks per second in idle games; score readings right vs the harness truth in `steps.jsonl`; arms offered vs played.
- **Then score A/B on held-out games of the component's own class,** in ABBA order, 5 minutes for waiting games:
  - **keep** if the process number moved as named, the gain on that class is ≥ +0.08 with ≥ 65% of pairs won over ≥ 12 pairs, and other classes don't lose more than 0.02;
  - **drop** if the gain is ≤ 0 after 12 pairs;
  - **otherwise** repeat once, then drop.
- **Stop and ask the owner when both are true:**
  1. Final A and Final B are each complete and each beats v14b on held-out games: projected hidden mean ≥ v14b + 0.08, weighted by class frequency among 16 hidden games, with the arithmetic shown.
  2. Each has passed a rehearsal run request: all 29 practice, gym and sample games back to back in one agent session, 3 min each, with 0 crashes and on-time ≥ 99%. This is the one request allowed up to 120 GPU minutes.
  3. Each passes every item of the robustness gauntlet (section 6b); report the pass numbers per item.

  Then propose 3 submissions of each; the owner approves. **"Confirmed" = the mean of 3 public scores.** If either falls short of the projection, go back to work.
- **Report every 3–4 blocks:** what you changed, measured gains and losses per class, GPU hours used and left, the next block.
- **If the GPU budget reaches its 3-hour reserve before the gates pass:** stop building, finish the best complete agent you have, and report honestly what is reachable.

## 8. Reading list (research every point; verify before you build on it)

1. This prompt.
2. `handoff/v18_architecture.md`, `handoff/v16_architecture.md`, `handoff/v14_ledger_review.md`, `handoff/v151_review.md`, `handoff/v15b_audit.md`.
3. `logs/testbed/` (agent logs and, if needed, the `*_r0.jsonl` step traces), `logs/lab6-v13.log`, `logs/lab7-v15-partial.log`.
4. `kestrel/agent/kestrel/core.py`, `coach.py`, `kernels.py`, `turnq.py`, `xgraph.py`, `wm.py`, `ledger.py`, `metric.py`, `cfg.py`.
5. `harness/gga/protocol.py`, `lockstep.py`, `scoring.py`, `game.py` (exact rules).
6. `notebooks/v16-0.352.ipynb` (the teammate's switches), `notebooks/v14b.ipynb`.
7. `handoff/IDEAS_PROMPT_v18.md`, `handoff/ARCHITECT_PROMPT_v16.md` (full fact lists), `TO_AGENT.md`, `README.md`, `docs/`.

Work, measure, fix, repeat. **Don't stop until both finals are proven and pass the whole gauntlet, or the budget forces an honest stop.** When one idea fails, try the next; there is always another CPU test, simulation or fix to make.
