# Prompt: read everything, then give us the best architecture nobody has built yet, for an agent that plays ANY game

Give the reviewer this whole file plus `gga_handoff_v18.zip` (or its 3 parts). **This round is analysis and design only:** no Kaggle runs, no API access, no token in the zip.

---

You are the chief architect of a two-person Kaggle team in **Generalist Gaming Agent**.

**Budget: about $80 of model usage for this whole job, so spend it on thinking, not on re-reading.**
- Follow the reading plan in section 7.
- Don't open the large `*_r0.jsonl` step traces unless you need one specific fact; the agent logs and digests carry what matters.
- Don't re-derive any fact in sections 1–5. Everything there is measured.

**What we want:** an agent that can play **literally anything**: whatever browser game we throw at it, in any genre, with any controls, it starts it, understands it, plays it and scores like the best general game-playing agents out there (top 1%). The leaderboard is only how we measure that.
- Treat this as **the design of our final submission**: the one we stand behind, with no "later version" to fix things.
- The private board is 16 games nobody has seen. Public #1 is 0.588.
- Our best public score is 0.392 (luck); our mean over 10 submissions is 0.352.
- **We want out-of-the-box ideas we haven't seen,** not polish on what we have. Bold is welcome if the reasoning and the numbers hold.
- **Don't simply copy what the top submissions seem to do.** You're free to change anything: the model (or use several), the serving stack, the datasets, extra pretrained models, offline-trained components, the whole architecture. Anything the rules allow is on the table.

## 1. The competition (verified; don't re-derive)

- **The games:**
  - 32 browser games across 10 genres, 10 minutes each, one `Agent` instance plays them back to back.
  - 4 samples known (Asteroid Capitalist, Blarglike, Cave Bots, Off Line); 28 hidden.
  - The agent sees pixels (a JPEG at viewport size), frames since the last decision, up to 8 history frames, a short brief (description and controls), and how the last action went.
- **Real time:**
  - 20 fps, a decision point every 200 ms. The game never waits.
  - The harness counts a late reply as if the game had run at full speed, so spare notebook time can't buy thinking time (`harness/gga/lockstep.py`).
  - `sequence` is a timed program of up to 200 steps at 50 ms resolution that runs while the agent thinks.
  - Tools: click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, sequence, skip.
- **Limits:** 90 s per decision (the game ends after that); startup ≤ 15 min; notebook ≤ 9 h; internet off; one RTX Pro 6000 (96 GB).
- **Scoring:**
  - per game: (best value − idle floor)/(human − floor), clipped to [0, 1]. **The harness keeps the best value of the 10 minutes.**
  - public = 4 samples + 12 hidden; private = 16 hidden. If our sample solvers score about 1.0 each, public ≈ (4 + 12·h)/16, where h is the hidden mean:

    | Public | Hidden mean h |
    |---|---|
    | 0.50 | 0.33 |
    | 0.588 (#1) | 0.45 |
    | ours today | 0.15–0.19 |

  - **The solver total is uncertain.** Locally, Off Line scores 0.985 and Blarglike 1.0, but a public solver-only notebook scored 0.196 public, which means 3.14 of 4. The only direct measure of our hidden mean is v9 (samples off): **h = 0.147**.

- **Restarts:** `Math.random` is seeded per page load, so an in-game restart is a new level, not a replay.
- **Rules:**
  - pretrained public models and external data are allowed (any model that fits the GPU and loads in the 15-minute startup; weights shipped as a Kaggle dataset or model);
  - up to 5 submissions per day, about 6 h to score.
- **Model we use now:** Qwen3.8-Flash-Next (125B MoE, W4A16) on SGLang with an MTP drafter, 3 parallel slots, about 9 min to start.
  - Reply times:

    | Call | Time |
    |---|---|
    | Thinking coach | 2–36 s (first reply median 16.5 s) |
    | No-think call | 0.15–0.5 s |

  - #1 (0.588) is said to use this same model and stack, so a better design can get far with it. But **this is not a constraint:** if another model, a mix of models, or a trained component would play better, propose it with the numbers.

## 2. Our agent today ("Kestrel" v14b: code in `agent_src/kestrel/agent/kestrel/`)

**A 200 ms CPU loop** (`core.py`, p50 about 18 ms on Kaggle):
1. perceive;
2. starter (leave title and game-over screens, remember which input left which screen);
3. one player: a coach-written Python controller (sandboxed), a brief-bound kernel (field/dodge planner, jump, Tetris "blocks", 2048 "merge" with expectimax, paddle), the no-think "actor", or an explorer;
4. turn mode with a move queue;
5. an attempt tournament plus replay of the best attempt for survival games.

**The coach** (`coach.py`): a thinking VLM called every 8–20 s or on events. It answers SCREEN/STATE/SCORE/LEARNED/PLAN/MODE/ACT/KERNEL/CODE.

**Switches added since v14b, all off by default:**
- `use_patient`: a short planning prompt for games that wait, 4k thinking, 12 queued moves;
- `use_metric_lock`: a CPU score reader from the v16 review, untested on real games;
- `use_looks_seed_guard`.

**Fixes since v14b, on:**
- **link ban:** a click that navigates the page off the game bans that spot;
- **2048 crash fix:** coach replies crashed while the merge kernel played (8–38 step errors per game).

## 3. Results so far (MEASURED)

- **Leaderboard** (public): v1 0.352 · v2 0.328 · v3 0.318 · v5.1 0.386 · v7 0.352 · v8 0.333 · v11 0.332 · v12 0.392 · v13 0.374 · v14 0.356.
  - A public study of 63 submissions of our design family: mean 0.360, sd 0.019, no version measurably better.
- **Labs:**
  - Identical code differs by 0.03–0.07 in mean and up to 0.6 on one game (per-game paired sd about 0.17).
  - Real gains came only from game-class kernels on their class: Tetris 0.03 → 0.86, 2048 0.42 → 0.71.
- **v15:** game card, named-object tracker, skills for coach code, code gate, judge. It **lost**: 0.093 vs v14's 0.196 on 3 games.
  - Causes found: the tracker took over the planner's player position; the judge starved new code (8 of 30 controllers ever played); the gate dropped the coach's fixes; a late tracker cost 8% of decisions.
  - All of it is switched off (`handoff/v151_review.md`).
- **Test-bed r1** (`logs/testbed/r1_*`): v14b on practice games played blind, 3 min each; cancelled after 9 of 17 games:

  | Game | Genre | Score | What the log shows |
  |---|---|---|---|
  | asteroid_capitalist | action/money | 0.226 | first coach reply 22 s, SCORE=? at first, code rewritten every reply |
  | blarglike | turn-based roguelike | 0.001 | MODE turns, 1 move per 6–15 s, ACTs mixed with waits |
  | off_line | survival dodge | 0.133 | coach code; planner and code swap |
  | g2048 | grid puzzle | 0.330 | merge kernel bound at once; 30 step errors (now fixed) |
  | black_hole_square | click puzzle | 0.083 | coach calls it STATE=menu and sends drags on a click puzzle |
  | radius_raid | arena shooter (mouse aim) | 0.015 | coach code holds the mouse; score barely moves |
  | zero_volt_x | vertical shooter | 0.030 | |
  | space_huggers | platformer | 0.000 | |
  | bounce_back | top-down roguelite | 0.000 | STATE=menu in 7 of 10 replies; quick restart sent a mixed click/key sequence |

  Mean 0.091 over 9 games. Not reached: canvas_td, a_dark_room, progress_knight, klondike, canvas_cruiser, puttlab, pulsegrid.
- **Test-bed r2** (`logs/testbed/r2_*`): v14b vs `use_patient`, 4 min; cancelled after 2 games.
  - Blarglike: 0.002 vs 0.000. The patient arm made 20 queued plans at about 16 s per reply and still scored nothing.
  - 2048: 0.453 with the patient arm. That game plays through the merge kernel, so this says nothing about the patient prompt.
- **Local runs, no model, 30–45 s each:**
  - klondike 0, a_dark_room 0, bubble_merge 0, falling_blocks 0.003, fair_mines 0.16 (random clicks reveal cells);
  - 2048 kept navigating off the page through a footer link, 4 or more reloads a minute (now fixed).
- **Classic pool** (labs 1–6): flappy 0 in every run; T-Rex 0.05–0.15; Hextris 0.74/0.14 (the first look called it a menu); racer (mph read as the score); breakout 0.82/0.30; pong 0.56/0.11; A Dark Room 0.05–0.26.
- **Where the points are** (published benchmark, 22 frontier runs × 32 games; `handoff/benchmark_concentration.py`):
  - 64–82% of every model's score comes from about 9 of 32 games: turn-based, puzzle, idle, menu, where slow play works.
  - On the 23 fast games even the best model averages 0.142.
  - The best-per-game oracle across all 22 runs averages 0.423, so #1 (h ≈ 0.45) beats every frontier model.

## 4. The problems we see, by kind (MEASURED in logs; you must solve each, for any game)

1. **Getting in:**
   - title, menu and loading screens are misread (Hextris pause, Cave Bots settings, black_hole_square "menu", bounce_back stuck in "menu");
   - re-entry after a game over can hang (70–225 s once);
   - links leave the page (fixed by the link ban).
2. **The score:**
   - SCORE=? in most real-time replies; mph, timers, lives and high scores taken as the score; money spent vs earned;
   - formats like "12m" and "1,250/2,000" misparsed.
   - The v16 CPU reader passed 11/11 on its author's fonts but only **7/11 on ours**: 48 of 257 readings wrong with a small font, and the speed veto never fired.
3. **Game over and restart:** restarting a live game, restart loops, 20–120 s to restart after a death, countdowns read as game over.
4. **Controls:**
   - the brief's keys vs the real ones;
   - mouse vs keys;
   - drags sent to click games;
   - holds left on;
   - the player not found on multi-colour sprites, scrolling views and mouse-only games.
5. **The model in real time:**
   - replies of 2–36 s;
   - code rewritten in 59% of replies, and it dies in about 4 s;
   - the right kernel picked and then dropped (Flappy) or never picked (T-Rex);
   - turn games get 1 move per 6–16 s;
   - idle games get 1 click per 20–30 s.
6. **Whole classes score about 0:** platformers, scrolling shooters, rhythm, card (klondike), idle (bubble_merge, a_dark_room), physics/aim (puttlab). Tower defence scores only a few waves.
7. **Variance:** the same code scores 0.82 one run and 0.30 the next, so most of our scores are luck.

## 5. What was tried and what was decided (don't re-propose without new evidence)

| Tried | Result |
|---|---|
| Faster coach | no gain |
| Code controllers off / actor off | 0.119 / 0.128 vs 0.185, one run each: within noise, **not established** |
| `ctl_hold` | no gain |
| Score sensor + epoch bandit | no gain, but **never fairly tested**: `coach.read_number` removes spaces, so a reply with two numbers ("600 155") read as 600155 and corrupted the credit (confirmed in code) |
| The v15 parts | lost; dropped |
| Public study rows: controllers tested on a recording, controller ledger, more controller time | no gain |
| v15b audit + v15.1 review | go back to v14b; build a patient lane and a clicker loop |
| v16 architecture (`handoff/v16_architecture.md`) | lanes by game class (patient / clicker / CPU robots configured by the model with JSON / menu marks); a CPU score reader; screen memory; a control probe; a run manager (explore → exploit → best-of-run); pause-step; predictive `sequence` timing; Set-of-Mark clicks; grids as text. It estimated h ≈ 0.33 central, 0.48 best |

Our objections to v16:
- **Pause-step:** the competition's own text says it wants agents "that don't pause the game to think".
- **The score reader isn't robust** on small and pixel fonts.
- **The fast-game robots don't exist yet.**
- **A rewrite of `core.py`:** fine if your design needs it, as long as the basics stay robust.

**One more review we received** (`handoff/v14_ledger_review.md`, a "measured learner" design; its code was never delivered).
- **Its diagnosis:** the agent explores all game and never exploits, because it has no trusted progress signal (the coach writes a new controller about every 25 s and the newest always plays). The model is asked for code, its weakest skill, at its slowest setting. Our lab instrument can't see changes below about 0.10.
- **Its design:**
  - a ledger: one rule for who plays, from a trusted score;
  - a coach contract: bind first, CODE only on request;
  - a no-think tactician that picks skills and targets;
  - a reflector called after each death;
  - marks binding;
  - a timed-press skill;
  - a turn executor;
  - hidden-only submissions as the measuring instrument.
- **Our view:**
  - The diagnosis matches our logs.
  - The ledger resembles v15's judge, which starved new controllers (8 of 30 played) and lost, so its rule must not throttle learning the same way.
  - Its suggestion to probe hidden-game classes through the leaderboard is something we will not do.
- Use its sound parts, and go beyond it.

## 6. What we want from you

**A. Diagnosis (1 page).** From the logs, the top 10 failure modes ranked by hidden-mean points lost. For each, which games it hits and the evidence (file and line).

**B. The architecture (the main part).**
- Design the agent that plays any game well. Think from first principles about what a 125B VLM plus a CPU can do in 0.2 s, 2 s, 20 s and 90 s, and about the "best value is kept" rule.
- **Give us something new, out of the box:** at least 5 architectural ideas that are in none of the reviews in the zip. Think about how the best general game-playing systems would approach this, and about what nobody in this competition is doing.
  - Some candidates, each to accept or reject with reasons and numbers: self-improving skill libraries; play-time program search over `sequence` scored by the game's own score; world-model-free planning; an in-context replay of the agent's own best attempt; a universal action affordance map; a second small fast model; curriculum across the 10 minutes; ensembles of strategies per game; anything else.
- It must cover **every genre and input type**:
  - genres: platformer, shooter (fixed and scrolling, mouse aim), racing, puzzle (grid, click, physics), card, idle/clicker, tower defence, simulation/management, rhythm, sports/physics aim, roguelike, adventure/maze, arcade classics, text/typing;
  - inputs: keys, mouse aim, click, drag, hold, combos.
- For each: who plays (CPU, model, or both), how the game type is recognised, and the expected score with the arithmetic.
- **Fix the basics of section 4, one by one,** with mechanisms that work on unseen games: entering play, the score, restarts, controls, timing, variance.
- Say what #1 most likely does, but design to beat it, not to copy it.
- Say plainly what reaches h 0.33 (public 0.50), what reaches h 0.45 (0.588), and what a top-1% general agent would reach.

**C. Out-of-the-box ideas ranked:** each with mechanism, why it works on unseen games, gain in h (with arithmetic), cost, risk, and a test on our practice games (no submission).

**D. The final-submission build:**
- What goes into it, in build order, with the dependencies.
- How to prove each part on our practice and gym games (14 practice + 11 gym + 4 samples, split into tuning and held-out), given the noise: keep/drop rules.
- Which parts carry the most risk, and the fallback for each.

**E. Code, optional:** the first module of your design, runnable, behind a `cfg.py` switch that is off by default, with a CPU check in `kestrel/runs/` style. Plus the exact prompts it sends to the model.

**Deliverables:**
- `v18_architecture.md` (sections A–E);
- `v18_package.zip` with any code, checks and patches.

## 7. Reading plan (stay within budget)

1. This prompt.
2. `handoff/v16_architecture.md` (the latest design; don't repeat it, improve on it), `handoff/v14_ledger_review.md` (short), then `handoff/v151_review.md` and `handoff/v15b_audit.md` §A–B.
3. `logs/testbed/r1_lab_runs/base/*/agent.log` and `r2_lab_runs/*/*/agent.log` (small; real-model behaviour on practice games), and `logs/lab6-v13.log`.
4. `agent_src/kestrel/agent/kestrel/core.py` (the loop: `_step`, `_decide`, `_starter`, `_poll_coach`, `_maybe_ask`), `coach.py` (prompts), `kernels.py` (what exists), `metric.py` (the v16 reader).
5. `harness/gga/protocol.py`, `lockstep.py`, `scoring.py` (exact rules).
6. Only if needed: `docs/`, `TO_AGENT.md`, the other `logs/`.

## Rules

- Tag claims MEASURED / GUESS / NOT TESTED; cite file:function.
- No code specific to the hidden games. Sample solvers stay.
- Every idea must name the game classes it serves and a practice or gym game that would test it.
- Honest over encouraging: if 0.588 or top-1% needs something outside the rules, say so, and say what the best design within them reaches.
