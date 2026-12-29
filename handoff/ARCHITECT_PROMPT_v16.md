# Prompt: design the agent that reaches 0.588. Think from first principles; everything we already know is below

Copy everything below the line into the reviewer, together with `gga_handoff_v16.zip`.

---

You are the chief architect of a Kaggle team. Your job: **design the agent that reaches the top public score of 0.588 on "Generalist Gaming Agent"**, and give us a build plan we can execute in the 9 weeks left.
- **You have full freedom.** Replace our architecture, the model, the serving stack, the way we use the 10 minutes; anything inside the rules.
- **Don't polish what we have.** Our design family has hit a measured plateau. Small changes to it don't show on the board, and we need a different idea, not a better-tuned one.
- **Everything we already know is in this prompt.** Don't re-derive it, re-audit it or re-propose what we tried; spend your thinking on what we haven't seen.
- Don't base your design on the public notebooks (we left them out on purpose). Reason from the rules, the harness code and our measurements.

## 1. The competition (rules; verified)

- **Games:** 32 browser games, 10 genres, 10 minutes of game time each, played back to back by ONE `Agent` instance.
  - 4 sample games are known: Asteroid Capitalist, Blarglike, Cave Bots, Off Line. Their game_id reaches the agent.
  - The other 28 are never distributed. The agent sees only pixels plus a short brief (`description`, `controls`).
- **Real time:** 20 fps, a decision point every 4 frames (200 ms). The game never waits.
  - A reply takes effect at the first decision point after it arrives; a slow reply is never dropped.
  - Every reply except `skip` replaces the running inputs.
  - `sequence` is a timed program of up to 200 steps that runs while the agent thinks.
  - Tools: click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, sequence, skip.
- **Observation:**
  - `obs.image` is a JPEG of the current frame at viewport size; its pixels are the action coordinates;
  - `obs.frames` are the frames since the previous decision;
  - `obs.history` holds up to 8 earlier full frames;
  - `obs.info` has the brief, `remaining_s` and the size;
  - `obs.last_action` says how the last reply went, including refusals.
- **Limits:**
  - each decision must return within **90 s**, or that game ends with its best score so far;
  - startup (installs, model server, `__init__`) ≤ **15 min**;
  - the whole notebook ≤ **9 h**: 32 × 10 min = 5.3 h of play, about 3.5 h slack;
  - internet **off**;
  - **one NVIDIA RTX Pro 6000 (96 GB)**.
- **Scoring:**
  - per game: (value − idle floor) / (human − floor), clipped to [0, 1]. The harness keeps the **best** value reached in the 10 minutes.
  - public = mean of 16 games (the 4 samples plus 12 hidden);
  - **private = mean of the other 16 hidden games, which decides the ranking.** Final = the better of 2 chosen submissions.
- **Repeatability:**
  - The same actions at the same moments give the same score. The organisers say run-to-run variation (0.001–0.01) comes only from the agent.
  - `Math.random` is seeded per page load, so an in-game restart does NOT replay the same level.
- **Other rules:**
  - Pretrained public models and external data are allowed, so training offline on open-source games is allowed.
  - Teams up to 5.
  - **Up to 5 submissions per day** (we've been using 1 per day); about 6 h to score.
  - Deadline **1 March 2027**. Today is 29 Dec 2026.
- **The arithmetic:**
  - Our sample-game solvers score about 1.0 each, so public = (4 + 12·h)/16, where h is the hidden mean.
  - **0.588 public ⇔ h ≈ 0.45.** Gold (0.446) ⇔ h ≈ 0.26. We are at h ≈ 0.17–0.19.
  - The private board has no samples, so it needs h ≈ 0.45 itself.
- `harness/gga/` is in the zip. Read `protocol.py` and the game runner for exact timing and input semantics.

## 2. Model and serving facts (MEASURED)

- **The model:** Qwen3.8-Flash-Next (125B MoE, W4A16 AutoRound), served by SGLang ("pennyroyal" wheels, dfranzen) with an MTP draft model and 64k context.
  - Startup to healthy: about 9 min of the 15.
  - We run 3 concurrent slots.
  - **The current #1 (Daniel Franzen, 0.588) uses this same model and stack** (they are his datasets). His harness is not public.
  - Of the models others have published scores for, this is the best (0.422 for a public notebook). Gemma 4 variants ≤ 0.32; the "Drex" decision model 0.083.
- **Reply times with the real model (lab logs):**

| Call | Time |
|---|---|
| Thinking coach | first reply median 16.5 s; typical 10–36 s |
| No-think "actor" (one command line, short prompt) | 0.19–0.53 s |
| No-think score reader (small crop, few tokens) | 0.14–0.17 s |

- The coach rewrites its controller code in 59% of replies.
- One server, 3 slots, shared by every role.

## 3. Our current agent, "Kestrel" (v14 behaviour; code in `agent_src/kestrel/agent/kestrel/`)

**The decision loop** (`core.py`), every 200 ms, CPU only, p50 about 18 ms on Kaggle:
1. **Perceive:** decode, content box, change metrics, a player tracker by agency (what moves with the keys).
2. **Starter:** leave title and game-over screens with the brief's inputs, learning which input left which screen.
3. **Decide who plays:**
   - a coach-written Python controller (sandboxed `control(s)`, called every step);
   - a brief-bound kernel (field/dodge planner, jump, Tetris "blocks", 2048 "merge" with expectimax, paddle);
   - the actor (a no-think model call for the next command line);
   - a random explorer.
4. **Turn mode:** when the brief says turn-based, only the coach's ACT plays (move queue optional).
5. **Survival games:** an attempt tournament ranks controllers by attempt length. Go-Explore-style replay of the longest attempt's inputs after a restart, aborted if the frames diverge.
6. **Coach** (`coach.py`): a thinking VLM, called on events or about every 8–20 s. It sees 1–2 crops and the history, and returns SCREEN/STATE/SCORE/LEARNED/PLAN/MODE/ACT/KERNEL/CODE.
7. **Sample games:** scripted solvers (about 1.0 each).

**Our strongest assets (keep unless you have a reason):**
- solvers worth +0.25 public;
- a robust harness layer: `step()` never raises, 100% on time, the DSL compiles to valid `sequence` programs (20k-program fuzz);
- the Tetris and 2048 kernels (Tetris 0.03 → 0.86, 2048 0.42 → 0.71 in labs);
- lab tooling: a 12-game open-source classic pool, the 33-game open jam set (`alexchilton/gga-open-jam-games-test-set`), interleaved paired labs, local Chrome runs with a stand-in model.

## 4. Results (MEASURED; don't re-derive)

**Leaderboard:**

| Version | Public score |
|---|---|
| v1 | 0.352 |
| v2 | 0.328 |
| v3 | 0.318 |
| v5.1 | 0.386 |
| v7 | 0.352 |
| v8 | 0.333 |
| v11 | 0.332 |
| v12 | 0.392 |
| v13 | 0.374 |
| v14 | 0.356 |

- **Mean 0.352, sd 0.025.**
- v9 (samples off) scored 0.110, so the hidden mean is about 0.15.
- A public study ran our design family (thinking coach + fast actor + code controllers) 63 times: mean 0.360, sd 0.019, **no version measurably better**.
- One public notebook scored 0.429 for its author and 0.330 for us.
- The leaderboard bands: 49 teams ≥ 0.443 · gold 0.446 · silver 0.411 · bronze 0.398 · #1 0.588, unchanged since 7 Dec.

**Labs** (classic pool, 12 games, 5 min, real model):
- Identical code differs by 0.03–0.07 in mean and up to 0.6 on one game. The per-game paired sd is about 0.17.
- So detecting +0.03 needs about 250 game pairs; +0.08 needs about 36; one 4-hour lab gives about 24.
- On the 8 pool games with no matching kernel, every version scores about 0.13.

**Where the points are (published benchmark, 22 frontier-model runs × 32 games; `handoff/benchmark_concentration.py`):**
- 64–82% of every model's total comes from **about 9 of 32 games**: turn-based, puzzle, idle/clicker, menu/management, where a slow model can still act.
- On the other 23 (fast real-time), even the best frontier model averages 0.142 and mid-tier models 0.05–0.09.
- Mapping (GUESS, from the benchmark's human reference): h 0.27 ≈ Claude Sonnet-class models in a generic harness; h 0.47 ≈ the best frontier model.
- **So 0.588 (h 0.45) means about frontier-model level overall, with a 125B open model.** Either the slow games get close to human, or the fast games get far above what frontier models manage, or both.

**Known failures in logs:**
- **Off Line:** the brief-bound planner survives 15–18 s per attempt; coach code survives 4 s.
- **Blarglike** (turn-based roguelike) blind: raw 2–6 against a human reference of 902. It makes about one move per 3–10 s.
- **A Dark Room** (idle): 0.05–0.26.
- **Flappy:** 0 in every run. The coach drops the flap kernel after about 12 s and writes code. 5 Hz decisions are too coarse.
- **T-Rex:** the coach writes code and never binds the jump kernel.
- **Hextris:** the first look calls the game a "menu" and clicks pause.
- **Racer:** the coach reads mph as the score.

## 4b. Basic problems we hit in play (MEASURED from the lab logs in `logs/`)

These basics fail before any strategy matters. A design that doesn't fix them won't reach 0.45 however smart it is.

1. **Getting into the game.**
   - The first start takes about 5 s in labs (start screens left at 4.8–5.2 s).
   - After a game over the agent goes back into its start sequence, and there it can hang (`lab4-v11-logs.txt`: start screens left only at 70 s, 120 s, 205 s and 225 s of game time).
   - Menus get misread:
     - Cave Bots clicked SETTINGS or CREDITS instead of PLAY (fixed with a menu stack);
     - on Hextris, the first look says "menu" and clicks pause;
     - the coach spends 10+ replies in STATE=menu on a countdown or loading screen (`lab1`, `lab5`).
   - Every second spent here is a second of the 10 minutes not played.
2. **Reading the score, money included.**
   - SCORE=? in most coach replies on real-time games: 90+ replies in `lab5-v12-logs.txt`; T-Rex 80+ replies.
   - Wrong numbers taken as the score:
     - speed (racer "120 mph");
     - timers, lives and health (the sensor trusts any changing number in survival games);
     - high score vs current score;
     - cash vs total earned in money games (Asteroid Capitalist scores money: reference $5,760).
   - Formats like "12m", "1,250/2,000", "~1200" and "**1250**" were misparsed.
   - A contest read "gained 600155 in 45 s" on T-Rex.
   - Everything that learns or compares (the tournament, the bandit, the judge) is only as good as this number.
3. **Game over and restarts.**
   - It restarts a live game.
   - It gets into restart loops (Blarglike: "STATE=gameover … tap Space" over and over).
   - It takes 20–120 s of STATE=menu replies to press restart after a death.
   - It reads countdown and loading screens as game over.
   - We know from labs that a fast, reliable restart is worth whole attempts per game.
4. **Controls.**
   - The brief's keys sometimes differ from the real ones (WASD vs arrows, mouse vs keys).
   - Coach code was refused by the sandbox 23 times in 5 sessions; 20 of those were `lambda`.
   - Holds stay held; opposite keys get combined.
   - Agency (finding what the keys move) fails on textured or multi-colour sprites, scrolling views and mouse-only games.
5. **The coach in real time.**
   - Replies take 1.5–36 s.
   - It writes new code in 59% of replies, and coach code dies in about 4 s on Off Line.
   - It binds the right kernel and then drops it (Flappy), or never binds it (T-Rex).
   - Turn-based play makes about 1 move per 3–10 s (Blarglike raw 2–6 against a human reference of 902).
   - Idle games get one click per 20–30 s.
6. **Per game, the extremes.**
   - Flappy raw 0–1 in every run; T-Rex raw 50–213; A Dark Room 0.05–0.26.
   - The same code on Breakout scored 0.82 and 0.30; on Hextris 0.74 and 0.14.
   - Variance this large means our agent's play is mostly luck on many games.

## 5. What we tried, with verdicts (don't re-propose these without new evidence)

| Idea | Result |
|---|---|
| Faster coach (think 600 tokens, every 8 s) | 0.173 vs 0.185: no gain |
| No code controllers / no actor | 0.119 / 0.128 vs 0.185: both help, keep them |
| Unstick + jump kernel (v10) | Pool mean equal; T-Rex up |
| Tetris "blocks" kernel (v11) | Tetris 0.86 vs 0.03; LB 0.332 (noise) |
| `ctl_hold` (refuse new code while the score rises) | No gain |
| 2048 expectimax + kernel stickiness + paddle kernel (v12) | 2048 0.71 vs 0.42; LB 0.392 (best, probably luck) |
| Score sensor (no-think reader) + epoch bandit over controllers (v13) | No gain; the bandit had bugs; LB 0.374 for the safe variant |
| Teammate's v14: 10 small switches (menu code, late code, error decay, quick restart, …) | LB 0.356 |
| **v15:** game card, named-object tracker ("looks"), skill library for coach code, code gate (dry-run new code), judge (controller trials with score evidence) | **Lost** lab 7 (0.093 vs 0.196, 3 games). An external review found the causes and every part was dropped: looks hijacks the planner's player position; the judge starves new code (8 of 30 controllers ever play); the gate drops the coach's fixes and rejects code on death-screen frames; a bigger prompt. See `handoff/v151_review.md`. |
| Public study rows: model tests controllers on a recording; controller ledger; more controller time | Means 0.368 / 0.349 / not better |

**Ideas already planned** (from the last two reviews; you may keep, change or kill them):
- **Patient player** for games whose screen waits: thinking on, up to 8 moves per reply, all 3 slots, a second sampled plan. Estimated +0.04 to +0.06 h.
- **CPU clicker/idle loop:** about +0.025.
- **Best-of-run play late in the game:** +0.005 to +0.01.
- **Key probe** in the first 3 s: about +0.005.
- Rejected by the last review: a second model, death memory, `sequence` search, a CPU digit reader. You may overturn these with arguments.

Those total about +0.08 h → public about 0.44. **That isn't enough. We need about +0.27 h.** This is why we're asking you.

## 5b. The central choice: which lever carries the score

Our agent has three ways to turn a model's understanding into points. Every gain so far came from one of them, and each has a known ceiling.

| Lever | What it is in our code | Evidence |
|---|---|---|
| **1. Coverage:** a specialised player per game class | `kernels.py`: field/dodge, jump, blocks (Tetris), merge (2048), paddle; the coach binds one by name | Huge where it fits: Tetris 0.03 → 0.86, 2048 0.42 → 0.71, T-Rex up. Zero where nothing fits. Binding is unreliable: the coach never binds jump on T-Rex, and drops flap on Flappy after 12 s. |
| **2. A stronger generic robot:** CPU players that work on any game | Agency tracker + field planner (`kernels.FieldKernel`), explorer, starter, attempt tournament, replay | Off Line: the planner survives 15–18 s, coach code 4 s. But on the 8 pool games with no fitting kernel, every version scores about 0.13. |
| **3. A better coach programmer:** the model writes a dynamic controller per game | `coach.py` CODE → `kernels.CodeController` sandbox | It helps (no code: 0.119 vs 0.185), but the code is weak: it dies in 4 s, is rewritten in 59% of replies, and every attempt to select or test it better gained nothing. |

**Decide how much of the design each lever carries, per game class, and why.** A middle path is allowed too: for example, the model picks and configures parametric robots (a few numbers) instead of writing code. Whatever you choose, the agent must play **any** game the hidden set can contain, not just our test games:

- **Coverage map.** Build a taxonomy of games along the axes that decide how they must be played:
  - input: keys, mouse aim, click, drag, text;
  - time: waits for input, slow real time, fast reflex;
  - objective: points, money, distance, survival time, levels, a timer to minimise;
  - view: single screen, scrolling, grid, menu.

  The 32 games span 10 genres (platformer, shooter, puzzle, racing, …; see the overview). For each cell, say which lever plays it, the expected score, and which of our 4 samples, 12 pool games and 33 jam games test it. Name the cells nobody covers.
- **Generalisation test.** Split the open games into a development set and a held-out set that you never tune on. The keep rule for any component is its score on the held-out games, not on the games it was built against. Say how to get more held-out variety cheaply: more open-source browser games, jam games, games made from templates.
- **No overfitting to the samples.** The private board has no sample games. A component that helps only the 4 samples is worth 0 on the private board.

## 6. What to read (in the zip)

1. This prompt; then `handoff/v151_review.md` and `handoff/v15b_audit.md` (the two latest reviews: what's broken, where the points are)
2. `docs/RULES AND OVERVIEW.txt`, `harness/gga/protocol.py` and the rest of `harness/gga/` (exact timing and semantics), `harness/games.json` (sample briefs and reference values)
3. `agent_src/kestrel/agent/kestrel/core.py`, `coach.py`, `kernels.py`, `act.py`, `vis.py`, `brief.py`, `turnq.py`, `cfg.py`
4. `logs/` (what the real model actually does; `lab6-v13.log` and `lab7-v15-partial.log` are the newest)
5. `notebooks/v15-architecture.ipynb` (how the server is launched and the agent is written; its CONFIG cell)
6. `agent_src/kestrel/local_eval/` (lab builder, pool, local runner, stand-in model) and `agent_src/kestrel/runs/` (CPU checks and simulations)

## 7. What I want back

**A. The architecture that reaches h ≈ 0.45 (main part; take the space).**
- Start from first principles: what a game score is, what the harness keeps (the best value), what 10 minutes allow, what a 125B model can do in 0.2 s, 2 s, 20 s and 90 s, and what the CPU can do in 200 ms.
- Then design the agent:
  - components and their contracts;
  - which model calls, with what prompt, how often and on which slot;
  - what runs on CPU;
  - how it decides the game class and switches strategy;
  - how it uses the 10 minutes (explore, then exploit?);
  - how it uses `sequence`, restarts and the "best value is kept" rule.
- **Your answer to section 5b first:** how much each lever carries (coverage / generic robot / coach programs / a mix), with numbers, and the coverage map, including the cells nobody covers yet.
- **Then the basics (section 4b), one by one.** For each of the 6 problem groups, say how your design removes it on any game: start, score and money reading, game over and restart, controls, coach timing, variance. Give the mechanism, what it costs per step and on the server, and a CPU or lab test that proves it.
  - **The score reader especially.** How the agent finds THE number the game is scored on: current, not best; money vs income vs total; distance vs speed; levels; a timer to minimise. Also how it reads it reliably and cheaply enough for everything else to learn from it.
- Per game class (turn-based/puzzle, idle/clicker, menu/management, platformer, shooter, racing, rhythm/reflex, physics, …): the expected score with your design, and why. Weight each class by how often it is likely to appear in 16 hidden games. The arithmetic must reach about 0.45, or tell us honestly where it falls short.
- If coach programs stay a lever: how to make a 125B model write controllers that survive. That means what the model must see, what library it calls, how the code is tested before and during play, and how it improves across attempts. If you think the model can't, say so and move the weight to the other levers.
- Consider bold options and judge each in numbers:
  - a different or extra model (smaller VLM, fine-tuned policy);
  - training on many open-source browser games offline (BC/RL with the 96 GB GPU at home, weights shipped as a dataset);
  - a learned world model or frame predictor;
  - program synthesis of whole game policies with self-testing;
  - search over `sequence` programs using restarts as simulator calls;
  - self-play on the jam set to build a strategy library keyed by game class;
  - using the 9 h budget's slack;
  - anything else.
- Name what #1 is most likely doing with the same model, and how we would match it.

**B. What to keep from Kestrel**, what to delete, and what to rewrite (module-level).

**C. Out-of-the-box ideas we haven't listed.** At least 5, each with:
- the mechanism;
- why it generalises to unseen games;
- the expected gain in h, with arithmetic;
- the cost in days;
- the risk;
- a test that needs no submission.

**D. The plan to 1 March.**
- Weekly milestones, with a go/no-go test for each.
- Our test budget: about 24 game pairs per 4-hour lab, at most 1 lab per day, and up to 5 submissions per day. Say whether we should use more submissions as an evaluation channel, and how, given public = 12 hidden games only.
- What to build in the first 72 hours.

**E. Code.** Write the first core module of your design in full:
- runnable, in our style (Python 3.11, numpy, PIL, optional cv2, no new pip dependencies unless shipped as wheels);
- behind a `cfg.py` switch, default off;
- with a CPU check in `runs/`.
Also write the exact prompts your design sends to the model.

## Rules

- Tag claims MEASURED / GUESS / NOT TESTED. Cite file:function when you talk about our code.
- No code specific to the hidden games (we can't see them). Sample-game solvers stay.
- Every component must name the game classes it serves and the held-out games that test it. "It worked on game X" is not evidence for unseen games.
- Fix the basics before strategy. If a part of your design needs a reliable score, start or restart, say which part of your design provides it.
- Numbers over adjectives. Depth on the few ideas that can move h by +0.05 or more; skip the small ones.
- If you conclude 0.588 is out of reach for any design within the rules and the time, say so, give the highest reachable target, and design for that instead.
