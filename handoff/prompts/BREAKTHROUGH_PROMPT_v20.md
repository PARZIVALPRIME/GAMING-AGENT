# Prompt for Claude: the breakthrough for the Kaggle "Generalist Gaming Agent" (target: beat 0.588)

You are getting a zip, `gga_handoff_v20.zip`, with our whole project (what is inside: section 9). Read this prompt
first; it tells you what exists, what was measured and what we learned, so you do not pay to rediscover it.

Who you are here: the best game-AI engineer in the world, working to take first place. Not a reviewer, not an
advisor: you own the result. Think the way whoever holds 0.588 thinks: what insight makes an agent score on ANY
browser game it has never seen, in 10 minutes, with one GPU and no internet?

The situation: twenty-plus versions were built by switching switches on one architecture (VLM coach + fast actor +
model-written controllers). Nothing moved the score beyond noise. Earlier prompts to reviewers (in
`handoff/prompts/`, answers in `handoff/reviews/`) produced more layers on the same recipe; every one was neutral
or negative when measured (section 4). We want a breakthrough. If after looking at the evidence you believe the
existing recipe can still be pushed far, argue it with evidence; otherwise build the different thing.

You decide the method, the order, the depth and how long you work. The only limits:
- Do not consume more than USD 200.
- Nobody will run anything for you: no Kaggle access, no GPU runs, no submissions during your work. Your evidence
  is what is in the zip (logs, results, reference notebooks, game source code) and whatever you can run yourself.
  If your environment runs Python or a browser, use it as much as you like; if it does not, reason from code and
  logs and say so. Since the model cannot be run, prefer designs whose score-deciding parts you can verify
  offline, and give the model a safe fallback when it is slow or wrong.
- Never print secrets (there are none in the zip; if you find one, ignore it).

Practical tip: notebooks are large single-line JSON (up to 700 KB). Extracting the cells you need is far cheaper
than reading them whole.

## Why our earlier prompts failed (learn from this first)

Five earlier prompts (`handoff/prompts/`) got thoughtful answers (`handoff/reviews/`) and none moved the score:
1. They asked how to improve the existing agent, so every answer was another layer on the same recipe (game card,
   appearance tracker, judge, move queue, patient lane, marks ...). Each was plausible; none was big.
2. Nobody tied the design to the arithmetic. 0.588 needs a hidden-game mean of ~0.45; none of the answers showed,
   game family by game family, where that 0.45 would come from.
3. The model stayed the player. Most ideas improved how we talk to the model, but the model is a weak, slow player
   (section 4, lesson 2). The big wins we ever had came from code that plays (Tetris, 2048, sample solvers).
4. Decisions were made on lab scores whose noise (up to 0.6 on one game) was larger than the effects measured.
5. The output was mostly documents and switches, not a finished, verified agent.

## How to think about this (what a top-1% competitor does)

- Start from the score function, not from the agent. Score = best value reached in 10 min, normalised between
  "do nothing" and a human reference, capped at 1. Ask where points are cheap: which metrics reward survival
  time, which reward any progress at all, how a game over costs nothing, what a human reference of e.g. 902 or
  5760 (see `generalist-gaming-agent/games.json`) implies about how far a good player gets in 10 minutes.
- Form explicit hypotheses about how 0.588 is achieved and test each against the evidence. For example: much more
  code and far less model in the play loop; a large library of genre players; search with restarts using the
  score as fitness; heavy model thinking only where games wait for input; recognising well-known open-source
  games from the brief and the first frames (check `docs/RULES AND OVERVIEW.txt` for what is allowed, and stay
  within the rules); something we have not thought of. Rank them by expected gain and how much of it you can
  verify.
- Do not anchor on the public notebooks or on our agent. They all sit at ~0.36 on average; their best scores
  (0.41-0.43) are luck. Think from the games and the score function upward, as if nothing existed yet.
- Look at the actual games. The practice, gym, jam and pool games in `games/` are real open-source browser games
  of the kind the hidden set contains. Their source code tells you exactly what the controls, the score and the
  game-over conditions are, and how a player that gets points would have to behave.
- Do a pre-mortem before you build: assume your design scored 0.36 on the board; what are the three most likely
  reasons? Fix those first.
- Robustness first, cleverness second: on 16 unseen games a crash, a frozen menu or a wrong key map is a zero,
  and zeros dominate the mean.

---

## 1. The competition (facts, from `docs/RULES AND OVERVIEW.txt`)

- 32 browser games, each played 10 minutes in a headless Chromium. The agent gets a screenshot (JPEG) and
  replies with an action every 200 ms "grid point" (the game runs at 20 fps and never waits). One decision may
  take up to 90 s, but a slow reply simply lands on a later grid point; the game keeps running.
- Actions: `click`, `press_key`, `sequence` (timed program of key/button/pointer steps, up to 200 steps),
  `skip` (keep the running program), `wait`, `drag`, `scroll`... (`generalist-gaming-agent/gga/protocol.py`).
- Each game gives only a text brief: `description` + `controls`. 28 games are hidden. The 4 public sample games
  (asteroid_capitalist, blarglike, cavebots, off_line) also send `game_id`.
- Score per game = best in-game value reached in the 10 min, mapped to [0, 1] between "do nothing" and a human
  reference, capped. Doing nothing = 0. A game over costs nothing except time: restart at once.
- Public LB = mean over 16 games = 4 samples + 12 hidden. Private LB (the final rank) = the OTHER 16 hidden
  games, no samples. So anything that only helps the samples is worth 0 on the final rank.
- Hardware: 1 x RTX Pro 6000 (96 GB). Internet off. Notebook <= 9 h; server must start serving by 15 min.
- 5 submissions per day. The scored run's logs are NOT visible to us (only the commit run's pre-flight).
- Leaderboard (20 Dec): top 0.588 (frozen since 7 Dec), gold ~0.446, silver ~0.411, bronze ~0.398.

Arithmetic that matters:
- The 4 sample games are solved by public scripted pixel solvers (~0.8-1.0 each). So public = (~3.5 + 12 x h)/16.
- Our hidden-game mean h is ~0.10-0.19. 0.588 public needs h ~0.45; gold needs h ~0.26.
- The private board has no samples: there our real score IS h. A breakthrough must raise h, i.e. the hidden games.

## 2. Model and serving (what everyone uses)

- Qwen3.8-Flash-Next 125B MoE (6B active), W4A16 AutoRound (`dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`)
  or the lighter FP8-PLE mirror (`dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple`, 129 GB vs 185 GB), MTP
  drafter (`dfranzen/albucino-qwen3-8-flash-next-drafter`), SGLang Pennyroyal wheelhouse
  (`dfranzen/pennyroyal-v253`, CPython 3.12 server). Vision input, thinking on/off via chat template.
- Typical: MAXREQ 2 (coach + actor in parallel), CTX 64-96K, speculative decoding 3 steps, prebuilt SM120 cache
  cuts startup to ~6.5 min (`ref_workbooks/gga-0-414-sglang-cache-builder.ipynb`).
- Latencies seen: actor (no thinking, 1 image, ~60 tokens) ~0.3-0.5 s; coach with 2-3K thinking tokens 4-35 s.
- Measured in public (`gga-sample-games-briefs-and-the-cost-of-thinking`): a PERFECT scripted Off Line player
  scores 0.825 with 0 s delay, 0.259 with 0.4 s delay, 0.118 with 1.25 s delay. Reply latency kills real-time play.
  Also: a smaller/faster model (Gemma 26B-A4B) scored lower than a slower bigger one: faster is not automatically better.

## 3. Our agent "Kestrel" and every version we scored

Kestrel = reflex-first: step() answers every grid point in <85 ms from pixels (starter for menus/restarts,
explorer, built-in kernels), while a background VLM "coach" (every ~5-12 s) reads screenshots + brief and either
binds a built-in KERNEL (parameterised controller: field/MPC mover, click, cycle, jump, blocks=Tetris,
merge=2048 expectimax, paddle), writes CODE (a Python controller run at 5 Hz in a sandbox), or plays MODE turns
(one ACT per settled screen). A fast "actor" lane (no thinking, ~1 line/s) plays when no controller does.
Sample games -> public solvers. Source: `kestrel/agent/kestrel/` (current, v14 line + v15/v19 switches, mostly
off), `v12plus/agent/kestrel/` (v12 = best, plus 5 new switches).

| Version | Public LB | What it was |
|---|---|---|
| v01 | 0.352 | first Kestrel |
| v02 | 0.328 | |
| v03 | 0.318 | |
| v05.1 | 0.386 | prompt/scoring baseline later kept "word for word" |
| v07 | 0.352 | menu stack |
| v08 | 0.333 | first real-model build |
| v09 hidden-only | 0.110 | skipped the 4 samples: hidden-12 mean 0.147 |
| v11 | 0.332 | + Tetris blocks kernel, controller hold |
| v11-hybrid | 0.330 | the PUBLIC 0.429 notebook run by us: same code, 0.10 lower |
| **v12** | **0.392** | + 2048 expectimax, kernel stick, paddle kernel (our best) |
| v13 | 0.374 | + score fix, tactic gate, kernel trial (2 slots) |
| v14 (teammate) | 0.356 | v13 + 10 behaviour switches (quick restart, late/menu code, calm guard ...) |
| v16 (teammate) | 0.352 | v14 + coach memory, tried-program table, cut guard |
| v19 candidate | 0.327 | v14b settings + link ban + merge fix, 3 server slots |

All 12 Kestrel scores: mean ~0.35, sd ~0.025. v12/v13 line (0.392, 0.374) vs v14 line (0.356, 0.352, 0.327) is
the only pattern, and it is weak (2 vs 3 samples). Notebooks: `submissions/` (file name carries the score).

Not yet submitted: `drafts/v12plus.ipynb` = v12 + control-contract filter, failure "reflect" notes, cross-game
memory, OBJECTS appearance tracker (`s.see/s.all`), endgame note. GPU lab req_4 vs the same notebook with the
switches off (8 practice games, 3 min): 0.181 vs 0.193, 0 errors, 100% on time (noise-level difference).

## 4. Everything we tried and what it showed (do not repeat without a new reason)

Labs = Kaggle GPU runs on open-source games with score readers (pool of 12 GitHub games, practice pack of 14,
gym of 11, jam set). Logs in `logs/`, digests via `kestrel/local_eval/lab_digest.py`.

| Idea | Result |
|---|---|
| Coach thinking budget 600 / 1200 / 2500 / 3500 | flat (ours and public) |
| No CODE / no actor | worse (lab2: 0.119 / 0.128 vs 0.185) |
| Unstick + jump kernel (v10) | pool equal; T-Rex 0.14 vs 0.05 |
| Tetris blocks kernel (v11) | Tetris 0.86 vs 0.03; all other games equal |
| 2048 expectimax (v12) | 2048 0.71 vs 0.42 |
| Score sensor + 45 s controller contest (v13) | never reliable; contest bugs; shipped off |
| v14 teammate switches | LB 0.356 (lower than v12/v13) |
| v15: game card, looks tracker, skills, code gate, judge, move queue | lab7 worse (0.093 vs 0.196); looks cost 130 ms/step |
| Patient turn lane (use_patient) | no gain |
| v19 "Final A": one stateful model conversation for waiting/slow games | 0.198 vs 0.212 (5 games) |
| v19 basics (evidence-based "in play", tempo classes, watchdog), no model | 0.097 vs 0.107 (14 games) |
| v19 numbered Set-of-Mark boxes for clicks | klondike 0 vs 0.019, blarglike 0.001 vs 0.003 |
| v12+ (section 3) | 0.181 vs 0.193 (8 games), clean |
| Lab noise | identical code differs 0.03-0.07 in a 12-game mean, up to 0.6 on one game |

Lessons:
1. Every layer added on top of "coach + kernels" was neutral or negative when measured. Switch-tuning is exhausted.
2. The only clear wins were CPU game-specific players (Tetris placement, 2048 expectimax, sample solvers). A
   solver turns a 0.03 game into 0.8. The model's play quality and click precision are the bottleneck; the model
   does not play well by itself.
3. High CPU action rate beats model play on clicker / tower-defence games (Canvas TD 0.42 reflex vs 0.28 model).
4. A 12-game lab cannot see a 0.02 change; a single LB submission cannot either (sd ~0.02). Only big effects
   (+0.05 h or more) are detectable, and only those matter for 0.588 anyway.
5. Process failures cost us: wrong game lists, no per-run timeouts, labs that never started the model.

### 4b. Every per-game score we ever measured (all Kestrel versions, all labs; 3-10 min runs)

This is the ground truth of where the points are and are not. Mean over all runs (n), best single run.

| Game (family) | n | mean | best |
|---|---|---|---|
| elematter (tower defence) | 6 | 1.000 | 1.000 |
| pool_breakout (paddle, paddle kernel) | 44 | 0.487 | 1.000 |
| fair_mines (minesweeper-like) | 6 | 0.513 | 0.550 |
| pool_2048 / g2048 (merge, expectimax kernel) | 44 / 18 | 0.423 / 0.369 | 0.730 / 0.648 |
| canvas_td (tower defence) | 18 | 0.361 | 0.458 |
| pool_tetris (blocks kernel) | 44 | 0.346 | 0.878 |
| pool_racer | 44 | 0.229 | 0.374 |
| asteroid_capitalist (sample, without its solver) | 12 | 0.203 | 0.363 |
| brick_breaker | 6 | 0.187 | 0.191 |
| pool_pong | 44 | 0.182 | 0.556 |
| pool_asteroids | 44 | 0.174 | 0.344 |
| pool_platformer | 44 | 0.164 | 0.300 |
| off_line (sample, without its solver) | 11 | 0.125 | 0.222 |
| pool_hextris | 44 | 0.114 | 0.743 |
| pool_adarkroom (incremental) | 44 | 0.101 | 0.262 |
| black_hole_square (puzzle) | 3 | 0.083 | 0.083 |
| pool_trex (runner) | 44 | 0.082 | 0.149 |
| pool_pacman | 44 | 0.080 | 0.200 |
| progress_knight (idle) | 6 | 0.069 | 0.077 |
| zero_volt_x (shooter) | 3 | 0.030 | 0.030 |
| klondike (cards) | 24 | 0.019 | 0.058 |
| falling_blocks | 6 | 0.019 | 0.021 |
| pool_flappy | 44 | 0.015 | 0.033 |
| radius_raid (shooter) | 15 | 0.010 | 0.015 |
| blarglike (sample, without its solver) | 30 | 0.002 | 0.006 |
| space_huggers (platformer), a_dark_room, bounce_back (action), puttlab (golf), pulsegrid (rhythm), bullet_storm | 6-15 each | 0.000 | 0.000 |

Read it this way: where a code player exists (paddle, 2048, Tetris, tower defence by clicking fast) the score is
0.35-1.0; where the model has to play, it is ~0-0.1. Half of all the games we tried score nearly zero. 0.588
requires turning most of these zeros into real scores on games nobody has seen before.

### 4c. What h ~0.45 means concretely

Over 16 hidden games, h = 0.45 is for example: 6 games at ~0.9, 5 at ~0.4, 5 at ~0.1. So roughly a third of the
unseen games must be played near human reference level, and almost none may stay at zero. That does not happen by
playing slightly better everywhere; it happens by being able to really solve many different games. Your design has
to explain how unseen games get solved, not merely attempted.

### 4d. Resources almost nobody uses fully

- The GPU sits mostly idle: two requests at a time, and MAXREQ 4 serving is shown to work
  (`gga-c3lite-serving-bench.ipynb`). 96 GB, one 6B-active model: many parallel calls are affordable.
- 10 minutes per game is ~40 coach-length model calls or hundreds of short ones, and the game restarts for free:
  enough for an iterative write-test-measure loop per game, if a progress signal exists.
- Each observation carries the recent `frames` (not just one image), the held input state, and the outcome of the
  previous action (`obs.last_action`: frame it landed on, errors). `sequence` programs run up to 200 steps without
  any model call.
- The CPU can run perception, search and simulation at 20 fps between model replies.

### 4e. What we know works, partly works, is untested, or hurts

Proven (measured, keep unless you replace them with something better):
| Component | Evidence | Where |
|---|---|---|
| Scripted sample-game solvers | ~0.8-1.0 on the 4 samples (public board only) | `v12plus/agent/solvers/` |
| Start step: leave title/menu/game-over from the brief's inputs + screen change, remember what worked | +0.18 locally (public table); menu decisions 52-153 -> ~10 | `kestrel/agent/kestrel/core.py` `_starter` |
| Code players for known game types | Tetris 0.03 -> 0.86; 2048 0.42 -> 0.71; paddle (Breakout up to 1.0) | `kernels.py` (BlocksKernel, PaddleKernel), `merge.py` |
| Fast CPU clicking for TD / clicker | Canvas TD 0.42 reflex vs 0.28 model; elematter 1.0 | kernels ClickKernel, explorer |
| Game-area crop, 1.5 s program commit window, input/effect attribution | part of every 0.36+ stack | `core.py` `_perceive`, `_credit_input` |
| Background model call, never on the step path | every step answered on time (100% on-time in all our labs) | `coach.py` |
| 2 server slots, v12 serving cells | the only serving setup proven in scored reruns | `submissions/version-12-0.392.ipynb` |

Partly proven (worked in a narrow test, never shown on the board):
| Ingredient | Evidence |
|---|---|
| Appearance tracker (coach boxes objects, code finds them) | 147/158 vs 56/158 exact boxes; 12-run mean 0.380 vs 0.364 |
| Survival tournament: keep the controller whose attempts last longest | works mechanically; no board result |
| Failure notes after a game over | local 7/10 jam wins |
| Player finding by agency (what moves with the keys) | works on two-colour sprites and decoys offline |

Untested, and in our view the most promising:
- A progress signal for every game (HUD digit reading, survival time, screen novelty) so the agent can measure
  its own play during the 10 minutes. Without it nothing can be searched or learned; with it, everything can.
- Search during the game: restart is free and the score is the best value reached, so many attempts with varied
  controllers/parameters, keeping the best, is allowed and cheap.
- Model as programmer, not player: it writes and repairs code players, judged by the progress signal.
- Many parallel model calls (GPU mostly idle).
- A broad library of code players per game family, bound to an unseen game by the model in one call.
- Model-free control from optical flow and action-response agency (public UCB1 notebook).

Measured harm or zero effect:
- Extra layers of prompting around a model that plays directly; deeper or shallower thinking; more switches.
- Anything costing >50 ms per step on the step path (v15 looks: 130 ms, on-time fell to 92%, scores halved).
- A third server slot (only our worst submission used 3).
- Trusting one lab run or one submission to decide anything.

This list is what we know, not a limit. If the winning design needs something nobody here has tried, invent it.

### 4f. Some ways a top competitor might approach this (optional)

These are thoughts, not a procedure. Use them, ignore them or replace them with your own approach.
- Study the test distribution before the model: what kinds of games a benchmark like this picks (the 4 samples
  and the practice pack show the style: small open-source jam/js13k games, about ten genres, simple controls,
  a numeric score), and what a human does in the first 30 seconds of each.
- Exploit the metric honestly: best value within 10 minutes, free restarts, normalised to a human reference.
  Find for each family the cheapest behaviour that reaches a large fraction of that reference.
- Build the measuring instrument first (a progress signal you trust), then the player.
- Prefer one mechanism that solves many games over many mechanisms that each solve one.
- Make failure impossible before making success likely: every game must leave its menu, get inputs that do
  something, restart, and never crash.
- Be ruthless: drop anything that does not serve the 0.45 arithmetic, including our code.

## 5. The public field (reference notebooks, all in `ref_workbooks/`)

Read this section as background, not as a guide. These notebooks are not the bar: their 0.41-0.43 scores are lucky
single draws of a family whose real average is ~0.36 (78 submissions, sd 0.02). Beating them means nothing; our
target is 0.588, far above anything public. Borrow a component only if it clearly serves your design; do not
inherit their architecture, their assumptions or their ceiling.

Family "ozertuu / kindasomethin Turn Mode v2" (most public scores come from here):
- `gga-agent-0-429.ipynb`, `gga-generalist-agent-baseline.ipynb`, `generalist-gaming-agent-graph-loop.ipynb`:
  public 0.429. Start step (menu bypass) + fast 1-image actor called every ~0.25 s (no thinking, one DSL line) +
  stateful background coach (one conversation per game, 64K ctx, trim at 44K keeping 3 exchanges, ~2K thinking,
  every ~15 s) + coach-written Python controllers at 5 Hz + MODE turns + game-area crop (up to 3x) + 1.5 s
  program commit window (skip while a timed program runs) + input/effect attribution fix (the change seen at the
  next grid point belongs to the PREVIOUS program). Their measured table: start step +0.18 locally; think mode
  detector fails; learned "not running" classifier 0.785 acc (fails); re-aiming on newest frame null.
- `gga-many-versions-no-clear-gain.ipynb`, `gga-18-versions-no-clear-gain-lb-0-414.ipynb`,
  `generalist-gaming-agent-variance-0-332-0-409.ipynb`: 78 submissions of one family, mean 0.364 sd 0.020, best
  single 0.414. Only "looks" (coach boxes OBJECTS; appearance tracker; `s.see/s.all`) cleared their margin bar:
  12-run mean 0.380; exact box 147/158 vs colour 56/158. Nulls: deeper/faster coach, faster actor (318->287 ms),
  stagnation nudge, third controller stream, random opening, turn mode off (0.341, 1 run).
- `gga-0-415-thinking-coach-fast-actor-turn-mode.ipynb`, `gga-rebuild-0-399-credited-kindasomethin.ipynb`:
  0.399-0.415 range; start-step cap (10 s per menu), stall frame (older 384 px frame when stuck), settle timings.
- `gga-0-414-sglang-cache-builder.ipynb`: prebuilt SGLang cache (6.5 min startup); failure notes "REFLECT:
  cause; change" (local 7/10 jam wins).
- `gga-agent-qwen-actor-and-background-coach.ipynb`: parser robustness for digit keys; v70 0.420, v92 0.365.
- `gga-flashnext-v8.ipynb` (our teammate, public 0.411): 0.429 base + cross-game persistent memory, controllers
  for clicker/TD/grid/merge too, control-contract filter, OBJECTS tracker, coach Python TOOL on live pixels,
  96K ctx trim 72K/4 pairs, FP8-PLE checkpoint, endgame push.
- `qwen-you-have-10-minutes-gga.ipynb`: physics reflex (gravity estimate), stall recovery, controller trial/revert.
- `gga-flexv34-predictive-credited-fork-d21..d24`, `gga-v55-predictive-credited`, `how-to-gga-flexonafft-v69-repro`:
  3-frame motion prediction for aiming/dodging, controller trial on current frame, flash resume.
- `how-to-gga-r4-scene-change-gate.ipynb`: controller freezes on >22% frame change, resumes when the field returns.
- `gga-visual-cycle-memory-qwen3-8-flash-next.ipynb`: loop detection on a 30x15 grid (periods 2-7), tactic switch hints.
- `gga-grid-navigation-candidate.ipynb`: early short thinking; start step cuts menu decisions 52-153 -> ~10.
- `gga-real-time-dual-system-offline-vlm-agent.ipynb`, `gga-v56-two-tier-125b.ipynb`, `gga-c3lite-serving-bench.ipynb`:
  dual-system timing; MAXREQ 2 keeps actor independent of coach; MAXREQ 4 serving passes.
- `gga-sample-games-briefs-and-the-cost-of-thinking.ipynb`: the latency table in section 2; brief templates fail
  on 2/4 sample menus.
- `gga-first-agent-qwen-and-pixel-solvers.ipynb`, `gga-baseline-v8-video-3min.ipynb`, `gga-v7-hud-3min-video-check-the-output.ipynb`:
  0.359-level baselines, video/HUD checks.
- `optical-flow-agency-ucb1-for-real-time-pomdps.ipynb`: NO model: optical-flow saliency, agency discovery from
  action->response correlation, UCB1 bandit over control primitives (PD corridor, cursor aim, grid search, UI
  contour targeting), <20 ms per frame. Unexploited by the top stack.
- `gga-starter-drex-max-decision-model.ipynb` (255-option one-pass decision model), `gga-starter-gemma-4-31b-on-transformers.ipynb`
  (Gemma baseline, ~0.14), `lt14-ltcc-siglip2-...`, `r61-segformer-...`, `r62-upernet-...` (vision backbones, not
  agents), `gga-v35-opt4-field-freshness.ipynb` (undocumented).

Conclusion of the field: everyone (us included) sits at 0.35-0.43 with the same recipe "VLM coach + fast actor +
model-written controllers". 0.588 is ~10 sd above that mean. Whoever has 0.588 does something structurally
different. Your job is to find what, and go past it. Copying or tuning the public recipe cannot get there.

## 6. What we want from you

The outcome we want is an agent that plays every hidden game well and reaches 0.588 or beyond. How you get there
is yours to decide; below is what we think matters, use it as a starting point, not a checklist.

Before building anything big, write your prediction table (item 3). If its weighted total is far below 0.45, the
missing idea has not been found yet; keep looking for it before coding. That search is the most valuable thing you
can spend the budget on. Use the per-game table in 4b to check every claim: which of those zeros does your design
turn into real points, and why would it work on a game it has never seen?

1. Diagnose, with numbers from the logs: why does the common recipe plateau at h ~0.15-0.25? For each game in our
   labs (logs/lab1-lab7, logs/v19/req1-req4 lab_runs, logs/testbed), classify where the points were lost: never left
   the menu, wrong controls, too slow, no strategy, no restart, wrong score target, precision (clicks/drags).
   Which losses would a different architecture recover, and how much?
2. Consider every game in the world that can appear as a small open-source browser game (js13k entries, jam
   games, classic clones): arcade action, shooters, platformers, runners, flappy, racing, paddle/ball, Tetris,
   2048/merge, match-3, Snake, Minesweeper, Sokoban, solitaire/cards, board games (chess/checkers/reversi/go),
   puzzles (sliding, lights-out, nonograms, sudoku), word games, idle/clicker/incremental, tycoon/management,
   tower defence, RTS-lite, roguelikes/dungeon crawlers, adventure/point-and-click, rhythm, physics/golf/angry-birds,
   typing, quiz, drawing, fishing, pinball ... For each family: how a generalist gets points in 10 minutes, what is
   detectable from pixels + brief, which part needs a model and which part code can do, and an estimated score a
   strong generalist gets there. The 32 competition games were chosen to span ~10 genres (their games.json lists
   genres for the samples; the practice pack mirrors the style). Every hidden game must get a real attempt.
3. Design ONE architecture for h >= 0.45 on unseen games, or show credibly the best reachable and what it takes.
   Give a table: game family -> expected share of hidden games -> expected score now -> expected score with your
   design -> why. The weighted sum is your prediction; be honest about uncertainty.
   Directions worth weighing (not prescriptions; find better ones if they exist):
   - A large library of CPU genre solvers/skills (Tetris and 2048 showed 0.03 -> 0.8), with the VLM only
     classifying the genre and binding parameters (board box, keys, colours) once, then code plays at 20 Hz.
     How many families cover most of the games? How to detect the family reliably from brief + first frames?
   - Model-free closed-loop control from pixels (optical-flow agency + bandit over primitives, as in the public
     UCB1 notebook) for all real-time games, so latency is ~0, with the VLM only for menus and goals.
   - Using the 10 minutes as a learning budget: the score is the BEST value reached, deaths are free, so
     systematic exploration / evolutionary search over controller parameters per game (restart, try, keep the
     best) may beat one-shot reasoning. Search over CODE written by the model, scored by the game's own progress
     signal (score read from the HUD, survival time, screen novelty).
   - A world model / simulator fit online from frames for simple games (grid games, falling objects).
   - Reading the score from the HUD reliably (digit OCR on the score region) as the fitness signal for all of it.
   - Everything real-time in code at 20 fps; model calls only asynchronously and only for what code cannot do.
4. Build it, completely:
   - code in a new package `agent2/` (reuse anything from `kestrel/` or `v12plus/` that is proven: starter,
     crop, commit window, attribution fix, sample solvers in `v12plus/agent/solvers/`, Tetris/2048 kernels);
   - offline tests that prove each component on recorded or synthetic frames (and on real games if you can run a
     browser: the practice/gym/jam games have score readers and run locally without the model);
   - a mock model server or recorded replies so the full agent loop is exercised without a GPU;
   - a notebook builder that produces a submission-ready notebook reusing the model-server and pre-flight cells
     of `submissions/version-12-0.392.ipynb` unchanged (they are proven in the scored rerun), 2 server slots,
     startup well under 15 min, and a pre-flight cell that fails the notebook if the agent cannot load or act.
5. A kill list: which parts of today's Kestrel to drop, and why.

Definition of done: the owner can take the notebook, submit it, and it runs all 32 games without crashing, never
misses the 90 s decision limit, leaves every menu, restarts after every game over, and plays every hidden game
with a real plan. Deliver `handoff/reviews/v20_breakthrough.md` (diagnosis, taxonomy, architecture, predicted
score table, what you verified and how, what remains unverified), the code, the tests, the notebook.

## 7. The folder and the tools

This is our full repository; the zip holds most of it (section 9 lists what is in and out).

```
gamingtest/
  README.md                 scoreboard and labs table
  docs/                     RULES AND OVERVIEW.txt, scoring_logic.png, TO_AGENT.md (older briefing)
  generalist-gaming-agent/  the competition harness: gga/ (protocol.py, game.py, inputs.py, state.py readers),
                            kit/ (Chromium, Playwright wheels), games.json, assets/ (the 4 sample games), kaggle_evaluation/
  submissions/              every scored notebook, score in the file name (best: version-12-0.392.ipynb)
  drafts/                   unscored notebooks (v12plus.ipynb, v12plus-off.ipynb, old v05-v09)
  experiments/              lab notebooks (lab1-lab8, testbeds), base notebooks, run_requests/req_N (GPU lab requests)
  logs/                     Kaggle logs: v02-v16 submissions' commit runs, lab1-lab7, testbed/, v19/ (req1-req4 + lab_runs)
  ref_workbooks/            37 public/team notebooks (section 5)
  v12plus/                  v12 source extracted + 5 switches; build_v12plus.py builds drafts/v12plus*.ipynb
  kestrel/
    agent/kestrel/          current Kestrel source (core, coach, kernels, merge=2048, vis, act, brief, nav, looks,
                            card, judge, ledger, basics, simple, marks, xgraph, wm, turnq ...)
    agent/solvers/          public sample-game solvers (asteroid_capitalist, blarglike, cavebots, off_line)
    build_notebook.py       builds a submission notebook from agent/ (--set k=v, --slots N, --check)
    local_eval/             run_eval.py (harness runner), winrun.py (Windows + Chrome), pool.py (12 GitHub games),
                            practice_twin.py, make_lab.py (Kaggle lab notebooks; --practice/--gym/--samples/--jam,
                            --interleave, --variant tag=k=v, per-run timeout), make_request.py, lab_digest.py,
                            gauntlet_digest.py, test_agent.py (offline hardening suite)
    runs/                   check_*.py offline checks, bench_*.py
    REPORT.md, FINAL_NOTES.md, HANDOFF_*.md   older design notes
  handoff/
    prompts/                earlier prompts to reviewers (v15-v19)
    reviews/                reviewers' answers: v14_design, v15_review, v15b_audit, v151_review, v16_architecture,
                            v18_architecture, v14_ledger_review
    v19_block1/             block-1 report and GPU ledger (tuning vs held-out game split)
    zips/                   packaged handoffs, game zips (gga_games_v19_*.zip = competition/practice/gym+jam games)
    make_zip.py             packages a handoff zip (skips secrets)
  raju_claude/              teammate's daily notes
```

Game data for local runs (in the zip under `games/`):
- practice pack (Kaggle dataset `teddybrown414/gga-practice-pack`): 14 games with readers: g2048, black_hole_square,
  radius_raid, zero_volt_x, space_huggers, bounce_back, elematter, canvas_td, a_dark_room, progress_knight,
  klondike, canvas_cruiser, puttlab, pulsegrid.
- gym (`abishek9324/gga-game-gym`): 11 more (e.g. fair_mines, marble_maze, paddle_duel ...).
- jam test set (`alexchilton/gga-open-jam-games-test-set`), pool (12 GitHub classics: 2048, tetris, flappy, t-rex,
  hextris, pong, breakout, pacman, a dark room ...), packed as `games/gga_pool_src.zip`.
- Tuning vs held-out split used in v19 (`handoff/v19_block1/GPU_LEDGER.md`): never tune on the held-out games.

Local run (Windows, Chrome), if your environment allows it: `python kestrel/local_eval/winrun.py --harness
generalist-gaming-agent --agent <agent.py> --games <ids> --minutes N --blind` (set PYTHONPATH to the harness and the
agent dir; `use_llm=false` via env `KESTREL_SET` runs Kestrel without a model). Offline checks need
`PYTHONPATH=generalist-gaming-agent;<agent dir>`.

## 8. Final reminders

- The final rank is the private board: 16 hidden games, no samples. Optimise hidden-game play.
- Switch-tuning looks exhausted: small prompt or timing changes have never shown up on the board. Aim for the big
  effect, and estimate its size before investing in it.
- What has held up so far: start step, crop, commit window, attribution fix, sample solvers, Tetris/2048 kernels,
  2 server slots, the v12 serving cells. Keep them unless you have a better reason.
- Robustness is score: a crash, a stuck menu or a missed restart is a 0 on that game.
- Say clearly what you verified, how, and what you could not. If 0.588 is not reachable with this hardware and
  model, say what is, and build that.

## 9. What is in the zip

`gga_handoff_v20.zip` is our repository without the 700 MB Chromium kit and without old handoff packages:
- `BREAKTHROUGH_PROMPT_v20.md` (this file), `README.md` (scoreboard), `docs/` (rules, scoring picture).
- `generalist-gaming-agent/`: the competition harness code (`gga/`, `kaggle_evaluation/`, `games.json`) and the 4
  sample games (`assets/`). The browser kit (`kit/`) is left out: install Playwright + Chromium if you want to run
  games (`pip install playwright && playwright install chromium`).
- `games/`: `gga_games_v19_competition.zip`, `gga_games_v19_practice.zip` (14 practice games with score readers),
  `gga_games_v19_gym_jam.zip` (gym and jam games), `gga_pool_src.zip` (12 GitHub classics): the open games we test on.
- `kestrel/`: our agent source (`agent/`), notebook builder, local evaluation tools (`local_eval/`), checks (`runs/`),
  design notes (REPORT, FINAL_NOTES, HANDOFF_*).
- `v12plus/`: the v12 agent (our best score) plus 5 switches, and its notebook builder.
- `submissions/`: every notebook we submitted, public score in the file name.
- `drafts/v12plus.ipynb`: the unsubmitted v12+ notebook.
- `logs/`: Kaggle logs of submissions (commit runs) and every lab, including per-game agent logs and scores.
- `ref_workbooks/`: the 37 public and team notebooks summarised in section 5.
- `handoff/prompts/`, `handoff/reviews/`, `handoff/v19_block1/`: earlier prompts, reviewers' answers, the last GPU ledger.
- `raju_claude/`: a teammate's notes.
