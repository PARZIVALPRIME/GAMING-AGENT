# Kestrel — report

Written 21 December 2026. Final submission deadline: 1 March 2027.

Every statement below is labelled by how it is known: **[source]** read in the harness or rules, **[measured]** run in this workspace (CPU sandbox, no GPU, no model), **[public]** reported by a public notebook or paper and not re-verified by me, **[hypothesis]** not yet tested.

## 0. Where this stands

What exists and has been run: the agent (`agent/`), two generated notebooks, a local evaluation that scores three of the four sample games through the harness's own reader mechanism, an ablation/compare tool, and an offline test suite.

What has not been run, because this workspace has no GPU and no model weights: the coach with a real model, and the notebook's model-server cells and final `GGAInferenceServer().run()` cell on Kaggle. The coach path was exercised end to end against a scripted stand-in server only. Treat everything that involves the model as unproven until the first submissions come back.

The honest headline is therefore narrow: **with no model at all, hidden identity and 1-minute episodes, the reflex layers score 0.124 on off_line and 0.13–0.16 on asteroid_capitalist, against 0.004 and 0.000 for the organizers' template** [measured]. That is a floor to build on, not a leaderboard prediction.

## 1. What I learned

### 1.1 The harness (all [source], file names in brackets)

**Timing.** The game runs in lockstep at 20 fps and is held to the wall clock; a grid point comes every 4 frames. A reply counts as received at the frame the game had reached, or, on a slow render, the frame a full-speed game would have reached since the observation was handed out, whichever is later (`game.py: counted_frame`). It takes effect at the first grid point after that. So a reply makes the *next* grid point only if it arrives within 3 frames (about 130 ms including transport both ways); otherwise it slips whole grid points. Slow rendering never buys thinking time.

**The picture is one decision old by construction.** The next observation is the grid point where the reply took effect, and its image is drawn *before* that reply's inputs. So the motion visible in observation N was caused by the reply to observation N−2. Anything that credits screen changes to inputs, or learns which sprite the keys move, must shift by one. Several public notebooks found this the hard way; Kestrel's agency detector and planner are built on it.

**Programs.** Every tool compiles to a program of complete held states (`inputs.py`). A new program keeps a key down if its first state lists it again, so re-sending the same open hold costs nothing and re-arms the watchdog; the last state of a program is released 10 s after it ends unless a non-skip reply comes. Steps start on exact frames, so a `sequence` can move for one frame and stop: control finer than the 200 ms grid. `skip` keeps the running program; everything else replaces it, and a click cut short is released.

**Scoring.** The score is the *best* validated reading of the game's own state over the run, sampled every animation frame (`state.py: OBSERVER_JS`, `game.py: _merge`), normalized by `(value − floor)/(reference − floor)` and clamped. Consequences: a death never lowers the score, so risk is free once a value is banked; whether restarts help depends on whether the game's counter resets (off_line's does, so only the best single attempt counts).

**Failure modes that cost a whole game.** A decision over 90 s ends the game with its best score so far (`gga_gateway.py`); an exception in `step()` plays skip; a reply the relay cannot serialize ends the game. The relay runs one call at a time, so one stuck step can also delay the next game. Startup must fit in 15 minutes.

**One agent, 32 games, fixed order and seeds.** A new game shows as `elapsed_s` dropping, or equal with an empty `last_action`. `last_action.dropped` with code `reload`/`relaunch` means the game restarted from its start. Hidden games send no `game_id`, `title` or `genre`. The game order is a salted hash of the ids and each game's seed is `crc32(salt:game_id)`, so every submission meets the same games in the same order with the same seeds. I do not use this: carrying information between submissions about hidden games would be probing the test set.

**Other details that matter.** The viewport differs per game and coordinates outside it are refused; the click tool's schema carries the bounds, which is the authoritative source (Kestrel reads the viewport from there, not from `obs.info`). `obs.frames` holds the 4 frames since the previous grid point, enough to estimate velocities inside a single observation. The gateway runs in a separate container from the agent, so its rendering does not compete with the agent's CPU, but every observation (up to 13 full-size JPEGs) crosses a gRPC relay whose latency I cannot measure from here.

### 1.2 The 30 notebooks

How I read them: I extracted every cell's source and text output from all 30 files. I read in full the two starters, the "cost of thinking" analysis, the "18 versions" study, and the central agent cell, model client, start step and serving cells of the most developed lineage (`gga-v55-predictive-credited`); for the remaining forks I read their headers, structure and stated changes rather than every line, because they are byte-near copies of that lineage. Three files (`lt14-…`, `r61-…`, `r62-…`) belong to a different competition and are noise.

**The field is one design.** Almost every scoring notebook is the same stack: Qwen3.8-Flash-Next (125B MoE, 6B active, 4-bit) served by SGLang with a drafter; a fast "actor" call (~280–320 ms) every step; a "coach" call with thinking every 6–15 s; and, following AutoPILOT, coach-written Python controllers that play at 5 Hz from colour blobs. Around it: a scripted start step, a game-area crop, turn mode, stall detectors.

**What separates the best from the rest is mostly not the agent.** The four sample games are played by hand-written pixel solvers that score about 1.0 each [public]. Those four are a quarter of the public board and none of the private one. A public score of 0.366 therefore means roughly (0.366 − 0.25) × 16/12 ≈ **0.155 on hidden games** [my arithmetic on public numbers; assumes the solvers score ≈1.0]. By the same arithmetic the 0.588 leader is at about 0.45 on hidden games, if they also use solvers [hypothesis].

**The most useful notebook is the one that reports a null result.** "18 versions, no clear gain": 63 submissions of 18 variants, mean 0.360, sd 0.019, no variant distinguishable from another (permutation p = 0.79) [public]. Deeper or faster coach thinking, bigger memory, score nudges, a controller ledger, an object tracker, testing controllers on recordings: all flat. Two readings, both important: single submissions cannot resolve gains under about 0.04, and prompt-level changes to this design have stopped paying.

**What works** [public]: getting off the start screen in code (+0.18 on jam games locally in one study); delegating to controllers rather than acting per model call; cropping to the game area; letting timed programs finish; crediting feedback to the right command. **What fails**: a smaller, faster model (0.036 vs 0.091); reply latency on real-time games (a perfect off_line player drops from 0.83 to 0.26 with 0.4 s of delay).

**What they all missed.**

1. *Measurement.* Nobody can see a gain smaller than the noise, and nobody has a scored local benchmark beyond a dozen jam games run once. This is the largest gap, and it is not an agent feature.
2. *The controllers cannot see and cannot plan.* The same study notes that the player-finder had not found the player once in 22 requests, and colour searches often returned the background. Their controllers are also purely reactive: one rule per frame, no model of where things will be.
3. *The sub-grid.* Nobody uses frame-exact programs for control; inputs are held states changed at 5 Hz, so a player that moves 94 units per decision cannot stop on a 36-unit target.
4. *The brief as data.* The brief is available at frame 0, before any model answers (and the model can take up to 13 minutes to load). It names keys, start inputs and often colours with roles. It is only ever passed to the model as text.
5. *Asking the model for less.* The model is asked to write a whole controller, perception included. Binding a tested controller (which colour is the player, what hurts, which keys) is a much smaller ask of a 6B-active model.

### 1.3 Outside research

AutoPILOT (Zhao et al., arXiv:2611.28202) is the design the field copied. Its ablations say more than its headline: with GPT-6.1 Sol, real-time success is 68.6% against 38.3% for a one-action-per-call harness, and almost all of the gap is the delegation tools; perception and memory tools add nothing for a strong model; high reasoning effort helps a controller-writing harness a lot (53% → 69% with one model) because "speed only delays when a working controller starts"; and the gains come largely from retries, where a controller plays the next attempt at game speed [primary source, read]. The same paper's open-weight models do far worse than the closed ones under the same harness (the best one I could read from its table reaches 39% in real time), which is the regime we are in: the model is the weak link, so the scaffold should demand less of it.

ViCoR (arXiv:2611.18723) and JoyTwin (arXiv:2612.07498) are dual-system designs whose fast path is still a model call (680 ms per reflex check in ViCoR) [abstracts only]. Kestrel's fast path contains no model.

From control and cognitive science rather than agents: receding-horizon control on a constant-velocity world model, solved exactly by dynamic programming over space-time, is standard, cheap, and absent from every notebook. Work on how people learn new games (Dubey et al. 2018 on human priors; Tsividis et al. 2021 on theory-based learning) points the same way: people bind a few object roles in seconds and then plan with a simple model. That is the split Kestrel makes: the model (or the brief) binds roles, a planner does the rest.

Models: DeepSeek-V4.1-Flash is 552B parameters [secondary sources] and does not fit 96 GB at 4 bits; Qwen3.8-Flash-Next at 4 bits does. I found no evidence of a stronger open vision model that fits and is fast, but I could not check model cards from here, so model choice stays an open experiment.

## 2. Strategy

### 2.1 What Kestrel is, in plain words

Three clocks that never wait for each other.

**Five times a second**, a reflex loop decodes the frames (1.5 ms each, using the JPEG decoder's built-in downscale), finds things by colour, tracks the player, and lets a controller choose the input. It replies in tens of milliseconds, so every reply lands on the very next grid point. It contains no model call and cannot block.

**Every several seconds**, a coach (the vision-language model, in a background thread) looks at screenshots, the brief, a palette of what is on screen and a log of what was tried. Its job is small: say whether this is a menu, a real-time game or a turn-based one; for real-time games, *bind* a built-in controller (or, if none fits, write one); for turn-based games, make the next move. The reflex loop only ever polls it.

**Once per attempt**, a starter leaves waiting screens using the inputs the brief names, checks that the screen actually changed, and remembers which input left which screen, so the next game-over is left within a grid point or two without a model call.

The built-in controller is the part I would defend as the core idea. It is a planner, not a rule. Each grid point it builds a cost volume over (time, y, x) for the next 1.8 s: touching something bound as "bad" costs, something "good" pays, being off the "path" costs. Things are assumed to keep their velocity; the player moves at a speed learned from watching it. Value iteration backwards through that volume gives the best route, and the first four frames of it are sent as a frame-exact program. It accounts for the reply lag it measures from `last_action`, and for the fact that the program sent last time is still running when the new picture was drawn.

Before any model answers, the same planner is bound from the brief alone: "avoid orange squares" makes orange bad; "hold the left mouse button to fire" with pointer aim makes it shoot what moves.

### 2.2 Why this should beat the field [hypothesis, with the evidence so far]

The field's hidden-game average is about 0.15 with a design that has stopped responding to tuning. The levers they have not pulled are the ones Kestrel is built around: a planner instead of reactive rules, frame-exact control, latency-correct attribution, binding instead of code-writing, and a floor that does not depend on the model being loaded or right.

Evidence so far [measured, 1-minute episodes, 2 seeds, identity hidden, no model]:

| Configuration | off_line | asteroid_capitalist |
|---|---|---|
| Organizers' template | 0.004 | 0.000 |
| Kestrel, reflex layers only | 0.090 ± 0.006 → 0.124 ± 0.002 after the perception rewrite | 0.158 ± 0.005; 0.130 ± 0.012 after it |
| … without brief binding | 0.031 ± 0.009 | 0.028 ± 0.005 |
| … without lag compensation | 0.008 ± 0.000 | 0.135 ± 0.009 |
| … with reworded briefs (1 seed) | 0.125 | 0.139 |

The two ablation rows were measured against the first version of the reflex layers (0.090 / 0.158), before the perception rewrite; they have not been repeated on the current code. An 8-minute off_line run (also on the first version) reached 0.131 (raw 102 against a human reference of 781), with 2,398 replies, none refused, all on the next grid point.

What this does and does not show. It shows the plumbing is right and that the two components I can test without a model each carry weight on two games. It does not show generalization: two games, both with briefs that happen to name colours or pointer aim. The asteroid drop from 0.158 to 0.130 after a refactor is within what a change of machine load does here (the sandbox rendered that game at 0.33–0.55× real time), and I have not resolved whether it is real. blarglike and cavebots score nothing without the coach; that is expected and is exactly the part I could not test.

### 2.3 Originality, component by component

| Component | New or borrowed | Note |
|---|---|---|
| Space-time DP planner bound by roles (`FieldKernel`) | **New here**; the technique is textbook control | No public notebook plans; none uses a world model |
| Frame-exact sub-grid programs for control | **New here** | The harness documents frame scheduling; nobody uses it for control |
| Role binding from the brief without a model | **New here** | Public agents pass the brief to the model only |
| KERNEL binding as the coach's primary output | **New here** | Inverts AutoPILOT's "model writes everything" for a weak model |
| Player tracking by reachability, not appearance | **New here** in this field | Motivated by the public finding that colour tracking fails |
| One-step-delayed attribution (agency, planner) | Borrowed insight, own implementation | Public "input attribution fix" |
| Coach-written controllers in a sandbox | **Borrowed** (AutoPILOT; public notebooks) | Own, smaller implementation; fallback when no kernel fits |
| Start step with screen-change check | **Borrowed** idea (public start step) | Added: remembering exits for instant restarts |
| Game-area crop, grid overlay, colour palette, turn mode, thinking fallback | **Borrowed** ideas | Reimplemented |
| Model server cells | **Borrowed verbatim** | Daniel Franzen's stack via the public notebooks; copied by script, credited |
| Controller tournament by measured score rate | Partly new | Public work reads the score but does not select on it. Untested |

Not in the code, deliberately: scripted solvers for the four sample games. They are worth nothing on the private board. This means Kestrel's public score will sit about 0.2 below notebooks that use them at equal skill; section 4 says how to read the board anyway.

## 3. The notebook and the local evaluation

Both are described in `README.md`. Two points of design worth stating here.

The notebook is generated from the tested sources and a check confirms the files it writes are byte-identical to them. A pre-flight cell loads the agent the way the evaluation does, pushes 40 observations through it, and validates every action with the harness's own validator; if it fails, the notebook fails and there is nothing to submit.

The local evaluation mirrors the gateway loop rather than the harness's own runner, because they differ where it matters: the service ends a game on a 90 s decision, the local runner plays skip. Scores come from `Game.get_score()` through local readers for off_line, asteroid_capitalist and blarglike (the reader snippets follow a public notebook; I checked their anchors against the bundle). cavebots is a WASM build with no page-visible counter and is unscored locally.

## 4. Two-month plan

### 4.1 Reading results against noise

Public evidence puts the sd of one submission near 0.02. To detect a difference of 0.02 between two configurations at that noise takes about 16 submissions per arm; 0.04 takes about 4. So the leaderboard can confirm large effects and nothing else, and at 5 a day it is a scarce instrument. The rule: **small decisions are made on a local pool, the board is used to confirm big ones and to calibrate the pool.**

Because Kestrel does not use sample-game solvers, set `play_published: false` for measurement submissions. The agent then skips the four sample games and `public score × 16 / 12` is the mean over the twelve hidden public games alone, the only public quantity that resembles the private board.

### 4.2 Week by week

**Week 1 (22–28 Dec): establish truth.** Day 1, five submissions: reflex notebook with `play_published` true (does the pipeline score at all?); reflex with it false (the model-free floor on hidden games); full notebook with it false, three times (first read of the coach and of noise). Day 2: full twice more, plus a fork of a public notebook with its sample solvers disabled, twice, to put the field's hidden-game number on our own account. Days 3–7: no tuning submissions. Use the slots for one ablation each of `use_kernels`, `use_code`, `use_brief_binding`, two runs each, only to catch disasters. In parallel, and more important: get a GPU session running the full agent on the sample games and read the coach's transcripts. I expect the first week to be mostly fixing what the real model does with my prompt.

*Decision at the end of week 1:* if the full agent is not clearly above the reflex floor on hidden games, the coach protocol is the problem and gets the next week; if the reflex floor itself is near zero on hidden games, the brief-binding idea transfers worse than hoped and effort moves to the coach binding path.

**Weeks 2–3 (29 Dec–11 Jan): build the instrument.** Assemble 40–60 open-source browser games across the ten genres (js13kGames entries, Ludum Dare and GitHub Game Off web builds with licences, and the public open jam-games dataset), each with a brief written in the organizers' style, a reader, an idle floor and a human reference from ten minutes of our own play. This is allowed (public, free data; none of it is the test set) and it is the highest-value work in the plan: it turns "0.02 is noise" into "we can see 0.01". Split it 60/40 into a development set and a held-out set that is only run weekly. Submissions these weeks: two a day of the current best, to tighten the noise estimate and track drift.

**Weeks 3–5 (12–25 Jan): the coach.** On the pool: kernel binding versus code versus both; thinking budget for the first call (AutoPILOT's result says spend more on the call that writes the controller); what the coach is shown (palette, crops of the tracked player, a frame pair); turn-based play, where the model is the whole agent; clicker, management and tower-defence games, which neither kernel covers and which need macros. Add kernels only when the pool shows a mechanic recurring: jump timing for runners, grid navigation, rotate-and-thrust steering. One confirmation batch of 4–5 submissions per accepted change of more than +0.03 on the pool.

**Weeks 5–7 (26 Jan–8 Feb): the untested ideas, in order of expected value.** Retry memory for deterministic restarts (off_line's course is identical every attempt; a level-based game's layout is too): replay the inputs that survived, frame-exact, and explore from the point of death. Learning valences from experience (what was touched before a death, what before a score change). Score reading from a crop the coach points at, to drive the controller tournament. Each is kept only if the held-out pool shows it.

**Weeks 7–9 (9–22 Feb): hardening.** Soak runs of all pool games back to back with the model server killed mid-run, a slow relay (`--latency-ms 60`), and a stalled coach. Freeze features on 15 February. Two submissions a day of the frozen candidates.

**Final week (23 Feb–1 Mar): selection.** No code changes after 24 February except fixes for failures seen in soak runs.

### 4.3 The two final submissions

A selected submission's private score comes from that submission's own run, so two selections are two draws. Choose them to fail differently, not to be the two highest public scores (the public half includes four games the private half does not, and public rank among near-equal runs is noise).

1. **The safe one:** the configuration with the best held-out pool mean whose soak runs had no failed game, coach on, kernels on, code-writing on only if the pool showed it does not lose.
2. **The hedge:** the structurally different runner-up. If the main risk at that point is the model (server stability, bad bindings), this is the most conservative coach setting; if it is the reflex layers, it is the variant that leans hardest on the model.

Both must have completed a scored run with a public score in the normal range, as proof that the exact version runs end to end.

## 5. Risks

| Risk | Why it could sink us | Guard |
|---|---|---|
| The coach path has never run with a real model | Prompt, parsing or server parameters may be wrong in ways a mock cannot show | First-week submissions and a GPU session before any tuning; the reflex floor plays regardless |
| The final server cell and model-server cells are unverified here | A notebook that does not start scores nothing | Server cells are verbatim from notebooks that run; the reflex variant has no server; day-1 submissions test both |
| Relay latency between containers is unknown | If transport eats the 130 ms window, every reply slips a grid point and control halves | The agent measures real lag from `last_action` and plans for it; `--latency-ms` tests it locally; mean step is 6–50 ms, leaving margin |
| Step time on a frame with many blobs | Worst case seen 65 ms in tests and 82 ms p95 under CPU starvation here | Blob and hazard caps bound the planner; the lag estimate degrades gracefully to slower control |
| Brief parsing is tuned on four games and one rewording | Regex heuristics may misfire on hidden briefs (binding the wrong colour, clicking the wrong thing) | Reworded-brief test caught two such failures already; the coach overrides the brief; the pool will supply 40+ more briefs |
| Colour words are a weak description of sprites | Textured or multi-colour art breaks role binding | RGB triples from the palette are accepted; tracker follows position, not appearance; code controllers as fallback |
| The planner assumes direct velocity control | Inertia, rotation and gravity games violate the model | It is a heuristic there; kernels for those mechanics are scheduled only if the pool shows the need |
| Two of four sample games score nothing without the model | Turn-based and strategy games depend entirely on the coach | Known; this is where week 3–5 effort goes |
| Overfitting to the sample games | The private board has none of them | No per-game code; blind mode by default; reworded briefs; held-out pool |
| A 90 s decision ends a game | One blocked step loses a game | `step()` never waits on the model; coach calls time out at 75 s in their own thread; exceptions are caught and return skip |
| Model server dies mid-run | Six hours is long | Supervisor relaunches it twice; the agent re-probes and plays on meanwhile |
| Startup over 15 minutes | The run fails | Serving starts at 13 minutes whether or not the model is up |
| Organizers change the harness or seeds | Timing assumptions shift | All constants are read from `obs.info` or measured; nothing depends on game order or seed |
| Rules | Disqualification | No hand-labelling, no cross-submission probing of hidden games, public free models only, borrowed code credited in the notebook |

## 6. What I would question in the brief I was given

"Finish first by a clear margin" is a goal I cannot honestly promise from here. The leader is at roughly 0.45 on hidden games by my estimate; the model-free floor I measured is 0.12–0.16 on two favourable sample games. Closing that gap rests on the coach doing its smaller job well, which is untested. The plan is built so that the first week tells us whether that bet is paying, and what to do if it is not.

## Sources

- Harness and rules: `../generalist-gaming-agent/gga/*.py`, `../generalist-gaming-agent/kaggle_evaluation/gga_gateway.py`, `../generalist-gaming-agent/kaggle_evaluation/gga/gga_inference_server.py`, `../generalist-gaming-agent/games.json`, `../RULES AND OVERVIEW.txt`
- Notebooks: `../ref_workbooks/` — in particular `gga-18-versions-no-clear-gain-lb-0-414.ipynb`, `gga-v55-predictive-credited.ipynb`, `gga-sample-games-briefs-and-the-cost-of-thinking.ipynb`, `gga-first-agent-qwen-and-pixel-solvers.ipynb`, the two `gga-starter-*.ipynb`
- [AutoPILOT: A Visual Agent Harness for Real-Time Gameplay (arXiv:2611.28202)](https://arxiv.org/abs/2611.28202)
- [Acting by Intent, Reacting by Sight: Visual Conditioned Reflexes for Real-Time VLM Agents (arXiv:2611.18723)](https://arxiv.org/abs/2611.18723)
- [JoyTwin: Acting While Thinking in Real-Time 3D Games (arXiv:2612.07498)](https://arxiv.org/abs/2612.07498)
- [GameWorld (arXiv:2604.07429)](https://arxiv.org/pdf/2604.07429)
- [DeepSeek-V4.1-Flash release note](https://deepseek.com/en/news/deepseek-v4-1-flash/) and [comparison page for Qwen3.8-Flash-Next](https://lumichats.com/compare/deepseek-v4-1-flash-vs-qwen-3-8-flash-next) (secondary, sizes only)
- Local measurements: `runs/*/results.json`
