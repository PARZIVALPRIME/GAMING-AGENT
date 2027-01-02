# RESEARCH AGENT BRIEF v5: Find every idea in the world that can make our game agent win

> **Tools you have:** read access to this whole project folder, and the open web (papers, arXiv, GitHub, blogs,
> benchmark sites, videos, docs). **You cannot open Kaggle**; we collected everything from Kaggle for you and put it
> in this brief (Part C) and in `research/forum/FORUM_NOTES.md`.
>
> **Read the whole brief before doing anything.** It is long because five earlier rounds failed for reasons listed
> here. It is organised as: A. mission · B. the competition · C. what the Kaggle forum already proved · D. where we
> stand · **S. where we are stuck (solve these)** · E. what to research (everywhere) · F. how to research ·
> G. deliverables · H. self-check.
>
> **Research is the main goal.** We do not want schedules, timelines or weekly plans. We want knowledge, answers to
> the problems we could not solve, and ideas with evidence.

---

# A. MISSION

We compete in the Kaggle competition **Generalist Gaming Agent** (4264 teams, ends 1 March 2027, USD 50,000).
We want to **finish at the top of the private leaderboard**. Today we are far from it:

| | Our agent (v12) | Leader | Rank ~10–20 | Typical public stack |
|---|---|---|---|---|
| Public score | 0.392 | 0.620 | 0.48–0.51 | 0.37 (mean of repeats) |
| **Mean per unseen game (what the private board measures)** | **≈ 0.19–0.25** | **≥ 0.49** | ≈ 0.40 | ≈ 0.19–0.25 |

The leader is about **twice as good as us on games it has never seen**, and nobody at the top has said how.

**Your mission:** search **everything in the world that could help**: directly (game-playing agents) or indirectly
(any field with a transferable idea: robotics, control, automated game testing, speedrunning, computer-use agents,
program synthesis, test-time learning, perception, LLM serving, human learning, anything). Filter hard against our
constraints and our evidence, and return **ranked, evidence-graded, code-located ideas** that can plausibly take our
**unseen-game mean from ~0.22 to ≥ 0.45**. Before that, **read everything in this folder and tell us what we
 actually know** (see G, `V5_WHAT_WE_KNOW.md`). And **attack every problem in Part S**, the places where we have been
stuck from the start.

You succeed if:
1. You give us a clear, sourced picture of what we know and do not know, from our own files.
2. For each stuck problem in Part S you give an answer: a solution with evidence, a way to find out, or a reasoned
   "this cannot be solved, here is why".
3. You find at least one idea, with evidence, that could plausibly add **+0.10 or more per unseen game**, with a
   concrete design and a cheap test, **or** you show convincingly (with sources) why no such idea exists.
4. Every recommendation says exactly where it goes in our code and how it could fail.
5. Nothing you recommend is on the "proven harmful / proven useless" lists in Part C, unless you bring new evidence
   that explains why it would work now.

---

# B. THE COMPETITION (verified facts)

Source: `docs/RULES AND OVERVIEW.txt`, harness `generalist-gaming-agent/gga/`.

- **32 browser games**, 10 genres, **10 minutes of game time each**, played back to back by one agent instance.
- **4 sample games** ship with id/title/genre: Asteroid Capitalist (Action), Blarglike (Adventure), Cavebots
  (Strategy), Off Line (Racing). The **other 28 are never distributed**: the agent sees only **pixels** and a **text
  brief** (objective + controls). Host: all are 2D.
- **Real time:** 20 fps, **a decision point every 200 ms**. The game never waits. A reply takes effect at the first
  decision point after it arrives; a slow reply lands late, never dropped. Every reply except `skip` replaces running
  inputs. To hit the next grid point a reply must arrive within 199/149/99 ms (handout lag 0/1/2 frames).
- **Observation:** `obs.image` JPEG (viewport size; pixels = coordinates), `obs.frames` (frames since last decision),
  `obs.history` (≤ 8 earlier frames), `obs.info` (brief, controls, remaining_s, width, height), `obs.last_action`
  (what happened to the last reply, refusal reason). See `gga/protocol.py`.
- **Actions (11 tools):** click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait (needs
  `duration_ms`), **sequence** (≤ 200 timed steps that run while the agent thinks; last state held 10 s after it ends,
  so end with an empty step), skip.
- **Per-game score** = (value − floor)/(human − floor), clipped to [0, 1]. **Value = best reading over the whole run**
  (`gga/state.py`: "keeps the run's best value"; `max`, or `min` for some games). A game over costs time, not score.
- **Repeatable** for identical actions at identical moments; level seeds vary between runs (the kit's `--salt` seeds
  games as the evaluation does).
- **Public board** = 16 games **including the 4 samples** (25% of public). **Private board** = 16 other unseen games,
  **decides the ranking**. Up to 2 final selections.
- **Limits:** startup (install, model server, `Agent.__init__`) ≤ 15 min; each decision ≤ 90 s; offline; ~9 h;
  **one RTX Pro 6000, 96 GB**. Public external data and pre-trained models allowed (see rules for conditions).
- **Submissions: 1 per day** (cut from 5); failed runs count.
- Host: "part of the challenge is online adaptation to the game"; humans scored ~70% of the strong human baseline and
  "it is very easy to perform quite well" on the sample games without reading the brief. Benchmark site:
  https://generalistgaming.org/ (organiser GARC).

---

# C. WHAT THE KAGGLE FORUM ALREADY PROVED (collected by us, 2 Jan 2027)

Full notes with links: `research/forum/FORUM_NOTES.md`. Key facts:

### C1. Noise
- Identical code, repeated public submissions: 0.355/0.363/0.324; 0.319/0.389; 0.395/0.367/0.332; 0.406/0.371;
  0.385/0.354/0.384/0.357. **Single-run noise ≈ ±0.035.** A notebook's shown "best score" is a max over many tries.
- Same agent, same game, three runs: 1376 / 2930 / 6586. Level seed alone: 5/16/5 (racer), 83/90/125 (platformer).
- Paired local A/B (same games, same seeds, ≥ 8 games, 90% bootstrap over games) is the only reliable test; SE of a
  paired difference 0.05–0.08 on 7 games × 2 runs. Add games before repeats.

### C2. The sample games hide the truth
- The public 0.429 stack **with its 4 sample-game solvers switched off averages 0.187 public** (3 repeats). With them
  ~0.37. **So ~0.18–0.20 of a typical public score is sample solvers**; the generalist part is ~0.25 per unseen game.
- Our v12 also has sample solvers (`use_solvers`, branches on `game_id`). Host ruling on them: none yet.

### C3. Proven HARMFUL on the leaderboard
| Idea | Result |
|---|---|
| Pixel reflexes overriding a healthy model (static-screen nudge, unstick) | 0.305 vs 0.36 (−0.06) |
| Game-over detector (3 s static + model check) + restart keys | 0.227 and 0.219 vs 0.36 |
| Lower coach token caps (1500) | code cut off, 0.374 |
| Specialised solvers tuned on local games | local 64% → 82%, public slightly down |
| Bigger model swap + multi-turn memory at once | 0.036 |

### C4. Proven USELESS (no gain in measured tests)
Telling the coach the score is stuck · restarting coach context · keyboard turn mode · screenshot loop detection ·
**model writes the game's rules, then searches a simulator (0 valid of 18)** · input-delay compensation · instant
repair of rejected controllers (3 of 549 rejected) · reminding the coach of unused commands · pre-launch controller
checks on past frames · synthetic-arena tuning (won 1, lost 4, tied 1 on real games) · Lumine2 VLA (blank actions,
cannot start games, SFT+RL still bad).

### C5. What helped or looks promising (measured, mostly local)
- **Strategy discovery is the biggest lever seen:** same agent, same game: **66,943 vs 2,035** (Crumble Invaders; the
  good run discovered early that "bonding with invaders multiplies the score"; the bad run knew the command but judged
  it "not yet needed"), 17,100 vs 2,425 (Zero Volt X), 6,628 vs 1,792 (2048).
- **Harness beats backbone:** the same 125B model scored 0.098 in one harness and ~0.39 in the public stack.
- **Model-free controllers are huge in-genre:** one-button flying pilot 0.97 vs LLM 0; steering 335 vs 47 (and
  321/296/321 on new layouts); aim/dodge/steer 2–20× the LLM agent on five games. But they are narrow.
- **Game-agnostic supervisor (Planto, rank 52, 7 subs 0.392–0.406):** priorities survival > actor latency (EMA ≤
  420 ms) > score velocity; per-controller KPI ledger + rollback to the best earlier controller; current-life score
  parsing ignoring "best" labels; one nudge only after 60 s and 3 flat readings; long KV prefix caching; extra output
  fields hurt cache hits. Paired lab 0.139 → 0.171/0.191.
- **Safe frozen-screen rule:** after any motion ≥ 0.15%, if the screen stays < 0.02% changed for 12 turns, press the
  brief's start key; judge success over 2 turns (games react a turn late). Replayed on 92 runs: fired 30×, never while
  the score was changing.
- **Planning:** separate look-ahead from commitment (commit 0.6–1 s when fast, 2–4 s when predictable); replan early
  when the frame changes unexpectedly, score/health moves, or the agent is not where predicted.
- **Engineering:** SGLang ready in 554–937 s; ~1 in 4 machines read weights slowly (up to 25 min) → load in a
  background thread, play model-free meanwhile; JPEG 1/8 draft decode 2.3 ms vs 20.9 ms full.
- Rank-13 team asked whether **distillation from a paid API model** is allowed (unanswered). Rank-44 team: 22-game
  dev set + simulator, repeated runs, model-free pilot. Others: expert iteration plans (model writes programs for
  ~30 practice games, keep the best, fine-tune).

### C6. Links already found (read them)
AutoPILOT real-time visual harness https://autopilot-harness.github.io/ · miHoYo slow+fast VLA
https://mihoyo-gamer.github.io/ · LightDecision https://lightdecision.github.io/ · Speculative Self-Distillation
https://arxiv.org/abs/2611.12016 · NVIDIA AutoFA https://huggingface.co/blog/nvidia/autofa · QuickGameBench
https://quickgamebench.com/ · Lumine2 https://huggingface.co/LumineResearch/Lumine2-EN · MiniCPM-o-5_5
https://huggingface.co/openbmb/MiniCPM-o-5_5 · organisers https://generalistgaming.org/

---

# D. WHERE WE STAND

- **Our agent (v12, "Kestrel"):** Qwen3.8-Flash-Next W4A16 on SGLang (2 slots); start step → fast actor + thinking
  coach (reports STATE/SCORE, picks keys, writes a Python controller that runs at 5 Hz) + kernels (paddle, jump,
  blocks) + "hold" (keep controller while score rises) + rare tournament + sample solvers.
  Code: `submissions/version-12-0.392.ipynb`, `kestrel/agent/`, `v12plus/`; docs `kestrel/README.md`, `REPORT.md`.
- **Our score history** (`submissions/`, name = public score): 0.318–0.392; best v12 0.392.
- **Our engineer's rounds v20–v25** (`handoff/prompts/`, `gga_v20/`–`gga_v22/`): bandit over hand-written players
  (+0.01), score meter from coach (80% exact), stall watchdog (untested; beware C3), "league" of controllers
  (untested). Conclusion "no lever above a few points", written without network access.
- **Real-model evidence:** `gga_v22/returns/req_221/` has 24 games × 2 arms with per-game logs
  (`lab_runs/<arm>/<game>/agent.log`, `results.json`, `lab.json`). In v12 the coach installed a new controller 12–22
  times per game in 9 of 24 games; v12 sat 5 of 6 minutes at one score on brick_breaker.
- **Public notebooks:** `ref_workbooks/` and `ref_workbooks/new_2027-01-02/` (ten newest/strongest, incl. the 0.429
  base). Notebooks are one-line JSON: `json.load(f)['cells']`, join `source`.
- **Local test beds:** 24-game gym `gga_v22/data/gga-game-gym.zip` (13 original games + `tools/compare.py` for paired
  tests), practice pack and pool (see `README.md`), harness `generalist-gaming-agent/`.
- Leaderboard: `research/lb/leaderboard.csv`. **Never open `.env`.**
- Everything else: `README.md` (scoreboard and history), `logs/` (lab logs, incl. sample-game scores),
  `experiments/`, `drafts/`, `kestrel/` (HANDOFF notes, FINAL_NOTES, REPORT), `claude_results/`, `raju_claude/`,
  `handoff/reviews/`, `gga_v20/`, `gga_v21/`, `gga_v22/` (engineer's code, tests, lab, returns), `research/`.
  **Read all of it** (skim code, read every Markdown/notes/log summary) before researching outside.

---

# S. WHERE WE ARE STUCK (solve these)

These are the problems we have not been able to solve from the start. For each one: find out what is really going on
(use our logs and code), search the world for how others solved the same or an analogous problem, and give us an
answer with evidence. If a problem is really several problems, split it.

| # | Problem | What we have seen | Where to look in our folder |
|---|---|---|---|
| S1 | **We do not know how the top teams reach ≥ 0.49 per unseen game.** | Everyone who publishes is at ~0.19–0.25. | Part C, `research/lb/leaderboard.csv`, `ref_workbooks/` |
| S2 | **We cannot tell whether a change helps.** | Public noise ±0.035, 1 submission per day; local lab without the model does not reproduce model behaviour; local wins did not show on the LB (ours and others'). | `gga_v20/`–`gga_v22/` (lab, requests, returns), `README.md` |
| S3 | **The agent does not discover what scores.** | Same game, same agent: 66,943 vs 2,035; ours 545 vs 4,350 (brick_breaker), 9,356 vs 16,032 (sunset_racer). | `gga_v22/returns/req_221/lab_runs/*/*/agent.log` |
| S4 | **The agent stalls for minutes at one score, yet restarting is dangerous.** | v12 said "playing, 545" in 20 of 30 coach replies; a naive restart cost another team 0.36 → 0.22. | req_221 logs (`STATE=... SCORE=...` lines), Part C3/C5 |
| S5 | **Good controllers get overwritten.** | The coach installed 12–22 controllers per game in 9 of 24 games; v12's tournament fired 0–1 times; the "hold" refused ~37 of ~175 installs. | req_221 logs (`[kestrel] controller:`, `hold:` lines), `kestrel/agent/` |
| S6 | **Whole genres score ~0 for us.** | In req_221 near-zero: buoy_run, lantern_cave, marble_maze, tower_guard, paddle_duel, echo_vault, polarity_gates, ice_slide, weigh_house, crane_stack, fair_mines. | `gga_v22/returns/req_221/lab.json`, game briefs in the gym zip |
| S7 | **Getting into the game at all.** | Runs stuck on menus/credits screens; start keys vary; mouse-only starts. | `kestrel/agent/` start step, logs |
| S8 | **Games with no readable score.** | The meter is 80% exact where a score is visible; unclear elsewhere. | `gga_v22/returns/req_221/meter_report.json` |
| S9 | **Actor vs coach share one GPU.** | Deep coach calls slow the actor; low token caps cut code. | Part C5 (Planto), our step-time numbers in req_221 |
| S10 | **We cannot bound the value of a different or bigger model.** | "Harness beats backbone" (same 125B: 0.098 vs 0.39); we never tested another model in our harness. | Part C5, `ref_workbooks/` (e.g. `gga-v56-two-tier-125b`) |
| S11 | **Puzzle, turn-based and mouse-heavy games.** | Model-written controllers fit real-time keyboard games best; clicks/drags often misplaced. | req_221 logs for puzzle games, `ref_workbooks/new_2027-01-02/gga-grid-navigation-candidate.ipynb` |
| S12 | **Why the same code swings so much.** | Level seeds, model sampling, reply timing all vary; we do not know which dominates for us. | req_221 (two arms), Part C1 |
| S13 | **Sample-game solvers: keep or drop?** | They add ~0.18–0.20 public and 0 private; host has not ruled. | Part C2, `submissions/version-12-0.392.ipynb` |
| S14 | **Anything else you find** in our files that looks like a recurring failure. | — | everything |

---

# E. WHAT TO RESEARCH: everywhere, in this order

Think of the problem as: **an unknown 2D real-time game, pixels + a short text, 10 minutes, one GPU, best score
counts.** Any idea from any field that improves (1) understanding the game fast, (2) acting well in real time, (3)
turning attempts into a higher best score, or (4) making the model stronger or faster is in scope.

### E1. Fast strategy discovery in an unknown game  ← highest priority (biggest measured lever)
How do the best systems and humans figure out what scores in an unknown game within 1–2 minutes?
Search: ARC-AGI-3 agents and winners (interactive unknown games; turn-based, so adapt), AutoPILOT, Cradle, Voyager,
SIMA/SIMA 2, BALROG, VideoGameBench, lmgame-Bench, "LLM plays Pokémon" harnesses (Claude/Gemini/GPT), NetHack and
Crafter agents, GVGAI (General Video Game AI) competitions and their winning controllers, Atari-57 exploration
(Go-Explore, Agent57, RND, NovelD, count-based), curiosity and empowerment, model-based "hypothesis → experiment →
verify" agents, causal discovery of action→effect, score-delta attribution (which action changed the score),
affordance detection, reading on-screen text/tutorials, human playtesting and "first-time user" studies, speedrun
routing, automated game testing (industry: bots that explore new builds, e.g. EA SEED, Ubisoft La Forge, King,
modl.ai, Unity ML-Agents testing).
**Deliver:** a concrete **discovery protocol for the first 60–120 s**: what the agent probes, in what order, what it
measures, what it writes down, how the coach uses it, how the controller is then chosen, and where it goes in v12.

### E2. Real-time control without the model in the loop
Generic pixel controllers that transfer across games: object and player detection (colour clustering, connected
components, frame differencing, optical flow, template/feature tracking, tiny CNN detectors), generic behaviours
(track/aim/lead, dodge via danger maps or potential fields, steer along a path, jump timing for runners,
grid/maze navigation with BFS/A*, paddle interception, match-3 / 2048 / Tetris heuristics), **parameterised skill
libraries** chosen by the model (options, behaviour trees, DSLs for controllers), classic game AI (GVGAI MCTS
controllers, rolling-horizon evolution), robotics visual servoing and PID/MPC, aimbot-style screen-space tracking
literature (single-player benchmark use only), RPA/UI automation for menus.
Constraint from C3/C5: tuned per-game solvers overfit; the design must pick and parameterise generic primitives from
the brief + screen, and must never override a healthy model blindly.
**Deliver:** a primitive library (≤ 10 primitives) with how each is detected as applicable, parameterised, verified
live (score/health response), and dropped.

### E3. Many attempts and the best-reading rule
Score = best over 10 minutes. Research max-of-N / risk-seeking objectives, quality-diversity (MAP-Elites), restart
strategies in search and SAT solving, bandits over strategies (UCB, Thompson) with non-stationary rewards,
Go-Explore "return then explore", open-loop replay of good prefixes with `sequence`. Reconcile with C3 (a naive
restart destroyed scores): design a restart policy that provably cannot fire during play (see the safe frozen-screen
rule in C5).
**Deliver:** an attempt policy with explicit safety conditions and the replay test (on saved logs) that proves it
never fires while scoring.

### E4. The model: which, how big, how fast, how many
Open VLMs downloadable for offline use that maximise **reasoning × tokens/s** on one 96 GB GPU within a 15-min
startup: Qwen-VL family (all sizes, MoE and dense), Gemma 3/4, InternVL, GLM-V, MiniCPM-V/o, Llama-4, Pixtral/Mistral,
Phi-vision, DeepSeek-VL, any newer. Dual-model designs (small fast actor + large slow planner). Serving: SGLang vs vLLM,
speculative decoding (MTP/EAGLE/Medusa), FP8/W4A16/AWQ, prefix caching, CUDA graphs, structured/constrained decoding,
fixed-length structured heads (LightDecision), streaming video input, background loading. Remember "harness beats
backbone" (C5).
**Deliver:** a candidates table and one recommended configuration, with the latency budget for actor and coach.

### E5. Prompting, memory and reflection for the coach
Structured game notes across calls, hypothesis lists, self-critique, Reflexion-style lessons after each life, few-shot
controller templates by genre, chain-of-thought budgets (C3: too-low caps hurt), prompt caching hygiene (C5: extra
fields hurt cache hits), tool-use schemas, code-generation reliability (self-debugging, tests on past frames: C4 says
pre-launch checks on past frames did not help; find why).
**Deliver:** a coach prompt/memory design with before/after examples.

### E6. Learning before the competition (offline) and at test time
Expert iteration / rejection-sampling fine-tuning / STaR / ReST / AlphaEvolve-style program evolution on 100+ local
games (gym, practice pack, pool, jam set, QuickGameBench, open-source HTML5/JS game collections), distillation from a
stronger model (check rules; rank-13 team asked), LoRA on the VLM, behaviour cloning of controllers, in-context RL and
test-time adaptation within 10 minutes, curriculum. Evidence on transfer to unseen tasks (the forum cites ARC-AGI-2 RL
that did not transfer).
**Deliver:** go / no-go, cost in GPU-hours, and the smallest experiment that decides it.

### E7. Adjacent fields worth a sweep (short verdict each)
Robotics foundation models and VLAs (RT-2, OpenVLA, π0, GR00T) · world models (Genie, DreamerV3, IRIS, DIAMOND) ·
video prediction for planning · MCTS with learned or heuristic rollouts · LLM-guided program synthesis (FunSearch,
AlphaCode) · computer-use agents (OSWorld, UI-TARS, Agent S, Operator/Claude computer use) · real-time systems and
control theory (APC/MPC, latency compensation) · HCI studies on how humans learn new games · esports/aim trainers ·
accessibility automation · automated QA bots · evolutionary strategies · Bayesian optimisation of controller
parameters online · anything else you find.
**Deliver:** a table `field | transferable idea | fits our constraints? | Δ per unseen game | grade | source`.

### E8. Reverse-engineering the top teams
Rank hypotheses for how ≥ 0.49 per unseen game is reached, using E1–E7 and the arithmetic (what per-genre scores would
produce it). Search public footprints **outside Kaggle** of: Daniel Franzen (dfranzen), "Preferred Gaming Agent"
(possibly Preferred Networks), insuperabilehart, Glenn D, Keith Tyser, Alex Air, theredbluepill, MY (rank 21),
phnghiapro (44), Planto (52), Victor Neves (55): GitHub, blogs, papers, talks, X/LinkedIn. Public material only.

---

# F. HOW TO RESEARCH

1. **Read our whole folder first** (Part D list): notes, reports, handoffs, prompts, engineer reviews, logs, lab
   results, public notebooks, forum notes, rules, harness. Measure things from the logs yourself where useful. Write
   `V5_WHAT_WE_KNOW.md` (see G) before going to the web. Note anything in this brief you think is wrong.
2. **Go wide:** for each of E1–E8, list ≥ 10 candidate sources (papers, repos, posts) before reading deeply. Use many
   search phrasings; follow citations forward and backward; prefer primary sources with numbers and code.
3. **Go deep:** read the best 3–5 per area in full. Extract the mechanism, the numbers, and the conditions.
4. **Transfer test for every idea** (write it down): Does it work (a) without a simulator or save-states, (b) within
   200 ms decisions or off the critical path, (c) on an unseen game from pixels + a brief, (d) on one 96 GB GPU,
   offline, (e) without breaking anything in C3/C4? If any answer is "no", say how to adapt it or drop it.
5. **Check against our code and data:** does v12 or the 0.429 base already do it (file + function)? Do our req_221
   logs show the problem it fixes (measure it)? Where exactly would it go?
6. **Grade evidence:** **A** = measured on this competition's leaderboard or a paired multi-game run here; **B** =
   measured elsewhere with numbers (paper/benchmark); **C** = reasoning only.
7. **Estimate in one currency:** Δ mean score **per unseen game** (private board), with a range; public effect
   separately. Show the arithmetic (e.g. "+0.5 on 3 of 16 genres ≈ +0.09").
8. **Red-team your top 5:** the strongest reason each will fail, referencing C3/C4.
9. **Save as you go:** `v5_S.md` (stuck problems) and `v5_E1.md` … `v5_E8.md` in `research/agent_report/`, so
   partial work is usable.

### Do not
- Recommend per-game solvers for unseen games, blind overrides of the model, or naive game-over restarts.
- Give a list of famous papers without the transfer test, a number and a code location.
- Restate this brief or our notes.
- Invent sources. If a page cannot be read, list it.

---

# G. DELIVERABLES (in `research/agent_report/`)

### `V5_WHAT_WE_KNOW.md` (written first, from our folder only)
1. **What we know for certain** (measured), each with the file it comes from.
2. **What we believe but have not proven**, and what would prove or disprove it.
3. **What we do not know at all.**
4. **Contradictions** between our files (e.g. a report claiming X where the logs show Y).
5. **Our agent in one page:** how v12 actually works, from the code, not from the docs.
6. **What every round (v01–v25) tried, what it cost, what it gained.**

### `V5_REPORT.md`
1. **Top line (≤ 10 lines):** the idea most likely to double unseen-game scores, why, and what result would confirm it.
2. **Stuck problems S1–S14:** for each, what is really going on, what the world knows about it (sources), and our
   answer: solution / how to find out / why it cannot be solved. Details in `v5_S.md`.
3. **Best single next submission:** one exact change (file, function, setting) or "resubmit v12 to measure noise",
   with reason and risk. Remember C1: a single submission cannot prove < 0.035.
4. **Master ranked table:**

   | Rank | Idea | Mechanism (1–2 lines) | Δ per unseen game | Δ public | Grade | Key sources | Transfer test (a–e) | In v12 / 0.429? (path) | Where it goes | Cost | How it fails |
   |---|---|---|---|---|---|---|---|---|---|---|---|

5. **E1 discovery protocol** in full (the most important research section).
6. **E2 primitive library**, **E3 attempt policy**, **E4 model configuration**, **E5 coach design**, **E6 go/no-go**.
7. **E7 adjacent-fields table** and **E8 top-team hypotheses**.
8. **Tests that would settle each top idea:** for each, the paired local test (same seeds, ≥ 8 non-sample games, full
   10 minutes) and the written pass criterion. No schedule.
9. **Questions for the host** (rulings we need).

### `V5_BRIEF_FOR_ENGINEER.md` (≤ 1 page)
What to build first, second, third; source, code location, pass criterion for each.

### `V5_SOURCES.md`
Every source: URL/path, one line on what it gave, grade. ≥ 60 sources expected across E1–E8.

---

# H. SELF-CHECK (answer before you finish)

- [ ] I read our whole folder and wrote V5_WHAT_WE_KNOW.md before researching outside.
- [ ] Every stuck problem S1–S14 has an answer (solution, way to find out, or why not).
- [ ] I read Part C and FORUM_NOTES.md; nothing I recommend is in C3/C4 without new evidence.
- [ ] E1 has a concrete first-2-minutes protocol, not a paper summary.
- [ ] Every ranked idea has Δ per unseen game, grade, source, transfer test, code location and failure mode.
- [ ] I covered all of E1–E8 with ≥ 10 candidate sources each, or said why not.
- [ ] The next-submission recommendation is one exact change, or plainly "resubmit v12".
- [ ] I gave no schedules or weekly plans, only knowledge, answers and tests.
- [ ] At least one idea targets **+0.10 per unseen game**, or I explained with evidence why none exists.
- [ ] Anything I could not access is listed at the top of V5_REPORT.md.
