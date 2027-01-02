# v5_S — The stuck problems S1–S14

Grades: **A** = measured on this leaderboard or a paired multi-game run here; **B** = measured elsewhere with numbers; **C** = reasoning. Δ = change in mean score per unseen game.

## S1. How do the top teams reach ≥ 0.49 per unseen game?
**What is really going on.** Public 0.620 with four near-1.0 sample solvers means a hidden mean of about (0.620×16 − 4×0.95)/12 ≈ **0.51**. The top of the board is not a random set of Kaggle players: it is the ARC-AGI-3 field.
- Rank 1 Daniel Franzen won the ARC-AGI-3 Milestone 2 prize with a modified Duck harness; every public GGA notebook (ours included) runs **his** serving stack (Pennyroyal SGLang, Intel W4A16 Flash-Next, Albucino drafter) [da-fr/arc-agi-3-solution; our `kestrel/FINAL_NOTES.md` §6].
- Rank 2 "Preferred Gaming Agent" are three Preferred ARC teammates; Tufa Labs (Duck authors, ARC-AGI-3 winners) entered GGA and climbed to 3rd within days; Keith Tyser (Team Turducken, ARC-AGI-3 gold) writes that "a lot of the ARC-AGI-3 work translates well" to GGA; Majkel (#10) and insuperabilehart (#3) were ARC-AGI-2/3 gold contenders [Loose Goose; keithtyser.com/now].
- Franzen had **0.588 by 28 Nov with ≤25 entries** (5 days after launch) and never improved on it in 30 further entries; Majkel 0.505 with 12 entries; rick 0.509 with 10; insuperabilehart 0.538 with 20 (`research/lb/leaderboard.csv`; Loose Goose boards). Large scores with few entries argue **against** public-board tuning and **for** a mature, ported harness.
**What the world knows.** The ARC-AGI-3 winning recipe (Duck harness, Franzen M2, Turducken, Tufa final): the model plays from a **persistent Python REPL** holding the frames as variables; it inspects with code, tests mechanics with small experiments, executes actions from code; long retained context with the thinking kept ("removing it leads to a large regression"); object segmentation and `frame_diff`; death frames and animation frames; retained functions; a notes file; throughput engineering (prefix cache hit rate 14.6% → 68–76% from one newline fix; whole-run 335 → 2,150 tok/s); general tools beat game-specific advice; optional (not mandatory) model-written simulator with a "brake" [B].
**Our answer (hypotheses, ranked, detail in `v5_E8.md`).** H1 a Duck-style discovery-first REPL coach with persistent thinking context (most likely); H2 cross-game memory/skills; H3 throughput and parallel streams; H4 distillation/fine-tuning; H5 public-board probing (least likely). **How to find out:** we cannot see their code; we can test H1's mechanism on our gym (E1 test) and read Franzen's/Tufa's open ARC code for transferable parts. Grade B for the population fact, C for the mechanism.

## S2. We cannot tell whether a change helps
**Really going on.** Three separate problems: (a) per-submission sd ≈ 0.021 (A), so one submission resolves only ≈ 0.05; (b) the sample solvers add their own variance to every public read; (c) local wins do not transfer (ours; Turducken: 12 local wins, only 3 confirmed on Kaggle [B]).
**Answer.**
1. **Measure the private quantity directly**: submit with `play_published=False`; public × 16/12 is the hidden-12 mean with no solver variance (v09 did this: 0.147). (A for the mechanism.)
2. **Paired lab with a noise arm** on ≥ 12 non-sample games × 10 min, same salt, v12 twice + candidate; decide on a pre-written rule with a 90% bootstrap over games (the gym's `tools/compare.py`). (A: this is how req_221 was misread without a noise arm.)
3. **Use low-variance intermediate metrics** that the change targets: time to first score increase, discovery recall (did the agent find the scoring input?), share of time in a flat tail, number of controller installs. These have far smaller variance than final raw score and are what the idea claims to move. (C)
4. **Failure-mode detectors on logs** (NVIDIA AutoFA approach: hypothesise a failure, write a detector, measure coverage/precision on past runs) before spending GPU. (B)
5. **Try determinism once**: the 0.429 stack claims greedy decoding and fixed-time reply slots; if two identical deterministic submissions land within 0.005, the board becomes an exact paired test. Forum reproductions of that stack (0.385/0.354/0.384/0.357) suggest GPU timing still varies → low prior. (C)

## S3. The agent does not discover what scores
**Really going on (req_221 logs).** (a) It never performs the input that advances the game: tower_guard's score is "the highest wave reached" and the brief says Space starts it; the coach wrote 22 controllers full of tower clicks at 16–29 s latency and the wave stayed at 1 all game (random agent also 1; bot 10). (b) It reads the wrong number: brick_breaker's best label. (c) Strategy knowledge known but not tested (forum's Crumble Invaders). (d) Five gym games at or below random.
**What the world knows.** Humans learn most of 90 Atari-like games in minutes by forming object-level theories and running targeted experiments (EMPA, theory-based RL [B]); WorldCoder-style agents write code models and explore optimistically [B]; Tufa's optional simulator + brake [B]; Franzen's `frame_diff`, difference images, death frames [B]; AutoPILOT's retries [B].
**Answer: the discovery protocol in `v5_E1.md`** — a model-free input census in the first ~20 s (every brief-named input pulsed, effect measured on screen regions and the score box), then coach hypotheses with explicit tests, verified by the meter, written into notes, then controllers. Δ +0.05 to +0.15 (C, with A evidence that the failures exist).

## S4. Stalls for minutes, yet restarting is dangerous
**Really going on — four different things share one symptom:**
| Sub-problem | Example | Fix |
|---|---|---|
| Frozen waiting / game-over screen | sunset_racer menu at the end | Safe frozen-screen rule (C5): after motion ≥ 0.15%, < 0.02% change for 12 turns → brief's start key, judged over 2 turns |
| Best-score label read as current score | brick_breaker 545 | Score-kind detection in discovery: find the *current* counter (changes on events), ignore labels containing BEST/HI/TOP or that never decrease across a death |
| Game running, controller cannot beat its own earlier best | brick_breaker, vector_rocks | Strategy rotation (league/portfolio), **not** a game restart |
| Game waits for a specific input | tower_guard wave start | Discovery census |
**Answer.** Never restart on score stagnation alone (C3: 0.36 → 0.22). Restart only through the frozen-screen rule; treat stagnation as a *strategy* problem (E3). Replay test in `v5_E3.md`.

## S5. Good controllers get overwritten
**Really going on.** 192 installs, 37 holds, tournament 0–1 firings; the hold credits readings that can be best-labels; the teammate's test shows the best of the first five programs is 1.62× the average and later rewrites add nothing (A-lab).
**Answer.** The league already built (v24/v25: measured rate per controller, champion keeps the game, a challenger every ≥ 45 s) **plus** (i) score-kind gate (current-life readings only), (ii) generate 2–3 controller variants in parallel streams at each coach cycle and let the league pick (ARC/Turducken evidence that parallel streams are nearly free in aggregate throughput [B]), (iii) the coach sees the league table (KPI ledger, Planto) in its persistent context. Δ +0.02 to +0.05 (C/A-lab).

## S6. Whole genres score ≈ 0
**Per game from req_221 logs and briefs:**
| Game | Why ≈0 | What would fix it |
|---|---|---|
| tower_guard | never starts the wave; 20 s replies | discovery census (Space → wave counter) |
| paddle_duel | 20 controllers, score 1; Q/A keys, opponent AI | paddle primitive bound to the brief's keys, league |
| marble_maze | WebGL, dark maze, exit "far right near top" | maze/explore primitive + goal direction from brief |
| lantern_cave | dark exploration, 14–22 code installs | frontier-exploration primitive with visited map |
| echo_vault | must remember a flashed sequence | give the coach **the animation frames** (`obs.history`), sequence extraction in code (Franzen: exposing animations was the strongest perception gain [B]) |
| fair_mines, ice_slide, weigh_house | deduction / planning puzzles | let the model compute: grid extraction + solver code in a REPL (AutoPILOT Trichromat: "the model uses Python to plan moves" [B]) |
| buoy_run, polarity_gates, crane_stack | drift steering, timing | steering/timing primitives + league |
**Answer.** Two general tools cover most of the list: the discovery census and a compute-capable coach (REPL over extracted grids/frames). Δ +0.03 to +0.08 (C).

## S7. Getting into the game at all
**Answer.** Keep the start step (brief inputs + screen-change check + menu stack). Add: (i) a start census identical to the discovery census, (ii) the frozen-screen rule, (iii) a per-game metric "time to first play" logged in every lab run (gate: < 10 s on ≥ 90% of games). Model-free play during model loading (forum: 1 in 4 machines loads slowly). Grade C; small Δ (+0.00 to +0.02).

## S8. Games with no readable score
**Answer.** The meter is good where a number is shown (80% exact). Elsewhere let discovery choose a **proxy** and state its trust: survival time, level/scene transitions (large full-screen change followed by a new layout), HUD bar length, count of collected/removed objects. The league uses the proxy only if it passes the existing trust rule (must rise or reset). Δ +0.01 to +0.03 (C).

## S9. Actor and coach share one GPU
**Answer.** Measured: actor 0.18–0.51 s, coach 1.5–31.5 s with 2 slots (`docs/TO_AGENT.md` D10). Rules: (i) turn the actor off whenever a controller is bound and scoring (v12 partly does); (ii) keep the coach prompt prefix byte-identical turn to turn (Turducken: one stripped newline cut cache hits from ~70% to 14.6% [B]); (iii) 3–4 slots with priorities actor > discovery > coach > variants; (iv) adaptive thinking budget: long (≥ 2,400) for discovery and first controller, short (≥ 1,200) for routine (C3: 1,500 caps cut code). Grade B/C.

## S10. Bounding the value of another model
**Answer.** Within 96 GB there is no stronger open VLM than Qwen3.8-Flash-Next (GPQA 91.7 / LiveCodeBench 91.9 vs Gemma 4 31B 84.3 / 80.0; Qwen4-35B-A3B is smaller) [B]. Bigger models help a lot in agent harnesses (AutoPILOT: GPT-6 Astra 75% vs DeepSeek-V4.1-Flash 39% under the same harness; Franzen: each model switch "brought a substantial improvement") [B], but they cannot be hosted. The only route to "a stronger model" is **distillation** (needs a host ruling) or **throughput** (expert pruning kept 384/512 experts for +22–24% throughput in ARC-AGI-3 [B]). Cheap bound: run v12 with Qwen3.8-27B dense vs Flash-Next on 8 gym games — if the smaller model loses > 0.05, model quality matters and distillation is worth asking about.

## S11. Puzzle, turn-based and mouse-heavy games
**Answer.** Three changes: (i) click verification — every click is followed by a diff check of the clicked region; (ii) the coach gets extracted structure (grid cells, components) and may run solver code (BFS/minesweeper logic) before acting; (iii) macros for turn-based play (AutoPILOT: macros are 26% of environment steps in turn-based games; removing them costs 5 points) [B]. Δ +0.02 to +0.05 (C).

## S12. Why the same code swings so much
**Answer.** Per-game log-ratio sd 0.78 (measured here). Decompose with one 3-arm lab: A = v12 seed s1, B = v12 seed s1 again (model sampling + timing), C = v12 seed s2 (level seed). sd(A−B) vs sd(A−C) separates the two. Also set temperature 0 for the actor and compare. Expect model sampling to dominate for our agent because discovery is a one-shot event early in the game (Crumble Invaders 30×) (C).

## S13. Sample-game solvers
**Answer.** Keep them (they add ≈ 0.18–0.20 public, 0 private, and dispatch only on explicit `game_id`), unless the host rules against them; ask the host (Q1 in the report). Never use public score differences that include solver variance to judge a change — use hidden-only submissions.

## S14. Other recurring failures found in our files
1. **Coach context is cache-hostile and forgets its reasoning** (sliding 3-turn window, thinking dropped) — the public 0.429 stack and every ARC-AGI-3 winner keep an append-only history with thinking.
2. **Hold and tournament trust best-labels** (brick_breaker: "score rose 305 → 545 under the controller" — those were best readings).
3. **20–30 s coach replies in click-heavy games** (tower_guard) make every ACT stale.
4. **v12 ≤ random on 5 of 24 games** — model-authored play can be worse than babbling; a low-cost "diversity arm" is missing.
5. **Requests designed without a noise arm** (req_211/221) produced misleading rules (v23/v24 reports).
