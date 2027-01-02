# V5 — What we actually know (from our own folder only)

Written 2 Jan 2027 before any web research was used. Every claim names the file it comes from. "Measured here" = I recomputed it from the raw files in this round.

## 1. What we know for certain (measured)

### 1.1 Leaderboard and noise
| Fact | Value | Source |
|---|---|---|
| Our public scores | v01 0.352, v02 0.328, v03 0.318, v05.1 0.386, v07 0.352, v08 0.333, v09 hidden-only 0.110, v11 0.332, v11-hybrid 0.330, **v12 0.392**, v13 0.374, v14 0.356, v16 0.352, v19 0.327 | `submissions/` file names, `README.md` |
| Direct hidden-game measurement | v09 with `play_published=False`: public 0.110 → mean of the 12 hidden public games **0.147** (older code than v12) | `README.md` scores table |
| Kestrel family spread | 10 scores: mean 0.352, sd 0.025 | `README.md` |
| Identical code, lab pool mean | differs by **0.026–0.074** (6 pairs, labs 3–5); single games up to 0.6 | `docs/TO_AGENT.md` §F14 |
| Public stack, 25 identical submissions (B2) | mean 0.366, **sd 0.021**; best 0.414 is best-of-80 | `ref_workbooks/new_2027-01-02/gga-many-versions-no-clear-gain.ipynb` |
| Per-game run-to-run spread, same code | sd of log-ratio 0.75 (public stack, jam games); **0.78 in our req_221** (measured here, 24 games) | same notebook; `gga_v22/returns/req_221/lab_runs/*/results.json` |

### 1.2 What v12 does with the real model (req_221: 24 gym games × 2 arms × 6 min; `off` = plain v12)
- Mean normalised score: v12 0.278, Atlas-v22 0.324 (`gga_v22/returns/req_221/lab.json`). Gym references are **bot scores, not human scores** (`gga_v22/data/gga-game-gym.zip` → `README.md`).
- **Plateaus (measured here from `best_by_minute`)**: in 19 of 48 runs (40%) the best score did not improve in the last 3 of 6 minutes; median run had reached 50% of its final best by minute 2.
- **v12 at or below a random agent** (the gym's `random_agent.py`, 10 min, vs our 6 min) on 5 of 24 games: brick_breaker 545 vs 4,975; echo_vault 1 vs 1; lantern_cave 1 vs 1; rail_switch 4 vs 5; tower_guard 1 vs 1 (measured here; random scores from the gym README).
- **Best of the two arms per game** averages 0.36 vs 0.28 / 0.32 for each arm (measured here; v24 report says the same) → the value of picking the better of two strategy draws is ≈ +0.04–0.08 on this pack.
- **Controller churn** (measured here from `[kestrel] controller:` lines): ≥12 installs in 9 of 24 games (rooftop_runner 22, tower_guard 22, paddle_duel 20, buoy_run 16, lantern_cave 14, bubble_merge 13, bullet_storm 12, marble_maze 12, sunset_racer 12); 192 installs in total; the `hold` refused 37.
- **Coach latency** (`paired.jsonl` `coach_p50`): 1.7–25.5 s median per game; in tower_guard replies were 16–29 s old when they arrived (`off/tower_guard/agent.log`).
- **Score reading**: 578 of 724 coach readings exact (80%), 92% within 5%; failures concentrate where the score is not a number on screen (`claude_results/v23_report.md`, `gga_v22/returns/req_221/meter_report.json`).
- Step time is not a problem: p95 think 4.5–36 ms, 0 refused, 0 late (`results.json` per game).

### 1.3 Other measured facts
- v12 blind on the sample games (testbed r1, real model): asteroid 0.226, off_line 0.133, blarglike 0.001 (`logs/testbed/r1_lab_runs/paired.jsonl`).
- Lab 2 (real model): base 0.185, no code 0.119, no actor 0.128 → both the code path and the actor carry weight (`README.md`).
- The coach's best program is **1.62×** the average program, clearly ahead in 7 of 10 games; later rewrites add nothing (`raju_claude/29-12-26_v16-score-and-reading-tests.md`).
- The model found the score on only 7 of 24 open jam games from the whole picture (same file).
- Tetris kernel 0.03 → 0.86, 2048 expectimax 0.42 → 0.71: single-mechanic players are large where they fit and zero elsewhere (`README.md` labs 4–5).
- Without a model, v12 scored 6,825 on brick_breaker in the lab (4 min) — with the model it scored 545 in Chromium (`gga_v21/results/v12_nomodel_4min.jsonl`, req_221).
- The coach conversation in v12 keeps only the **last 6 text messages, each cut to 2,500 characters, with the model's thinking discarded and no images**; temperature 0.6 (`kestrel/coach.py` lines 233–345 in the v12 notebook). The public 0.429 stack instead keeps an append-only per-game conversation **with the reasoning preserved** (`ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb`, class `CoachConvo`).

## 2. What we believe but have not proven
| Belief | Why we believe it | What would prove / disprove it |
|---|---|---|
| v12's unseen-game mean is 0.19–0.25 | Arithmetic from 0.392 assuming sample solvers score 0.8–1.0 | One submission of v12 with `play_published=False` (public × 16/12 = hidden-12 mean). v09 measured 0.147 this way |
| "v12 stalls on a dead screen" (v23 report) | 20 of 30 coach replies said "playing, 545" on brick_breaker | The same log later says "SCORE=0 (in-game; best-so-far metric 545)" and "SCORE=300 (in-game…)": the game **was running**; 545 was the HUD's best label and the paddle kernel kept losing lives below it. It is partly a **score-kind misread + weak control**, not only a frozen screen |
| The league adds +0.01–0.04 | Stand-in coach lab only | req_251 (never run) |
| The watchdog reduces stuck runs | Not run with the model | req_231/241 (never run) |
| Family shares of the hidden games (shooter 15/104, racing 14/104 …) | Census of 104 practice briefs | Not provable before the end; the host lists 10 genres |
| Lab results transfer to Kaggle | Direction agreed on 4 of 5 games | Only paired GPU runs |

## 3. What we do not know at all
- How the top 10 reach ≥ 0.49 per unseen game (no top-10 method is published on Kaggle).
- Whether the evaluation salt (seed per game) is the same for every submission. The harness seeds each game with `crc32(SALT:game)` (`generalist-gaming-agent/gga/runner.py`); the rules say variation "comes from the agent".
- Whether sample-game solvers and API-model distillation are allowed (no host ruling; `research/forum/FORUM_NOTES.md`).
- v12's per-game scores on the real hidden games (only totals are ever visible).
- How often the hidden games show a readable current score.
- Whether any change since v12 is better on the board (none exceeded noise).

## 4. Contradictions between our files (and with the brief)
1. **Noise size.** Rules: "the same notebook submitted again typically moves by 0.001 to 0.01" (`docs/RULES AND OVERVIEW.txt`). Measured: sd 0.021 per submission (25 reads of one build) and ±0.035 swings (forum). The rules text is wrong for LLM agents.
2. **"Level seeds vary between runs"** (brief, Part B) vs rules ("games are repeatable… variation comes from the agent") and `kestrel/REPORT.md` ("every submission meets the same games… with the same seeds"). Unresolved: depends on whether the hidden salt is fixed.
3. **brick_breaker stall** — see §2 row 2: the logs show a best-label misread, not (only) a frozen screen.
4. **`kestrel/REPORT.md`** says sample solvers are "deliberately not in the code"; v12 ships `use_solvers: True`. Doc drift.
5. **`README.md`** target "0.588" is stale (leader 0.620 on 1 Jan; `research/lb/leaderboard.csv`).
6. **`docs/TO_AGENT.md`** says the repo README still claims noise 0.03 — measured 0.026–0.074.
7. **v22 report** calls the lab's v12 brick_breaker 6,825 "one lucky attempt"; the gym's random agent scores 4,975 in 10 minutes, so high brick_breaker scores are normal for non-model play, and the model arm (545) is the outlier.
8. **Forum notes** call Planto "rank 52"; in `leaderboard.csv` rank 52 is Reymond88 and no team is named Planto (team names differ from handles).

## 5. Our agent in one page (from the code, `submissions/version-12-0.392.ipynb`)
- **Entry**: `agent.py` → `KestrelAgent.step()` (`kestrel/core.py`). Every step is wrapped: any exception plays `skip`.
- **Per step (5 Hz)**: decode JPEG at low resolution (`vis.py`), track colour blobs, then in order: `_feedback` (what the last reply did), `_perceive`, `_attempt_tick` (attempt bookkeeping + replay of the longest attempt's inputs after a restart), `_poll_coach`, `_maybe_ask`, `_poll_actor`, `_maybe_act`, then `_decide`.
- **`_decide`**: (1) starter: leaves waiting screens with the brief's start inputs and checks the screen changed (`_starter`); when the screen freezes **and the model is up, it defers to the coach**; (2) turn-based briefs wait for the coach's ACT; (3) a bound controller plays: built-in kernels (`FieldKernel` MPC, jump, paddle, blocks/Tetris, 2048 expectimax, click) or a **coach-written Python `control()`** in a soft sandbox; (4) otherwise the **explorer** (model-free play from the brief) or the **actor** (no-thinking model, one command line about every second).
- **Coach** (`coach.py`): background thread every ~12 s; screenshots + brief + palette + recent inputs + score readings + notes; thinking ≤ 2,500 tokens, reply ≤ 1,100; parses `STATE / MODE / SCORE / ACT / KERNEL / CODE`. History: last 3 turns, text only, thinking dropped.
- **Selection**: `hold` keeps a controller while its score rose (≤4 refusals in a row); `tournament` by measured score rate (fired 0–1 times per game in req_221); `attempt_tournament` only for survival-time games.
- **Sample games**: `solvers/dispatch.py` plays the 4 published games with pixel solvers, by explicit `game_id` only.
- **Server**: Qwen3.8-Flash-Next W4A16 AutoRound + Albucino MTP drafter on Pennyroyal SGLang (Daniel Franzen's public stack), 2 slots, `mem-fraction 0.94`, supervisor restarts it twice.

## 6. Every round: what it tried, cost, gain
| Round | What was tried | Cost | Measured gain |
|---|---|---|---|
| v01–v03 | First agents | 3 subs | 0.352 → 0.318 |
| v05.1 | Mode switching on exact reply, fresh replies, solvers by id | 1 sub | **0.386** |
| v06–v07.1 | Fast turns, turn recovery, new SCORE wording | 1 sub + drafts | 0.352 (−0.034, inside noise) |
| v08 | First real-model build | 1 sub + lab 1 | 0.333; lab 0.149 vs 0.152 |
| v09 | Hidden-only measurement | 1 sub | hidden-12 = 0.147 |
| v10 | Unstick + jump kernel | 1 sub (score unknown), lab 3 | 0.187 vs 0.186 |
| v11 | Tetris kernel + controller hold | 1 sub, lab 4 | 0.332; lab gain all from Tetris |
| v12 | 2048 expectimax, paddle kernel | 1 sub, lab 5 | **0.392** (lab 0.254 vs 0.204) |
| v13/v13-safe | Score fix, tactic gate, kernel trial, sensor, contest | 1 sub, lab 6 | 0.374; lab 0.269 vs 0.265 |
| v14, v16 (teammate) | 10 fixes; coach memory, ledger, cut guard | 2 subs | 0.356, 0.352 |
| v15 | Architecture (game card, looks, judge) | lab 7 (partial) | none shown |
| v19 | v14b + link ban, 3 slots | 1 sub, 4 GPU requests | 0.327 |
| v20–v22 (Atlas) | Bandit over hand-written arms, meter, browserless lab | req_211, 212, 221 (~10 GPU-h each) | +0.01 attributable with model; +0.055 without model |
| v23 | Stall watchdog | req_231 (not run) | untested |
| v24–v25 | League (keep best controller), recency weighting | req_241/251 (held) | lab only: better in 5 of 6 paired stand-in runs |
