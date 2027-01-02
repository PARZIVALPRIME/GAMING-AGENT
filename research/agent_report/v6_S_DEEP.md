# v6_S_DEEP — the stuck problems, measured from our own logs

Research only. Written 2 January 2027. Replaces the short S1, S2 and S7–S13 entries of `v5_S.md` (S3–S6 and S14 stand).
Grades: **A** = measured with a control (paired runs here, or a controlled study elsewhere); **B** = measured once, or reported with numbers by a top team; **C** = reasoning. All numbers below were computed from our files unless a source is named.

## 0. What I could not read or measure

| Gap | Effect | Workaround used |
|---|---|---|
| Agent logs have **no per-line game time** (lines are dumped at game end) | Times to first play are **reconstructed**: each coach reply is placed at request time + its `age`, the next request at max(reply, previous request + 3 s). Error of a few seconds | Cross-checked with the exact times printed in `start: … left the screen at Ns` lines and with score-by-minute in `results.json` |
| req_221 base-arm step traces (`*_r0.jsonl`) were not returned | No per-step data (which input played when, stale actor drops) | Counts from log lines only |
| req_211 per-game agent logs not returned (only `notebook_output.txt`, 44 coach lines) | S11 for klondike / black_hole_square rests on scores, not logs | Scores only |
| req_231 / 241 / 251: requests exist, **no returns** | No further repeats | — |
| No two runs of *identical* configuration with the model | Noise is estimated from games where the Atlas arm let Kestrel play ≥ 90% (or 100%) of steps, i.e. near-repeats | Bounded above by the all-game difference |
| Stale actor replies are dropped silently (`core.py` `_poll_actor`), and the actor log line prints only every 25th use | Actor use is known to within 25 per game; staleness is not | — |
| Top GGA teams' code is not public | S1 stays inference | ARC-3 write-ups of the same people |
| Intel W4A16 AutoRound model card not fetched | Checkpoint named by its Kaggle mirror only | — |

Sources named as [..] refer to `v6_ARC3_METHODS.md` §8.

---

## S1. How do the top GGA teams reach ≈ 0.5 per unseen game? (updated with v6)

**What our files and the board show.** Leader public 0.620 (54 entries), implying a hidden-game mean of about 0.51 (v5). The top of the GGA board is the ARC-AGI-3 field: Franzen (1st; his ARC-3 Milestone-2 harness was the base of ARC-3 ranks 3, 4, 11, 20, 46 [S1]), Preferred (2nd; Preferred ARC was 33rd on the ARC-3 private board [L1]), insuperabilehart (3rd; ARC-3 27th), Tyser (5th; Turducken, ARC-3 11th), Majkel (10th; ARC-3 14th). Tufa Labs, the ARC-3 **winners**, sit around 65th on GGA (0.444, 91 entries). Jack Cole is 47th.

**What the world knows (v6).** The ARC-3 winning pattern is a long per-game conversation with reasoning kept, code tools over frames, notes that survive trims, guards against wasted actions, and very high token throughput; optional world models pay only after hours; general tools beat game advice; the remaining failures are about the *idea* of a level, not mechanics [T3, F1, N1, D1, I1].

**Answer (most likely shape of a top GGA agent).** Grade C, reasoned from who they are and what transferred:
1. **A Duck/Franzen-style planner conversation per game**, reasoning retained, append-only, trimmed in blocks, running *asynchronously* beside the game. Franzen had 0.588 within five days with ≤ 25 entries and then barely moved: that is a ported general harness, not per-game tuning.
2. **A fast execution layer that does not wait for the model**: code or kernels that play every 200 ms, installed by the planner. ARC-3's "model acts from inside Python in batches" maps to "model writes a controller that acts at 5 Hz" in GGA. The public 0.429 notebook already has this shape (background coach with preserved thinking, coach-written controllers, a fast actor).
3. **Serving skill**: prefix-cache hygiene and low first-reply latency matter more in GGA than raw throughput, because games run one at a time.
4. **Perception aids from ARC-3**: difference image, the frame before a scene change, object lists, no-op memory.
5. **Not** a heavy world-model harness: Tufa's strength (model-written simulator plus search, paying after ~5 hours) does not fit 10-minute real-time games, which is the most plausible reason the ARC-3 winner is mid-table here. Preferred ranks much higher on GGA than on ARC-3, which suggests GGA rewards real-time control engineering that ARC-3 did not.

**Where it goes.** Items 1–4 are the v6 brief (`V6_BRIEF_FOR_ENGINEER.md`) plus S7/S9 below. **Test.** The v6 T1–T4 tests. Grade C.

---

## S2. We cannot tell whether a change helps

**What our logs show.** Three paired returns, both arms on the same games and the same salt (`local`):

| Return | Games × min | All-game paired diff sd | Near-repeat games (Kestrel played ≥ 90% of steps in the Atlas arm) | Fully Kestrel (100%) |
|---|---|---|---|---|
| req_221 (model) | 24 × 6 | 0.185 (upper bound on noise: 0.131 per run) | n = 17, diff sd 0.127 → **per-run sd 0.090**, mean abs diff 0.088 | n = 6, diff sd 0.085 → **per-run sd 0.060** |
| req_211 (model) | 14 × 10 | 0.134 (≤ 0.095 per run) | n = 5, per-run sd 0.107 | — |
| req_212 (no model) | 38 × 6 | 0.166 (≤ 0.118 per run) | n = 9, per-run sd 0.075 | n = 5: **every diff exactly 0.000** |

Cross-checks: the public board's per-submission sd of 0.021 over 16 games implies about 0.084 per game if games are independent (0.021 × √16), consistent with 0.06–0.09. On ARC-3, Chen measured a per-game paired-difference sd of 19.2 points (0.19 on our scale) between two identical configurations [C1], the same size as our all-game 0.185.

**Sample sizes (computed).** Paired test over n games with r repeats per arm; per-game per-run sd σ; effect heterogeneity τ between games; two-sided α = 0.05, power 0.8:

| σ | Effect | Game-pairs needed (τ = 0) | With τ = 0.05: games at r = 2 / 3 / 4 / 6 |
|---|---|---|---|
| 0.06 | +0.05 | 23 | — |
| 0.09 | +0.05 | **51** | 33 / 25 / 21 / 16 |
| 0.09 | +0.03 | **141** | 92 / 69 / 57 / 45 |
| 0.13 | +0.05 | 106 | — |
| 0.13 | +0.03 | 295 | — |

With a one-sided α = 0.10 decision rule (reasonable for go/no-go), σ = 0.09 needs 29 game-pairs for +0.05 and 81 for +0.03. So on our 24 gym games: **+0.05 needs about 2–3 repeats per arm (≈ 100–150 game-runs in total); +0.03 needs about 6 repeats per arm (≈ 290 game-runs), and more if the effect differs between games**. At ~6.3 wall-minutes per 6-minute game, req_221's 48 game-runs took about 10 hours.

**What the world knows.** Turducken: 12 of 14 local wins did not hold on Kaggle [K1]. NVIDIA judged on the area under the score-over-time curve of 9-hour local runs and on mechanism metrics [N1]. Chen: single runs cannot resolve effects below a few points; keep a change if it fixes a directly observed fault [C1]. Tufa ran a combined factorial sweep (108 runs, regression with robust errors) instead of one-at-a-time ablations [T3].

**Answer.**
1. Stop deciding from one paired run: at σ ≈ 0.09 a 24-game single pair reliably detects only effects of about 0.07 or more (2.8 × 0.09 × √(2/24) ≈ 0.073 at 80% power).
2. Use **common random numbers**: same salt, same game order, and (new) a fixed sampling seed in both arms, which should shrink σ further (req_212 shows that without model sampling the pairs are identical).
3. Judge each change first on **the mechanism metric it targets** (cache share, time to first controller, repeated-input rate, attempts improved after the 3rd death); these have far smaller noise than the score.
4. For score claims, run **factorial sweeps** (Tufa's method): vary 4–6 binary switches at once across repeats and fit one regression; every run informs every switch.
5. Measure the private quantity with `play_published = False` submissions (public × 16/12 = hidden-12 mean).

**Where it goes.** The lab runner (`kestrel/local_eval/run_eval.py`, `compare.py`): add `--seed` for the coach sampling, a `repeats` column, and a factorial design file. **Test.** Two identical arms with fixed seeds on 24 games: pass if per-run sd ≤ 0.05 (then the tables above halve). Grade **A** for the noise numbers (paired here), B for the method.

---

## S7. Getting into the game

**What our logs show (req_221, reconstructed times).**
- The CPU starter leaves the start screen almost at once: `start: 'tap Enter' left the screen at 0.8 s` in 15 of 24 games (5.2 s with a centre click in 2 more).
- **Model-guided play starts late.** The first coach reply arrives at a median of **19.7 s** in v12 (28.4 s in the Atlas arm); **12 of 24 games over 20 s** in v12, 14 of 24 in the Atlas arm.
- The cause is the **first look writing code**: when the first reply contains CODE it takes a median of **20.7 s** (n = 17, range 12.6–35.0 s); when it binds a built-in kernel it takes **5.8 s** (n = 4: brick_breaker, falling_blocks, moth_watch, paddle_duel); first turn-based moves take 13.8 s (n = 3).
- Menus: the first reply said `menu` in paddle_duel (both arms) and in comet_golf, fair_mines and orchard_keeper in the Atlas arm; comet_golf (Atlas arm) reached play only at ~66 s, orchard_keeper at ~57 s.
- Scoring starts late in some games: first non-zero best in minute 6 (lantern_cave, both arms), minute 3 (echo_vault, paddle_duel, weigh_house v12).

Games over 20 s in v12 and why:

| Game | First reply (s) | Why |
|---|---|---|
| rail_switch | 35.6 | first look wrote code (35.0 s) |
| echo_vault | 34.8 | code (34.2 s); then the controller crashed (`KeyError: 't'`) and the game sat on game over until 112.8 s |
| orchard_keeper | 33.4 | code (32.6 s) |
| comet_golf | 30.6 | code (29.9 s) |
| marble_maze | 29.0 | code (28.4 s) |
| bullet_storm | 28.8 | code (28.0 s) |
| rooftop_runner | 25.8 | code (25.2 s) |
| crane_stack | 21.4 | code (20.7 s) after a 5.2 s start click |
| lantern_cave | 21.0 | code (20.3 s) |
| vector_rocks | 20.8 | code (20.1 s) |
| buoy_run, tower_guard | 20.4 | code (19.6 s / 28.8 s with a long request age) |

**What the world knows.** Speed matters most for the *first* controller (AutoPILOT, v5). Tufa's prompt gives a checklist on a level's first turn [T1]; Chen's deployment added keep-alive inputs during model load [C1]. Nothing in ARC-3 is real-time, so no team measured this directly.

**Answer.** Split the first look in two: **(a) a fast first reply** (no thinking or ≤ 600 thinking tokens, no CODE field) that reads the screen state, binds a kernel if one fits, and gives an ACT, due in ≤ 6 s; **(b) the code reply** requested in parallel (S9 slot) or right after. Keep the CPU starter. Fix the controller crash class (`KeyError` from `s.mem` access) by wrapping controller calls so a crash reverts to the last good controller.

**Where it goes.** `core.py` `_maybe_ask` (`why == "first look"` → two requests), `coach.py` `Coach._run` (the `coach_first_think_tokens` switch already exists, default 0: set it, and drop CODE docs from the first prompt), `core.py` controller install path (`_install`). **Test.** 24 gym games: pass if median time to first model-guided input ≤ 8 s, ≤ 2 games over 20 s, and no game's score below the baseline arm by more than 0.1. Grade **B** (measured cause), C for the size of gain (expected small but broad: +0.00–0.02).

---

## S8. Games with no readable score

**What our logs show.** The v12 "meter" is the coach's SCORE field. For each of the 24 gym games: share of coach replies with a numeric SCORE, the highest reading vs the true best (raw), the Atlas-arm reader (exact / n), and the model-free HUD counter's correlation with truth (ρ, Atlas arm):

| Game (score per brief) | Numeric (v12) | Max read / true best | Atlas reader exact | HUD ρ | Verdict | Proxy that would have tracked progress |
|---|---|---|---|---|---|---|
| ledge_runner (distance) | **0 / 19** | — / 50 | 48/54 | 0.39 | **Unreadable** (no number on screen) | Survival time + horizontal scroll (scene shift) |
| fair_mines (most cells revealed) | 30/30 | **18 / 31** | **2/21** | — | **Misread** (reads a different number) | Object count: revealed cells |
| marble_maze (mazes done) | 27/27 | **0 / 1** | **0/49** | 0.03 | **Misread / never moved** | Scene change (new maze); ball–exit distance |
| moth_watch (moths) | **7/31** | 69 / 73 | 28/32 | 0.92 | Mostly unread in v12 (read fine in Atlas arm) | HUD counter (ρ 0.92); lamp health bar |
| bullet_storm | 23/23 | **250 / 500** | 30/31 | 0.64 | Under-read | HUD counter |
| polarity_gates (gates) | 18/19 | **5 / 8** | 30/30 | 0.57 | Under-read | Survival time; gates passed (scene shift) |
| echo_vault (solves) | 14/15 | 0 / 1 (never moved) | 30/30 | 0.59 | Readable, flat | Round length (number of lit tiles per round) |
| lantern_cave (caves) | 23/24 | 1 / 1 (flat) | 29/29 | 0.39 | Readable, flat | Explored area (visible cells); scene change |
| paddle_duel (points in a match) | 27/27 | 1 / 1 (flat) | 18/18 | — | Readable, flat | Rally length (ball returns) |
| tower_guard (wave) | 27/27 | 1 / 1 (flat) | 29/29 | — | Readable, flat (wave never started) | Enemies on path / wave counter after Space |
| buoy_run (rings) | 27/28 | 5 / 5 | 29/29 (Atlas arm stayed 0) | — | Readable | Rings passed; pointer-dot direction |
| brick_breaker | 25/30 | 545 / 545 | 26/35 | 0.48 | Readable (Atlas arm read 3/30: fragile) | Bricks remaining (object count) |
| falling_blocks | 30/30 | 5,995 / 6,280 | 5/25 (16 within 5%) | — | Readable, approximate | Rows cleared |
| sunset_racer | 27/28 | 9,175 / 9,356 | 14/30 | 0.78 | Readable, lags | HUD counter |
| crane_stack | 27/28 | 7 / 8 | 23/23 | — | Readable | Tower height (object count) |
| 9 others (bubble_merge, comet_golf, ember_courier, ice_slide, orchard_keeper, rail_switch, rooftop_runner, vector_rocks, weigh_house) | ≥ 14/15 | max read = true best (rail_switch 3/4, bubble_merge 145/154) | ≥ 12/19 exact | 0.23–0.63 | Readable | — |

Totals (Atlas arm reader): 578 of 724 readings exact, 668 within 5% (80% / 92%). **Unreadable or misread in v12: 3 games** (ledge_runner, fair_mines, marble_maze); **under-read: 3** (moth_watch, bullet_storm, polarity_gates); **readable but flat all game: 4** (echo_vault, lantern_cave, paddle_duel, tower_guard), where the real problem is S3 (never found what scores) and a proxy is needed only to guide exploration.

**What the world knows.** ARC-3 has no score at all: teams used level change and game over as the only reward and learned from frame changes [T1, F1]. Chen's click report and Franzen's `gameplay_changed` (interior-board change, excluding a border bar) are "did anything happen" proxies [C1, F1].

**Answer.** Keep the coach reading, but let the agent carry **one proxy per game** chosen at discovery time from four CPU signals (survival time; scene change; bar length; object count), each with a trust test (must rise with play, or reset on death). Prefer the HUD counter where its ρ ≥ 0.5 (9 of the 18 games where it had a value). Never use a flat readable score as evidence that a controller fails (the S4 rule).

**Where it goes.** `core.py` `_perceive` (signals), `ledger.py` `ScoreTrack` in the current kestrel (trust rule, off today), `judge.py` (credit). **Test.** On the 10 games above, per-minute proxy vs true best: pass if Spearman ρ ≥ 0.6 in ≥ 7 of 10. Grade **A** for the table (measured), C for the proxy choice.

---

## S9. Actor and coach on one GPU

**What our logs show (req_221).**
- **Coach latency** (v12 arm, 674 replies): p10 1.8 s, p50 **6.7 s**, p90 **22.4 s**, p99 32.5 s, max 36.9 s. Atlas arm (643): p50 7.7 s, p90 24.3 s. Request age minus latency ≤ 0.2 s at p90, and no reply was older than the 40 s stale limit: replies are *late*, not dropped.
- **The coach lane is saturated**: the sum of coach latencies covers a median **78%** of game time per game (p90 97%). Why the coach was asked: routine 362, **screen frozen 161 (24%)**, your move 104, first look 24, game over 20.
- **Actor** (no thinking): p50 0.3 s, p90 0.4 s (Atlas arm 0.6 s). It played a lot only where no controller was installed: ≥ 126 uses in bullet_storm, ≥ 76 in rail_switch, ≥ 51 in buoy_run, echo_vault and ledge_runner, ≥ 26 in comet_golf and rooftop_runner; **≤ 25 uses in 15 of 24 games**, because a controller was installed in 21 of 24 games and the actor is suppressed while a controller plays (`core.py` `_maybe_act`). Idle by design most of the time; its stale drops are not logged.
- So the bottleneck is **one busy coach lane**, not the actor: an event (game over, menu, frozen screen) waits on average for half a reply in flight (≈ 3–11 s) before it can even be asked.

**What the world knows.** ARC-3 servers ran 10–96 streams on this GPU; aggregate throughput rose to ~2,000 tok/s while each stream slowed to 25–67 tok/s [N1, K2]. Franzen capped admission at 10 streams to keep prefixes cached [F1]. GGA runs one game at a time, so 3–4 concurrent requests of one game fit easily.

**Answer.** Four lanes with priorities: **(1) event lane** (no thinking, ≤ 5 s: game over, menu, frozen, first look part a), **(2) coach lane** (reasoning conversation, v6 item 1), **(3) code lane** (controller writing, long), **(4) actor** (only when nothing plays). Never let routine calls occupy the event lane. Launch the server with `--max-running-requests 4` and watch the cache share (v6 T4).

**Where it goes.** `coach.py` (`Coach` becomes a small pool with named lanes; `busy` per lane), `core.py` `_maybe_ask` (route by `why`), notebook serving cell (launch flags). **Test.** Pass if event-response p50 ≤ 5 s, first model-guided input median ≤ 8 s (S7), routine coach p50 ≤ 1.3× baseline (≤ 8.7 s), cache share ≥ 80%. Grade **A** for the measurements, B for the serving facts, C for the gain.

---

## S10. Would another model help? (conclusion unchanged: stay on Qwen3.8-Flash-Next)

**What our files show.** v12 runs the Intel W4A16 AutoRound build of Qwen3.8-Flash-Next with the Albucino MTP drafter on Franzen's Pennyroyal SGLang (Kaggle inputs `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`, `dfranzen/albucino-qwen3-8-flash-next-drafter`, `dfranzen/pennyroyal-v253`, per the req_221 log). Model healthy 575 s after notebook start in req_221.

**Exact checkpoints that fit one 96 GB RTX PRO 6000 with room for KV cache.** Flash-Next has 125 B parameters (6 B active) plus a 51 B n-gram (PLE) table and a 4 B MTP head; every team kept the PLE table in host RAM.

| Checkpoint | What it is | Fit and speed notes | Verdict |
|---|---|---|---|
| Intel W4A16 AutoRound Flash-Next (our Kaggle input) + Albucino drafter | 4-bit weights, BF16 PLE on host | Franzen: similar quality and throughput to NVFP4, more VRAM left for KV [F1] | **Keep (baseline)** |
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | NVFP4, NVIDIA Model Optimizer | Card: GPQA 91.5 vs 92.0 for FP8; vLLM; card lists B200/B300 (RTX PRO 6000 not listed, but NVIDIA's ARC team served NVFP4 experts on it [N1]) | Alternative, no expected gain |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | NVFP4 experts only, FP8 PLE, 135 GB | About 84 GB on GPU with PLE on host (computed: 135 − 51): tight for KV; card notes longer agentic outputs than BF16 | No |
| `senfu/Qwen3.8-Flash-Next-NVFP4` | RadixArk experts + FP8 dense path, 131 GB | **38% fewer weight bytes per token at batch 1** (card; measured on 2×B200, needs an SGLang PR build). GGA decodes at low concurrency, so this is the one speed candidate | Test for latency only |
| NVIDIA NVARC3 pruned 320-expert + QAD + GSQ pack | 34 GB experts, attached to their Kaggle notebooks | Untrained prune lost 8.4 points at 4 h on ARC-3; QAD recovered most; 10 active experts at serve time added 3.2 points [N1] | Possible latency win; distilled on ARC-3 traces |
| Chen ARC-Forge 320-expert INT3 + QAD | W3A8, on GitHub `fieldsmodelorg/ARC-Forge` | Same idea; 256 experts scored −16 on ARC-3 [C1] | As above |
| `Qwen/Qwen4-35B-A3B` (Dec 2026, Apache 2.0) | 35 B, 3 B active, image input | GPQA 86.9; 4-bit ≈ 23 GB (third-party figures) | **Fast-lane (actor/event) candidate only** |
| `Qwen/Qwen3.8-27B` | dense 27 B, image input | On ARC-AGI-2 ~59% vs 88.6% for Flash-Next under one protocol [C1] | Bounding test only |
| `google/gemma-4-31B`, Meta Muse Glimmer 1.5 (Dec 2026) | 31 B / 30 B | Weaker or unverified vision for this task | No |
| `gpt-oss-120b` | text only | Cannot read pixels | No |

**Cheapest tests that bound the value of model quality.**
1. **Oracle-hint test (the cheapest, one lab run).** On our own gym games we know the rules. Give the coach one true line per game (the key idea, never the moves) in the first turn, v12 otherwise unchanged, 24 games × 2. The gain is an upper bound on what better reasoning about *this* game could add. On ARC-3 the same test gave 64.4 → 85.7 (the last dance [D1]) and 90 → 116 of 157 levels (Idea Gap [I1]). If our gain is < 0.05, the model's understanding is not what limits us (control, latency and scoring are); if > 0.10, discovery and model quality are the lever. Legal: human knowledge of our own practice games, not of test data.
2. **Weaker-model slope.** Same run with `Qwen/Qwen4-35B-A3B` or `Qwen3.8-27B` as coach: if the score drops < 0.03, a stronger model would likely add little at our harness.
Grade B for the checkpoints (model cards, write-ups), C for the verdicts.

---

## S11. Puzzle, turn-based and mouse games: what went wrong, and which ARC-3 tool fixes it

| Game (v12 score) | What the log shows | ARC-3 tool that addresses it |
|---|---|---|
| fair_mines (0.39) | Turn mode, **one click per reply at 5–25 s**; guesses led to game over 3 times; score stuck at 18 after the 4th move; Atlas reader exact 2/21 | Cells extracted as a grid in code and a solver run before clicking (Tufa: analysis in code is free, actions cost; Chen: code over the text record) [T1, C1]; click report |
| ice_slide (0.03) | One move per reply at 3–23 s: **24 moves in 6 minutes**, score rising 1 per move | Deterministic puzzle: write the slide rule as code, verify against recorded moves, search, then play **10–20 moves per batch** (Chen's batch advice; Tufa's checked world model) [C1, T1] |
| weigh_house (0.13) | First 100 s lost to 26 s replies with multi-click batches (`clicks 100 812 3` toggles crates back off); then found a routine and scored 0 → 74 | Click report (what the click hit and whether it changed) [C1]; did-nothing memory (v6 item 3) |
| echo_vault (0.03) | First look 34 s; its controller crashed (`KeyError: 't'`); game sat on game over to 112.8 s; sequence memory needed | **Animation frames as data** (the flashed sequence lives in `obs.history`), with a hint only when transient pixels appear (Franzen: the strongest perception gain) [F1]; crash-safe controller install |
| rail_switch (0.008) | Real-time switch game treated as `live` with **29–35 s replies**; the actor clicked switches blindly | Not an ARC-3 problem (ARC waits). Needs a controller that reads train colours and sets switches at 5 Hz, tested by a hypothesis→expectation check (v6 item 9) |
| tower_guard (0.10) | 20–29 s replies repeating tower clicks; **wave never started** (score 1 all game, both arms) | Did-nothing memory + repeat guard (v6 item 3); the discovery census (v5 E1) |
| comet_golf (0.05) | First look 30 s; game-over and menu loops; 4 strokes counted | Trajectory simulation in code before each shot (optional world model, Tufa) [T1]; death frame (v6 item 2) |
| klondike, black_hole_square (req_211, 0.02–0.04 and 0.17–0.50) | No per-game logs returned; the v19 notes in `marks.py` say drags went to guessed coordinates | Set-of-Mark numbering (`marks.py`, off) / click report |

**Common causes:** (1) one move per 5–35 s reply in games that wait for moves; (2) clicks without feedback on what they hit; (3) no code analysis of boards that are fully visible. **Answer.** For games whose tempo is WAIT (current kestrel `basics.py` measures it): a coach turn returns a **batch** of moves computed in code over an extracted grid, verified move by move (stop at the first move whose effect differs from the expectation), plus the click report. **Where it goes.** Current kestrel `simple.py` (`SimpleLane`, off) + `turnq.py` (`MoveQueue`, off) + `xgraph.py`; `wm.py` for the verified rule (off, do not wire for live games). **Test.** On fair_mines, ice_slide, weigh_house, echo_vault, comet_golf (× 3 repeats): pass if moves per minute rise ≥ 3× and the mean of the five rises ≥ 0.10. Grade **A** for the failure log, B for the tools, C for the size.

---

## S12. Why the same code swings

**What our data show.**
1. **Without the model, play is reproducible.** In req_212 (CPU only) the five games where the Atlas arm let Kestrel play every step (black_hole_square, crane_stack, fair_mines, klondike, paddle_duel) scored **exactly the same** in both arms, including non-zero scores (0.096, 0.475, 0.333).
2. **With the model, it is not.** In req_221 the six fully-Kestrel games (crane_stack, fair_mines, falling_blocks, ice_slide, paddle_duel, weigh_house) differ with a paired sd of 0.085 (**per run ≈ 0.06**); over the 17 near-repeat games, per run ≈ 0.09.
3. **Level seeds did not cause these differences**: both arms used the same salt.
4. **Swings are lumpy**: in the 17 near-repeat games, 6 differ by ≥ 0.10 (buoy_run −0.25, sunset_racer +0.26, moth_watch −0.24, bubble_merge +0.15, fair_mines +0.13, crane_stack +0.12) and 6 by ≤ 0.03. Single discoveries (a ring found or not, a routine found early or late) decide a game.
5. The rules text says the same notebook moves by 0.001–0.01 if the model samples or its reply time changes; our measured public sd is 0.021.

So: **the model introduces the swing** (sampling and/or reply timing); the browser and CPU timing alone did not, and level seeds were held fixed. Our data cannot yet split sampling from timing.

**What run would tell (decomposition design, 24 gym games, same salt unless noted).**

| Arm pair | What differs | Variance it measures |
|---|---|---|
| A vs A′ | nothing (identical, temperature 0.6) | sampling + timing |
| G vs G′ | coach and actor greedy (temperature 0, fixed seed) | timing only |
| T vs T′ | greedy **and** replies applied only at fixed game times (e.g. every 10 s, quantised) | residual (should be ≈ 0, as in req_212) |
| A vs A″ | different salt | adds level-seed variance |

var(A−A′) − var(G−G′) = sampling; var(G−G′) − var(T−T′) = reply timing; var(A−A″) − var(A−A′) = level seed.
**Cheapest leaderboard check on seeds:** submit the model-free v12 twice. req_212 shows it is deterministic under a fixed salt, so identical public scores mean the evaluation salt is fixed between submissions; different scores mean seeds vary per submission. This also settles whether the board can be used as an exact paired test for model-free parts.

**Answer for now.** Treat a single submission as ±0.04 (2 × 0.021). Reduce sampling variance where it does not cost quality: greedy decoding for the event lane and actor (the 0.429 notebook already runs its actor greedy), keep temperature for the reasoning coach. Grade **A** for findings 1–4, C for the split.

---

## S13. Sample-game solvers: is our decision consistent with the rules?

**Our decision.** Keep the scripted sample-game solvers out of both final submissions; measure everything with `play_published = False`.

**Rules text (`docs/RULES AND OVERVIEW.txt`).**
- The four sample games are part of the **scored public set**: the public leaderboard is the mean over 16 games including the four samples, and they are the only games whose `game_id`, title and genre reach the agent.
- The general rule: submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records.
- Competition Data are defined to include private and public test sets.
- Winners must license the submission and its source under MIT and may have to give a reproducible description.

**Consistency.** The decision is consistent and conservative. A hand-written solver dispatched on a published `game_id` encodes human knowledge of a scored public test game, which is the most direct reading of "human prediction of test data records". It adds nothing to the private score, because the private 16 games exclude the samples. With `play_published = False` the agent replies `skip` in the sample games, which costs only public score.

**Risks we had not listed.**
1. **Prompt tactics tuned on sample games.** v12's system prompt carries genre tactics (`_PADDLE_TACTIC`, `_BLOCKS_TACTIC`, jump/runner lines in `coach.py`). If any were written from watching the sample games, the same clause could be read against them. Tuning on *distributed* sample games is normal practice and likely fine, but keep a written note of where each tactic came from (gym vs sample), and prefer gym-derived ones. Turducken also found game-specific advice can hurt hidden games [K1].
2. **External data used to develop and test.** The rules allow data other than Competition Data only if it is publicly available and equally accessible to all participants at no cost, or passes the host's reasonableness standard. Our private gym and practice packs, and any human play recorded on them, are used to develop and test. Self-made data is usually accepted, but to remove doubt: publish the gym games (MIT) before the deadline, or confirm with the host. This matters more if we ever train on traces.
3. **Human play.** Our rule (human play only on local practice games) is consistent, **provided no practice game is a copy or close re-creation of a sample game**; a re-creation would carry sample-game knowledge in by another route.
4. **Distillation from a paid API.** Already on hold; note the rules' reasonableness standard and the MIT obligation: a trained checkpoint would have to be described and reproducible.
5. **Licences of what we ship.** Qwen3.8-Flash-Next is under the Qwen Community License; the rules exempt pretrained models with incompatible licences from the MIT grant, so this is fine, but the licence notice must travel with the weights. Pennyroyal (SGLang fork) and the Albucino drafter are public Kaggle inputs; record their licences in the notebook.
6. **Data security.** The rules forbid giving Competition Data to non-participants. Our project folder and reports quote briefs and harness files; keep the folder restricted to team members.
7. **Submission limit mismatch.** The rules text says five submissions per day, while our brief says the limit was cut to one. Use the stricter number; the difference does not change any decision.
8. **Cross-game memory from sample games.** Carrying notes from sample games into later games inside one run is automated learning, not human labeling, and the host describes online adaptation as part of the challenge. With `play_published = False` the agent does not play the samples, so there is nothing to carry anyway.

Grade B (rules text read in full for these clauses; the host's interpretation is not known).

---

## Summary of the measurements (for quick reference)

| Problem | Key number (our logs) | Answer | Grade |
|---|---|---|---|
| S2 | per-game per-run sd 0.06–0.09 with the model; 0 without it | +0.05 needs ≈ 50 game-pairs, +0.03 ≈ 140; use common random numbers and mechanism metrics | A |
| S7 | first coach reply median 19.7 s; code-writing first look 20.7 s vs kernel 5.8 s | fast first reply without code, code in a second lane | B |
| S8 | 3 games unreadable/misread, 3 under-read, 4 readable but flat | one trusted proxy per game | A / C |
| S9 | coach p50 6.7 s, p90 22.4 s; lane busy 78% of the time; actor ≤ 25 uses in 15/24 games | four lanes with an event lane | A / C |
| S10 | — | stay on Flash-Next; oracle-hint test bounds model value | B / C |
| S11 | ice_slide 24 moves in 6 min; fair_mines one click per 5–25 s | batches computed in code + click report for WAIT games | A / C |
| S12 | five no-model games identical across arms; model adds sd ≈ 0.06–0.09 | greedy/timing decomposition run; double model-free submission for seeds | A / C |
| S13 | — | decision consistent; note tactics provenance, publish gym, licence notes | B |
