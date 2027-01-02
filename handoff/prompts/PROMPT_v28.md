# Prompt v28 for Claude: the research is complete; build these and test them

This follows `PROMPT_v27.md` (everything there still holds; if you have started on v27, keep going and fold this in).
Everything in `BREAKTHROUGH_PROMPT_v20.md` and `PROMPT_v21.md` to `PROMPT_v27.md` still holds: target, loop, safety
rules, your freedom of method, USD 200 for this round, the owner running any Kaggle notebook you need.

New in `gga_handoff_v28.zip` (read in this order):
1. `research/agent_report/V6_BRIEF_FOR_ENGINEER.md`: one page, three changes with file, function and pass criteria.
2. `research/agent_report/v6_S_DEEP.md`: our stuck problems measured from our own returns.
3. `research/agent_report/v6_ARC3_METHODS.md`: how the top ARC-AGI-3 teams built their agents (the same people lead
   this competition), with the code map to v12 and the 0.429 notebook.

## 1. What the research established

- **Every top ARC-AGI-3 team kept the model's reasoning in one append-only conversation.** Removing it was a large
  regression (Franzen), collapsed the score (46th place); OpenAI's ARC-3 result went 13.3% → 38.3% mainly from this.
  v12 sends `history[-6:]`, cuts turns to 2,500 chars and drops reasoning, and the sliding window misses the cache.
  The public 0.429 notebook already does it right (`CoachConvo`, `FlashNextBackend._converse`, `QwenAgent._convo_trim`).
- **Notes written at milestones** were NVIDIA's only prompt change with a clear gain. In GGA the milestones are deaths
  and restarts: attempt notes + the frame before death.
- **9.9% of v12's coach inputs (44 of 446) repeated one of its last three with no score change.** A per-screen
  "did nothing" memory targets this.
- **Our first coach reply arrives at a median 19.7 s; 12 of 24 games took over 20 s.** Replies that write code take
  20.7 s; replies that pick a built-in controller take 5.8 s. A fast first reply without code, with the code arriving
  separately, is a cheap general gain.
- **The single coach lane is busy 78% of game time** (p50 6.7 s, p90 22.4 s). Four request lanes with one reserved
  for events (game over, menus) is worth testing.
- **Noise with the model:** per-game run-to-run sd ≈ 0.06–0.09. Detecting +0.05 per game needs about 30–50 paired
  games, +0.03 about 80–140. Judge each change also on the mechanism metric it targets (cache share, repeat rate,
  time to first play), not only the mean.
- **World models, pattern libraries and self-written "ideas"** did not help ARC-3 agents in a 10-minute budget, or
  made them worse. Do not build them for live games.

## 2. What we ask you to build (your design; these are the research's recommendations)

In this order, each behind its own switch so the lab can pair them:
1. **Persistent coach** (V6 brief item 1): append-only, reasoning kept (`preserve_thinking`, fallback as in 0.429),
   byte-exact history, images only in the newest turn, block trim near 44 k tokens, log `prompt_tokens` and
   `cached_tokens` per call.
2. **Fast first reply:** the first coach reply of a game picks a built-in controller or action without code; the
   controller code comes in the next reply.
3. **Attempt notes + frame before death** (V6 brief item 2).
4. **Per-screen "did nothing" memory and repeat guard** (V6 brief item 3), with timer masking.
5. If time allows: **more request lanes** (one reserved for events), and the discovery census from v27.

Still do not build: restarts on a flat score, reflexes that override a scoring controller, per-game solvers, model
swaps, mandatory world models.

## 3. How we will judge

- Lab: 24 gym games, same salt in both arms, **v12 twice** as the noise arm, pass criteria written before the run
  (use T1–T4 from the V6 brief).
- GPU request: builds 1–4 against two v12 arms, the same 24 games, 2 repeats if it fits in ~10 h. Rules written in
  advance; include the mechanism metrics.
- **Sample solvers:** we keep them out of our two final submissions (rule: no hand labeling or human prediction of
  test data), and every submission from now on uses `play_published = False`. Also check the coach's genre tactics in
  the system prompt were not derived from the sample games; if they were, remove them from the final builds.

## 4. Deliverables

In `gga_v28/`: `handoff/reviews/v28_report.md` (start with the lab pairs and the cache/latency logs of build 1), the
agent notebook, and the GPU request with its decision rules.
