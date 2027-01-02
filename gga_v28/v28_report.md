# v28 report: four builds from the research, the GPU request that tests them, and what is verified so far

## 0. Plain status

- **Built**, each behind its own switch (all off = Kestrel v12, verified action for action): (1) persistent coach,
  (2) fast first reply, (3) attempt notes + frame before death, (4) per-screen "did nothing" memory with a repeat
  guard and timer masking. Also `use_neutral_tactics` (section 4) and two log-only switches.
- **Not built this round**: more request lanes (item 5) and the v27 discovery census, league revision and
  stagnation rule (section 6).
- **Not run with the model**: nothing in this report comes from the real model or the real server. The lab pairs
  and the build-1 cache/latency logs with the real model come from **req_281** (section 5), which is ready to run.
  What follows in section 1 is what can be shown without a GPU: byte-stability of the conversation against a
  stand-in server that counts cached tokens the way a prefix cache does, equivalence with v12, and the plumbing
  of every log line the GPU readout parses.

## 1. Lab pairs and the cache/latency logs of build 1 (what exists now)

### 1a. Lab pairs with the real model: none yet
req_281 produces them: 24 gym games x 6 min x arms `v12a`, `v12b`, `b1`, `b4` (section 5).

### 1b. Build 1: cached share per coach call, stand-in server (`tools/mock_llm.py`)
The stand-in counts a message as cached only if it and every message before it are byte-identical to an earlier
request or to the reply generated for it (as SGLang's radix cache keeps prompt + output). It measures whether
**what we send** is cache-stable; it cannot measure the real server's cache (the hybrid linear-attention model
caches at 64-token snapshots with `--mamba-radix-cache-strategy extra_buffer`, `MAMBA_CACHE=16`).

| Run (stand-in, 3 s per reply) | Calls | Cached share per call, in order | Prompt tokens first -> last |
|---|---|---|---|
| v12 window (`history[-6:]`), ledge_runner | 19 | 0.54 0.36 0.38 0.42 0.31 0.31 ... 0.31 | 3,894 -> 6,697 |
| b1, ledge_runner (trim at 44k) | 17 | 0.00 0.54 0.69 0.76 0.81 0.84 0.86 0.88 0.89 0.90 0.91 0.92 0.93, trim, 0.32 0.66 0.75 | 3,888 -> 16,944 |
| b1, crane_stack, 1 min | 12 | 0.00 0.62 0.73 0.79 0.83 0.85 0.87 0.89 0.90 0.91 0.92 0.92 | 5,533 -> 43,552 |

Over five gym games x 1.5 min with all four arms (`runs/arms`, `runs/arms2`): cached share **0.32-0.33 in both
v12 arms, 0.84-0.85 in `b1` and `b4`** (median per call 0.30-0.32 vs 0.86); no call of `b1`/`b4` after the 2nd was below 50% except the
first call after a trim (T4 holds on the stand-in). In v12 only the system prompt is reused: the six-turn window
slides every call, so the prefix changes at the first history message.

**What this implies for latency on the real server (to be checked in req_281).** v12 sends ~6.7k tokens of which
~31% are reused, so ~4.6k are prefilled per call. b1 near a trim sends ~44k of which ~92% are reused, so ~3.5k
are prefilled. Prefill work per call should not rise; decoding over a longer context is somewhat slower on the
full-attention layers. Rule 1(d) of REQUEST.md bounds it: coach p50 <= 1.5x v12.

### 1c. Switched off = v12
- `tests/equiv_v12.py`: the v25 source and v28 with its switches off, model-free, on a synthetic shooter and a
  menu -> static puzzle scene: **600 of 600 actions identical** (558 of them inputs).
- Browserless lab, model-free, 1.5 min: crane_stack 4 / 4, vector_rocks 20 / 20, ice_slide 6 / 6 (raw scores).
- `tests/nb_preflight.py agent2_submission.ipynb` runs the notebook's config, agent-file and pre-flight cells
  offline: smoke ok, 24/24 embedded files identical to the build, sandbox ok, slowest step ~0.1 s.

### 1d. Plumbing of builds 2-4 (stand-in model, so only mechanics)
- Fast first reply: the first request asks for 600 thinking tokens (`max_tokens` 1,700 instead of 3,600), the
  stand-in drops CODE on that turn, and the follow-up request ("write the controller") comes on the next call.
- Attempt notes: deaths are recorded from three sources: a known game-over screen left by its learned input; a
  frozen screen left by the start inputs or by the coach's input; the coach's STATE turning from playing to
  gameover. Model-free brick_breaker, 3 min: 4 deaths found; the chosen frames were 0.4-8.2 s before the end, so the
  look-back is now capped at 3 s (a quiet game looks settled for a long time). crane_stack: 0 found (its game over is not a frozen screen the starter knows; with the model the
  coach's STATE path covers it). One early "death" at 6 s in brick_breaker is the ball waiting to be served.
- Final code, four arms, brick_breaker + lantern_cave (`runs/arms2`): 5 deaths logged in every arm, 5 NOTE lines
  stored in `b4`, first coach reply at 5.6 s game time in `b4` vs 5.3-5.8 s in the v12 arms. (An earlier version
  ran the reasoning probe on the first call and delayed it to 9 s; the probe now runs when the server is first
  seen up.)
- Repeat guard: on a static screen with a ticking timer, the timer cell is learned as ambient, the dead click is
  counted twice and blocked the third time; a click that changed the screen is never blocked there
  (`tests/test_v28.py`). In the stand-in lab runs the guard blocked 3 repeats in `b4` and none elsewhere.

## 2. What was built, where, and how each can fail

| Build | Switch | Code | What it does | Mechanism metric (req_281) | How it can fail |
|---|---|---|---|---|---|
| 1 Persistent coach | `use_convo` (+ `convo_trim_tokens` 44000, `convo_keep_pairs` 3, `convo_images` "all") | `coach.py` `Coach._run`, `_trim`, `_stored_user`, `_probe_reasoning`, `_inline_thoughts`; `core.py` `_coach_text` (brief only in the first turn), `_convo_head` | One list of messages per game; user turns appended exactly as sent; assistant turns with `reasoning_content` and the full reply; `preserve_thinking` on; trim in one block to the last 3 exchanges, images dropped from them, brief + attempt notes + last notes in front | cached share after the 2nd call (T1 >= 80%), share of calls < 50% (T4 <= 5%), coach p50/p90, trims per game | server drops or refuses the reasoning field (probe and 400/422 fallback handle both: reasoning then travels inside `<think>` in the content); mamba snapshots evicted (cache misses: T4 shows it); long contexts make replies slower or ramble |
| 2 Fast first reply | `use_fast_first`, `fast_first_think_tokens` 600 | `core.py` `_maybe_ask` (first look text, `meta.fast_first`), `_poll_coach` (`want_ctl`, event "write the controller"); `coach.py` `_run` (think budget) | First reply: no CODE, kernel or ACT now, short think; next full call asks for the controller | median time to first coach controller, games > 20 s | short think picks a wrong kernel that then sticks (`use_kernel_stick`); a menu screen wastes the fast turn |
| 3 Attempt notes + frame before death | `use_attempt_notes`, `notes_max` 10; `log_deaths` (record only) | `core.py` `_perceive` (15 s ring of frames at 2.5 Hz), `_on_death`, `_freeze_death`, `_starter` (confirmed restarts), `_poll_coach` (STATE gameover, NOTE); `coach.py` `FIELDS` += NOTE | At a death: record length, best reading, who played; the next coach call shows the frame before death instead of the older screenshot and asks for one NOTE line; notes stay in every turn (or the trim head) | deaths per game, notes written, T2 trend (attempts 4+ vs 1-3) | false deaths (serve waits, level transitions) cost one coach call each; a wrong note is repeated (kept short, at most 10) |
| 4 Did-nothing memory | `use_noop_memory`, `noop_block_after` 2, `noop_screen_tol` 6, `noop_cell_tol` 3, `noop_ambient` 0.15, `noop_wait_s` 1.0 | `core.py` `_noop_tick` (ambient cells from quiet steps, effects 1 s later), `_noop_guard` (in `_send`, coach and actor lines only), `_norm`, `_screen`, `_noop_list`; `_coach_text`, `_maybe_act` | Per screen signature: inputs that changed at most one non-ambient cell are counted; listed to coach and actor; after 2 the input is not sent and the coach is told | sent-repeat rate (T3 <= 5%), blocked count | a button that needs two presses or a delayed effect is blocked (only after 2 failures; any success unblocks it for that screen); a fully animated screen is never judged (mask < 20% of cells) |

Log-only changes in every arm: `t=` (game time) in the coach line, `(t=..., origin)` in the controller line,
`coach usage` lines (`log_usage`), `death` lines (`log_deaths`).

## 3. Deviations from the V6 brief, and why

1. **Images stay in earlier turns until a trim** (`convo_images="all"`), as the 0.429 notebook does. Stripping
   the image from the previous turn at each call changes the prefix there, so the last turn is prefilled again on
   every call; stripping once at the trim keeps every call between trims cache-exact. `"newest"` is available.
2. **The note field is `NOTE:`**, asked only on the call after a death, one line of at most 25 words.
3. **Frame before death from a 15 s ring** (2.5 Hz), not `obs.history` (8 frames, 0.4 s): the end screen is often
   recognised seconds after the death. The frame is the last one at least 0.4 s before the end screen settled,
   and never more than 3 s before the end.
4. **A one-time reasoning probe** when the server is first seen up: two one-token requests that differ only by a
   60-word `reasoning_content`; if the prompt does not grow, the server drops the field silently and the
   reasoning is moved into the content. Without this, a silent drop would lose the reasoning with no error.

## 4. The coach's genre tactics: derived from the sample games?

The tactics block was added on 22 Dec (`kestrel/HANDOFF_2026-12-22.md`, item D6: "Added a tactics block in our
own words") from the public baseline notebook's prompt (`ref_workbooks/gga-generalist-agent-baseline.ipynb`, the
same text as `gga-first-agent-qwen-and-pixel-solvers.ipynb`). Line by line, every v12 tactic has its counterpart
in that public text (shooter 0.70 similarity, physics/golf 0.86, tutorials 0.68, tower defence and clicker
paraphrased, "Left/Right usually ROTATE the car" verbatim in the public text), with one exception: **"(each move
may cost)"** in the roguelike line, which is not in the public text and may come from Blarglike's battery. No
sample-game name or object (asteroid, cavebots, blarglike, off line, battery, flower, barricade, mutant) appears
in any prompt. `use_neutral_tactics` removes that phrase; it is on in the candidate and in `b1`/`b4`, off in the
v12 arms so they stay exact.

Other things tuned on sample games are code, not prompts: the menu-stack rule (measured on Cavebots), the
tracker and path-guard fixes (measured on Off Line), and the sample solvers. The solvers never play with
`play_published = False`: the solver loader refuses, and the step returns skip for any game that sends `game_id`.
Whether tuning generic code on the published sample games is a concern under the "no hand labeling or human
prediction of test data" rule is a question for the host; I see no labels of test data in it.

## 5. The GPU request: req_281

`requests/req_281/` (notebook, `kernel-metadata.json`, REQUEST.md, README.md). Built from req_221's notebook (ran
on Kaggle on 2 Jan) with the v28 agent files, four arms set by `KESTREL_SET`, Atlas off in all.

- 24 gym games x 6 min x 4 arms = 96 runs, about 10 h 15 min (req_221: 376 s per run). Arm order rotates per
  game. No new game after 11.0 h, so the readout always runs.
- Detectable: with per-run sd 0.06-0.09, against the mean of the two v12 arms, the smallest mean gain this run
  can show (one-sided 10%, power 0.8) is +0.03 to +0.05 per game. "Better in >= 14 of 24" happens 27% of the time
  with no effect, so every score rule is paired with a mechanism rule.
- The rules (in REQUEST.md and applied by the last cell, which prints `SUBMIT`): build 1 passes on score + cache
  (median share >= 80%, <= 5% of calls below 50%) + latency (p50 <= 1.5x v12); the bundle passes on the same plus
  sent repeats <= 5% and first controller >= 5 s earlier; submit `b4`, else `b1`, else nothing; void if the two
  v12 arms differ by > 0.03.
- `tools/local_arms.py` runs the same arms in the browserless lab with the stand-in and applies the same readout
  cell: it runs end to end (section 1b numbers).

Two repeats do not fit in one 12-hour session (20 h). If `b1` passes but the bundle is unclear, the next request
should be `b1` vs `b4` alone, 24 games x 2 repeats (about 10 h), which detects about +0.035.

## 6. Not built, and why

- **More request lanes (item 5).** The server runs with `MAXREQ=2` (coach + actor) and 16 mamba cache slots. A
  reserved event lane needs a third concurrent request, which changes the server's memory plan and the cache
  behaviour that build 1 depends on. It should follow req_281, once the cache logs show how much room is left.
- **v27 discovery census, revised league, stagnation rule.** Not started; v28 asked for builds 1-4 first. The
  census is the next CPU-only item.
- Per the prompt, not built: restarts on a flat score, reflexes over a scoring controller, per-game solvers,
  model swaps, world models.

## 7. What to look at first when req_281 comes back

1. `coach: reasoning probe ...` line: did the server keep earlier reasoning?
2. `coach usage` lines of `b1`: cached share after the 2nd call; if low, whether misses follow actor calls
   (mamba snapshot eviction) or trims.
3. Coach p50/p90 per arm and trims per game.
4. `b4`: time to first controller, `guard:` and `noop:` lines per game (false blocks), `death`/`note` lines.
5. Then the scores, paired per game, against the noise arm.

## 8. Files

```
gga_v28/
  agent2/                     Kestrel v12 + v28 builds (kestrel/coach.py, core.py, cfg.py), v25 atlas (off), solvers
  agent2_submission.ipynb     the candidate: builds 1-4 on, use_neutral_tactics on, Atlas off, play_published False
  build_v28.py                builds both notebooks from agent2/ and the two bases in base/
  base/                       the v25 agent notebook, the req_221 lab notebook, the v25 source (for equivalence)
  requests/req_281/           GPU request: notebook, kernel-metadata.json, REQUEST.md (decision rules), README.md
  tests/test_v28.py           8 offline tests (conversation, cache, probe, fallback, fast first, guard, deaths)
  tests/equiv_v12.py          switches off = v25 source, action for action
  tests/nb_preflight.py       runs a built notebook's pre-flight cells offline
  tools/mock_llm.py           stand-in server, now with conversation keywords and prefix-cache counting
  tools/local_arms.py         the req_281 arms and readout in the browserless lab
  lab/                        browserless lab (v21 copy)
  runs/                       the stand-in and model-free runs quoted above
```
