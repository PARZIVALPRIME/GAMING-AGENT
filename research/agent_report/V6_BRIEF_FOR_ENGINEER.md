# V6 brief for the engineer: three changes from ARC-AGI-3, with their tests

One page. Research basis: `v6_ARC3_METHODS.md` §3–§7. Code paths: **v12** = `kestrel/` extracted from `submissions/version-12-0.392.ipynb`; **0.429** = `ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb` (already does most of item 1; copy its logic).

## 1. Keep the coach's reasoning, append only, trim in blocks, never rewrite history
**Why.** Every top ARC-AGI-3 team kept reasoning in the conversation; removing it was a large regression (Franzen), collapsed the score (46th place), and OpenAI's ARC-3 score rose 13.3% → 38.3% mainly from retained reasoning plus compaction. A one-line bug that changed blank lines in re-sent reasoning cost another team 48.9% of cache hits.
**Today (v12).** `coach.py` `Coach._run` sends `history[-6:]`, stores user text cut to 2,500 chars and replies cut to 2,500 chars, drops `reasoning_content`, and the window slides every call (the prefix changes, so the cache misses).
**Change.**
- `Coach._run`: keep one per-game list of messages; append the user turn **exactly as sent** (images only in the newest turn; strip images from older turns once, at trim time) and the assistant turn with `reasoning_content` and the full reply; send `chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True}`. On HTTP 400/422 for the reasoning field, fall back to reasoning inside `<think>` in content (0.429 `FlashNextBackend._converse` does exactly this).
- New `Coach._trim()`: when prompt + reply tokens of the last call exceed ~44 k, keep the last 3 exchanges, drop their images, and prefix the first kept user turn with brief + notes + attempt notes (0.429 `QwenAgent._convo_trim`). Trim rarely and in one block.
- `Coach.new_game` stays the only full reset. Log `prompt_tokens` and `cached_tokens` per call (0.429 logs both).
**Fails if** the server rejects reasoning history, latency rises because the cache misses (check the log), or long old reasoning makes replies ramble (watch reply length).

## 2. Attempt notes and the frame before death
**Why.** NVIDIA's level notes (written when a level is cleared, kept across every trim) were their only prompt change with a clear gain; in GGA the milestones are deaths and restarts (best value counts, a game over costs only time). Franzen showed the fatal frame and its diff; Tufa showed the lost board.
**Change.**
- `core.py` `_attempt_end`: record per attempt `{t_start, t_end, seconds alive, best reading, controller that played}` and keep the last settled frame before the big change (use `obs.history` to avoid a mid-animation frame).
- `core.py` `_maybe_ask`: on the first coach call after a death or restart, attach that frame as an extra image with one line saying it is the screen just before the game ended (0.429 `big_before`).
- `coach.py` `parse_reply` + `SYSTEM`: one new field `ATTEMPT_NOTE:` (2–4 lines: what worked, what ended the run, what to try next), requested only on that call. `_coach_text` shows all attempt notes in an `ATTEMPTS` block; they survive trims (item 1). If a note update fails, keep the previous note.
**Fails if** notes are wrong and get repeated (keep them short, let later notes overwrite), or the picked frame is a transition screen.

## 3. Per-screen "did nothing" memory and a repeat guard
**Why.** Franzen's no-op guards, NVIDIA's snippet-fingerprint guard, Chen's click report; the 0.429 notebook keeps a `noop` set per screen key. In req_221 (v12 arm) **9.9% of non-wait coach inputs (44 of 446) repeated one of the previous 3 with the same score**; worst: lantern_cave 10/24, bullet_storm 8/23, ledge_runner 5/19.
**Change.**
- `core.py` `_credit_input` (or `_send`): when a program is replaced, if the game area did not change while it ran (mask HUD timers/counters: cells that change without input), add `(screen signature, command)` to a per-game `noop` map. Cap 20 entries per screen.
- `core.py` `_coach_text`: line "On this screen these inputs did nothing: …" and "You sent exactly this at t=… and nothing changed" when the coach repeats itself. For clicks, add what the click hit (colour and region size under the point; Chen found 8.6%/5.3% of clicks changed nothing vs 2.1% of other actions).
- Current kestrel already has `xgraph.py` (off): reuse its screen signatures.
**Fails if** timers make every input look effective (mask them) or a screen signature merges two different states.

## Tests (pass criteria written before the run; from v6 §7)
| Test | Setup | Pass if |
|---|---|---|
| T1 retained reasoning (items 1) | v12 vs v12 + item 1, 24 gym games × 2 seeds, 6 min, same salt | Mean per-game score higher in ≥ 14 of 24 games **and** cached-token share ≥ 80% after the 2nd call **and** coach p50 latency ≤ 1.5× baseline (baseline p50 6.7 s, p90 22.1 s) |
| T2 attempt notes + death frame (item 2) | T1 winner ± item 2 | In games with ≥ 3 deaths, the best score after the 3rd death rises more often than in the baseline arm |
| T3 did-nothing memory (item 3) | ± item 3 | Repeated coach inputs with unchanged score fall from 9.9% to ≤ 5% of non-wait inputs |
| T4 cache health (every run) | any | No coach call below 50% cached tokens after the 2nd call, except the first call after a trim |

Noise floor (v6_S_DEEP S2): per-game run-to-run sd ≈ 0.06–0.09 with the model; a +0.05 change needs ≈ 30–50 game-pairs, a +0.03 change ≈ 80–140. Use paired games, same salt, and these mechanism metrics (T2–T4) rather than the mean alone.
