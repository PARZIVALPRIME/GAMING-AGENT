# v6 — ARC-AGI-3 methods, and what they mean for a 200 ms real-time game agent

Research only. No schedules. Written 2 January 2027 for the Generalist Gaming Agent (GGA) team.
Every item carries a source (numbered, see §8) and a grade.

**Grades.** **A** = the source measured it with a control (ablation with a confidence interval, or paired repeated runs).
**B** = a top team reports it from one comparison, or the mechanism is directly observed in their logs.
**C** = our inference, or a claim without a measurement. Transfer to GGA is graded separately where it differs.

---

## 0. What I could not read (read this first)

| Item | What happened | What I used instead |
|---|---|---|
| Tufa Labs' main ARC-3 write-up on Kaggle ("General approaches now beat domain-specific tricks") | The page returned no text | Tufa's own supplementary site: harness spec, common architecture, ablations, full verbatim game trace, framediff spec, RL notes [T1–T6]; their code README [T7] |
| Tufa `prompts.py` (raw file) | No text returned | The verbatim system prompt on their example-trace page [T4] |
| Team Turducken (Keith Tyser) Kaggle write-up "Stuffing the Turducken" and paper "Abundant Tokens, General Tools" | Not retrievable | Tyser's two blog posts [K1, K2] and a cross-solution summary [S1] |
| Franzen's paper-track paper "Efficient Long Context for ARC-AGI-3" | Only the subtitle came back | His full Milestone-2 write-up and configuration guide [F1, F2] |
| xz (4th) write-up | Not found directly | A press summary of it [X1] and the cross-solution summary [S1] |
| Grigoriy Zatravkin & co (5th) write-up | Not read | Cross-solution summary only [S1] |
| Preferred ARC, Majkel1337, insuperabilehart | **No ARC-3 write-up found** (searched). Private ranks: Majkel 14th (50.05), insuperabilehart 27th (43.07), Preferred ARC 33rd (40.67) [L1] | Nothing. Anything said about their ARC-3 methods would be a guess, so I say nothing. |
| "The Idea Gap" paper | Read the abstract and a per-arm results table from a summary site, not the full PDF | [I1, I2] |
| PRO-LONG (paper-track 1st) | Abstract and introduction only | [P1] |
| Chen & Frieder 72-page report | Read the ARC-AGI-3 sections (3, 5, 6, 12) in full; ARC-AGI-2 parts skimmed | [C1] |

Note: the brief said Kaggle cannot be opened. The web fetcher did return the full text of two Kaggle write-ups (NVIDIA 3rd [N1], the last dance 6th [D1]) and one 46th-place write-up [V1]; the Tufa and Turducken pages came back empty.

---

## 1. Top line

1. **Every top ARC-3 team kept the model's reasoning in the conversation.** Removing it was a "large regression" for Franzen [F1], the score collapsed for the 46th-place team [V1], and OpenAI's own ARC-3 result went from 13.3% to 38.3% mainly by retaining reasoning and compacting instead of truncating [R2]. Grade **A/B**. Our v12 coach throws reasoning away and keeps 6 text turns cut to 2,500 characters (`coach.py` `Coach._run`). The public 0.429 notebook already keeps it (`CoachConvo`, `preserve_thinking`). This is the clearest single gap between us and the public frontier.
2. **Cache hygiene is worth more than prompt ideas.** Append-only history, trims in large blocks (hysteresis), and no byte drift in re-sent reasoning (one stripped blank line cost 48.9% cache misses [V1]). Grade **B**.
3. **What survives a trim is what matters**: short *level notes* written when a level is cleared were "the only prompt change that gave a clear gain" for NVIDIA [N1]; Turducken and Chen used notes files [K1, C1]; the last dance kept a *skeleton* of dropped tool calls rather than a model-written summary, because a third of summaries were unusable [D1]. Grade **B**. GGA analog: **attempt notes** written at every game over / restart.
4. **Screen tools that measurably helped**: the board image (−2.7 points without it, 95% CI ±1.6 [T3]), the frame before death, difference images, animation frames as inspectable data, larger image scale [F1]. **Segmentation, frame differences, level reflection and the strategy audit showed no measurable effect at Tufa's final configuration** [T3]. Grade **A** for the Tufa rows, **B** for Franzen's.
5. **World models: optional beats mandatory beats none, but only late.** Tufa's optional model-written simulator won 2.7–4.2 points at 9 hours, yet runs *without* it led for the first ~5 hours [T3]. The last dance tried world models three times with no gain [D1]; the Idea Gap study found offered world-model tools inside the noise [I1]. Grade **A** (Tufa), **B** (others). **For GGA, with ~10 minutes and a real-time game, a mandatory world model is very unlikely to pay.**
6. **The real bottleneck on hidden games is the "idea", not mechanics or memory.** In 22 of 35 failed levels the strongest open agent had the mechanics right and the key idea missing; telling it the idea raised clears from 90 to 116 of 157 levels; a library of 57 cross-game patterns and self-written "ideas" did **not** help (self-written ideas lowered clears to 76) [I1, I2]. The last dance's oracle test agrees: rules plus a one-line hint per level took the public score from 64.4 to 85.7 [D1]. Grade **A/B**.
7. **Budget mismatch.** Top ARC-3 agents spent roughly 0.6–1.0 M generated tokens per game [C1, N1, K2]. Our v12 coach answers about 47 times per 10-minute game (28.1 replies per 6-minute game in req_221, 674 replies / 24 games), at most ~168 k tokens per game. Chen measured that a lean Duck-style harness beat a notes-heavy agent at 150 k tokens per game and lost at 800 k [C1]. Grade **B**. So at our budget, the lean pattern (long retained conversation, few structures to maintain) is the right one, **unless** we raise the per-game token budget by running several requests in parallel within one game (§3.4).

---

## 2. Who did what (ARC-AGI-3 private leaderboard, closed 2 Nov 2026)

| Private rank | Team | Private | Lineage | Distinctive choices | Sources |
|---|---|---|---|---|---|
| 1 | Tufa Labs ("the Seal") | 72.56 | Their own Duck → Seal | Per-level conversation, files survive levels, optional model-written world model checked on every move plus search, frame descriptions as numpy edit scripts, costs stated in the prompt, level reflection, strategy audit, 80 games decoding at once | [T1–T7, L1] |
| 2 | Yi-Chia Chen @ Fields Model | 71.16 | Codex agent runtime | Workspace files (`notes.md`, `levels/`, `lib/`, `scripts/`), read-only environment record, click report, dynamic compaction with a note-writing reminder, read-only reviewer, game cards, RL weights swapped in at 6 h | [C1, C2] |
| 3 | NVARC3 (NVIDIA) | 59.30 | Franzen's Duck fork | Persistent Python, level notes + trim summaries, keep 24 k after trim, force-act on truncated reasoning, snippet-fingerprint guard, 96 games via CPU KV offload, pruned + distilled model | [N1] |
| 4 | xz | 56.68 | Franzen's Duck fork | Notes, attention-guided eviction, park stalled games and give the slot to waiting games, variables persist | [X1, S1] |
| 5 | Grigoriy Zatravkin & co | 55.67 | — | Not read | [S1] |
| 6 | the last dance (JKU Linz) | 54.27 | Duck port | Whole conversation with reasoning, cliff compaction, 36% shorter system prompt, one per-turn reminder line, replay of earlier attempts, oracle test | [D1] |
| 11 | Team Turducken (Tyser et al.) | 51.92 | Franzen's notebook | Notes file that survives trims, solved-level description, retained functions, fresh conversations after long stalls, throughput 605 → 2,150 tok/s | [K1, K2, S1] |
| 14 / 27 / 33 | Majkel1337 / insuperabilehart / Preferred ARC | 50.05 / 43.07 / 40.67 | — | No ARC-3 write-up found | [L1] |
| 18 | The ARChitects | 47.23 | — | Franzen's 2024 ARC team carried this name; whether this entry is his is **unverified** | [L1] |
| 20 (15th public) | "Tokens Are Progress" | — | Franzen's notebook | Keeps reasoning; trims ~118 k → ~58 k; `# Rule for level N` comments survive trims; hypothesis-check function for click games; stuck reset after 30 no-change steps | [W1] |
| 46 | Cakpo Vital | 38.77 | Franzen's notebook | Fixing two cache bugs beat every prompt idea; dropping past reasoning collapsed the score | [V1] |

Franzen's public Milestone-2 notebook (public 27.89 at the time) is the base of ranks 3, 4, 11, 20 and 46 [F1, S1]. Note for context: on the GGA board the ranks differ (Franzen 1st, Preferred 2nd, Tufa's Dries 65th per our v5 sources), so ARC-3 rank is not a proxy for GGA skill.

---

## 3. Part 1 — the methods in detail

### 3.1 How they run the long conversation

| Team | Window / output cap | Trim or compaction | Reasoning kept? | What survives a trim | Measured effect | Grade |
|---|---|---|---|---|---|---|
| Franzen [F1, F2] | 128 k window, 12 k output cap (server 136 k) | Trim from the front in a **large block** once over budget, back to ~57 k (hysteresis), so the prefix stays reusable for many requests | Yes; removing it was a large regression (inherited from Duck) | System prompt, retained Python functions (whole game) | 93.4% of prompt tokens served from cache in a demo run; larger context helped hard levels; the structured text world model was best **switched off** once context was long; inserted or replacing summaries gave no clear gain | B |
| Tufa Seal [T1, T2, T4] | 181 k window, 32 k reply cap, prompt budget ~148 k | One conversation **per level**; when full, a model-written summary (~11 k tokens, no thinking) replaces old turns; the tail is kept without reasoning | Yes (past reasoning rides the chat template's reasoning field) | Files in the working directory survive levels; the Python namespace is reset per level; palette legend restored after a summary | Token continuation: each prompt is an exact extension of the last, so it hits the cache; a re-render is treated as an error | B (design), A for the ablations in §3.2 |
| NVIDIA [N1] | 128 k window, 12 k output | Trim keeps only **24 k** (a trim removes ~80%); cheaper trims gave 15–16% more tokens/s | Yes (keeping reasoning history was one of their first score steps) | **Level notes** (written at each level clear) and a **trim summary**; both survive resets; a failed notes update keeps the old notes | Level notes were the only prompt change with a clear gain; summaries cost ~4% of calls; last changes together cut actions on stuck levels from 47% to 27% | B |
| Chen [C1] | 240 k served, thinking cap 24,576 | Codex compaction at 100–150 k, moving with the number of live games; a **note-writing reminder** 20–25 k before compaction; after compaction the agent must reread `notes.md` and all level files | Codex summary + files | `notes.md` (beliefs, ruled-out hypotheses, current attempt), `levels/` (one document per cleared level: goal, rules, clearing sequence, what failed), `lib/` | A second-generation harness that **rebuilt** each window from notes scored 21.71 vs 38.68 (same levels per token; lost on re-prefill and speed). Halving served context 262 k → 120 k cost 1.1 points | B |
| the last dance [D1] | 174 k context, 25 seats | **Cliff compaction**: drop whole old turns, keep the newest verbatim; in place of the dropped turns keep a short record of every dropped call on this level (code, actions, where they left the game, end of reasoning), Python variables and functions, and the winning frames of cleared levels | Yes, the whole conversation including reasoning | Skeleton of dropped calls + Python state + winning frames | Model-written summaries worked poorly: about a third unusable, most repeated what was still in history. Compaction inside the agent's own conversation was one of the three biggest single jumps (27.9 → 39.3 together with priority scheduling) | B |
| Turducken [K1, S1] | — | Trim + host copy of cached history | — | A **notes file** the model keeps; a description of each solved level written at the next level start; functions kept to game end; **fresh conversation** after a long stall | Runs with notes, longer context and reusable code scored better; 12 of 14 local wins did not transfer | B/C |
| 46th place [V1] | — | — | Dropping past reasoning: score collapsed | — | A one-line harness bug that stripped blank lines from re-sent reasoning made 48.9% of continuations miss the cache | B |
| Frontier harnesses [R1, R2, R3] | — | Provider Adapter: retained opaque reasoning + compaction | Yes | — | GPT-5.6 Sol 13.3% → 38.3% with two settings (retained reasoning, compaction instead of rolling truncation); ARC Prize's standard harness drops reasoning after every action and was judged to under-elicit models; GPT-6.2 Astra 56% → 100% with reasoning carried between moves | B |

**Consensus:** keep reasoning; append only; trim rarely and in big blocks; carry a small, structured, *harness-maintained* record across trims (notes written at milestones, or a mechanical skeleton) rather than asking for free-form summaries. Structures the model has to keep updating (dashboards, ledgers) were rarely kept up to date [D1].

### 3.2 Screen tools given to the model

| Tool | Who | Evidence | Grade |
|---|---|---|---|
| Board image every turn (8×–10× upscale) | Tufa (8×), Franzen (10×, up from 4×: the image change that helped him most) | Tufa ablation: removing the image −2.7 ± 1.6 on average across harness levels; at the submitted optional-world-model level only +0.8 ± 3.0, and −6.2 ± 2.4 with no world model and no files [T3] | A |
| Frame before death + fatal-frame diff | Franzen (death frame, last-alive vs fatal diff image); Tufa (lost board in the next turn) | Reported to help understanding [F1]; not separately ablated | B |
| Difference image / structured frame diff | Franzen `frame_diff()` (moved, rotated, appeared, disappeared, recoloured, resized); Tufa framediff as a short numpy edit script; Chen `lib/arc.py` changed cells | Tufa ablation: frame differences −0.7 ± 1.6 (no measurable effect), except −4.0 ± 2.4 when there is no world model and no files [T3]. Franzen kept it | A (small or no effect) |
| Animation frames as data | Franzen: frames and a compact timeline as REPL variables; hint only when "transient pixels" appear (a pixel changes more than once). Tufa: `describe_animation(i)`. Chen: every frame as PNG; per-frame PNGs beat video (18/24 vs 11–15 correct) | Franzen: of all perception changes, exposing animations showed the strongest benefit; composite animation images and auto-inserted timelines did **not** help [F1] | B |
| Segmentation / object list | Tufa `segment()` (4-connected same-colour components, hash, bbox, adjacency); Franzen segmentation with shape and pose hashes | Tufa ablation: segmentation +0.7 ± 1.6 (no measurable effect) [T3] | A (no effect) |
| Click report (what the click hit) | Chen | Clicks that changed nothing were 8.6% / 5.3% of clicks vs 2.1% of other actions; an LLM trace reader found agents clicked beside objects and concluded the object was inert [C1] | B |
| No-op and stale-state guards | Franzen: stop a batch when the interior board does not change; block a second action after an ineffective one; stop after game over / level change. NVIDIA: whole-board no-op test with timer cells masked | Part of the package (with undo, action info, level transfer and retained functions) that Franzen reports gave a large gain on the competition set [F1] | B |
| Replay of earlier attempts | the last dance: code can read and replay every earlier attempt at a level | 43.6 → 49.9 together with a longer Python timeout [D1] | B |
| Camera map (SLAM) for scrolling games | the last dance | Helped the two scrolling games, overall score unchanged, not shipped [D1] | B |
| Stated costs in the system prompt | Tufa | Not stating costs −1.9 ± 1.6 [T3] | A |

### 3.3 The experiment loop (how hypotheses are stated, tested, recorded)

- **Tufa (optional executable world model)** [T1, T4]: the model may write `world_model.py` with `initial_state()`, `do_move(state, move)`, `render(state)` (−1 marks cells the model declines to predict) and optionally `distance_to_win`. It must raise `Unknown` only for moves never observed. `test_world_model()` replays the whole level history and compares every frame; once it passes, **every real move is checked against the model**, and a batch stops at the first mispredicted move. A search process can then plan over the model. The system prompt adds a rule: if you conclude a level is impossible, list the assumptions and test the unobserved ones. Ablation: optional −0 (submitted), mandatory −3.5 ± 2.0, none −2.7 ± 2.1; runs without a world model act about twice as much (41–45 k vs 23 k actions per run) [T3]. **A**.
- **Chen (short experiments, written record)** [C1]: batches of 1–2 actions to test a hypothesis, 10–20 once a rule is known; the command stops a batch the moment the score changes; `notes.md` holds current beliefs, **ruled-out hypotheses** and the current attempt; one document per cleared level records goal, rules, clearing sequence and what failed. **B**.
- **FinalSunFlower (gated recovery)** [G1]: only after enough same-level actions and repeated unchanged frames, prompt the agent to build a small executable model, replay the recorded transitions against it, and plan only if the history matches exactly; then act in short batches and re-observe. Their own caution: a model can fit all history and still miss hidden timers. **C** (no score isolated).
- **"Tokens Are Progress"** [W1]: for click-only games, write your understanding as a function predicting what each action changes, and plan with it only after it explains every recorded transition. **C**.
- **Franzen game-over protocol** [F1]: after a death, the prompt names the fatal action, the death frame and the frame before it, tells the model to check whether a shrinking budget bar was empty (the only case where the budget caused death), and forbids replaying the same fatal sequence in a deterministic game; record the diagnosed cause. **B**.
- **NVIDIA repetition guard** [N1]: fingerprint code snippets associated with reset, death, no change, memory failure or timeout; block an identical repeat once for reconsideration. Reminders after repeated action-less replies: inspect evidence, challenge an assumption, run a discriminating experiment. **B**.
- **What did not help**: a stronger step-verification hint, repeated-state guards, death ledgers [F1]; method advice and "experiment contracts" in the system prompt (the last dance cut its prompt by 36% and gained) [D1]; six prompt rewrites with no measurable effect [V1]; ideas the agent writes for itself (76 vs 90 clears) [I1].

### 3.4 Token budgets and latency per step

| Team | Throughput | Tokens per game (approx.) | Per-request limits | Notes |
|---|---|---|---|---|
| Franzen [F1] | 609 tok/s harness-side (demo run), 10 streams | — | 12 k output; yield after 2,048 generated tokens | Temperature 0.7, top-p 0.95, top-k 20 |
| Tufa [T1] | up to 80 games decoding | None per game on Kaggle; cluster runs capped a level at 175 k tokens | 32 k reply, Python call 180 s, search 130 s, tool output 4 k tokens | Temperature 0.6, top-k 194, effort xhigh |
| NVIDIA [N1] | 2,211 tok/s over 9 h, 96 games; 25 tok/s per game at start, 47 at end | ≈ 650 k (computed: 2,211 × 9 h / 110) | 12 k output; **20 k output scored 3.3 lower** at 6 h | Force-act cut output-limit hits 2.28% → 0.12%; 12.3% of tokens had been spent in cut-off replies |
| Turducken [K1, K2] | 605 → 2,150 tok/s, 32 lanes | ≈ 630 k (computed) | — | 7.36 → 41.97 mostly from speed; lossy speed-ups later lowered the score |
| Chen [C1] | 1,980 → 2,109 tok/s moved the score +0.17 | ≈ 1 M (their own estimate from a 2-hour run) | thinking cap 24,576 | Duck harness led at 150 k tokens/game; Codex led at 800 k |
| 46th place [V1] | 1,060 tok/s; top teams 1,700–3,400 | — | — | Score followed tokens per game: ×1.47 tokens → ×1.40 score; a "think less" fine-tune cost −31% |

**GGA comparison (computed from our own logs, req_221):** v12 produced 28.1 coach replies per 6-minute game, so ≈ 46.8 per 10-minute game; at the configured 2,500 thinking + 1,100 reply tokens that is at most ≈ 168 k tokens per game, about **6× less** than an ARC-3 top agent. Coach latency p50 6.7 s, p90 22.1 s (674 replies).

### 3.5 The prompts (summarised in my words; links in §8)

- **Tufa system prompt** [T4, verbatim trace]: you solve the whole multi-level game, not the current screen; be token- and action-efficient; three stated costs (tokens, actions above a baseline, code runtime free), so search and analyse in code rather than in prose or with real actions; every level is solvable with what it shows; if reasoning says "impossible", list and test the unobserved assumptions; an action that looks inert may work later; a detailed API section (history of the level, frames, segment, ascii grid, animation description, files survive levels, module data read-only).
- **Franzen prompt additions** [F1]: flag semantics for game over vs level complete vs run complete; the game-over diagnosis message and a message forbidding a replay of the fatal moves; a level-transfer message (carry supported mechanics forward as a hypothesis, inspect new elements with small tests, re-check the goal); follow-up prompts that say explicitly when nothing new happened.
- **the last dance** [D1]: system prompt cut to game facts and the API (9.3 k characters); never ask for fewer actions (asking cut actions 22% but cleared fewer levels); **one per-turn reminder line** to count, locate and compare with code instead of reading the picture by eye had more effect than anything in the system prompt.
- **Turducken** [S1]: asking for fewer actions reduced actions and cleared fewer levels, so the final prompt emphasised clearing levels; game-specific advice (e.g. "ignore bars at the screen edge") broke a game where the edge bar showed the goal [K1].
- **Chen** [C1]: batch-size advice (1–2 to test, 10–20 to exploit), view the image after every batch, use code for exact positions, reread notes after compaction, a final-call notice 15 minutes before the end (raised action rate, no measurable level gain).

---

## 4. Part 2 — what changes when the game never pauses (200 ms decisions)

The ARC-3 loop is **observe → think as long as needed → act in a batch → observe**. GGA cannot wait: a slow reply lands late and the running input is held. So every item splits into a **fast path** (CPU, every 200 ms, inside `step()`), a **slow path** (model, seconds, in a background thread), and **what the controller does while the model thinks**.

| ARC-3 item | Fast path (≤ 200 ms, CPU) | Slow path (model, async) | Controller while the model thinks | GGA-specific risk |
|---|---|---|---|---|
| Retained reasoning, append-only conversation | Nothing; just queue the next user turn | Each coach call appends (user turn, reply with its reasoning) to one per-game conversation; trim in one big block (e.g. at ~44 k, back to the last few turns plus brief and notes, as the 0.429 notebook does) | Keeps playing the last installed controller | Longer prompts raise latency only if the cache misses; a re-rendered history (changed whitespace, re-encoded images) silently drops the cache [V1]. Send images only in the newest user turn |
| Frame before death / before a scene change | Keep a ring of recent frames; detect a big change (game over, menu, new level) | Attach the last frame before the change to the next coach call with one line saying what it is | Restart or continue per the existing restart logic | Many GGA games show a death *animation*; `obs.history` (≤ 8 frames) may already hold it |
| Difference image | Compute changed pixels between two chosen frames | Attach as a third image | — | Tufa found no measurable effect at their final configuration [T3]; cheap, keep it, do not expect much |
| Animation / transient pixels | From `obs.frames` and `obs.history`, flag pixels that changed more than once between decision points | Attach a small strip only when flagged (Franzen's rule) | — | Fast-moving games would flag every step; cap by a rate limit |
| No-op / stale-state guard | Record (screen signature, command) → did the screen change? | List "inputs that did nothing on this screen" in the coach text | **Stop** a controller whose commands leave the game area frozen for N steps; stop on scene change or refusal | Timers and score counters change even when nothing happens; mask them as NVIDIA did [N1] |
| Experiment loop (hypothesis → test → record) | Run the probe program the coach sent; measure whether the **expected** change happened (e.g. "the red block moves left", "the counter rises") on the next frames | Coach reply carries `HYPOTHESIS`, `TEST` (a short program), `EXPECT` (observable change); the next coach turn receives `PASS/FAIL` measured by the CPU; ruled-out hypotheses go into notes | The probe *is* the controller for 1–3 s; then the previous controller resumes | Real-time games change by themselves; the expectation check must compare against a no-input baseline |
| Optional world model + search | Only for games that wait (turn-based, puzzles): step a model-written `do_move` to check each move | Coach writes the rules as code; harness replays history; plan only when it fits | — | Tufa's gain appeared only after ~5 h of a 9 h run [T3]; inside 10 minutes of a live game it will mostly cost. Our repo already has `wm.py` (unwired): keep it off for live games |
| Level notes → **attempt notes** | At each game over / restart, record time alive, best reading, what killed us (from the pre-death frame) | At the next coach call, the model writes 2–4 lines: what worked, what killed us, what to try next; these survive every trim | Attempt replay (already in v12) plays the best attempt's inputs up to shortly before it ended | GGA scores the best value over the run and a game over costs only time, so attempts are the natural "levels" of a GGA game |
| Force-act on truncated reasoning | — | If thinking runs out of budget, close the reasoning and ask for the reply in the same turn | Keep playing | v12 and 0.429 already do this (re-ask without thinking, with "your analysis so far") |
| Stated costs | — | One line: time is the only cost; a game over costs seconds, not score; the best value counts | — | Matches the GGA rules; v12's system prompt already says most of it |
| Repetition guard | Fingerprint the last N coach programs with their outcomes | Tell the coach "you sent this exact program at t=…, it changed nothing" | — | — |
| Parallel streams | — | GGA plays one game at a time, so ARC-style concurrency (32–96 games) is not available. The only way to use batch throughput is **several requests inside one game**: e.g. 2–4 independent coach samples per decision, or a second lane reviewing the notes | The judge / tournament picks between the controllers they produce by score readings | Breadth, not depth: each lane is still a single sequential chain. Chen's parallel reviewer on ARC-3 was net zero (6 levels gained, 5 lost, 81.23 vs 82.85) [C1]; independent second solvers did help on ARC-AGI-2 (+6.1 points) |

**Throughput arithmetic (computed):** a single stream at 100–300 tok/s gives 60–180 k tokens in 600 s; the aggregate throughput that ARC-3 teams reached on the same GPU (about 2,000 tok/s) would give ~1.2 M tokens in 600 s, but only with many parallel requests. This is the one lever that could close the 6× token gap (§1 item 7). It is untested for GGA. Grade **C**.

---

## 5. Part 3 — what to carry from game to game (allowed inside one submission)

### 5.1 Evidence

| Evidence | What was carried | Result | Grade |
|---|---|---|---|
| Idea Gap [I1, I2] | A library of 57 cross-game patterns offered to the agent | 16 of 35 replayed failures cleared vs 15.75 unchanged: no effect | A |
| Idea Gap [I1, I2] | The agent's own written "uses of mechanics" / ideas | 76 vs 90 clears on 157 levels: **worse** | A |
| Idea Gap [I1, I2] | Fresh start with no conversation and no functions | 1 of 35 cleared at 15 minutes (the told-idea arm cleared 12): losing in-game memory is catastrophic | A |
| Chen [C1] | Game cards (25 offline + cards written during the run) given to the reviewer only | Shipped in one final; no isolated effect; the reviewer itself was net ≈ 0 | B |
| Turducken [K1] | Advice tuned to public games | Usually did not help on hidden games; one rule broke a game | B |
| NVIDIA [N1], Franzen [F1], Tufa [T1] | Within one game, across levels: notes, retained functions, files | Level notes were NVIDIA's only clear prompt gain; function retention saves generation | B |
| PRO-LONG [P1] | Full structured interaction log searched with code | +18.0 points over a base coding agent on ARC-3 public games (frontier models); on NetHack, cross-episodic memory reached up to 2.2× the base agent | B (different models and budgets) |
| ARC Prize analysis [R1] | — | The winning pattern this year: models build compact symbolic models of a new environment and carry learning in context, outside the weights | C (analysis) |
| GGA host (v5 sources) | — | The host's own benchmark keeps memory across games | C |

### 5.2 What this implies for GGA

1. **Carry tools, not ideas.** What transfers between unrelated games is *procedural*: working helper code (perception functions, controller primitives, restart/menu handling) and facts about the harness. Game-level "ideas" and pattern libraries did not transfer in the best controlled test [I1]. Grade **B** for the direction, **C** for the GGA size of effect.
2. **Carry only what was verified.** A helper or controller enters the cross-game store only if, in the game where it was written, it ran without errors and the score rose while it played (our judge/tournament already credits score readings to controllers). Free-form model reflections are excluded.
3. **Keep it short and out of the way.** A few hundred tokens in the first coach turn of the next game: a menu of named helpers with one-line descriptions and the genre they worked in, plus 3–5 harness facts learned in practice (e.g. "start screens usually need Enter or a click on the largest button"). Never inject another game's notes as if they described this game.
4. **Most value is inside a game.** The strongest memory evidence is within-game: retained reasoning, notes that survive trims, attempt notes at each death. Build those first; cross-game memory is a second-order gain in the evidence we have.

Possible carry set (C): `helpers.py` of verified functions (find player, track moving blobs, read a numeric HUD, click largest button, detect menu), `starts.json` (menu/start/restart inputs that worked, by screen signature family), `tempo.json` (which tempo classes the controllers suited), and a counter of how often each helper helped. Failure mode: a helper that worked in one game installs confidently in the wrong game; gate by the same score-credit rule before it is allowed to keep playing.

---

## 6. Part 4 — map to our code, and whether the public 0.429 notebook already does it

Paths: **v12** = `submissions/version-12-0.392.ipynb`, extracted to `kestrel/` (same code as `gga_v21/agent2/kestrel`); **current** = `kestrel/agent/kestrel/` (newer, with switches mostly off); **0.429** = `ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb`.

| # | Item | Where it goes (v12) | Current kestrel | 0.429 notebook | Grade (source → GGA) | How it could fail |
|---|---|---|---|---|---|---|
| 1 | Retained reasoning, append-only per-game conversation | `coach.py` `Coach._run`: replace `self.history[-6:]` text-only (2,500 chars, reply cut to 2,500, reasoning dropped) with an append-only list that stores `reasoning_content`; send `preserve_thinking`; `Coach.new_game` stays the reset | Same gap (`history[-6 or -10]`); `simple.py` `Talk` also slides a window and drops reasoning | **Yes**: `CoachConvo.add`, `FlashNextBackend._converse` with `preserve_thinking`, fallback to reasoning-in-content if the server refuses | A/B → B | Latency grows if the cache misses; longer replies if old reasoning invites rambling; a server that rejects the reasoning field (0.429 handles it) |
| 2 | Block trim with hysteresis and a re-head | New `Coach._trim()` called from `Coach._run`: at ~44 k tokens keep the last 3 exchanges, strip their images, prefix brief + notes + attempt notes | Not present | **Yes**: `QwenAgent._convo_trim` (44 k → last 3 pairs, images dropped, brief + journal re-headed) | B → B | Trimming too often breaks the cache; too little context left after a trim (NVIDIA kept 24 k, Franzen ~57 k) |
| 3 | Byte-stable history (no re-encoding, no whitespace edits) | `Coach._run`: store the exact assistant text and reasoning; never rebuild old user turns (today `text[-2500:]` truncation rewrites them) | Same | Mostly (stores messages as sent) | B → B | Invisible: measure cached-token share per call (0.429 logs `cached_tokens`) |
| 4 | Attempt notes that survive trims (GGA analog of level notes) | `core.py` `_attempt_end` records time alive, best reading, pre-death frame; `_coach_text` adds an `ATTEMPTS` block with the model's 2–4 line note per attempt; notes written in the reply after a death | `ledger.py` / `judge.py` track attempts and score but no model-written attempt notes | Partly: `journal` of last replies (SCREEN, SCORE, LEARNED, PLAN) re-headed after trims; no per-attempt note | B → B | Notes become stale or wrong and get repeated (NVIDIA kept the previous note when an update failed); cost of an extra field per reply |
| 5 | Frame before death / scene change | `core.py` `_maybe_ask`: keep the last frame before a big change and attach it with one explanatory line | Not present | **Yes**: `big_before` + explanatory text in `_plan_request` | B → B | Picks a mid-animation frame; use `obs.history` to pick the last settled one |
| 6 | Difference image | `core.py` `_maybe_ask` + a `vis.py` helper (changed pixels in colour on dark grey) | Not present | **Yes**: `_diff_image` | A (no effect at Tufa) → C | Adds image tokens; little gain expected |
| 7 | Animation strip on transient pixels | `core.py` `_perceive` already reads `obs.frames`; add a transient-pixel test and a strip image when flagged | Not present | No | B → C | Fires constantly in action games; rate-limit |
| 8 | Per-screen no-op memory + repetition guard | `core.py` `_credit_input` / `_coach_text`: "on this screen these inputs did nothing"; fingerprint repeated programs | `xgraph.py` (exact memory of what each input did per screen, **default off**) | **Yes**: `noop` dict per screen key, `_looping`, `_warnings` | B → B | HUD timers make every input look effective; mask them |
| 9 | Hypothesis → TEST → EXPECT → PASS/FAIL loop | `coach.py` `parse_reply` adds `HYPOTHESIS/TEST/EXPECT`; `core.py` runs TEST as a short program and measures EXPECT with `vis`; result goes into the next `_coach_text`; ruled-out hypotheses kept in notes | Not present (`wm.py` is the heavy version, unwired) | No (has LEARNED only) | B (Chen, gated recovery) → C | The CPU cannot judge vague expectations; restrict EXPECT to measurable forms (object moves / colour appears / counter changes / screen changes) |
| 10 | Optional world model for waiting games only | `kestrel` current `wm.py` + `xgraph.py` (already written); wire only when tempo = WAIT | Present, not wired, off | No | A (Tufa, late payoff) → C | Costs most of a 10-minute budget before it helps; keep off for live games |
| 11 | Per-turn reminder line (one line, every coach turn) | `core.py` `_coach_text`, last line | — | No | B → C | Wrong line entrenches a bad habit; test one line at a time |
| 12 | Drop game-family tactics from the system prompt | `coach.py` system patches `_JUMP_LINE`, `_BLOCKS_TACTIC`, `_PADDLE_TACTIC` (genre advice) | Same | Has its own tactics | B (Turducken, last dance) → C | Some sample-game gains may vanish; measure on hidden-like gym games, not the samples |
| 13 | Force-act on truncated reasoning | Already in `Coach._run` (re-ask without thinking with "analysis so far") | Same | **Yes** (same fallback) | B | — |
| 14 | Parallel coach samples within one game | `coach.py`: allow 2–4 outstanding requests; `core.py` `_offer` / judge decide by score | `judge.py` exists (off) | No (one outstanding coach request across games) | C | Server contention raises latency of the main lane; evidence from ARC-3 reviewer is net zero |
| 15 | Cross-game store of verified helpers | New module, written at game end from controllers that the judge credited; read in `_new_game` | `card.py` is per-game (brief → card), not cross-game | No | B (negative for ideas) → C | Confident misuse in the wrong game; gate by score credit |
| 16 | Stated costs | `coach.py` `SYSTEM` already states real time, best value and restart | — | Similar | A (Tufa −1.9 without) | — |

### 6.1 Ranked by expected value for the unseen-game mean (my judgement)

1. **Items 1–3 together (retained reasoning, block trim, byte-stable history).** Strongest cross-team evidence; the 0.429 notebook, which is ahead of us, already does it. Expected +0.02–0.06 per unseen game (v5 estimate stands; evidence now stronger). Grade B.
2. **Item 4 (attempt notes)** plus **item 5 (pre-death frame)**. The only prompt-level change NVIDIA could measure was notes written at milestones; GGA's milestones are deaths and restarts. Grade B/C.
3. **Item 8 (no-op memory / repetition guard)**, which also attacks the req_221 pattern where 40% of runs stopped improving in the second half. Grade B/C.
4. **Item 9 (measured hypothesis tests)**: cheap version of the experiment loops that Chen and Tufa used, fitted to real time. Grade C.
5. **Item 14 (parallel lanes)**: the only way to approach ARC-level token budgets inside one GGA game; evidence is mixed. Grade C.
6. Items 6, 7, 10–12, 15: small or uncertain.

Nothing in this report supports an isolated +0.10 per unseen game from a single ARC-3 item. The Idea Gap and last-dance oracle results say the remaining gap is mostly the *idea* of each game, which time and retained context help with, and which written advice does not supply.

---

## 7. Cheap tests (pass criteria stated before the run)

| Test | Setup | Pass if |
|---|---|---|
| T1 Retained reasoning | v12 vs v12 + items 1–3 on the 24 gym games × 2 seeds, 6 min | Mean per-game score higher in ≥ 14 of 24 games **and** cached-token share ≥ 80% **and** coach p50 latency not above 1.5× baseline |
| T2 Attempt notes | T1 winner ± item 4 + item 5 | Games with ≥ 3 deaths improve their best score after the 3rd death more often than baseline |
| T3 No-op memory | ± item 8 | Share of coach replies that repeat a program already marked "did nothing here" falls by half |
| T4 Cache check | Any run | Log `prompt_tokens` and `cached_tokens` per coach call (0.429 already logs them); flag any call below 50% cached after the second turn |

Noise reminder (v5): per-submission sd ≈ 0.021 on the public board; per-game log-ratio sd 0.78 locally. Chen measured a per-game paired-difference sd of 19.2 points on ARC-3 [C1]. Single runs cannot resolve effects below a few points; use paired games and repeats.

---

## 8. Sources

ARC Prize and frontier harnesses
- [R1] ARC Prize 2026 Results and Analysis (Mike Knoop, 4 Dec 2026). https://arcprize.org/blog/arc-prize-2026-results-analysis — and results page https://arcprize.org/competitions/2026
- [R2] "Harnesses Reshape ARC-AGI Scores" (AIB, 25 Aug 2026): GPT-5.6 Sol 13.3% → 38.3% with retained reasoning and compaction. https://www.aib.vote/en/news/arc-agi-3-harness-benchmark-scores
- [R3] Benchmark Almanac, ARC-AGI-3 page (Epoch AI review: standard harness drops reasoning, trims at 175 k characters). https://www.benchmarkalmanac.com/benchmarks/arc-agi-3/
- [L1] Kaggle ARC-AGI-3 private leaderboard (final standings). https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard
- [S1] Cross-solution summary of the ARC-AGI-3 write-ups (compsearch.dev). https://compsearch.dev/competition/arc-prize-2026-arc-agi-3/summary

Tufa Labs (1st)
- [T1] The ARC3 harness (Seal) specification. https://tufalabs.github.io/arc-writeups/supplementary/harness_arc3/harness_arc3.html
- [T2] The harness: common architecture (slots, token continuation, reasoning field). https://tufalabs.github.io/arc-writeups/supplementary/harness_common/harness_common.html
- [T3] ARC3 ablations (108 simulated 9-hour runs, OLS with HC3 intervals). https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html
- [T4] A full ARC3 game, verbatim trace including the system prompt. https://tufalabs.github.io/arc-writeups/supplementary/arc3_example_trace/arc3_example_trace.html
- [T5] framediff specification. https://tufalabs.github.io/arc-writeups/supplementary/harness_framediff/harness_framediff.html
- [T6] Reinforcement learning notes (Flash-Next recipes gave no additional gain). https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html
- [T7] Code: https://github.com/Tufalabs/arc-prize-2026/tree/main/arc3 and the Seal package https://github.com/Tufalabs/arc-prize-2026/tree/main/arc3/packages/seal ; Duck (Milestone 1) https://tufalabs.ai/research/duck-harness/

Daniel Franzen (Milestone 2; base of many top entries)
- [F1] WRITEUP.md. https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md
- [F2] CONFIGURATION.md and harness README. https://github.com/da-fr/arc-agi-3-solution/blob/main/ARC3-Inference/CONFIGURATION.md , https://github.com/da-fr/arc-agi-3-solution/blob/main/ARC3-Inference/README.md

Other teams
- [C1] Chen & Frieder, "No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents" (arXiv 2612.07885; PDF). https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf , https://arxiv.org/abs/2612.07885
- [C2] Fields Model Initiative summary. https://fieldsmodel.org/arc-prize-2026
- [N1] NVIDIA team solution (3rd). https://www.kaggle.com/c/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution
- [D1] the last dance, short overview (6th). https://www.kaggle.com/c/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview
- [X1] "xz gives the waiting games a turn" (press summary of xz's write-up). https://arc.markbarney.net/news/xz-when-stuck-games-yield
- [K1] Keith Tyser, ARC Prize 2026: ARC-AGI-2 and ARC-AGI-3. https://keithtyser.com/blog/arc-prize-2026-arc-agi-2-and-arc-agi-3.html
- [K2] Keith Tyser, Half the Experts, 6x the Tokens. https://keithtyser.com/blog/arc-prize-2026-inference-engineering.html
- [W1] "Tokens Are Progress" (15th public, 20th private). https://www.kaggle.com/c/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee
- [V1] Cakpo Vital, "Fixing the plumbing beat every prompt idea" (46th). https://www.kaggle.com/c/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat
- [G1] FinalSunFlower working note (gated recovery). https://github.com/FinalSunFlower/arc-agi-3-working-notes/blob/main/WORKING_NOTE.md

Papers
- [I1] Dwivedi et al., "The Idea Gap: Why Open LLM Agents Fail New Environments" (arXiv 2612.08999). https://arxiv.org/abs/2612.08999
- [I2] Per-arm results table of the Idea Gap paper (summary site). https://atlas.scime.ai/preprint/2612.08999
- [P1] Fox et al., "PRO-LONG: Programmatic Memory Enables Long-Horizon Reasoning" (arXiv 2607.20064). https://arxiv.org/abs/2607.20064
- [M1] Makarov, "What Moved the Score on ARC-AGI-3: A Measured Account" (64% of completed levels already at the cap; one extra level per game worth far more than efficiency). https://makaroff.ai/arc-agi-3/full/
- [Q1] logxio, "Breaking Frontier Lock" (agents spend 52–83% of actions on the last unsolved level; a 16 k context cap cut the public score 81%). https://github.com/logxio/arc-agi-3-paper

Our own files
- `submissions/version-12-0.392.ipynb` (v12; `coach.py` `Coach._run` history handling, `core.py` `_maybe_ask`, `_coach_text`, `_poll_coach`, `_attempt_end`).
- `kestrel/agent/kestrel/` (current: `simple.py`, `xgraph.py`, `wm.py`, `judge.py`, `ledger.py`, `card.py`, all switched off in `cfg.py`).
- `ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb` (`CoachConvo`, `FlashNextBackend._converse`, `QwenAgent._convo_trim`, `_diff_image`, `big_before`, `noop`).
- `gga_v22/returns/req_221/lab_runs/off/*/agent.log` (674 coach replies over 24 games; latency p50 6.7 s, p90 22.1 s).
