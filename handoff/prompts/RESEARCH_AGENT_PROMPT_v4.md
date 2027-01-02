# RESEARCH AGENT BRIEF v4: How do we get from ~0.22 to ~0.50 on unseen games?

> **Your tools:** read access to this whole project folder, and the open web (papers, GitHub, blogs, benchmark sites).
> **You cannot open Kaggle.** We collected the Kaggle forum and the public notebooks for you; they are in the folder.
> Read this brief fully before starting. It is the result of five failed rounds; every rule here exists for a reason.

---

## 1. The problem in five lines

1. Kaggle "Generalist Gaming Agent": one offline agent plays 32 unseen browser games, 10 min each, in real time.
2. Our public score is **0.392**. About **0.18–0.20 of that comes from hand-written solvers for the 4 sample games**,
   which are **not** in the private board (the one that decides the ranking). Our real generalist level is a mean of
   roughly **0.19–0.25 per unseen game**.
3. The leader (0.620 public) must score **≥ 0.49 per unseen game**, about twice us. Ranks 10–20 (0.48–0.51) about 0.40.
4. **Nobody in the top 10 has said how.** Everyone who posts measured results is stuck at 0.19–0.25 per unseen game,
   with the same recipe (Qwen3.8-Flash-Next coach + fast actor + coach-written Python controller).
5. **Your job: find the ideas, from outside this competition, that most plausibly double unseen-game scores, and check
   each against our code and logs.** Also give us the best thing to submit today.

---

## 2. Read these first (in this order)

| # | File | Why |
|---|---|---|
| 1 | `research/forum/FORUM_NOTES.md` | **Everything measured on the Kaggle forum**: what hurt, what helped, noise, host statements, links to papers. The single most important input. |
| 2 | `docs/RULES AND OVERVIEW.txt` | Exact rules (timing, actions, scoring, limits). |
| 3 | `research/lb/leaderboard.csv` | Full public board, 2 Jan 2027 (4264 teams). |
| 4 | `ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb` | The public base most teams use. Notebooks are one-line JSON: `json.load(f)['cells']`, join `source`. |
| 5 | `submissions/version-12-0.392.ipynb` | Our best. Also has sample solvers (`use_solvers`, branches on `game_id`). |
| 6 | `gga_v22/returns/req_221/` | 24 unseen-style games × 2 arms with the real model: `lab.json`, per-game `lab_runs/<arm>/<game>/{results.json,agent.log}`. How our agent actually behaves. |
| 7 | `handoff/prompts/PROMPT_v25.md`, `PROMPT_v26.md` and `research/agent_report/` (if present) | What our engineer and the last research pass concluded. Do not repeat it. |

Other useful paths: harness `generalist-gaming-agent/gga/` (`state.py` = best-reading scoring; `protocol.py`;
`game.py`), games list `generalist-gaming-agent/games.json`, 24-game gym `gga_v22/data/gga-game-gym.zip`, our
agent `kestrel/agent/`, other public notebooks `ref_workbooks/`. **Never open `.env`.**

---

## 3. Facts you must build on (all sourced in FORUM_NOTES.md or the rules)

- Decision every 200 ms; the game never waits. `sequence` runs up to 200 timed steps while the model thinks.
- Per-game score = best reading over the 10 minutes, between "do nothing" (0) and a human baseline (1). Humans scored
  ~70% on the benchmark; the host says humans adapt online and "it is very easy to perform quite well".
- Games are repeatable for fixed actions; level seeds vary between runs.
- One RTX Pro 6000 (96 GB), offline, startup ≤ 15 min (model loading can be slow on some machines), ~9 h for 32 games.
- **Public submissions now limited to 1 per day**, and single-run noise is ±0.035. A submission cannot prove a small
  gain; only large gains are visible.
- **Measured on the leaderboard, these HURT:** reflexes that override the model (−0.06); game-over detector + restart
  (0.36 → 0.22); lower coach token caps (cut-off code); specialised solvers tuned on local games (local up, LB down).
- **Measured, no gain:** telling the coach the score is stuck; restarting coach context; turn mode; input-delay
  compensation; asking the model to write the game rules and search a simulator (0 of 18 valid).
- **Model size is not the answer by itself:** the same 125B model scored 0.098 in one harness and ~0.39 in another.
- **The biggest swings are strategy discovery:** same agent, same game: 66,943 vs 2,035 because one run discovered
  early that "bonding with invaders multiplies the score". Also 17,100 vs 2,425 and 6,628 vs 1,792.
- Model-free controllers can be huge on their genre (one-button flying 0.97 vs LLM 0; steering 335 vs 47; aiming and
  dodging 2–20×) but are narrow, and solvers tuned locally did not transfer.

---

## 4. The research questions (in priority order)

### Q1: Strategy discovery in the first minutes (highest priority)
The largest measured swings come from whether the agent discovers the scoring mechanic early. Research how the best
systems **explore an unknown game quickly and systematically**: hypothesis → test → verify loops; curiosity/novelty;
probing every control; reading on-screen text; score-delta attribution (which action changed the score); structured
"game understanding" notes kept across coach calls. Sources to start from: AutoPILOT
(https://autopilot-harness.github.io/), miHoYo VLA slow+fast reasoner (https://mihoyo-gamer.github.io/), ARC-AGI-3
agents and winners' write-ups (interactive unknown games; note it is turn-based), Voyager, Cradle, SIMA/SIMA 2,
BALROG, VideoGameBench, lmgame-Bench, "Claude/Gemini/GPT plays Pokémon" harnesses, Reflexion, Go-Explore.
**Deliver:** a concrete exploration protocol for the first 60–120 s of an unseen game, with what the coach asks, what
it logs, and how the controller uses it, and where it goes in our code.

### Q2: Fast control without the model in the loop
Research general (not per-game) fast controllers: object/player detection from pixels (colour, motion, frame
difference), generic aim / dodge / steer / jump / track policies, optical flow, template tracking, and how a model can
**parameterise** such a controller instead of writing code from scratch (skill library with parameters). Judge
against the finding that locally tuned solvers overfit. QuickGameBench (https://quickgamebench.com/) and the gym are
test beds.
**Deliver:** a small library of genre-agnostic control primitives with evidence from the literature, and how the coach
selects and parameterises them.

### Q3: Using the "best reading" rule and attempts
Score = best over 10 minutes; a game over costs only time. But a naive restart hurt badly on the LB. Research how to
use many attempts safely (what the literature on risk-seeking / max-of-N objectives says), and design a restart rule
that cannot fire on slow or puzzle games (see the frozen-screen rule in FORUM_NOTES that fired 30× in 92 runs, never
during scoring).
**Deliver:** a restart / attempt policy with explicit safety conditions, and the test that proves it does no harm.

### Q4: Model and serving
Which open VLMs (with weights downloadable for offline use) give the best **tokens per second × reasoning** on one
96 GB GPU within 15-min startup: Qwen-VL family sizes, Gemma 3/4, InternVL, GLM-V, MiniCPM-o/V, Llama-4, Pixtral; MoE
vs dense; speculative decoding; FP8 vs W4A16; SGLang vs vLLM; background loading. Also: is it better to run a small
fast model + a large slow model? Remember "harness beats backbone".
**Deliver:** a short table of candidates with VRAM, expected speed, licence and a verdict.

### Q5: Offline improvement (medium term)
Expert iteration / rejection-sampling fine-tuning / distillation: let the model write controllers for 100+ local
games, keep the best by score, fine-tune on them (STaR, ReST, AlphaEvolve-style program search, "Speculative
Self-Distillation" https://arxiv.org/abs/2611.12016, NVIDIA AutoFA https://huggingface.co/blog/nvidia/autofa).
What does it cost, and what evidence is there that it transfers to unseen tasks? (The forum reports ARC-AGI-2 RL
that did not transfer.) Check the competition rules on external data/models and paid-API distillation (asked by the
rank-13 team, not yet answered).
**Deliver:** go / no-go with cost, and the smallest experiment that would tell.

### Q6: What the top teams are likely doing
Using everything above, rank hypotheses for how 0.49+ per unseen game is reached. Look for public footprints of top
names (Daniel Franzen / dfranzen, Preferred Networks for "Preferred Gaming Agent", insuperabilehart, Glenn D, Keith
Tyser, Victor Neves, theredbluepill, phnghiapro, Planto) **outside Kaggle**: GitHub, blogs, papers, X/LinkedIn.
Public material only.

---

## 5. How to work

1. **Read section 2 first.** Write `research/agent_report/v4_00_orientation.md` (≤ 15 lines) with the 5 facts that
   surprised you and anything in this brief you think is wrong.
2. **Go wide on the web, then deep.** For each question, list candidate sources first, then read the best ones in full.
   Follow references and code repos.
3. **Check every idea against the folder:** Does v12 (or the public 0.429 base) already do it? Use a file path and
   function name. Is there evidence for or against it in `gga_v22/returns/req_221/` logs or in FORUM_NOTES?
4. **Grade evidence:** A = measured on the Kaggle leaderboard or a paired multi-game run; B = measured elsewhere
   (paper, benchmark) with numbers; C = reasoning only.
5. **Estimate in one currency:** expected change in **mean score per unseen game** (this is what the private board
   measures), with a range. Also give the public effect.
6. **Kill your own ideas:** for each top recommendation, write the strongest reason it will fail, using the "hurt"
   and "no gain" lists in section 3.
7. **Save as you go:** one file per question (`v4_Q1.md` … `v4_Q6.md`) in `research/agent_report/`.

### Do not
- Recommend anything already measured as harmful or useless in section 3 without new evidence that explains why it
  would now work.
- Recommend per-game solvers for games we cannot see.
- Give a literature list without a fit verdict, a number and a place in our code.
- Restate our notes back to us.

---

## 6. Deliverables (in `research/agent_report/`)

### `V4_REPORT.md`
1. **Top line (≤ 10 lines):** the single idea most likely to double unseen-game scores, why, and how we would know
   within one week.
2. **Today's submission:** one recommendation for today's single submission, with the exact change (file, function,
   setting), the reason, and the risk. If nothing beats "resubmit v12 to measure noise", say so.
3. **Ranked idea table:**

   | Rank | Idea | What exactly (1–2 lines) | Δ per unseen game (range) | Evidence grade | Key sources | Already in v12 / 0.429 base? (path) | Where it goes | Cost | How it could fail |
   |---|---|---|---|---|---|---|---|---|---|

4. **Answers to Q1–Q6**, each ≤ 1 page, pointing to the `v4_Q*.md` files.
5. **A 4-week plan:** ordered experiments, each with the local test (paired, same seeds, ≥ 8 games, full 10 minutes,
   written pass criterion) and the decision it drives.
6. **Questions for the host.**

### `V4_BRIEF_FOR_ENGINEER.md` (≤ 1 page)
What to build first, second and third, each with source, code location and the pass criterion.

### `V4_SOURCES.md`
Every source with URL or path, one line on what it gave, and its grade.

---

## 7. Self-check before you finish
- [ ] I read FORUM_NOTES.md fully and nothing I recommend is on its "hurt" or "no gain" lists without new evidence.
- [ ] Each ranked idea has a Δ per unseen game, a grade, a source, a code location and a failure mode.
- [ ] Q1 (strategy discovery) has a concrete protocol, not a summary of papers.
- [ ] Today's recommendation names an exact change, or says plainly to resubmit v12.
- [ ] If I could not access something (web page, file), I listed it at the top of V4_REPORT.md.
