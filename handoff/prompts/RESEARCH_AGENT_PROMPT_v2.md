# RESEARCH AGENT BRIEF v2: Generalist Gaming Agent (Kaggle)

> **Read all of this before doing anything.** It is long on purpose: every section exists because an earlier AI
> wasted a round by not knowing it. It tells you what the competition is, what we already know, what already
> failed, which hypotheses to test, how to work, and exactly what to hand back.

---

## PART 1: WHO YOU ARE AND WHAT WINNING LOOKS LIKE

**Role.** You are the research lead for a small team in a Kaggle competition. You have read access to this folder
(the repository root is the folder containing this `handoff/` directory) and, we assume, to the web. You do
**research, not engineering**: you find, verify and rank what can raise our score. A separate engineering AI
("Claude") and the owner will build and submit what you recommend.

**Mission.** Our best public score is **0.392** (rank ~593 of 4264). The leader is at **0.620**. Other teams know
something we do not. **Find out what, prove it as far as you can, and turn it into actions we can take today and
over the next weeks.**

**You have succeeded if, at the end:**
1. We can submit something **today** that is more likely than not to beat 0.392, with a named source and evidence.
2. We know, with evidence, **what separates ~0.43 from 0.50–0.62**, or have a ranked list of hypotheses with the
   test that settles each.
3. Every recommendation is concrete enough to implement without asking you anything (file, cell, function, setting,
   value).

**You have failed if** you return a generic literature survey, a list of ideas without sources or numbers, or the
conclusion "nothing big exists" without having checked the forum, the public notebooks and the top teams (that
exact conclusion was reached once already without network access, and the leaderboard refutes it).

---

## PART 2: THE COMPETITION (verified facts; sources in brackets)

**Name and page:** Generalist Gaming Agent, https://www.kaggle.com/competitions/generalist-gaming-agent.
Deadline 1 March 2027. USD 50,000. Research category. 4264 teams as of 2 Jan 2027.
[`docs/RULES AND OVERVIEW.txt`, Kaggle CLI]

| Fact | Detail | Source |
|---|---|---|
| Games | 32 browser games, 10 genres, 10 minutes of game time each, played back to back by one agent instance | rules |
| What the agent knows | 4 sample games ship with id/title/genre. The other 28 are never distributed: only **pixels + a text brief** (objective, controls) | rules |
| Sample games | Asteroid Capitalist (Action), Blarglike (Adventure), Cavebots (Strategy), Off Line (Racing) | `generalist-gaming-agent/games.json` |
| Real time | 20 fps, **decision point every 200 ms**; game never waits; a late reply lands late, never dropped; every reply except `skip` replaces running inputs | rules |
| Observation | `obs.image` JPEG (pixels = coordinates), `obs.frames`, `obs.history` (≤ 8 frames), `obs.info` (brief, remaining_s, size), `obs.last_action` (incl. refusal reason) | rules, `gga/protocol.py` |
| Actions | click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, **sequence** (≤ 200 timed steps running while you think), skip | rules |
| Per-game score | (value − floor)/(human − floor), clipped to [0, 1]. **1.0 = human baseline.** | rules |
| **Value = best reading of the run** | The observer "keeps the run's best value"; aggregation `max` (or `min` for some games). A game over costs time, not score. | `generalist-gaming-agent/gga/state.py` |
| **Repeatable games** | "The same actions at the same moments give the same score." Variation comes only from the agent (0.001–0.01 between identical submissions). | rules |
| Public board | Mean over **16 games, including the 4 sample games** | rules |
| Private board | Mean over the **other 16 (all hidden)**. **Decides the final ranking.** Best of up to 2 selected submissions. | rules |
| Limits | Startup ≤ 15 min (installs, model server, `Agent.__init__`); each decision ≤ 90 s or the game ends; offline notebook; ~9 h; **RTX Pro 6000, 96 GB** | rules |
| Allowed | Public external data and pre-trained models (check exact wording and any host clarifications) | rules |

**Consequence you must quantify (Hypothesis H1 below):** the 4 sample games are **25% of the public score and 0% of
the private score**. Our agent scores poorly on them (lab runs: Asteroid Capitalist 0.16–0.36, Blarglike
0.001–0.006, Off Line 0.11–0.22; `logs/lab7-v15-partial.log`). A team that scripts all four to ~1.0 gains up to
**+0.15 to +0.20 public** with **zero** private gain. Part of the 0.62 may be this.

---

## PART 3: WHERE WE ARE

### 3.1 Scores (`submissions/`, file name = public score)
v01 0.352 · v02 0.328 · v03 0.318 · v05.1 0.386 · v07 0.352 · v08 0.333 · **v09 hidden-only 0.110** · v11 0.330/0.332
· **v12 0.392 (best)** · v13 0.374 · kestrel v14 0.356 · v16 0.352 · v19 candidate 0.327.

### 3.2 Leaderboard, 2 Jan 2027 (`research/lb/leaderboard.csv`, full board)
| rank | 1 | 2 | 3 | 10 | 20 | 50 | 100 | 213 (top 5%) | 426 (top 10%) | ~593 (us) |
|---|---|---|---|---|---|---|---|---|---|---|
| score | 0.620 | 0.598 | 0.538 | 0.505 | 0.478 | 0.456 | 0.433 | 0.416 | 0.403 | 0.392 |

Top names: Daniel Franzen (0.620), Preferred Gaming Agent (0.598), insuperabilehart, Glenn D, Keith Tyser, Alex Air,
rick, Francis & Flávio, yeonggon, Majkel. Also use the `SubmissionCount` and `LastSubmissionDate` columns: who jumped
recently, and how many tries it took.

### 3.3 Our agent (v12, "Kestrel")
- **Model:** Qwen3.8-Flash-Next W4A16 on SGLang, 2 slots (same model as nearly every public notebook).
- **Loop:** start step (menus) → fast **actor** (model reply every few hundred ms) + slower **thinking coach** (reads the
  screen, reports `STATE/SCORE`, picks keys, often **writes a Python controller**) → the controller runs at 5 Hz
  between coach replies. Plus hand-written kernels (paddle, jump, blocks), a "hold" that keeps a controller while the
  score rises, and a rarely-firing tournament.
- **Code & docs:** `submissions/version-12-0.392.ipynb`, `kestrel/agent/`, `v12plus/`, `kestrel/README.md`,
  `kestrel/REPORT.md`, `kestrel/FINAL_NOTES.md`.

### 3.4 What was tried in rounds v20–v25 (do not re-propose without new evidence)
Details: `handoff/prompts/` (our side) and `gga_v20/`, `gga_v21/`, `gga_v22/` (engineer's side, with Kaggle returns).

| Tried | Result with the real model |
|---|---|
| "Atlas" bandit over hand-written per-genre players | about +0.01; trial time cost 7–8% where v12 was already winning |
| Replay search, cut-out score reading, restart probe, model-free counter | nothing or negative |
| Score meter from coach replies | now 80% exact: infrastructure, not points |
| Stall watchdog | real problem (v12 sat 5 of 6 min on brick_breaker at 545), fix untested |
| "League" (keep best coach controller by measured score) | est. +0.01–0.04, untested |
| Engineer's conclusion (v25, no network) | "no general lever worth more than a few points": **refuted by the board** |

### 3.5 Richest local evidence
`gga_v22/returns/req_221/`: 24 games × 2 arms with the real model, per-game `results.json` and `agent.log`.
Log lines look like `[kestrel] coach (4.4s, age 4.4s, routine): STATE=playing MODE=live SCORE=4363 ACT=hold ArrowUp
KERNEL=none CODE=yes`, `[kestrel] controller: code`, `[kestrel] hold: score rose 305 -> 545 ...`. Use these to
measure where time goes (menus, stalls, game-over, controller churn).

### 3.6 Public notebooks we hold
- `ref_workbooks/` (older, 0.33–0.41) and **`ref_workbooks/new_2027-01-02/`**: `gga-agent-0-429` (ozertuu, titled 0.429,
  667 votes, the common base), `qwen-you-have-10-minutes-gga` (updated 2 Jan; adaptive latency, colour/template
  tracking), `gga-agent-qwen-actor-and-background-coach` (frame-clock actions), `gga-universal-68-73-85-23-5-game-local`
  (six control mechanisms, **scripted routes for the 4 sample games**), `gga-many-versions-no-clear-gain`,
  `gga-0-414-sglang-cache-builder`, `gga-grid-navigation-candidate`, `0-401-qwen3-8-flash-next-fixes-its-code-mid-game`,
  `gga-privtop1-actor-coach-credited`, `gga-0429-p0-s3f`.
- Notebooks are single-line JSON. Read code with Python: `json.load(f)['cells']`, join `source`.

---

## PART 4: HYPOTHESIS REGISTER (test these; add your own)

For each: find evidence for and against, grade it, estimate the gain, and say what test would settle it.

| ID | Hypothesis: "Top teams score higher because..." | Where to look first | Would confirm | Would refute |
|---|---|---|---|---|
| H1 | ...they script the 4 sample games near 1.0 (public-only gain) | public notebooks with sample routes; forum; our sample scores | a public notebook with sample routes whose public score jumps ~+0.1 | top teams' private-relevant posts showing high hidden scores |
| H2 | ...they use a **bigger / better VLM** (or two models: small actor + big coach) | forum, notebook inputs (`kernel-metadata.json`), Kaggle Models uploads | top-linked notebooks mounting a larger model | all strong public work on Qwen3.8-Flash-Next |
| H3 | ...they exploit **best-reading scoring**: many short, risky attempts, fast restarts | forum; code for restart logic; our logs (time after game over) | posts/code doing deliberate restarts; measurable wasted time in our logs | scores dominated by long single runs |
| H4 | ...they exploit **determinism**: record a good action sequence and replay/extend it with `sequence` | forum; code using `sequence` with recorded timings | code that replays prefixes | evidence that timing jitter breaks replay |
| H5 | ...they have **generic pixel controllers** (paddle, shooter aim, runner jump, steering, maze/grid) that beat model-written code | public notebooks (grid navigation, universal), forum | notebooks showing per-genre controller gains | — |
| H6 | ...their **timing** is better (latency compensation, frame-clock alignment, lead targets) | `qwen-you-have-10-minutes`, `actor-and-background-coach` | measured gains from latency work | — |
| H7 | ...they waste less time on **menus, start screens, game-over, stalls** | our req_221 logs; notebooks' start steps | we lose > 20% of game time there | — |
| H8 | ...their **coach prompting** is better (per-genre templates, few-shot controllers, reflection on failures) | public notebook prompts; forum | prompt changes with measured gains | — |
| H9 | ...they **fine-tuned** a model on many local games (expert iteration, distillation) | forum, Kaggle Models, HF, GitHub of top teams | a fine-tuned model used in a top solution | — |
| H10 | ...they built **many more local games** / a big offline test bed and tuned on it | forum, datasets of top teams | public game-gym datasets; posts about local eval | — |
| H11 | ...something rule-adjacent (hidden-game identification, per-game hard-coding) | forum, host posts | host posts on it | — |
| H12 | ...a harness/engineering edge (startup, caching, faster serving, more slots, speculative decoding) | cache-builder notebook, forum | measured throughput → score gains | — |

**H11 rule:** report what the host has said. Do **not** try to identify hidden games or their sources yourself.

---

## PART 5: HOW TO WORK (protocol)

### Phase 0: Orient (short)
Read, in order: `docs/RULES AND OVERVIEW.txt`; `README.md`; `kestrel/README.md`; the newest files in
`handoff/prompts/`; `research/lb/leaderboard.csv`; skim `ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb`.
**Output:** `research/agent_report/00_orientation.md`: 10 lines on what you understood and anything that contradicts
this brief.

### Phase 1: Competition intelligence (largest share of your effort)
1. **Forum:** read every discussion thread of this competition (Kaggle → competition → Discussion; sort by hot, top
   and recent). Priority: host posts, rule clarifications, posts by anyone in the top 50, threads about score jumps,
   models, timing, sample games, restarts, determinism.
2. **Public notebooks:** list all (`kaggle kernels list --competition generalist-gaming-agent --sort-by scoreDescending
   --page-size 100`, and again with `--sort-by dateRun`; page through). For each ≥ 0.40: its public score (from the
   leaderboard/version list/comments), version history, inputs (models, datasets), what it adds. Build the
   **lineage** (who forked whom; credits are in the notebooks' first cell).
3. **Top teams:** for each top-20 name, search Kaggle profile, GitHub, X/Twitter, blogs, papers, talks. Example
   queries: `"Daniel Franzen" kaggle`, `dfranzen github game agent`, `"Preferred Networks" game agent real-time VLM`,
   `"Generalist Gaming Agent" kaggle solution`, `"Generalist Gaming Agent" benchmark paper`. Record only public material.
4. **Organisers:** who built the benchmark; any paper/blog about it, its human baselines, its genres, and predecessor
   benchmarks. Their design choices hint at what the benchmark rewards.
5. **Models/datasets on Kaggle:** models and datasets attached to strong notebooks; newest uploads tagged with this
   competition.
**Checkpoint:** write `research/agent_report/01_intel.md` **before** moving on, with a first draft of the
"today" list. (If you are interrupted later, this file alone must be useful.)

### Phase 2: Score decomposition (our data)
1. **H1:** estimate the public points from sample games for us and for the strongest public notebooks; estimate the
   hidden-game mean implied by each top score under different sample assumptions (formula: public = (Σ4 sample +
   Σ12 hidden)/16).
2. **H7 / H3:** from `gga_v22/returns/req_221/lab_runs/*/*/agent.log`, measure per game: seconds in menu/game-over,
   longest stretch with unchanged score while "playing", number of controller installs, time to first score.
3. **Genre gaps:** which genres score near 0 for us and for public stacks (use `games.json`, briefs, req_221 results).
**Checkpoint:** `research/agent_report/02_decomposition.md`.

### Phase 3: Methods from the field
Survey, then **filter hard** by our constraints (200 ms real time, no simulator, no save-states, 10 min per unseen
game, one 96 GB GPU, offline, 15-min startup). Cover at least: dual-system fast/slow agents; VLM game agents and
benchmarks (Voyager, Cradle, SIMA/SIMA 2, BALROG, VideoGameBench, lmgame-Bench, "plays Pokémon" harnesses, UI-TARS,
Agent S); code-as-policy and program search (Eureka, FunSearch, AlphaEvolve, self-repairing controllers, skill
libraries); determinism and max-score exploitation (Go-Explore, The Brute, open-loop replay); fast perception
(colour/motion segmentation, optical flow, template tracking, score OCR); test-time adaptation (bandits over
controllers/macros, in-context RL); offline learning (expert iteration, ReST, STaR, distillation, behaviour cloning,
VLAs); world models and novelty exploration (say why they fit or do not).
For each idea the table in Part 6. **Do not list an idea without a fit verdict and a gain estimate.**
**Checkpoint:** `research/agent_report/03_methods.md`.

### Phase 4: Models and serving
Candidate open VLMs that fit 96 GB with speed headroom (larger Qwen-VL sizes, Gemma 3/4, InternVL, GLM-V, MiniCPM-V,
Llama-4, Pixtral/Mistral, Phi-vision, any newer). For each: params, quantisation, VRAM, expected latency for
1 image + short answer and for ~50 lines of code, availability on Kaggle Models (weights must be mounted offline),
licence. Serving: SGLang vs vLLM, speculative decoding (MTP drafter), prefix caching, FP8/W4A16, CUDA graphs, startup.
**Checkpoint:** `research/agent_report/04_models.md`.

### Phase 5: Synthesis, red team, and final report
1. Rank all findings by **expected private gain × probability ÷ cost**, with a separate column for public gain.
2. **Red team your top 3:** for each, write the strongest argument that it will not work, and what would show it.
3. Write the deliverables in Part 6.

### Rules of evidence
- **Grade every claim:** **A** = measured on the Kaggle leaderboard or in a controlled paired run; **B** = reported
  with numbers by its author, unchecked; **C** = plausible from literature/reasoning, unmeasured here.
- **A title is a claim, not a score.** Find the real score (leaderboard, version list, comments).
- **Cite every fact** with URL or `path` (+ cell number for notebooks). Unsourced = say "unverified".
- **Estimate in one currency:** Δpublic = Σ(Δscore per game)/16. Give ranges. Give **public and private separately**.
- **Concreteness test:** if an engineer would have to ask "where exactly?" or "which value?", it is not finished.

### Anti-patterns (these wasted earlier rounds)
- Concluding "no big lever" without reading the forum and top notebooks.
- Testing a mechanism on 2 games and calling it evidence.
- Counting 20% per-game differences without knowing run-to-run noise (we measure noise with two identical arms).
- Proposing per-game players for games we cannot see.
- Lists of famous papers with no fit verdict and no number.

---

## PART 6: DELIVERABLES (all in `research/agent_report/`)

### `REPORT.md`: exactly these sections
1. **Executive summary** (≤ 15 lines): the 3 most likely reasons top teams reach 0.50–0.62 (with evidence grade), and
   the single best action for us.
2. **Today's submission plan:** at most 5 items, ranked, in this table:

   | # | Change | Exact source (URL / path + cell / function) | Evidence grade | Δpublic | Δprivate | Risk | Cheap test |
   |---|---|---|---|---|---|---|---|

   Then a decision rule: "If we can do only one thing today, do #_ because ...".
3. **Hypothesis verdicts:** H1–H12 (+ yours): verdict (likely / unlikely / unknown), evidence grade, key sources,
   estimated gain, the test that would settle it.
4. **Competition intelligence:** forum findings, notebook lineage diagram (Mermaid welcome), feature → score table.
5. **Score decomposition:** sample vs hidden; where our 10 minutes go; genre gaps.
6. **Methods table:**

   | Idea | One-line description | Fits our constraints? (why) | Δpublic | Δprivate | Build cost | Grade | Key sources |
   |---|---|---|---|---|---|---|---|

7. **Models table:**

   | Model | Params / quant | VRAM | Latency (1 img, short) | Latency (code) | On Kaggle Models? | Licence | Verdict |
   |---|---|---|---|---|---|---|---|

8. **Rules and fair play:** what is allowed, what the host said, anything risky.
9. **Plan for the next 2–4 weeks:** ordered bets, expected gain, and the result that would prove or kill each.
10. **Red team** of the top 3 recommendations.
11. **Open questions** for the host or for our own tests.

### `SOURCES.md`
Every source: URL/path, date, one line on what it gave, evidence grade. Group by forum / notebooks / people / papers /
models.

### `NOTEBOOK_DIFFS.md`
For the 5 strongest public notebooks: what each adds over `submissions/version-12-0.392.ipynb`, **at function and
setting level** (name, what it does, where), plus what v12 has that they lack.

### `BRIEF_FOR_ENGINEER.md` (≤ 1 page)
A hand-off we paste directly to the engineering AI: what to build, in order, with source and evidence for each, and
the decision rule for keeping or dropping it after a run.

### Interim files
`00_orientation.md` … `04_models.md` as you go, so partial results are usable if time runs out.

---

## PART 7: CONSTRAINTS ON YOU

- **Read-only** on everything outside `research/agent_report/`.
- **Never open, print, copy or quote `.env`** or any credential file.
- Do not submit to Kaggle, run Kaggle notebooks, push to git, post in forums, or contact anyone.
- Quote public Kaggle notebooks with credit (Apache 2.0 by default); no private or licence-restricted code.
- Do not seek or use the identity/source of the hidden games (report only what the host has said).
- If a tool or the web is unavailable, **say so at the top of `REPORT.md`** and state which sections are weakened.

---

## PART 8: FINAL SELF-CHECK (answer each before you finish)

- [ ] Did I read the forum and every public notebook above 0.40, or say clearly why not?
- [ ] Does every recommendation have a source, an evidence grade, and Δpublic/Δprivate?
- [ ] Is there at least one item we can submit **today**, with the exact change?
- [ ] Did I separate public-only gains (sample games) from private gains?
- [ ] Did I red-team my top 3?
- [ ] Could the engineer implement each recommendation without asking me anything?
- [ ] Did I avoid everything in the anti-pattern list?

If you find something big, put it in the first line of `REPORT.md`. If you find nothing big, say so plainly and show
exactly where you looked.
