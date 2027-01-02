# Research Agent Brief: Generalist Gaming Agent (Kaggle), find what the top teams know

You are a research agent. You have read access to this whole folder and (we assume) to the web. Your job is
**research, not coding**: find the ideas, methods, facts and public work that can lift our Kaggle score, verify them
as far as you can, and hand back a ranked, evidence-graded plan. Part of the plan must be something we can put into a
submission **today**.

Read this brief fully before you start. It tells you what the competition is, where we stand, what has already
failed, how to research, and exactly what to deliver.

---

## 0. The mission in one paragraph

We are in the Kaggle competition **Generalist Gaming Agent** (https://www.kaggle.com/competitions/generalist-gaming-agent,
deadline 1 March 2027, USD 50,000, 4264 teams). Our best public score is **0.392** (rank about 593). The public
leaderboard top is **0.620**; rank 10 is 0.505; rank 20 is 0.478; the top-5% line is 0.416 and the top-10% line is
0.403. After many rounds of our own work, our gains have been +0.01 to +0.03 at a time. Other teams clearly know
something we do not. **Find out what it is, or what it most likely is, and how we can do it.**

---

## 1. The competition: facts you must know (source: `docs/RULES AND OVERVIEW.txt`)

- **Task:** one offline agent plays **32 browser games**, **10 minutes of game time each**, back to back. 10 genres.
- **Only 4 sample games are shipped** (their id, title and genre reach the agent). The other **28 are never
  distributed**. For those the agent sees only **pixels** and a **brief** (objective + controls text).
- **Real time:** the game runs at **20 fps**, with a **decision point every 4 frames (200 ms)**. The game does **not**
  wait for the agent. A reply takes effect at the first decision point after it arrives; a slow reply lands late.
  Replying `skip` lets running inputs continue.
- **Observation:** `obs.image` (JPEG, viewport-sized, pixels = action coordinates), `obs.frames` (frames since the last
  decision), `obs.history` (up to 8 earlier frames), `obs.info` (brief, controls, remaining_s, width, height),
  `obs.last_action` (what happened to the last reply, including refusals). See `generalist-gaming-agent/gga/protocol.py`.
- **Actions (11 tools):** click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, **sequence** (a
  timed program of up to 200 steps that runs while the agent thinks), skip.
- **Scoring per game:** value mapped to [0, 1] between a floor (doing nothing = 0) and a **human baseline (= 1)**,
  capped at 1. **The value is the best reading over the whole run** (`generalist-gaming-agent/gga/state.py`: "keeps
  the run's best value"; aggregation `max`, or `min` for some games), not the final one.
- **Repeatable games:** "the same actions at the same moments give the same score". Variation comes only from the
  agent.
- **Leaderboards:** public = mean over **16 games including the 4 sample games**; private = mean over the **other 16**
  (all hidden), and the private board decides the ranking. We pick up to 2 final submissions.
- **Limits:** startup (installs, model server, `Agent.__init__`) ≤ 15 min; each decision must return within 90 s
  (else the game ends with its best score so far); the notebook runs offline (no internet) on an **RTX Pro 6000
  (96 GB)**; about 9 h total. Public external data and pre-trained models are allowed (check the rules text for the
  exact conditions).
- **Local harness:** `generalist-gaming-agent/` (the official kit: `gga/game.py`, `gga/state.py`, `gga/scoring.py`,
  `gga/lockstep.py`, `gga/readers/`, `games.json`, sample games in `assets/`).

**One structural fact to examine early:** the 4 sample games are 4 of the 16 public games (25% of the public score)
and are **not** in the private set. Public notebooks ship scripted routes for the sample games. A very high public
score may partly come from maxing the sample games. Quantify this: what public score does a team get from the
samples alone at 1.0 each, and what does that imply for their hidden-game mean? Our own `submissions/v09-hidden-only-0.110.ipynb`
is relevant evidence. This tells us how much of the 0.62 is transferable to the private board.

---

## 2. Where we are

### Score history (file names in `submissions/` carry the public score)
v01 0.352, v02 0.328, v03 0.318, v05.1 0.386, v07 0.352, v08 0.333, v09 (hidden-only) 0.110, v11 0.330/0.332,
**v12 0.392 (best)**, v13 0.374, kestrel v14 0.356, v16 0.352, v19 candidate 0.327.

### Our agent (v12 / "Kestrel"), in brief
- Model: **Qwen3.8-Flash-Next W4A16** served with **SGLang**, 2 slots.
- Architecture (the same recipe as most public notebooks): a **start step** (get past menus), a **fast actor** (model
  reply each few hundred ms), a slower **thinking coach** (reads the screen, states STATE/SCORE, chooses keys, and
  often **writes a Python controller**), and that **controller** runs at 5 Hz between coach replies. There are also
  kernels (paddle, jump, blocks ...), a "hold" that keeps a controller while the score rises, and a tournament.
- Code: `submissions/version-12-0.392.ipynb`, `kestrel/agent/`, `v12plus/`, docs in `kestrel/README.md`,
  `kestrel/REPORT.md`, `kestrel/FINAL_NOTES.md`, `kestrel/HANDOFF_*.md`.

### What another AI engineer (Claude) tried over rounds v20–v25, and the outcome
Read `handoff/prompts/` (our prompts) and `gga_v20/`, `gga_v21/`, `gga_v22/` (its deliverables and the returned
Kaggle results under `returns/`). Summary:
- **Atlas bandit / code arms** (hand-written game players tried in short trials): about +0.01 with the model.
- **Replay search, cut-out score readings, restart probe, model-free counter signal:** nothing or negative.
- **Score meter** (reading the score from the coach): now 80% exact. Infrastructure, not points.
- **Stall watchdog** (restart when the score has not moved for minutes): real problem (v12 sat 5 of 6 minutes on
  brick_breaker at 545), untested fix.
- **League** (keep the best coach-written controller by measured score): +0.01 to +0.04 estimated, untested.
- Its final verdict (v25): "no general lever worth more than a few points on this model", reachable 0.44 to 0.50.
  **The leaderboard contradicts this**: 20 teams are at ≥0.478 and the leader at 0.620 under the same rules.
- Local evidence: `gga_v22/returns/req_221/` (24 gym games, two arms, logs per game) is the richest data we have on
  how v12 actually behaves with the model. Sample log lines: `[kestrel] coach (...): STATE=playing MODE=live SCORE=545
  ACT=... KERNEL=none CODE=yes`, `[kestrel] controller: code`, `[kestrel] hold: score rose ...`.

### The leaderboard today
`research/lb/leaderboard.csv` (full public board, 2 Jan 2027). Top: Daniel Franzen 0.620, "Preferred Gaming Agent"
0.598, insuperabilehart 0.538, Glenn D 0.521, Keith Tyser 0.515 ...

### Public notebooks we have
- `ref_workbooks/` (older, ~0.33–0.41) and **`ref_workbooks/new_2027-01-02/`** (current best and newest):
  `gga-agent-0-429.ipynb` (ozertuu, titled 0.429, most voted), `qwen-you-have-10-minutes-gga.ipynb` (updated 2 Jan),
  `gga-agent-qwen-actor-and-background-coach.ipynb`, `gga-many-versions-no-clear-gain.ipynb`,
  `gga-universal-68-73-85-23-5-game-local.ipynb`, `gga-0-414-sglang-cache-builder.ipynb`,
  `gga-grid-navigation-candidate.ipynb`, `0-401-qwen3-8-flash-next-fixes-its-code-mid-game.ipynb`,
  `gga-privtop1-actor-coach-credited.ipynb`, `gga-0429-p0-s3f.ipynb`.
- Notebooks are single-line JSON; parse them with Python (`json.load`) to read code cells.

---

## 3. What to research (prioritised)

Work through the tracks in this order. Spend most effort on A, B and E; they are most likely to pay today.

### Track A: Competition intelligence (highest priority)
1. **Kaggle discussion forum** of this competition: every thread, especially from top-20 teams, hosts, and anyone
   explaining a jump in score. Look for: what model they use, whether they use a larger model, how they handle
   timing, controllers, sample games, restarts, the "best reading" scoring, and host clarifications of the rules.
2. **All public notebooks**, sorted by score and by recency (`kaggle kernels list --competition generalist-gaming-agent
   --sort-by scoreDescending` and `--sort-by dateRun`). For each one above 0.40: what it adds, its version history,
   and the score each version got if stated. Build a **lineage** (who built on whom) and a **feature → score** table.
3. **Top teams' public footprint:** Daniel Franzen (dfranzen, credited inside several public notebooks), the
   "Preferred Gaming Agent" team (likely Preferred Networks; check their blog/GitHub/papers), insuperabilehart, Glenn D,
   Keith Tyser, and others in the top 20: public notebooks, GitHub repos, datasets, models, posts, talks, papers on
   real-time game agents. Do **not** contact anyone or ask for private code.
4. **Kaggle Models and Datasets** attached to top notebooks: which models/weights/caches the strongest public
   notebooks mount (`kernel-metadata.json` / inputs), and any newer models uploaded for this competition.
5. **Host material:** the competition overview, data tab, any organiser paper/blog about this benchmark, its
   predecessor benchmarks, and how the human baselines and floors were set.

### Track B: Decompose the score
1. How much of a public score comes from the 4 sample games? Estimate sample vs hidden contribution for us (v12,
   v09 hidden-only), for the public 0.429 notebook, and what the top scores imply.
2. Which **genres** of hidden games are most likely scored low by everyone, and where is the cheapest +0.1 per game?
   Use `games.json`, the briefs we have, the gym/practice games, and `gga_v22/returns/req_221/lab.json`.
3. Given "best reading over 10 minutes" and "repeatable games": what share of our 10 minutes is wasted (menus,
   stalls, game-over screens, dead controllers)? The req_221 agent logs let you measure this per game.

### Track C: Methods from the field (what the world knows)
Survey and judge for applicability under our constraints (real time, 200 ms decisions, no simulator, no save-states,
10 minutes per unseen game, one 96 GB GPU, offline). For each, say what it would take and what gain is plausible.
- Real-time / dual-system agents: fast reactive policy + slow deliberative model (e.g. "Thinking fast and slow"
  agent designs, hierarchical VLM agents, speculative/streaming action).
- LLM/VLM game agents and benchmarks: Voyager, Cradle, SIMA / SIMA 2, BALROG, VideoGameBench, GameBench, lmgame-Bench,
  OSWorld/computer-use agents, Gemini/Claude/GPT "plays Pokémon" style harnesses, Agent S / UI-TARS.
- Code as policy and program search: code-as-policies, Eureka, FunSearch, AlphaEvolve, LLM-written controllers with
  self-repair, skill libraries.
- Exploiting determinism and max-score scoring: Go-Explore, "The Brute", restart/attempt strategies, open-loop
  replay with `sequence`, risk-seeking policies when only the peak counts.
- Fast perception without an LLM: object detection by colour/motion, optical flow, template tracking, OCR of score,
  pixel-based controllers (pong/breakout/runner/shooter heuristics), generic Atari heuristics.
- Learning at test time: in-context RL, bandits over controllers/macros, online adaptation within 10 minutes.
- Learning offline: fine-tuning the VLM on its own best controllers (expert iteration, ReST, STaR, rejection sampling),
  distillation from a larger model, behavioural cloning from scripted players on the many local games, vision-
  language-action models.
- World models and exploration (Dreamer, MuZero, RND/NovelD): likely too slow here, but say why or why not.

### Track D: Models and serving
1. Which open VLMs (as of now) fit in 96 GB with room for speed, and how fast are they at a 1-image prompt and at
   writing ~50 lines of code? Candidates: the Qwen3.x-VL family at larger sizes, Gemma 3/4, InternVL, GLM-V, MiniCPM-V,
   Llama-4 variants, Mistral/Pixtral, Phi vision, etc. Note licences and whether each is available on Kaggle Models
   (the notebook is offline, so weights must be mounted).
2. Are top notebooks using a second model (small fast actor + large coach)? What is the latency trade-off?
3. Serving tricks: SGLang vs vLLM, speculative decoding (MTP drafter), prefix caching, quantisation (W4A16, FP8),
   CUDA graphs, warm-up, the startup 15-minute budget.

### Track E: Today's submission (must deliver)
From everything above, what can we put into a submission **today**, with the least risk? Examples of the form we
want (not prescriptions): "switch base to public notebook X, which scored Y"; "add change Z from notebook W (code
cell N), reported +0.0x"; "change setting S from a to b". For each item: exact source (notebook + cell or URL),
expected gain with the evidence for it, risk, and how to test it cheaply.

### Track F: Rules and fair play
Check the rules and host posts on: external data, pre-trained models, using knowledge of where the hidden games come
from, per-game hard-coding, and team/notebook sharing. Flag anything that would be risky. **Do not** research or use
the identity or source of the hidden games unless the host has explicitly allowed it; if you find that question
discussed, report what the host said.

---

## 4. How to research (method)

1. **Start with the folder, then the web.** Skim in this order: `docs/RULES AND OVERVIEW.txt`, `README.md`,
   `kestrel/README.md`, `handoff/prompts/` (latest first), `gga_v22/returns/req_221/`, `ref_workbooks/new_2027-01-02/`,
   `research/lb/leaderboard.csv`. Then go out to Kaggle and the wider web.
2. **Go wide, then deep.** First build a list of every candidate source (threads, notebooks, repos, papers), then read
   the most promising deeply. Follow credits and links: public notebooks credit each other; follow the chain to the
   original author and their other work.
3. **Verify in code.** A title like "0.429" is a claim. Where possible, find the actual score (version history,
   leaderboard entry, comments) and the actual code change that produced it.
4. **Grade every claim:**
   - **A:** measured on the Kaggle leaderboard or in a controlled paired run;
   - **B:** reported by the author with numbers, not independently checked;
   - **C:** plausible from the literature or reasoning, no measurement here.
5. **Estimate in the same currency.** For each idea, give the expected change in public score and, separately, in
   private (hidden-only) score, with a range and the reasoning (e.g. "+0.3 on 3 of 16 games ≈ +0.056").
6. **Cite everything** with a URL or a file path (and cell number for notebooks). No unsourced claims presented as
   facts. If you are unsure, say so.
7. **Prefer what is transferable to the private board** (hidden games) over tricks that only help the 4 sample games,
   but report both.
8. **Be concrete.** "Use a better controller" is useless. "Notebook X, cell 12, function `ctl_trial`, keeps the
   previous controller unless the new one raises the score within 8 s" is useful.

---

## 5. Constraints on you

- Read-only on existing files. Write only inside `research/` (create `research/agent_report/`).
- **Never open, print or copy `.env`** or any credentials.
- Do not submit to Kaggle, push to git, run Kaggle notebooks, or contact people.
- Do not copy private or licence-restricted code; public Kaggle notebooks (Apache 2.0 by Kaggle default) may be quoted
  with credit.
- Do not use or seek the identity/source of hidden games (see Track F).

---

## 6. Deliverables (in `research/agent_report/`)

1. **`REPORT.md`**, structured exactly as:
   1. **Executive summary** (≤ 15 lines): the three most likely reasons the top teams score 0.50–0.62, and the single
      best thing we should do.
   2. **Today's submission plan** (Track E): a ranked list of at most 5 concrete changes, each with source, evidence
      grade, expected public and private gain, risk, and cheap test. Say which one to do first if we can only do one.
   3. **Competition intelligence** (Track A): what the forum, notebooks and top teams reveal; notebook lineage;
      feature → score table.
   4. **Score decomposition** (Track B): sample vs hidden; genre gaps; time wasted.
   5. **Methods from the field** (Track C): a table `idea | what it is | fits our constraints? | expected gain | cost |
      evidence grade | key sources`.
   6. **Models and serving** (Track D): a table of candidate models with size, fits-in-96GB, expected latency,
      availability on Kaggle, licence.
   7. **Rules and fair play** (Track F).
   8. **Medium-term plan** (next 2–4 weeks): ordered bets with expected gain and what would prove or kill each.
   9. **Open questions** we should ask the host or test ourselves.
2. **`SOURCES.md`**: every source consulted, with URL/path, one line on what it gave, and its evidence grade.
3. **`NOTEBOOK_DIFFS.md`**: for the 5 strongest public notebooks, what each adds over our v12
   (`submissions/version-12-0.392.ipynb`), at function level.
4. **`BRIEF_FOR_ENGINEER.md`** (≤ 1 page): a hand-off we can pass directly to our engineering AI (Claude), listing what to
   build, in what order, with the evidence for each.

---

## 7. What success looks like

- We can submit something **today** that is more likely than not to beat 0.392, with a named source and evidence.
- We understand, with evidence, **what separates 0.43 from 0.50+**, or we have a short, ranked list of hypotheses and
  the test that would settle each.
- Every recommendation is concrete enough that an engineer can implement it without asking you anything.

If you find something big, put it at the top. If you find nothing big, say so plainly and show where you looked.
