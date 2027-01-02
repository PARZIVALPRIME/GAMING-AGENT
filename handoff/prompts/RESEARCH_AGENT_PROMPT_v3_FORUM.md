# RESEARCH AGENT BRIEF v3: Find out what the top teams know, and check it against our code

> You have **the web and read access to our whole project folder**. Use the web to find what the top teams do; use
> the folder to check whether our agent already does it and where a change would go.
> The previous research pass could not open our files, restated our own notes, and recommended something we had
> already built. This time we want **new information from outside**, each item with a link, **mapped onto our
> code** with a file path.

---

## 1. Context (all you need to know)

- **Competition:** Kaggle "Generalist Gaming Agent", https://www.kaggle.com/competitions/generalist-gaming-agent
  (deadline 1 March 2027, USD 50,000, ~4264 teams).
- **Task:** one offline agent plays 32 browser games, 10 minutes each, in real time (decision every 200 ms, the game
  never waits). 4 sample games are shipped (Asteroid Capitalist, Blarglike, Cavebots, Off Line); 28 are hidden (agent
  sees pixels + a short text brief). Per-game score = progress between "doing nothing" (0) and a human baseline (1),
  using the **best reading over the run**. Games are **repeatable** (same actions at same moments → same score).
  Public board = 16 games **including the 4 samples**; private board = 16 other hidden games (decides ranking).
  Hardware: one RTX Pro 6000 (96 GB), offline, 15-min startup, ~9 h.
- **Nearly every public notebook** uses the same recipe: Qwen3.8-Flash-Next (W4A16) on SGLang, a fast "actor", a
  slower "thinking coach" that writes Python controllers, scripted routes for the sample games.
- **Us:** best public 0.392 (~rank 593). **Leaderboard 2 Jan 2027:** #1 Daniel Franzen 0.620, #2 Preferred Gaming
  Agent 0.598, #3 insuperabilehart 0.538, #4 Glenn D 0.521, #5 Keith Tyser 0.515, #10 0.505, #20 0.478, #100 0.433,
  top 5% 0.416, top 10% 0.403.
- **Even if a top team scores 1.0 on all 4 sample games, the leader's other 12 games average ~0.49 vs our ~0.19.** So
  the leader is far better on unseen games. **That is the gap we want explained.**

### Already known to us: do NOT report these as findings
Stall/menu watchdog; keeping the best controller by measured score ("league"); hand-written per-genre players
(paddle, jumper, shooter); score reading from the coach; latency compensation; object tracking by colour/template;
SGLang cache builder; turn mode; the public notebooks `ozertuu/gga-agent-0-429`, `flexonafft/qwen-you-have-10-minutes-gga`,
`dennis6886/gga-agent-qwen-actor-and-background-coach`, `goodpjw2008/gga-many-versions-no-clear-gain`,
`evgendvorkin/gga-universal-68-73-85-23-5-game-local`, `kindasomethin/gga-0-415-thinking-coach-fast-actor-turn-mode`;
that public scores vary between runs (0.33–0.43 for the same code).
Mention these **only** if a source adds a **number or detail we do not have** (e.g. "X gained +0.05 from Y").

### Our folder: where things are (read-only for you)
The project root is the folder that contains `handoff/`. Notebooks are single-line JSON: read them with Python
(`json.load(f)['cells']`, join each cell's `source`) or search their text.

| What | Path |
|---|---|
| Rules (full text) | `docs/RULES AND OVERVIEW.txt` |
| Official harness (scoring, protocol, game loop) | `generalist-gaming-agent/gga/` (`state.py`, `scoring.py`, `protocol.py`, `game.py`, `lockstep.py`), `generalist-gaming-agent/games.json` |
| **Our best submission (v12, 0.392)** | `submissions/version-12-0.392.ipynb` |
| Our other scored submissions (score in file name) | `submissions/` |
| Our agent source and docs | `kestrel/agent/`, `kestrel/README.md`, `kestrel/REPORT.md`, `kestrel/FINAL_NOTES.md`, `v12plus/` |
| Project scoreboard and history | `README.md` |
| Real-model runs: 24 games × 2 arms, per-game logs | `gga_v22/returns/req_221/lab_runs/<arm>/<game>/{results.json,agent.log}`, summary `gga_v22/returns/req_221/lab.json` |
| Older lab logs (incl. sample-game scores) | `logs/` (e.g. `logs/lab7-v15-partial.log`) |
| Public notebooks (older) | `ref_workbooks/` |
| Public notebooks (newest, 2 Jan 2027) | `ref_workbooks/new_2027-01-02/` |
| Full public leaderboard, 2 Jan 2027 | `research/lb/leaderboard.csv` |
| Our engineer's rounds and conclusions | `handoff/prompts/` (PROMPT_v20 … v26), `gga_v20/`, `gga_v21/`, `gga_v22/` |
| Previous research pass | `research/agent_report/` (if present) |

Do **not** open `.env` or any credential file.

---

## 2. Your task

Answer one question with sources: **What are teams scoring 0.45–0.62 doing that the public 0.40–0.43 recipe does
not?** Secondary: **what have the hosts clarified** about the rules?

### Step 1: Read the competition forum (mandatory; most of your time)
- Start at https://www.kaggle.com/competitions/generalist-gaming-agent/discussion. Go through it sorted by **Hot**,
  **Most votes** and **Recent**, page by page.
- Open **every** thread that matches any of: host/organiser posts; rule clarifications; posts by anyone in the top 100;
  titles mentioning a score ≥ 0.44; model choice (bigger model, two models, fine-tuning, quantisation); timing or
  latency; sample games; restarts or "best score"; determinism or replay; controllers or code generation; local
  evaluation / game collections; "what worked", "what didn't", "tips", "insights", "lessons".
- **Read the comments**, not just the first post. Top-team members often reveal hints in replies.
- **Target: at least 40 threads opened.** Record each in the log (Section 3), even if it had nothing useful.

### Step 2: Follow the top teams' public footprint
For each of the top 20 names on https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard:
- Their Kaggle profile: public notebooks, datasets and models (anything uploaded for this competition), discussion
  posts and comments in this competition.
- Outside Kaggle, **public material only**: GitHub, personal blogs, X/Twitter, LinkedIn posts, papers, talks. Example
  searches: `"Daniel Franzen" kaggle`, `dfranzen github`, `"Preferred Networks" real-time game agent`,
  `"Preferred Gaming Agent" kaggle`, `"Generalist Gaming Agent" kaggle solution`, `"Generalist Gaming Agent" benchmark`.
- Note any Kaggle **model or dataset** they published (a larger or fine-tuned model is a strong signal).

### Step 3: Public notebooks and models we have not seen
- Code tab sorted by score and by recent: https://www.kaggle.com/competitions/generalist-gaming-agent/code. List every
  notebook **not** in the "already known" list that shows a score ≥ 0.42 or a clearly new idea. For each: URL, score
  shown, **what is new**, and which models/datasets it mounts (the "Input" panel).
- Kaggle Models/Datasets linked to this competition, uploaded in the last 6 weeks: which models people use besides
  Qwen3.8-Flash-Next.

### Step 4: Organisers
Who built the benchmark; any paper, blog or repo; how human baselines were set; stated intentions ("what a good agent
should do"). These hint at what scores well.

### Step 5: Check every finding against our code (uses the folder)
For each finding from Steps 1–4:
1. **Do we already do it?** Search `submissions/version-12-0.392.ipynb` and `kestrel/agent/` for it. Answer yes /
   partly / no, with the function or setting name and path.
2. **Where would it go?** Name the file and function in v12 that would change, and what the change is (one line).
3. **Is there evidence in our own runs?** Where relevant, check `gga_v22/returns/req_221/` logs (e.g. if a finding is
   "top teams restart early after game over", measure how long our agent spends on game-over screens).
4. **Sample games:** from `logs/` and the public notebooks, report what we and the best public notebooks score on the
   4 sample games, so we know how much of any public score is sample-only (this part does not help the private board).

### Step 6: Build today's candidate list
From Steps 1–5, list at most 5 changes we could put into a submission **today**, ranked by expected gain on the
**private** board (hidden games), with the public gain shown separately. A change qualifies only if it has an outside
source with a link **and** a named place in our code.

---

## 3. Deliverable: one file, `FORUM_INTEL.md`, in exactly this structure

**A. Top line (≤ 10 lines):** the 3 most likely explanations for the 0.45–0.62 scores, each with its best link and
evidence grade (A = measured on the leaderboard or stated by a top-team member with numbers; B = stated by someone
credible without numbers; C = your inference).

**B. New findings table:** only items not in the "already known" list.

| # | Finding (specific) | Who said it / where | Link | Grade | Do we have it? (path/function) | Where it would go in v12 | Δprivate / Δpublic (range) |
|---|---|---|---|---|---|---|---|

**C. Host clarifications:** every rule-relevant host statement, quoted briefly, with link and date (external data,
pre-trained or fine-tuned models, larger models, hard-coding, sample-game scripting, anything about hidden games).

**D. Top-team footprint:** one row per top-20 team: what public material exists (links), and what it suggests.
"Nothing public found" is a valid entry.

**E. New notebooks, models and datasets:** URL, shown score, what is new, inputs mounted.

**F. Thread log:** every thread opened, with columns: title, link, date, author (rank if top 100), useful? (yes/no),
one-line note. Must have ≥ 40 rows, or a stated reason why not.

**G. Access problems:** every page or file you could not load or read (login walls, rendering), so we can open it
ourselves.

**H. Today's candidates (Step 6):** at most 5 rows.

| Rank | Change | Outside source (link) | Our code location | Δprivate | Δpublic | Risk | How we test it |
|---|---|---|---|---|---|---|---|

Then one sentence: "If we can do only one thing today, do #_ because ...". If nothing qualifies, say so.

**I. Hand-off for our engineer (≤ 15 lines):** what to build, in order, each with link, code location and the result
that would make us keep or drop it.

Write the file to `research/agent_report/FORUM_INTEL.md` (create the folder if needed). Write nothing else in our
folder.

---

## 4. Rules

- **Every finding must have a working link.** No link = leave it out.
- **Quote, do not paraphrase loosely**, when a top-team member states a method or a number.
- **Do not pad.** Do not restate this brief, our setup, or the "already known" list. Do not give a generic literature
  survey. Do not give implementation plans beyond one line per finding.
- **If you cannot browse Kaggle** (pages do not render or need login), stop after 10 minutes of trying, say so on the
  first line, and fill Section G with the exact URLs you need us to open. Do not invent content.
- Public material only. Do not contact anyone, post anything, or try to identify the hidden games (report only what
  hosts have said about it).
- **Our folder is read-only** except `research/agent_report/`. Do not run notebooks, submit, or push to git. Never
  open `.env`.
- **Web first, folder second.** Spend most of your time on Steps 1–3; use the folder to check and place findings,
  not to summarise our own notes back to us.

## 5. Self-check before you finish
- [ ] ≥ 40 threads in the log, with links (or a stated reason).
- [ ] Every row in table B is new to us and has a link.
- [ ] Section A names concrete methods, not categories ("uses Qwen3-VL-32B as coach at 2 Hz" rather than "better model").
- [ ] Nothing from the "already known" list is presented as a finding.
- [ ] Every row in table B says whether v12 already does it, with a path.
- [ ] Section H has only items with both an outside link and a code location, or says nothing qualifies.
