# RESEARCH AGENT BRIEF v3: Find out what the top teams know (forum and public-work intelligence only)

> This is a **narrow, web-only** task. You do **not** need our files: everything you need is in this brief.
> The previous research pass restated our own notes and recommended something we had already built. This time we
> want **only new information from outside**, with a link for every claim.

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

---

## 3. Deliverable: one file, `FORUM_INTEL.md`, in exactly this structure

**A. Top line (≤ 10 lines):** the 3 most likely explanations for the 0.45–0.62 scores, each with its best link and
evidence grade (A = measured on the leaderboard or stated by a top-team member with numbers; B = stated by someone
credible without numbers; C = your inference).

**B. New findings table:** only items not in the "already known" list.

| # | Finding (specific) | Who said it / where | Link | Grade | What we should do with it |
|---|---|---|---|---|---|

**C. Host clarifications:** every rule-relevant host statement, quoted briefly, with link and date (external data,
pre-trained or fine-tuned models, larger models, hard-coding, sample-game scripting, anything about hidden games).

**D. Top-team footprint:** one row per top-20 team: what public material exists (links), and what it suggests.
"Nothing public found" is a valid entry.

**E. New notebooks, models and datasets:** URL, shown score, what is new, inputs mounted.

**F. Thread log:** every thread opened, with columns: title, link, date, author (rank if top 100), useful? (yes/no),
one-line note. Must have ≥ 40 rows, or a stated reason why not.

**G. Access problems:** every page you could not load or read (login walls, rendering), so we can open it ourselves.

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

## 5. Self-check before you finish
- [ ] ≥ 40 threads in the log, with links (or a stated reason).
- [ ] Every row in table B is new to us and has a link.
- [ ] Section A names concrete methods, not categories ("uses Qwen3-VL-32B as coach at 2 Hz" rather than "better model").
- [ ] Nothing from the "already known" list is presented as a finding.
