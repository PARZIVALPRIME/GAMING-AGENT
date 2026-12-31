# Prompt: break v15 before the leaderboard does

Copy everything below the line into Claude together with the zip `gga_handoff_v15.zip`.

---

You are reviewing the agent we are about to test on Kaggle GPUs. Your job is to **find where it fails**, not to praise it. Assume every new part has bugs until you have checked it. We will fix what you find, run the lab, and come back.

## 1. Context (measured; don't re-derive)

- **The task:** the Kaggle "Generalist Gaming Agent" competition.
  - One agent plays 32 unseen browser games, 10 minutes each, from pixels and a text brief.
  - The game never pauses: a decision point every 200 ms.
  - Per game, score = (best value − idle floor) / (human − floor), clipped to [0, 1].
  - The private leaderboard = 16 hidden games and no sample games.
- **Leaderboard so far:** v12 0.392, v13 0.374, v14 0.356.
  - Our 10 submissions average 0.352 with a spread of 0.025.
  - A public study of this whole design family (Qwen3.8-Flash-Next coach + fast actor + code controllers) found mean 0.360, sd 0.019 over 63 submissions, with no version measurably better (`ref_workbooks/gga-18-versions-...`).
  - **Conclusion:** small fixes don't move the score. v15 changes the architecture.
- **Lab noise:** identical code differs by 0.03–0.07 in pool mean, and by up to 0.6 on one game.
- **Lab 6** (`logs/lab6-v13.log`):
  - The score sensor reads in 0.14–0.17 s and is trusted in most games.
  - The old 45 s contest was misled by misreads ("gained 600155 in 45s" on T-Rex).
  - Coach CODE churn: 59% of replies.
  - First coach reply: median 16.5 s.

## 2. What v15 adds

The base is v14: `agent_src/kestrel/agent/kestrel/`. Every new part has its own switch, and all are ON in `notebooks/v15-architecture.ipynb`.

| Layer | Switch | Code | What it does |
|---|---|---|---|
| Understand | `use_card` | `card.py`, `core._card_tick` | At t=0, one text-only, no-thinking call turns the brief into a JSON card: family, turn_based, score direction / per_attempt / survival, start, restart, keys, objects to track. The card sets brief flags, puts its start inputs first, re-gates the coach prompt by family, and sets the judge's direction and mode. |
| See | `use_looks` | `looks.py`, `kernels.S.see/all`, `core._poll_coach` | The coach adds `OBJECTS: player x0 y0 x1 y1; enemy ...` (0–999 grid, on the screenshot it saw). Each name learns a colour lookup table (bins the box's centre has and the rest of the frame lacks), a size and a 12×12 grey template. Every step, `s.see(name)` / `s.all(name)` return blobs with velocity. `s.me()` falls back to the named player. A new box that agrees with the tracker blends in; one that disagrees replaces the old one. |
| Program | `use_skills` | `kernels.S.toward/away/steer/aim/both` | Command lines built from targets and the brief's movement keys. The coach is told about them in the CODE docs. |
| Test | `use_code_gate` | `core._dry_run`, `core._poll_coach` | New CODE is run on the last ~3 s of recorded perception states (8 states, every other step). Two crashes, or output the harness would refuse, means rejection, and the coach is told why. A young (< 30 s), error-free coach CODE is not replaced by the next CODE. |
| Measure | `use_judge` | `judge.py`, `core._judge_tick/_judge_offer` | Score readings (coach SCORE plus the trusted sensor) are credited to the controller in play. Its mark is its best score in per-attempt games, or confirmed rise per minute where the score adds up. A new coach controller gets a trial (40 s, or one attempt), then stays only if its mark ≥ 0.9 × the previous one; otherwise the previous one comes back. A record run still climbing is not interrupted (≤ 45 s). Misreads 5× off the median need confirmation. Replaces ctl_hold, the rate tournament and the epoch contest outside survival games. |
| Act | `use_move_queue` | `turnq.py` | In turn mode, a multi-move ACT plays one move at a time on a settled screen; a move that changed nothing or a scene change stops the plan, and the coach is asked at once. |

Also on: the score sensor (3 server slots). The epoch contest is off.

## 3. What has been tested (all CPU, none with the real model)

- **`runs/check_v15.py`** (all pass):
  - card parsing: clean, messy and broken replies;
  - the card fixes the "Tap to fly through the gaps between pipes" gate;
  - judge marks; the misread filter on the lab 6 T-Rex sequence;
  - in-agent trial and revert;
  - dry-run rejection; young-code protection;
  - skills output;
  - prompt unchanged with the switches off;
  - a whole-agent run on a simulated dodge-and-collect game with a stand-in coach: 0 step errors, best 7 coins.
- **`runs/check_looks.py`** (synthetic scene):
  - player found in 60 of 60 frames, against 0 of 60 for the largest-green-blob search;
  - all 4 enemies found;
  - a box drawn 8 s late still works;
  - 3.1 ms per step.
- **`runs/check_move_queue.py`:** goals 6 → 12 on a simulated grid game.
- **Local real-browser smoke test** (`runs/v15_smoke/`, stand-in model server, 3 sample games blind, 1.5 min each):
  - no step errors;
  - the move queue ran on Blarglike;
  - the code gate fired;
  - step timing the same as v14.

  The stand-in server's replies are scripted, so the scores mean nothing.
- **NOT TESTED:**
  - the real model: does it fill the card JSON, give good OBJECTS boxes, use the skills, list several moves?
  - real jam games beyond the 3 samples;
  - the 3-slot server under card, sensor, coach and actor load.

## 4. What I want from you

Read in this order:
1. `card.py`, `looks.py`, `judge.py`, `turnq.py`
2. the new parts of `core.py`: search `_card_tick`, `_judge_tick`, `_judge_offer`, `_dry_run`, `code gate`, `looks`, `mq`
3. the `S` skills in `kernels.py`
4. the prompt changes in `coach.py`: `_OBJECTS`, `_LOOKS_API`, `_SKILLS_API`, `build_system`

Then answer:

**A. Failure list.** Every way v15 can score *lower* than v14 on an unseen game, ranked by expected damage (how many of 16 hidden games, times how much).

For each:
- the scenario (game type, what happens);
- the exact code path (file:function and the line or condition);
- MEASURED / GUESS / NOT TESTED;
- a concrete fix, and a CPU test that would catch it.

Cover at least:
- **Judge:**
  - bad credit: readings that arrive late, from the coach's old screenshot, credited to a newer controller;
  - wrong mode: per-attempt vs rate, decided from one reset;
  - minimize games;
  - games with no score reading at all;
  - a trial that reverts to a controller that was only lucky;
  - interaction with the survival tournament (`_att_on`), `_stick` and board kernels.
- **Looks:**
  - same-coloured objects (player and enemies share a palette);
  - animated sprites; camera scrolling; tiny sprites (< 20 px);
  - the coach boxing the wrong thing or using the wrong grid;
  - frames where the content box changes (`vis.content_box`, `g.box_view`).
- **Card:**
  - a wrong `turn_based` (a real-time game switched into waiting for the coach);
  - wrong start keys put first;
  - a re-gated prompt that drops a needed tactic line;
  - the card arriving after the first coach request.
- **Code gate:**
  - a good controller rejected because the recorded frames were menus or a death screen;
  - young-code protection blocking a needed fix;
  - deepcopy cost.
- **Skills:**
  - games where the brief's movement keys are empty or wrong;
  - mouse-only games;
  - `both()` merging conflicting holds.
- **Move queue:**
  - real-time games the card wrongly calls turn-based;
  - camera-follow games where every move changes the screen a lot.
- **Load:**
  - 3 server slots shared by coach, actor, sensor and card;
  - does anything add latency to the coach's first reply?

**B. Bugs.** Actual bugs you can point to in the code (wrong conditions, off-by-one, state not reset per game, exceptions swallowed, threads). Quote the line.

**C. Lab 7 review.** `notebooks/lab7-v15.ipynb`:
- arms: v15, v14, v15 again, v14 again;
- games: 8 pool games with no fitting kernel, plus asteroid_capitalist, blarglike and off_line played blind;
- 5 min each, about 4.4 GPU hours.

Is this the right test? What log lines should we read to see whether each new part worked with the real model? Write the exact things to grep for and the pass/fail thresholds.

**D. Missing pieces.** What would a top-1% generalist agent have that v15 still lacks? Only ideas that would help on games nobody has seen. Give each with expected gain and cost.

Rules:
- Cite file:function for every claim.
- Mark everything MEASURED / GUESS / NOT TESTED.
- Don't propose classic-game-specific code.
- Be concrete; we will act on your list directly.
