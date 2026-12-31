# Prompt: v15 lost its first real-model lab. Decide what we build next, find what's wrong, and give better ideas

Copy everything below the line into the reviewer (Claude / Copilot), together with the zip `gga_handoff_v15_1.zip`.

---

You are the lead engineer reviewing our entry for the Kaggle "Generalist Gaming Agent" competition. You have full authority to decide.
- **Read the files in the zip before answering.** Run the CPU checks if you can.
- **Be blunt.** If our direction is wrong, say so and say what to do instead. A clear "drop X, build Y" is worth more to us than a balanced list.

**Target: public leaderboard 0.450**, about **0.27 mean on the hidden games**. Public = (4 sample games at about 1.0 + 12 hidden) / 16; the private board = 16 hidden games only.
- Today we are at about 0.17–0.19 hidden (public 0.35–0.39).
- Deadline 1 March 2027. 1 submission per day; at most 1 GPU lab per day (about 4 h).

## 1. What happened since the last review (new; read `logs/lab7-v15-partial.log`)

1. **The previous audit** (`handoff/v15b_audit.md`, read it): v15 has under a 5% chance of reaching 0.45.
   - 64–82% of any model's score comes from about 9 of 32 games that a slow model can play: turn-based, puzzle, idle/clicker, menu.
   - Recommended next: a patient-player lane, a CPU clicker loop, best-of-run play, a key probe and a jam-game practice pool.
2. **Lab 7, real model, stopped early.** Asteroid Capitalist, Blarglike and Off Line, blind, 5 minutes, one run per arm:

| Game | v15 | v14 | v15 again |
|---|---|---|---|
| asteroid_capitalist | 0.160 (8% late, p50 65 ms) | **0.363** | 0.269 (p50 33 ms) |
| blarglike | 0.006 | 0.003 | 0.001 |
| off_line | 0.114 | **0.222** | (stopped) |

3. **Cause of the late decisions (MEASURED, fixed in v15.1, commit `b866358`):**
   - `looks._template_search` looped in Python, about 130 ms per colourless object per step.
   - The fix:
     - a vectorised search, giving the same answers on 40 of 40 cases;
     - a 12 ms budget per step for `warm()`, with stale results plus velocity for objects it doesn't reach;
     - a shape search when an object's colour covers most of the frame.
   - Whole-step CPU profile (`runs/prof_step.py`): old v15 p50 281 ms, v15.1 66 ms, v14 54–78 ms.
4. **Not explained by latency:** Off Line, v15 0.114 against v14 0.222, with 100% on time in both.
   - Off Line is a survival game, so the judge steps aside and the attempt tournament seats controllers.
   - The differences there are the card, looks, skills, code gate and score sensor.
   - The per-arm agent logs were lost; we don't know which part.
5. **Judge starvation (`runs/check_v15b_audit.py` N5, CONFIRMED on CPU):**
   - In a simulated 10-minute game the coach writes 30 controllers and only 8 ever play.
   - New ones wait for trials or for the winner's turn, and a newer one replaces a waiting one.
   - v14 plays the newest controller at once.
6. **The noise floor:**
   - Our 10 leaderboard scores: mean 0.352, sd 0.025.
   - The public study (63 submissions of this design family): mean 0.360, sd 0.019.
   - Labs: identical code differs by 0.03–0.07 in mean and up to 0.6 on one game.
   - **One 5-minute game per arm proves nothing on its own.**

## 2. What v15 is (each part has a switch in `cfg.py`; all on in `notebooks/v15-architecture.ipynb`)

| Part | Switch | Code |
|---|---|---|
| Game card from the brief (text-only call at t=0; turn-based only once the screen confirms it) | `use_card` | `card.py`, `core._card_tick`, `core._turns_check` |
| Named-object tracker (coach OBJECTS boxes → colour LUT + template; `s.see` / `s.all`) | `use_looks` | `looks.py`, `kernels.S` |
| Skills for coach code (`s.toward/away/steer/aim/both`) | `use_skills` | `kernels.S` |
| Code gate: new code tried on 4 recent frames; protection for young controllers | `use_code_gate` | `core._try`, `core._dry_run` |
| Judge: timeline credit, trials with evidence, winner's turn, equal-count verdicts, top-two marks (fix2) | `use_judge`, `use_judge_fix2` | `judge.py`, `core._judge_tick/_judge_offer` |
| Move queue for turn-based games | `use_move_queue` | `turnq.py` |
| Score sensor (3 server slots) | `use_score_sensor` | `coach.Sensor` |

v14, the best measured, = the same code with those switches off (lab arm `v14` in `make_lab.py`).

## 3. What to read

1. `logs/lab7-v15-partial.log`, `handoff/v15b_audit.md`, `handoff/v15_review.md`
2. `README.md`, `TO_AGENT.md`, `docs/RULES AND OVERVIEW.txt`, `harness/games.json`, `harness/gga/` (timing, inputs, scoring)
3. `agent_src/kestrel/agent/kestrel/`: `core.py` (the whole decision loop), `coach.py` (prompts and reply parsing), `kernels.py`, `looks.py`, `judge.py`, `card.py`, `turnq.py`, `brief.py`, `vis.py`, `act.py`, `cfg.py`
4. `logs/lab6-v13.log`, `logs/lab5-v12-logs.txt` (what the real model does: first reply about 16.5 s; 59% of replies rewrite the code)
5. `agent_src/kestrel/runs/` checks, plus `bench_looks.py` and `prof_step.py`; `agent_src/kestrel/local_eval/make_lab.py` (lab builder: `--samples`, `--jam`, `--variant`)
6. `ref_workbooks/gga-18-versions-no-clear-gain-lb-0-414.ipynb` (the plateau study)

## 4. What I want, in this order

**A. Decision (half a page, first).** Pick one and defend it with numbers:
1. keep v15 (v15.1) and fix it;
2. go back to v14 and add only the audit's lanes (patient player, clicker loop, best-of-run, key probe);
3. something else.

Say which v15 parts to keep, which to switch off, and which to delete. Give your probability that the chosen path reaches public 0.45.

**B. Why v15 lost.** From the code, explain the most likely reasons for the Off Line loss (0.114 vs 0.222, both on time) and the Asteroid Capitalist loss beyond latency.
- Name the parts that can make a survival game or a clicker worse: card start/restart inputs, `S.mouse`, code-gate rejections, young-code protection, sensor readings feeding the attempt tournament, the card's `gate_words` changing the coach prompt, and anything else you find.
- Rank them. Mark each MEASURED / GUESS / NOT TESTED.
- Write a CPU check that would show each one, in the style of `runs/check_v15_breaks.py`.

**C. Issues anywhere.** Bugs and design holes, including any introduced by v15.1:
- the stale-results budget in `looks.warm`;
- the `mask.mean() > 0.25` shape fallback;
- the `_dry_run` deepcopy;
- the judge's N5 starvation.

Quote file:function. Rank by expected damage to the hidden mean.

**D. Better ideas.** For each one:
- what it is, concretely (module and functions);
- why it works on unseen games;
- expected gain in hidden mean, with the arithmetic;
- cost in days;
- how to test it without a submission.

Consider the audit's lanes and go beyond them, for example:
- using the full 90 s decision limit in games that wait;
- parallel plans across the 3 server slots;
- a CPU digit reader trained from the score sensor;
- a key/agency probe;
- death memory;
- search over the `sequence` tool for grid and turn-based games;
- explore early, exploit late within the 10 minutes;
- a smaller second model for fast perception.

**E. Lab and submission plan, 14 days.**
- Each day: the lab arms, games and length; the keep/drop rule given the noise; what to submit.
- The lab must make a verdict possible. Say how many repeats or games per arm it needs to detect a +0.03 change, and how to keep the per-arm agent logs (we lost them this time).
- Use the jam set (`alexchilton/gga-open-jam-games-test-set`, `make_lab.py --jam`) if it helps.

**F. Code.** Where you are confident, write the patch:
- behind a `cfg.py` switch, default off;
- with a CPU check in `runs/`;
- complete enough to apply as-is.

## Rules

- Read the code before claiming anything about it. Cite file:function.
- Mark every claim MEASURED / GUESS / NOT TESTED.
- No game-specific code for the classic games. Every idea must help on games nobody has seen. Sample-game solvers are allowed only for the 4 public sample games.
- Numbers over adjectives. A few big ideas over many small ones.
- Honest beats encouraging: if 0.45 is out of reach, say what is reachable and what would have to change.
