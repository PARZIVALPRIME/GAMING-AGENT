# Prompt: honest audit of v15. Can it reach 0.450, and what are we missing?

Copy everything below the line into Claude together with the zip `gga_handoff_v15b.zip`.

---

You are auditing our entry for the Kaggle "Generalist Gaming Agent" competition. **Read every file in the zip that matters before answering.** Be honest: if our approach cannot reach the target, say so and say what would. We would rather hear "this will not work" now than after another week.

**Target: public leaderboard 0.450.** That means about **0.27 average on the hidden games**: public = (4 sample games at about 1.0 + 12 hidden games) / 16. We are at about 0.17–0.19 on hidden games today.

## 1. Facts (measured; don't re-derive)

- **The game:**
  - 32 unseen browser games, 10 minutes each, played from pixels and a text brief.
  - The game never pauses: a decision point every 200 ms.
  - Score per game = (best value − idle floor) / (human − floor), clipped to [0, 1].
  - The private leaderboard = 16 hidden games, no sample games.
  - Deadline 1 March 2027. We can afford 1 submission per day. Final rank = the better of 2 chosen submissions.
- **Our leaderboard results:** v1 0.352, v2 0.328, v3 0.318, v5.1 0.386, v7 0.352, v8 0.333, v11 0.332, v12 0.392, v13 0.374, v14 0.356.
  - Mean 0.352, sd 0.025.
  - A public study (`ref_workbooks/gga-18-versions-...`) ran the same family of agent — the Qwen3.8-Flash-Next coach, a fast actor and code controllers — 63 times: mean 0.360, sd 0.019, no version measurably better.
  - **Small changes to this design don't show on the board.** The top public score is 0.588.
- **Labs** (12 open-source classic games, 5 min each, real model): identical code differs by 0.03–0.07 in mean, and by up to 0.6 on one game.
  - The only real gains so far were game-specific kernels on their own games: Tetris 0.03 → 0.86, 2048 0.42 → 0.71.
  - On the 8 games without a matching kernel, every version scores about 0.13, close to our hidden-game estimate.
- **Lab 6** (`logs/lab6-v13.log`):
  - The coach's first reply takes a median of 16.5 s.
  - 59% of coach replies rewrite the controller code.
  - Flappy is 0 in every run.
  - The score sensor reads in 0.14–0.17 s.
- **Models on Kaggle:** our model (Qwen3.8-Flash-Next, 125B MoE, W4A16) has the best public score of any listed model (0.422). Gemma 4 variants score ≤ 0.32; the Drex decision model 0.083.

## 2. What v15 is (all ON in `notebooks/v15-architecture.ipynb`; each part has a switch in `cfg.py`)

| Part | Switch | Code |
|---|---|---|
| Game card from the brief (text-only call at t=0; its turn-based flag is used only once the screen confirms it) | `use_card` | `card.py`, `core._card_tick`, `core._turns_check` |
| Named-object tracker: the coach boxes things in OBJECTS; colour, size and template are tracked every step; `s.see` / `s.all` | `use_looks` | `looks.py`, `kernels.S.see/all/me` |
| Skills for coach code: `s.toward`, `away`, `steer`, `aim`, `both` | `use_skills` | `kernels.S` |
| Code gate: new code tried on 4 recent frames (150 ms cap); protection for young controllers that are working | `use_code_gate` | `core._try`, `core._dry_run` |
| Judge: readings credited by screenshot time; trials with evidence; the winner gets its turn; equal-count verdicts; misread filter; minimize games | `use_judge` | `judge.py`, `core._judge_tick/_judge_offer` |
| Move queue for turn-based games | `use_move_queue` | `turnq.py` |
| Score sensor (3 server slots) | `use_score_sensor` | `coach.Sensor`, `core._poll_sensor` |

- A red-team review (`handoff/v15_review.md`, `runs/check_v15_breaks.py`) found 23 suspected failures.
  - 20 are fixed.
  - 3 still report "confirmed" by design: J7 is a fixed simulation, S1 tests the agent's "empty reply keeps the input" rule, C1 bypasses the card path.
- **Rejected from the review, with evidence:**
  - Timed skill holds: 1 coin against 3 with open holds in the simulated dodge game.
  - Moving every box onto the nearest sprite: 3 coins against 6. Boxes are now only moved when they are mostly background.
- **Tests, all CPU:**
  - `runs/check_v15.py`, `check_looks.py`, `check_move_queue.py`, `check_v13.py`, `local_eval/test_agent.py`;
  - local real-browser smoke runs with a stand-in model server.
  - **Nothing in v15 has run with the real model.**
- **Lab 7** (`notebooks/lab7-v15.ipynb`, not yet run):
  - arms: v15, v15 without the judge, v14, v15 again;
  - games: 8 pool games without a fitting kernel, plus Asteroid Capitalist, Blarglike and Off Line played blind;
  - `local_eval/lab7_readout.py` prints PASS/FAIL per part.

## 3. What to read

1. `README.md`, `TO_AGENT.md`, `docs/RULES AND OVERVIEW.txt`, `harness/games.json`
2. `agent_src/kestrel/agent/kestrel/`: all of `core.py` (decision loop), `coach.py` (prompts), `kernels.py` (controllers, sandbox, skills), `card.py`, `looks.py`, `judge.py`, `turnq.py`, `brief.py`, `vis.py`, `act.py`, `cfg.py`
3. `harness/gga/` (timing, inputs, scoring)
4. `logs/lab6-v13.log` and `logs/lab5-v12-logs.txt` (what the real model actually does)
5. `handoff/v15_review.md` (the previous review) and `v14_design.md`
6. `ref_workbooks/gga-18-versions-no-clear-gain-lb-0-414.ipynb`

## 4. What I want, in this order

**A. Honest verdict (half a page).**
- Can v15, after tuning, reach a hidden mean of 0.27 (public 0.45)? Yes, no or unlikely, with your reasoning in numbers.
- If not, what kind of agent could? Be specific about why it would beat the plateau of about 0.36 that 63 public submissions hit.

**B. Issues.** Bugs and design holes still in the code: anything the previous review missed or that our fixes introduced. Quote file:function and the line.
- Rank them by expected damage to the hidden mean.
- Mark each MEASURED (you ran a check) / GUESS / NOT TESTED.
- Write a CPU check for every one you can, in the style of `runs/check_v15_breaks.py`.

**C. What we are missing.** For each piece:
- what it is, concretely (module and functions);
- why it works on games nobody has seen;
- expected gain in hidden mean, with the reasoning;
- cost in days;
- how to test it without a submission.

Consider at least the following, and add your own:
- a CPU score reader that learns digits from the sensor;
- a key/agency probe at the start;
- a fast no-thinking perception reply;
- cheap generic policies while the coach thinks;
- a death memory;
- search or planning for grid and turn-based games;
- using the 90 s decision limit and the `sequence` tool better;
- a smaller or second model;
- better use of the 10 minutes, for example exploring early and exploiting late.

**D. Plan to 0.450.**
- A ranked list of what to build next, as a two-week schedule with 1 submission and at most 1 lab (about 4.4 GPU hours) per day.
- Say which lab arms to run, the keep/drop rule for each change given the noise, and when to submit.
- If 0.450 is not reachable this way, say what is reachable and what would have to change.

**E. Lab 7.** Is `notebooks/lab7-v15.ipynb` the right next GPU run? If you'd change the arms or games, say exactly how.

## Rules

- Read the code before claiming anything about it. Cite file:function.
- MEASURED / GUESS / NOT TESTED on every claim.
- No classic-game-specific code. Every idea must help on games nobody has seen.
- Numbers over adjectives. Few big ideas over many small ones.
- If you write code, keep it behind a `cfg.py` switch, default off, with a CPU check.
