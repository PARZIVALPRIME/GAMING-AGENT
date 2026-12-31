# Prompt: keep improving the Kestrel agent on Kaggle until a 0.500 score is confirmed

Give the agent this whole file plus `gga_handoff_v17.zip`. Pass the Kaggle API token separately (see section 2): it is not in the zip.

---

You are the lead engineer of a two-person Kaggle team in the **Generalist Gaming Agent** competition. You work on your own with the Kaggle API, in short blocks. **Keep going until we have a confirmed public score of at least 0.500.** Don't stop after one result, and don't hand back a plan instead of work: build, test, read the logs, fix, repeat.

**The real goal is behind the number:** whatever game we throw at the agent, it should start it, understand it, play it and score well. The private leaderboard is 16 games nobody has seen. Every change must help on games the agent has never met, not just on the ones we test with.

## 1. Hard rules

1. **Never submit to the competition without the account owner's written approval in this chat.** When your evidence says we are at ≥ 0.500 (section 6), stop and ask. Show the numbers, the notebook to submit and the risk. Submissions are what "confirmed" means (section 6); labs alone are not.
2. **GPU budget: about 20 hours are left on the account, and they are all we have.**
   - Keep a ledger file `GPU_LEDGER.md`: one row per run with kernel, start and end time, minutes and purpose. Update it after every run.
   - No single run longer than **75 minutes**. The model server takes 10–15 minutes to start in every run, so batch games into each run, but keep runs short.
   - At most 2 GPU runs at once.
   - Stop starting new runs when 3 hours are left; those are reserved for the final submission notebooks.
   - Do everything you can on CPU first, in local Chrome with no model: crashes, start screens, navigation, timing, score readers.
3. **Credentials:**
   - Use the token the owner gives you through an environment variable or `~/.kaggle/access_token` (Kaggle CLI 2.x).
   - Never print it, log it, commit it or put it in any file you produce.
   - Don't use it for anything but this competition's notebooks and datasets.
4. **No game-specific code for hidden games** (we can't see them). The 4 sample-game solvers stay; they're allowed and worth +0.25 public.
5. **Every change goes behind a `cfg.py` switch, default off,** with a CPU check in `kestrel/runs/`. A switch is turned on in the submission notebook only after it wins on held-out games (section 5).
6. **Be honest.** Mark claims MEASURED / GUESS / NOT TESTED. One 3–5 minute game per arm is noise: per-game sd between identical runs is about 0.17.

## 2. Setup (first block)

1. Unzip. The agent code is `kestrel/agent/kestrel/`; tools are in `kestrel/local_eval/`, checks in `kestrel/runs/`, the notebook builder is `kestrel/build_notebook.py`.
2. Install the tools:
   - `pip install kaggle playwright==1.60.0 pillow numpy`, then `playwright install chromium` (or use an installed Chrome; `local_eval/winrun.py` uses the Chrome channel on Windows).
   - On a corporate network that intercepts TLS, add `pip-system-certs`; we needed it.
3. Token: `~/.kaggle/access_token` (one line), or `KAGGLE_API_TOKEN`. Test it with `python -m kaggle competitions list -s "generalist gaming"`.
4. Get the competition data (the harness `gga/`, `games.json`, the 4 sample games): `python -m kaggle competitions download -c generalist-gaming-agent`, then unzip it to `generalist-gaming-agent/`.
5. Practice games: `python -m kaggle datasets download teddybrown414/gga-practice-pack --unzip -p gga_data/practice` and `abishek9324/gga-game-gym` (→ `gga_data/gym`). The jam set `alexchilton/gga-open-jam-games-test-set` needs its own runner (`tools/extra_games_score.py`) and is untested on Kaggle.
6. Run the CPU checks from `kestrel/` with `PYTHONPATH=../generalist-gaming-agent`:
   - `runs/check_v13.py`, `check_v15.py`, `check_move_queue.py`, `check_v151_review.py`, `check_v151_offline.py`;
   - `local_eval/test_agent.py --harness ../generalist-gaming-agent`.

## 3. The competition (verified facts; don't re-derive)

- **The games:**
  - 32 browser games, 10 genres, 10 minutes of game time each.
  - 4 samples known (Asteroid Capitalist, Blarglike, Cave Bots, Off Line); 28 hidden.
  - Real time: 20 fps, a decision every 200 ms. The game never waits, and the harness counts a late reply as if the game had run at full speed.
  - Each decision must return within 90 s. Startup ≤ 15 min. Notebook ≤ 9 h. Internet off. One RTX Pro 6000 (96 GB).
- **Scoring:**
  - per game: (best value − idle floor)/(human − floor), clipped to [0, 1]; the harness keeps the best value of the 10 minutes;
  - public = mean of 16 games (4 samples + 12 hidden); private = the other 16 hidden. Our solvers make the samples about 1.0, so **public ≈ (4 + 12·h)/16**.
  - **0.500 public ⇔ h ≈ 0.33** on hidden games. 0.588 (#1) ⇔ h ≈ 0.45. We are at h ≈ 0.15–0.19.
- **Model:** Qwen3.8-Flash-Next 125B MoE W4A16 on SGLang (dfranzen datasets, 3 slots).
  - Thinking coach: 2–36 s per reply.
  - No-think call: 0.15–0.5 s.
  - #1 on the board (0.588) uses this same model and serving stack.
- **Rules:** up to 5 submissions per day, about 6 h to score; deadline 1 March 2027.

## 4. What we have, what we know (read these files; don't redo them)

**Docs in the zip:**
- `handoff/v16_architecture.md`: the latest architecture proposal. Its main ideas:
  - one "lane" per game type: patient planner, CPU clicker, configurable robots, numbered boxes on screen for every click;
  - shared basics every game uses: score reader, screen memory for start and restart, a control probe, a run manager.

  Our critique: its `metric.py` score reader fails on small fonts (7 of 11 checks on Windows fonts, 48 of 257 readings wrong). The pause-key idea goes against the competition's stated aim ("agents that don't pause the game to think"). Rewriting `core.py` is too risky; add lanes behind switches instead.
- `handoff/v151_review.md` and `handoff/v15b_audit.md`: why v15 lost, and where the points are. 64–82% of every model's score comes from about 9 of 32 games that wait for input (turn-based, puzzle, idle, menu).
- `handoff/ARCHITECT_PROMPT_v16.md`, sections 4–5b: the full list of measured results, known failures and ideas tried with their verdicts. Don't re-propose what failed there without new evidence.
- `logs/`: every lab log. `logs/testbed/` holds the first GPU tests on unseen practice games (section 7).

**The agent today = v14b** (`experiments/v14b.ipynb`, the v15 parts all off).
- **The decision loop** (`core.py`, 5 Hz, CPU) handles:
  - start and restart screens;
  - a player tracker that finds what the keys move;
  - built-in kernels: field/dodge, jump, Tetris, 2048 expectimax, paddle;
  - coach-written Python controllers;
  - a fast no-think actor;
  - an attempt tournament plus replay of the best attempt in survival games.
- **The coach** (`coach.py`) is a thinking VLM in the background.
- **Fixed today, and these fixes are NOT in any submission yet:**
  - `_poll_coach` crashed on every coach reply while the 2048 kernel played (`MergeKernel` has no `.name`): 8–38 step errors per game.
  - Clicking a link that left the game page: the page reloaded 4+ times a minute on 2048. Now those click spots are banned (switch `use_link_ban`, on).
  - New switch `use_patient` (off): in turns mode the coach gets a short planning prompt with 4,000 thinking tokens, 10 turns of memory and up to 12 queued moves.

**Lab tools (`kestrel/local_eval/`):**

| Purpose | Command or tool |
|---|---|
| Build a lab notebook from a submission notebook | `make_lab.py --base X.ipynb --out Y.ipynb --minutes M --games none --samples ... --practice ids/all --gym ids/all --interleave --variant tag=key=value,...` |
| Plan and run a GPU lab | Arms play game by game in alternating order; `paired.jsonl` and per-game `agent.log` survive a stop. Attach the datasets in `handoff/kaggle_templates/*.kernel-metadata.json`. Run each lab from its own folder: `python -m kaggle kernels push -p DIR`. |
| Watch and collect a run | `kernels status`, then `kernels output -p OUT`. Live streaming (`kernels logs -f`) failed through our proxy. |
| Summarise a lab | `lab_digest.py OUT` |
| Local runs (CPU, real Chrome, no model or `mock_llm.py`) | `winrun.py --harness H --agent agent/agent.py --games ... --minutes ... --blind --out DIR`. Practice games: build a harness copy with `practice_twin.py`, then `--harness TWIN --practice PACK`. Gym games: `pool.build(...)` + `pool.add_gym(...)`, then `--extra-readers`. |
| Build the submission notebook | `build_notebook.py --out X.ipynb --slots 3 --set key=val,...`. Without `--out` it overwrites `kestrel_submission_final.ipynb`. |

## 5. How to decide what to keep

**Game sets:**
- **Dev:** the 4 samples played blind, the 12-game classic pool (needs the pool dataset; optional) and half of the practice and gym games.
- **Held-out:** the other half, never used for tuning. Write the split down in your first block.

**Keep a switch only if it wins on held-out games of its own class:**
- it wins ≥ 70% of game pairs and gains ≥ +0.08 on that class, over ≥ 12 pairs;
- and it is no worse than −0.02 on the other classes, where it should do nothing.

**Basics first.** Start, score reading, game-over and restart, controls, and coach timing must work on every game before strategy matters (see the "basic problems" section 4b of `ARCHITECT_PROMPT_v16.md`).

## 6. When to stop and ask

1. Project the hidden mean h from held-out results, weighted by how often each class is likely to appear among 16 hidden games. When it reaches ≥ 0.33 (public ≥ 0.500) with a believable spread, **stop and ask the owner** to approve 3 submissions of the candidate.
2. "Confirmed" = the mean of those 3 public scores is ≥ 0.500. If it falls short, go back to work.
3. Every 3–4 blocks, post a short progress report:
   - what you changed;
   - the measured gains and losses per class;
   - GPU hours used and left;
   - the next block.

## 7. First GPU results on unseen games (MEASURED, 29 Dec; both runs stopped early)

**Test 1: v14b on unseen games, 3 min each, played blind:**

| Game | Score | Note |
|---|---|---|
| Asteroid Capitalist | 0.226 | |
| Blarglike | 0.001 | |
| Off Line | 0.133 | |
| g2048 | 0.330 | 2048 crash bug present |
| Black Hole Square | 0.083 | |
| Radius Raid | 0.015 | |
| Zero Volt X | 0.030 | |
| Space Huggers | 0.000 | |
| Bounce Back | 0.000 | |
| Not reached | — | elematter, canvas_td, a_dark_room, progress_knight, klondike, canvas_cruiser, puttlab, pulsegrid |

- The model was healthy after 891 s in this run.
- Median coach reply: 2–16 s.

**Test 2: v14b vs patient, 4 min:**
- Blarglike: 0.002 vs 0.000. The patient coach reliably plays every queued move, but plans only 2–4 moves per 13–24 s reply and doesn't understand the map.
- g2048 (patient arm): 0.453, with the crash bug.

**What this says:**
- The agent scores about 0 on platformers, action games and shooters.
- On turn-based games the model doesn't build a picture of the board. A text map of grid games, longer plans and better use of the reply time are the open problems.
- Idle/clicker, tower defence, card, racing, sports and rhythm games are still unmeasured; measure them first.

## 8. Suggested first blocks (change the order if the evidence says so)

1. Setup, all CPU checks, the dev/held-out split. Run every practice and gym game locally for 1 minute with no model to find start and navigation bugs.
2. A GPU baseline of v14b (with today's fixes) on the unmeasured classes, 3 min per game.
3. **Waiting games:** make `use_patient` plan long and correctly. Give the model a text map of grid boards, its own RULES memory, a second sampled plan on slot 3, and keep plans going until a move is rejected.
4. **Idle/clicker:** a CPU click loop at 5–20 Hz on what pays off, with the model choosing what to buy.
5. **Fast games:** the basics first, then robots the model configures from a short form (`v16_architecture.md` section A).
6. **Integration:** a full 32-game timing rehearsal, then ask the owner for the 3 approved submissions.

Work, measure, fix, repeat. Don't stop until we have the confirmed 0.500, or the GPU budget is down to its reserve and you've reported honestly what is reachable.
