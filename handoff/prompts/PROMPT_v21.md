# Prompt v21 for Claude: from v20 (h ~0.20) to first place (beat 0.588)

This is round two. In round one you delivered v20 (`gga_v20/` in this zip). It was honest, careful work, and the
lab you built is the best tool this project has. But it predicts h ~0.20, about 0.38-0.40 public. The target has
not moved: beat 0.588, i.e. a hidden-game mean h of ~0.45 or more. This round is about closing that gap, and you
keep working until the evidence says you have closed it, or until you can show exactly what blocks it.

`BREAKTHROUGH_PROMPT_v20.md` (also in the zip) holds all facts, history and measured results up to v20. Do not
re-derive them; this prompt only adds what is new.

## 0. What changed since round one (read this first)

1. **The owner can now run things for you on Kaggle, with a GPU.** Nothing is off the table for compute time: up
   to a full 9-hour GPU session (RTX Pro 6000, 96 GB) or CPU sessions, with the real model, the practice packs,
   internet-on notebooks for data collection or training, whatever the breakthrough needs. The rule: ask only for
   what you truly need, and batch it. Each request is one notebook (or a very small set) that the owner runs once
   and returns the outputs and logs of. Write it so it cannot waste the run: per-run timeouts, progress printed
   as it goes, results written incrementally, a decision rule for each measurement written in advance. You may
   make several requests over the round, but each one must be worth a day.
2. **Facts from the rules that open doors** (`docs/RULES AND OVERVIEW.txt`):
   - "The games themselves are repeatable: the same actions at the same moments give the same score."
     The games are deterministic. A good attempt can be replayed frame-exactly after a restart and then extended:
     search over attempts is far more powerful than anyone has used it.
   - "Freely & publicly available external data is allowed, including pre-trained models" (section 6). You may
     attach any public model or dataset, and you may train your own models offline on public data (for example
     on hundreds of public js13k / jam games, the practice and gym packs, public game footage) in Kaggle notebooks
     with internet, publish the weights as a dataset, and load them in the submission. The winning code and
     weights must be open-sourceable (MIT) and must not use hand labels of the test games (rule 6/7b).
   - The GPU has 96 GB. The current model takes most of it at MEMFRAC 0.94; a smaller memory fraction or a
     second, smaller model (an OCR model, a detector, a small policy) is a legitimate trade-off to consider.
3. **We checked your v20 delivery on the owner's Windows machine:**
   - `tests/run_tests.py`: 11/11 pass. But full-loop timing was p50 46 ms, p95 83 ms, max 259 ms per step (your
     sandbox: p50 13, p95 19). The step budget is ~85 ms to make the next grid point. Assume a slow CPU on Kaggle.
   - The lab runs (`lab.py --probe bullet_storm` loads and reads the game, Node 24).
   - The notebook embeds the exact v12 `kestrel/` and `solvers/` plus `atlas/` and a new `agent.py`.

## 1. Where v20 stands, and why it is not enough

Strong: the deterministic browserless lab; the finding that a meter, not a player, is the missing piece (with the
true score the bandit reached 0.86 of the best raw score vs 0.58 for v12); safe construction over exact v12.

Not enough:
1. h ~0.20 predicted. Target ~0.45.
2. The gain rests on model score readings that were never measured. With the model-free meter Atlas was only
   level with v12 (brick_breaker 6825 -> 2320).
3. ~40% of games (turn-based puzzles, cards/board, roguelikes, level platformers, precise clicking) unchanged.
4. The lab covers ~25 of 79 pack games and none of the DOM / turn-based ones (2048, Klondike, A Dark Room,
   Progress Knight): the families that matter most for the gap are unmeasured.
5. Evidence: 12 games, one seed, mostly shooters and dodgers.

## 2. How to work this round: a loop, not a report

Repeat until the exit condition holds:

1. **Predict.** Keep a live table: game family -> share of hidden games -> current measured share-of-best or
   normalised score in the lab -> target -> the mechanism that gets there. Its weighted total is your current h.
2. **Pick the biggest gap** in that table (largest share x missing score), not the most interesting idea.
3. **Build the smallest thing that moves it**, as an arm or a module that the meter can keep or drop.
4. **Measure it in the lab** on games it was not tuned on (hold out at least a third of each family), several
   seeds where a game is random, 10-minute episodes when the rate of gain matters.
5. **Update the table**, commit the result to `results/` with the command that produced it, and go back to 1.

Whenever a question can only be answered with the real model or the real browser, write a GPU request (section
0.1) and continue with other gaps while you wait; do not block on it.

Exit condition: the table, backed by lab numbers (and GPU numbers where the model matters), predicts h >= 0.45
with a stated uncertainty, and the notebook built from it passes every offline check. If the budget (USD 200)
runs low first, stop at a clean state: everything working, the table honest, the next three steps written down.

## 3. Think bigger than the last round

You know the game-AI literature and the world's games. Use all of it. Some directions, as provocations, not
instructions:

- **Determinism + free restarts = search.** Go-Explore style: remember states reached (by attempt prefix of
  inputs), return to the most promising one by replaying inputs, explore from there. Keep the best attempt,
  extend it. The score counts only the best value, so this turns 10 minutes into a search budget.
- **A meter that needs no model**: locate the score by what changes like a counter, learn its glyphs online (or
  use a small public OCR/digit model attached as a dataset), read the number; survival time, level and novelty
  where no score shows. Measure accuracy against the readers' truth on every lab game that shows a score.
- **Train offline, play online.** Public game corpora (js13k archives, itch.io jam games with source, the packs)
  let you train on hundreds of games in Kaggle: a digit/HUD reader, a "what moves with my keys" detector, a
  genre classifier from brief + first frames, a small policy or value model across genres, a menu/button finder.
  Anything trained on public games and shipped as weights is allowed.
- **Players for the families at zero**: grid/turn games (read the grid, plan on CPU: Sokoban-like, sliding,
  minesweeper-like, match-3, 2048 variants, roguelike grids); cards and drag games (read ranks and suits, plan
  legal moves, drag precisely); runners/platformers/flappy (obstacle-aware, jump timing learned from deaths);
  shooters/dodgers (dodge predicted motion, aim with lead). Each is an arm; the meter decides.
- **The model as a planner and programmer for the games that wait**: it can think for 30 s in a turn-based game
  without cost; let it plan several moves, write and repair code players, verified by the meter.
- **Use the whole GPU**: parallel requests, a second small model, batched reads.
- Something we have not thought of. The person at 0.588 found something; find it, or something better.

## 4. Safety rules that stay (they cost nothing and prevent zeros)

- The step path stays fast on a slow CPU: measure p95 with an artificial slowdown and keep a clear margin below
  85 ms. Heavy work goes to background threads or the GPU.
- Never cost v12's strong games: solvers, Tetris/2048/paddle kernels, start step, fast clicking.
- Any error falls back to the plain v12 behaviour.
- Model calls are asynchronous and have a fallback; say how each one is verified.
- 2 server slots unless a measurement shows more helps; v12 serving cells unless a measured change beats them.

## 5. Lab coverage you need

- Make the DOM / turn-based games run in the lab (2048, Klondike, A Dark Room, Progress Knight and similar), or
  build a second lab path for them (e.g. a headless browser request to the owner if Node cannot host them).
- Run as many of the 79 pack games as possible, plus the 12 pool classics. Report share-of-best per game over
  30+ games, held-out games marked.

## 6. Deliverables

`gga_v21/` with: the agent (agent3 or a new agent2 version), the lab with its new games, tests, the built
submission notebook, `requests/` (every GPU/CPU notebook you want the owner to run, each with a one-paragraph
README: what it measures, how long it runs, what decision it drives), `results/` for every number you quote, and
`handoff/reviews/v21_report.md` with:
- the family table (share, measured now, target, mechanism) and its weighted h, with uncertainty;
- meter accuracy per game; per-game lab results over 30+ games (held-out marked, seeds);
- what is verified, how, and what is not; the risks for the first real submission;
- if h >= 0.45 is not yet reached: the exact remaining gap by family and the plan to close it.
