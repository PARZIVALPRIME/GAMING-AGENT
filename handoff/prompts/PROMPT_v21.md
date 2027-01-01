# Prompt v21 for Claude: continue from v20 and take it to 0.588

You delivered v20 (`gga_v20/` in this zip: agent2 "Atlas", the browserless lab, 11 tests, the notebook, and
`gga_v20/handoff/reviews/v20_breakthrough.md`). This is the next round. `BREAKTHROUGH_PROMPT_v20.md` is also in
the zip: all facts, history and measured results from before are there; do not re-derive them.

Same limits as before: do not consume more than USD 200; nobody runs anything for you (no Kaggle, no GPU, no
submissions); you decide method, order and depth. Think like the person who holds first place.

## 1. What we checked in your v20 delivery (on the owner's Windows machine)

- `tests/run_tests.py`: 11/11 pass. But the full-loop timing here was p50 46 ms, p95 83 ms, max 259 ms per step
  (your sandbox: p50 13, p95 19). The step budget is ~85 ms to make the next grid point. Treat the Kaggle CPU as
  slow: the step path needs real headroom.
- The lab runs here: `lab.py --probe bullet_storm` loads and reads the game (Node 24).
- The notebook embeds the exact v12 `kestrel/` and `solvers/` (we diffed it) plus `atlas/` and a new `agent.py`.

## 2. Our verdict on v20 (so you know where we stand)

Best part: the lab (deterministic, no browser, no GPU) and the finding that a meter, not a player, is the
missing piece: with the true score the bandit reached 0.86 of the best raw score vs 0.58 for v12.

Why it is not enough:
1. Your own prediction is h ~0.20 (0.16-0.25), i.e. ~0.38-0.40 public. The target is h ~0.45 (0.588 public).
2. The gain rests on model score readings that nobody can measure before a submission. With the model-free meter
   Atlas was only level with v12 (brick_breaker 6825 -> 2320).
3. 40% of the games (turn-based puzzles, cards/board, roguelikes, level platformers, precise clicking) were left
   unchanged, and you wrote yourself that h = 0.45 needs them to move.
4. The lab covers ~25 of 79 pack games and none of the DOM / turn-based ones (2048, Klondike, A Dark Room,
   Progress Knight), so the families that matter most for the gap are unmeasured.
5. Evidence is 12 games, one seed each, mostly shooters and dodgers.

## 3. What this round must achieve

Turn your h ~0.20 into a design with lab evidence for h >= 0.45, or find out precisely what blocks it and solve
that. Everything score-deciding should be measurable in your lab, so the owner can trust it without a GPU.

What we think it takes (starting points, change them if you find better):

1. A meter that needs no model. Score digits are the most reliable signal in almost every game: locate the
   region whose glyphs change in a counter-like way, learn the glyphs online (digits repeat, values only grow or
   reset), read the number. Measure it against the readers' truth on every lab game that shows a score. Target:
   correct readings on most score-showing games; survival time / level / novelty where no score is shown. With a
   trustworthy model-free meter, your true-score result (0.86) becomes reachable without betting on the model.
2. Attempt-aware search. Assign arms per attempt (between deaths), not per time slot, so good attempts are never
   cut up (the brick_breaker loss). Keep the best attempt's inputs when the game is deterministic.
3. Players for the families at zero, each kept only where the meter says it pays:
   - grid/turn games (Sokoban-like, sliding, minesweeper-like, match-3, 2048 variants, roguelike grids): read the
     grid from pixels once the model or code has located it, then plan with search on CPU;
   - cards and drag games (Klondike-like): locate cards, read ranks/suits (model once per change or templates),
     plan legal moves on CPU, drag precisely;
   - runners/platformers/flappy: obstacle-aware control from pixels (player found by agency, obstacles ahead,
     jump timing learned from deaths), not fixed patterns;
   - shooters/dodgers: dodge by predicted motion, aim with lead.
   A new player is just another arm; the bandit keeps it only where it pays.
4. Lab coverage: make the DOM / turn-based games run (2048, Klondike, A Dark Room, Progress Knight and similar),
   and run as many of the 79 pack games as possible. Report share-of-best per game over 30+ games, with a
   held-out subset you never tuned on. More seeds where a game is random.
5. Safety: the step path must stay fast on a slow CPU (measure p95 with a CPU slowdown, keep a clear margin below
   85 ms), Atlas must never cost v12's strong games (kernels, solvers, start step), and any error must fall back.
6. Model use only where code cannot do it (reading a card rank, finding a board, a menu text), asynchronous, with
   a fallback. Say for each use how it is verified without the model.

## 4. Deliverables

`gga_v21/` with the agent (new version of agent2 or agent3), the lab with the new games, the tests, the built
notebook (v12 serving cells unchanged, 2 slots), `results/` for every number you quote, and
`handoff/reviews/v21_report.md`: the meter accuracy table, per-game lab results (30+ games, held-out marked),
the predicted h per family now backed by lab numbers, what is verified and what is not, and the risks for the
first real submission. If h = 0.45 still looks out of reach, say what would close the gap and how far you got.
