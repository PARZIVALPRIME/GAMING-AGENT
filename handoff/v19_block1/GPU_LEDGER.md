# GPU ledger (Kestrel v19)

Budget at start of v19 work (30 Dec 2026): about 17-20 GPU h. Reserve: 3 h (final notebooks + rehearsal).
Rule: no request over 75 GPU min (the rehearsal may take 120); at most 2 out at once.
Estimate per request = 10 min model start + games x arms x minutes x 1.15.

## Tools available in this workspace (block 1, MEASURED)

| Tool | Available | Note |
|---|---|---|
| Python 3.12, numpy, Pillow | yes | |
| playwright / Chromium | **no** | package install is blocked here; no local browser. No local Chrome runs. |
| internet | no | |
| CPU | 1 core, 8 GB | the slow offline checks take minutes |
| `gga_handoff_v19.zip` | yes | unpacked |
| `gga_games_v19_competition.zip`, `_practice.zip`, `_gym_jam.zip` | **not supplied** | only the handoff zip was attached. The harness sources are in `harness/gga` (no game assets, no readers). CPU checks run with `PYTHONPATH=../harness`. Practice/gym games exist only on Kaggle (datasets in the run requests). |
| Recorded frames | **no** | `logs/testbed/*_r0.jsonl` hold actions and agent meta only: no images, no harness score. Gauntlet truth must come from new runs (`run_eval.py --truth`, added in v19). |

## Game split (written in block 1, before any v19 run)

Classes: WAIT (game waits for input), SLOW (moves by itself, clicks/menus drive it), FAST (real-time avatar).
Held-out games are played only at proofs.

| Class | Tuning (15) | Held-out (14) |
|---|---|---|
| WAIT | blarglike (sample, blind), g2048, klondike, fair_mines (gym) | black_hole_square, puttlab, bubble_merge (gym) |
| SLOW | a_dark_room, canvas_td | progress_knight, elematter, cavebots (sample, blind; strategy) |
| FAST | asteroid_capitalist (sample, blind), off_line (sample, blind), radius_raid, space_huggers, pulsegrid, falling_blocks (gym) | zero_volt_x, bounce_back, canvas_cruiser |
| Gym games not yet named (8) | the first 2 in alphabetical order of `games_gym.json` | the other 6 |

Rule for the 8 unnamed gym games: the alphabetical rule above is fixed now; their class is assigned from the brief
alone the first time a request prints `games_gym.json`, before any score of theirs is read.

## Requests

| # | Purpose | Games | Arms | Min/game | Est. GPU min | Status | Actual GPU min | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Decisive A/B race: Final A slow lane vs v14b (section 6 step 2) | blarglike (sample, blind), g2048, klondike, a_dark_room, canvas_td | base (v14b), finalA | 5 | 67.5 | ready, sent 30 Dec | | |
| 2 | Gauntlet without the model on the 15 tuning games, harness truth: basics vs v14b (CPU notebook, GPU off) | tuning set: 3 samples (blind) + 7 practice + 4 gym (`--gym tuning`) | base (use_llm=false), basics (use_llm=false) | 3 | **0** (about 2 h CPU wall) | ready, sent 30 Dec | | |

GPU used so far in v19: 0 min. Out: req 1 (67.5 est). Reserve 180 min untouched.
