# Kestrel v19 - report after block 1 (30 Dec 2026)

GPU used: 0 min. Out: request 1 (GPU, est. 67.5 min) and request 2 (CPU only, 0 GPU min). Reserve: 180 min untouched.

## CPU robustness gauntlet (runs/check_gauntlet.py --quick; 6 stand-in games, 40 s each; Final A uses a stand-in
## model that answers after 0.6 s (no-think) / 3 s / 8 s (thinking) of game time: it tests the plumbing, not the model)

| Item | v14b | basics, no model | Final A (basics + simple lane) |
|---|---|---|---|
| First play, 3-screen menu (PLAY among SETTINGS/CREDITS/QUIT, difficulty, tutorial OK) | 20.4 s (random clicks) | not reached in 40 s | **5.4 s** |
| Start/restart inputs sent into live play, 6 games | 29 | 5 (first seconds of games that start in play) | **0** |
| Re-entry after game over (dodge game, click to retry) | 3.0-3.2 s | **1.8 s x3** | 1.4 / 2.8 / 2.8 s |
| Inputs during loading bar + countdown | 6 | 1 | 1 (countdown digit) |
| Accidental pause resumed after | 3.0 s | **1.8 s** | 1.0-4.6 s re-entries |
| Drags sent to a click puzzle | 0 | 0 | 0 (4 dropped from plans) |
| Link ("MORE GAMES") navigations | 2 | 3 (ban zone widened after this run) | **0** |
| Idle clicker, best coins in 40 s | 13 | 16 | **191** (CPU loop clicks at 6 Hz) |
| Step errors (3 undecodable frames injected) | 0 after the bad-frame fix | 0 | 0 |
| Watchdog, brief keys that do nothing | - | fired at 20 s | - |
| Step time p99 / max on this box (about 8x slower than Kaggle) | 84-172 / 88-174 ms | 58-100 / 76-152 ms | p50 18-31 ms, p99 90 ms |

Score parsing (unit): 9 formats read right ("600 155" never joined, "1,250/2,000", "12m", "x3", "$1.2K", "1:23" ...),
4 non-scores refused (mph, lives, HI 9000, ?); a 10x misread is never accepted.

## Honest status against the stop conditions

| Gate | Final A | Final B |
|---|---|---|
| Built | basics + simple lane: yes (CPU-checked) | WAIT lane (grid.py + wm.py), SLOW build order, physics planner: **not built** |
| Beats v14b on held-out (projected h >= v14b + 0.08) | not measured: request 1 is the first race (tuning games) | - |
| Rehearsal (29 games, 0 crashes, on-time >= 99%) | not run | - |
| Gauntlet on real games | CPU stand-ins pass most items; real-game numbers come from requests 1-2 | - |

## Next block (while requests 1 and 2 run)
1. Final B's WAIT lane: grid.py (lattice + legend), wm.py wired (rules as code, verified, searched).
2. Numbered marks (Set-of-Mark) for the lane's clicks; first-play on the CPU-only path (button blobs via xgraph).
3. Read results 1 and 2 with gauntlet_digest.py and lab_digest.py; record verdicts; plan request 3 (second race
   round + fair_mines) per the pre-registered rules in REQUEST.md.

Regression (all v19 switches off): check_v13, check_move_queue, check_scoretrack, check_v15, check_v151_review,
check_xgraph, local_eval/test_agent.py all pass; build_notebook.py --check passes; base CONFIG equals v14b's.
After the gauntlet run above: game-over screens are read by the lane 1.2 s after play stops (dodge re-entry
5.0 -> 2.8 s), and the link-ban zone was widened; both are in requests 1-2.
