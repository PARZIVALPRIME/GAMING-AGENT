# Generalist Gaming Agent (Kaggle)

Goal: beat the public leaderboard top score of 0.588. One submission per day.

## Folders

| Folder | What is in it |
|---|---|
| `submissions/` | Notebooks that were submitted; the number in the name is the public LB score |
| `drafts/` | Notebooks that were never scored |
| `experiments/` | Lab notebooks (score the agent on 12 open-source games without a submission), the next candidate, the game pool dataset zip |
| `logs/` | Kaggle logs of submissions and labs |
| `docs/` | Competition rules and scoring |
| `kestrel/` | Agent source (`agent/`), notebook builder, local evaluation tools (`local_eval/`) |
| `ref_workbooks/` | Public reference notebooks |

## Scores

| Version | Public LB | Notes |
|---|---|---|
| v01 | 0.352 | |
| v02 | 0.328 | |
| v03 | 0.318 | |
| v05.1 | **0.386** | best so far |
| v07 | 0.352 | |
| v08 | 0.333 | same pool score as v5.1 (lab 1): difference is LB noise |
| v09 hidden-only | 0.110 | measurement: skips the 4 sample games, so hidden-12 mean = 0.147 |
| v10 unstick + jump | submitted 26 Dec | pool: same mean as without the fixes, T-Rex better |
| v11 blocks + ctl hold | 0.332 | pool +0.06 (all from Tetris 0.03 -> 0.86); other 11 games unchanged |
| v11-hybrid (public Forge, gga-agent-0-429) | 0.330 | public notebook scored 0.429 for its author: LB swing of the same code ~0.10 |
| v12 board + paddle | **0.392** | new best. 2048 expectimax, working board kernels stay, paddle kernel (Pong/Breakout) |
| v13 sensor + contest | lab only (experiments/v13-sensor-contest.ipynb) | score fix, brief-gated tactics, 45 s kernel trial, score sensor (coach marks SCORE_BOX, fast lane reads it, trusted only after agreeing with the coach), 45 s controller contest on confirmed gain; server 3 slots |
| v13-safe | candidate (experiments/v13-safe.ipynb) | v13 with sensor and contest off, 2 server slots: score fix, tactic gate, kernel trial |

## Labs (pool mean over 12 games, 5 min each)

| Lab | Result |
|---|---|
| lab1 | v5.1 0.152, v8 0.149 |
| lab2 | base 0.185, fast 0.173, nocode 0.119, noactor 0.128 |
| lab3 | v10 fixes on: base 0.164, new2 0.210 (avg 0.187); off: old 0.217, old2 0.156 (avg 0.186). T-Rex 0.14 vs 0.05 (jump kernel works); Hextris swing 0.03 vs 0.44 is first-look luck |
| lab4 | v11: base 0.251, v11b 0.224 (avg 0.238); v10: 0.148, v10b 0.201 (avg 0.174). Tetris 0.86 vs 0.03; without Tetris 0.181 vs 0.188 (equal) |
| lab5 | v12: base 0.291, v12b 0.217 (avg 0.254); v11: 0.191, 0.217 (avg 0.204). 2048 0.71 vs 0.42; weak everywhere: flappy, hextris, pacman, T-Rex, A Dark Room, pong (<0.15) |
| lab6 | v13 full vs v13 without contest vs v13-safe vs v12 behaviour: pending |

Run-to-run noise of one lab agent is about 0.03.
