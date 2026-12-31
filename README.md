# Generalist Gaming Agent (Kaggle)

Goal: beat the public leaderboard top score of 0.588. One submission per day.

## Folders

| Folder | What is in it |
|---|---|
| `submissions/` | Notebooks that were submitted; the number in the name is the public LB score |
| `drafts/` | Notebooks that were never scored |
| `experiments/` | Lab notebooks, base notebooks for tests, `run_requests/` (Kaggle GPU test requests req_N) |
| `logs/` | Kaggle logs of submissions and labs; `logs/v19/` = v19 GPU tests (reqN.log + reqN_lab_runs/) |
| `docs/` | Competition rules and scoring, TO_AGENT.md, Forge file list |
| `handoff/` | Work for outside reviewers: `prompts/`, `reviews/` (their answers and designs), `zips/` (packages, `make_zip.py` writes here), `v19_block1/` (v19 block 1 report and GPU ledger), `kaggle_templates/` |
| `kestrel/` | Agent source (`agent/`), notebook builder, local evaluation tools (`local_eval/`), checks (`runs/`) |
| `ref_workbooks/` | Public reference notebooks |
| `raju_claude/` | Daily updates of the v14/v16 line (one file per day) |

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
| v13 (= v13-safe) | 0.374 | v13 with sensor and contest off, 2 server slots: score fix, tactic gate, kernel trial |
| v14 (teammate) | 0.356 | v13-safe + 10 fixes (menu/late code, error decay, show source, brief words, quick restart, calm guard, units fix, wide gate) |
| v16 (teammate) | 0.352 | v14 + coach memory, table of tried programs, cut-off guard, honest eyes (player named only with evidence). Not the v16 of `handoff/`. See `raju_claude/` |
| v19 candidate | 0.327 | v14b settings (v14 line, v15/v19 switches off) + link ban + 2048 crash fix; the only build with 3 server slots (all others 2) |
| v15 architecture | candidate (experiments/v15-architecture.ipynb) | game card, named-object tracker (looks), skills, code gate (dry run), judge (measured trials), move queue, score sensor; 3 slots. Lab 7 first |

All 10 Kestrel scores: mean 0.352, sd 0.025. A public study of the same design family (63 submissions) found mean 0.360, sd 0.019 and no version measurably better: one submission cannot rank changes smaller than ~0.05.

## Labs (pool mean over 12 games, 5 min each)

| Lab | Result |
|---|---|
| lab1 | v5.1 0.152, v8 0.149 |
| lab2 | base 0.185, fast 0.173, nocode 0.119, noactor 0.128 |
| lab3 | v10 fixes on: base 0.164, new2 0.210 (avg 0.187); off: old 0.217, old2 0.156 (avg 0.186). T-Rex 0.14 vs 0.05 (jump kernel works); Hextris swing 0.03 vs 0.44 is first-look luck |
| lab4 | v11: base 0.251, v11b 0.224 (avg 0.238); v10: 0.148, v10b 0.201 (avg 0.174). Tetris 0.86 vs 0.03; without Tetris 0.181 vs 0.188 (equal) |
| lab5 | v12: base 0.291, v12b 0.217 (avg 0.254); v11: 0.191, 0.217 (avg 0.204). 2048 0.71 vs 0.42; weak everywhere: flappy, hextris, pacman, T-Rex, A Dark Room, pong (<0.15) |
| lab6 | v13 full 0.249, no contest 0.216, v13-safe 0.269, v12 0.265 (logs/lab6-v13.log) |
| lab7 | v15 vs v14, each twice, on 8 kernel-free pool games + 3 sample games blind (experiments/lab7-v15.ipynb): pending |
| v19 req_1 (GPU) | Final A (simple lane) 0.198 vs v14b 0.212 on 5 games, 5 min |
| v19 req_2 (CPU) | basics without model 0.097 vs 0.107 on 14 games |
| v19 req_3 (GPU) | marks (numbered boxes) vs v14b: blarglike 0.001 vs 0.003, klondike 0.000 vs 0.019; then hung on fair_mines (not a practice game; run_eval never exited) until cancelled at ~8 h |

Run-to-run noise: labs 3-5 had arms with identical settings; identical code differs by 0.03-0.07 in pool mean and up to 0.6 on one game.
