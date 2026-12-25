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
| v11 blocks + ctl hold | candidate (experiments/v11-blocks-hold.ipynb) | Tetris kernel (local: 0.03 -> 0.195 in 90 s), keeps a controller while score rises |

## Labs (pool mean over 12 games, 5 min each)

| Lab | Result |
|---|---|
| lab1 | v5.1 0.152, v8 0.149 |
| lab2 | base 0.185, fast 0.173, nocode 0.119, noactor 0.128 |
| lab3 | v10 fixes on: base 0.164, new2 0.210 (avg 0.187); off: old 0.217, old2 0.156 (avg 0.186). T-Rex 0.14 vs 0.05 (jump kernel works); Hextris swing 0.03 vs 0.44 is first-look luck |
| lab4 | v11 (base, v11b) vs v10 (v10, v10b): pending |

Run-to-run noise of one lab agent is about 0.03.
