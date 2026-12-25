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
| v10 unstick + jump | not submitted | waiting for lab 3 |

## Labs (pool mean over 12 games, 5 min each)

| Lab | Result |
|---|---|
| lab1 | v5.1 0.152, v8 0.149 |
| lab2 | base 0.185, fast 0.173, nocode 0.119, noactor 0.128 |
| lab3 | to run: v10 with new features on (base, new2) vs off (old, old2) |

Run-to-run noise of one lab agent is about 0.03.
