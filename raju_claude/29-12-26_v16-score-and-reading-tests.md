# 29 Dec 2026: v16 scored 0.352, reading the score off the screen failed

Naming: v15, v16 and v17 here are the raju_claude line, built on v14. They are not the v15 to v18 in `kestrel/` and `handoff/`.

## Summary

- **v16 scored 0.352** (v14 0.356, v13 0.374, v12 0.392). This is inside the luck range of about 0.03, so there is no visible gain.
- **Reading the score from the picture is not reliable enough to choose programs by.** It worked in 7 of 24 games; the pass mark was 16.
- **v17 was built but not submitted**, because it depends on that reading.
- **Next idea:** give the coach more time to think, so that it writes fewer but better programs. Not started.

## v16, submitted 29 Dec 14:12 IST

Notebook: `submissions/kestrel-v16-0.352.ipynb`. It is v14 plus these switches:

| Switch | What it does |
|---|---|
| `use_long_memory` | The coach's conversation covers minutes instead of its last 3 replies |
| `use_ledger` | Table of every program tried, with its measured result |
| `use_fresh_rise` | A program is protected only if the score rose in the last 30 s |
| `use_cut_guard` | A reply cut off at the length limit no longer removes the program in play |
| `use_honest_eyes` | The player is named only after evidence for and against |

Lab before submitting (6 pool games, 5 min, 2 runs each): v16 0.216, v14 0.167. The difference of +0.0497 just missed our mark of +0.05, and all of it came from Racer. The leaderboard shows no gain either.

Two faults found on the way may also matter for the other line:

- **Player tracker:** the old one named the wrong object about 60% of the time on our recordings. The new one is wrong 9% of the time, but says "not known" 72% of the time.
- **Cut-off replies:** a program cut off at the token limit was read as `CODE: none`, which threw out the working program.

## Tests today

All pass marks were written down before the results were read.

| Test | Result | Mark | Verdict |
|---|---|---|---|
| Is choosing the best program worth it? Each coach program played alone, 10 game runs, true score | Best program 1.62 times the average; clearly ahead in 7 of 10 | 1.50 and two thirds | Passed, narrowly |
| Can the model read the score? Public open jam games, up to 12 pictures each | 7 of 24 games (whole picture), 6 of 24 (cut-out) | 16 of 24 | Failed |
| Is "a number that rises" enough? Same readings | 8 of 21 games | 14 of 21 | Failed |
| v17 live on 3 pool games, 5 min each | 0 errors, all moves on time, mean 0.178 | No errors | Passed |

A first run of the reading test also failed (4 of 25 games), but the test itself had two faults. The table shows the repaired run.

**What v17 is:** v16 plus an "audition". It gives about 5 programs 30 s each, keeps the one with the best score, then stops rewriting. In the live run the score sensor was trusted in only 1 of 3 games, so the audition hardly took part.

## What we learned

1. Good programs exist among the coach's first 5. Later rewrites add nothing: the last program is as good as the average one.
2. The agent usually cannot tell which program is good, because it cannot read the score reliably. In about a quarter of the jam games the model found no score number at all.
3. This affects every part that relies on the score sensor or a contest between controllers. Use it only in games where the reading has proved itself.
4. The 12 submissions we track average 0.352. Small fixes have not moved that.

## Next (proposed, not started)

**Question:** does the coach write better programs with about 12,000 thinking tokens instead of 2,500?

- **Test:** same game situations, 6 games, 48 programs, each played alone against the true score.
- **Cost:** about 0.5 to 0.8 GPU hours (estimate).
- **Pass:** at least 1.3 times the points, and better in at least 4 of 6 games. Otherwise the idea is dropped.
