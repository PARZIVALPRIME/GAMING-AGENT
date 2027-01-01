# req_211 (GPU): does the model read the score, and does Atlas pay with the real model?

GPU, internet off, same inputs as the v12 notebook plus the practice pack. 14 practice games, 10 game minutes each,
two arms interleaved: `base` = agent2 v21 (Atlas on, score readings alternate whole frame / cut-out) and
`off` = the same notebook with atlas_enabled=false (= plain v12). About 5.5 hours. Do not submit this notebook.

What to send back: the whole notebook log (the last cell prints the METER REPORT and the atlas lines), and if
possible /kaggle/working/lab_runs and meter_report.json.

Decisions this run makes (written before the run):
1. Reading accuracy over all games: >= 70% within 5% -> the meter is usable as it is; 40-70% -> use the better of
   whole / cut-out and read twice; < 40% -> Atlas ships with readings off (model-free mode) until a reader is trained.
2. Atlas on vs off, per game raw score: on better on >= 4 games and worse on <= 2 -> submit agent2; otherwise not.
3. Step p95 of the base arm <= 85 ms -> timing is fine on Kaggle; above -> lower budget_ms to 45.
