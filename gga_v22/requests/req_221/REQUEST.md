# req_221 (GPU): Atlas v22 against v12 with the real model on the 24 gym games

GPU, internet off, same inputs as req_211 (competition data, practice pack, game gym, model). 24 gym games,
6 game minutes each, two arms interleaved: `base` = agent2 v22 (Kestrel keeps the game unless a code arm
measures 1.25x its score rate) and `off` = atlas_enabled=false (= plain v12). About 10 hours, like req_211.
Do not submit this notebook.

What to send back: the whole notebook log (the last cell prints the METER REPORT and the atlas lines),
lab.json and meter_report.json. If the proxy allows, the *_r0.jsonl traces of the base arm for 6 games.

Decisions this run makes (written before the run):
1. Atlas on vs off, per game raw score, counting only differences of 20% or more: better on >= 5 and worse on
   <= 2 -> agent2 v22 is worth a leaderboard submission. Anything else -> Atlas is retired and v12 stays.
2. Readings: exact on >= 60% over the games that show a score -> the meter is settled; else it needs a reader.
3. v12's own scores here are the anchor per genre for the next design (which families the model already plays).
