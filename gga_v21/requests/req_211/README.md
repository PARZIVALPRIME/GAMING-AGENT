# req_211

GPU run, about 5.5 hours. Measures (1) how often the model's score reading equals the game's own reader, for whole-frame and cut-out readings, on 14 practice games; (2) Atlas on against Atlas off (plain v12) with the real model, 10 minutes per game; (3) step time on Kaggle. It decides whether agent2 is submitted with score readings on, with readings off, or not at all. The decision rules are in REQUEST.md and were written before the run.

Run `gga-req-211.ipynb` once on Kaggle with the inputs listed in `kernel-metadata.json` (internet off) and send back the notebook log and, if possible, `/kaggle/working/lab_runs` and `meter_report.json`. The last cell prints the METER REPORT table.
