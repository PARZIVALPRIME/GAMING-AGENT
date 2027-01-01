# req_212

CPU run, about 6 hours, no model. Plays 25 games (14 practice, 11 gym; includes the DOM and turn-based games the browserless lab cannot host) in the real Chromium with Atlas on and off. It checks the lab's numbers against the real browser, measures the model-free counter signal on real renderings, and shows what Atlas costs or gains when no score reading is available. Decision rules in REQUEST.md.

Run `gga-req-212.ipynb` once on Kaggle with the inputs listed in `kernel-metadata.json` (internet off) and send back the notebook log and, if possible, `/kaggle/working/lab_runs` and `meter_report.json`. The last cell prints the METER REPORT table.
