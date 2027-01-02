# req_221

GPU run, about 10 hours (24 gym games, two arms, 6 game minutes each, real model). It answers one question: with the model playing, does Atlas v22 add anything on arcade-style games, where the no-model run req_212 showed the code arms doubling the score? It also gives v12's own score with the model on 24 more games, by genre. The decision rule is in REQUEST.md and was written before the run: if Atlas is not clearly better, it is retired.

Run `gga-req-221.ipynb` once with the inputs in `kernel-metadata.json` (internet off) and send back the notebook log, `lab.json` and `meter_report.json`.
