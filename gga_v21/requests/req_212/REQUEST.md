# req_212 (CPU): Atlas without a model against v12 without a model, in the real browser, on 25 games

CPU only (no model server), internet off; inputs: competition data, practice pack, game gym. 14 practice + 11 gym games, 6 game minutes each, two arms interleaved: `base` = agent2 v21 with use_llm=false,
`off` = the same with atlas_enabled=false (= v12 without a model). About 6 hours. Do not submit this notebook.

What to send back: the whole notebook log (the last cell prints the METER REPORT), and if possible
/kaggle/working/lab_runs and meter_report.json.

Decisions this run makes (written before the run):
1. Lab fidelity: for the games that also run in the browserless lab, raw scores of both arms should be within a
   factor of 2 of the lab's. If not, lab numbers for that game are not trusted.
2. The model-free counter signal (hud rho column): median >= 0.4 over the games with a score -> keep it as the
   fallback meter; below -> drop it from the reward.
3. Atlas without readings must not lose to v12 on more than 3 of 25 games by a factor of 2; if it does, the
   share of play Kestrel keeps without a live meter goes from 75% to 90%.
