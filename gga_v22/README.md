# gga_v22: agent2 ("Atlas") v22, the browserless lab, tests, notebook builder and Kaggle requests

Read `handoff/reviews/v22_report.md` first (v20's and v21's reports are the background): what was measured, what it is worth, what was not verified.

## Layout

Put this folder into the repository root (next to `generalist-gaming-agent/` and `submissions/`), or set the
environment variables below.

| Path | What |
|---|---|
| `agent2/` | The agent: `agent.py`, `kestrel/` (exact v12 source), `atlas/` (arms, meter, bandit, score reader), `solvers/`, `kestrel_config.json` (the v12 config) |
| `agent2_submission.ipynb` | Built notebook. Not run on Kaggle yet: do a commit run first, both pre-flight cells must pass |
| `build_notebook.py` | Builds and checks the notebook from `agent2/` and the v12 notebook |
| `lab/` | Browserless lab: `labhost.js`, `dom.js`, `canvas2d.js` (Node), `lab.py`, `run_many.py`, `report.py` |
| `tests/run_tests.py` | 13 offline tests |
| `requests/` | `req_221` (GPU): notebook for the owner to run on Kaggle, with REQUEST.md (decision rule) and a README |
| `returns/` | `lab.json` and `meter_report.json` of req_211 and req_212 |
| `tools/mock_llm.py` | Stand-in model server (plumbing only) |
| `results/` | The lab runs quoted in the report |

## Requirements

Python 3.10+ with numpy and Pillow (opencv optional). For the lab: Node 18+; the `sharp` npm module only for
games that load image files (`npm i sharp`, or set `LAB_SHARP` to its path).

Environment:
- `GGA_HARNESS`: folder that holds `gga/` (default `../generalist-gaming-agent`)
- `GGA_POOL_PY`: path of `kestrel/local_eval/pool.py` (default `../kestrel/local_eval/pool.py`); with `games/gga_pool_src.zip` unzipped into `<GGA_GAMES>/pool` the lab also lists the pool classics
- `GGA_GAMES`: folder into which `games/gga_games_v19_practice.zip` and `games/gga_games_v19_gym_jam.zip` were
  unzipped, so that it holds `gga_data/` (default `../games_unpacked`)

## Commands

```
# tests (about 30 s)
python tests/run_tests.py

# notebook (add --set key=value to change ATLAS_CONFIG, e.g. --set 'read_mode="alt"')
python build_notebook.py --base ../submissions/version-12-0.392.ipynb --out agent2_submission.ipynb --check

# lab: list games, check that one loads, run agents, compare
python lab/lab.py --list
python lab/lab.py --probe bullet_storm
KESTREL_SET=use_llm=false ATLAS_SET=enabled=false  python lab/run_many.py --agent agent2/agent.py --games set:report --minutes 4 --out runs/v12.jsonl
KESTREL_SET=use_llm=false ATLAS_SET=slot_s=8,exploit_s=30  python lab/run_many.py --agent agent2/agent.py --games set:report --minutes 4 --out runs/atlas.jsonl
python lab/report.py v12=runs/v12.jsonl atlas=runs/atlas.jsonl
```

Lab switches: `LAB_VIEWPORT=960x600` runs 1600x1000 games smaller (faster); `LAB_THIN=0` pictures all four
frames per grid point (default: only the grid frame); `--lag N` lands every reply N grid points late;
`ATLAS_SET=oracle=true` feeds the true score to the meter (a test of the bandit, never for submission);
`ATLAS_SET=log_path=slots.jsonl` writes one line per slot; `ATLAS_SET=rewind=true` turns the replay-search arm on. Atlas settings can also be passed as `atlas_<key>=value` inside `KESTREL_SET` (that is how the Kaggle lab tooling sets them). On Windows set the variables with `set NAME=value`.

## Switching Atlas off

In the notebook set `ATLAS_CONFIG["enabled"] = False`: the agent is then plain Kestrel v12.
