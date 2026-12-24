# Kestrel — reflex-first agent for the Generalist Gaming Agent competition

Everything here was written against the harness source in `../generalist-gaming-agent/gga/` (API 1.3).

| Path | What it is |
|---|---|
| `REPORT.md` | What was learned, the strategy, the 2-month plan, the risks. Start here. |
| `kestrel_submission.ipynb` | The Kaggle notebook (coach on). Generated; do not edit by hand. |
| `kestrel_submission_reflex.ipynb` | The same agent with no model at all (needs only the competition data). |
| `build_notebook.py` | Builds both notebooks from `agent/`. |
| `agent/agent.py`, `agent/kestrel/` | The agent: `core` (orchestrator), `vis` (pixels), `brief` (reads the brief), `act` (commands to harness programs), `kernels` (controllers, MPC planner, sandbox), `coach` (model client), `cfg` (switches). |
| `local_eval/run_eval.py` | Plays games headless the way the evaluation service does, with scores. |
| `local_eval/readers_local.py` | Stand-in score readers for 3 of the 4 sample games (cavebots has none). |
| `local_eval/compare.py` | Paired comparison of two configurations with intervals. |
| `local_eval/test_agent.py` | Offline checks: DSL fuzz against the harness validator, hostile observations, parser, sandbox. |
| `local_eval/mock_llm.py` | A scripted stand-in model server, to test everything around the model without a GPU. |
| `local_eval/alt_briefs.json` | Reworded briefs for the sample games (wording-robustness test). |
| `runs/` | Results of the measurements quoted in `REPORT.md`. |

## Local evaluation

The single-run candidate leaves live plateau review off, keeps turn recovery,
and rejects mixed or best-score text as numeric controller feedback. Controller
rate comparisons start on a fresh playing-frame reading after installation.
Interactive blind practice saves and displays a four-frame contact sheet per
game (`kestrel_<game>_evidence.jpg` in Kaggle working output); scored reruns do
not record these sheets. Unknown objective values are missing data, not zero.

`use_live_review` uses the next routine coach request to inspect a possible
plateau after three numeric playing-screen readings agree over at least 12
seconds. Menus and ambiguous readings break the streak. It asks whether the
number is current or best, never restarts solely on that signal, and waits at
least 30 seconds before another review. The report records `live_reviews`.

`use_turn_recovery` adds a strategic review when three of four emitted turn
programs start with the same movement key and all four have the same known
visible score. It does not ban that key or assume a flat score means failure.
The blind report counts these requests under `turn_reviews`. Compare actual
game progress at equal duration; review counts are not scores.

The post-0.386 candidate keeps the v5.1 model and four inputs. `use_fast_turns`
keeps explicitly turn-based briefs in turn mode and uses a short non-thinking
coach request for routine moves between full reviews. Disable this switch to
compare with v5.1. Compare blind `turn_programs_sent`, visible game progress,
and refusals at equal episode length: more moves alone is not a better score.

The executed v5 interactive run selected all four sample solvers from brief text
after their IDs had been hidden. Its 3,596 replies test solver cadence, not
generalist performance. The submission now dispatches solvers only by explicit
published ID. In a blind GPU run, each game must have no scripted solver and
at least one fresh parsed coach response; a zero actor count alone is not a
failure (turn-based play and bound controllers deliberately suppress the actor).

Needs Python 3.11+ with `playwright==1.60.0`, `pillow`, `numpy` (and `opencv-python`: optional, but perception is about twice as fast with it), plus Chromium (`playwright install chromium`, or the dataset's `kit/browsers`). On Python 3.10, or without `greenlet`, `local_eval/compat/` is used automatically.

```bash
# from this folder; H = the dataset root
H=../generalist-gaming-agent

python local_eval/test_agent.py --harness $H                      # offline checks, about a minute

# reflex layers only, sample games, identity hidden, 3 seeds, 10-minute games as in the competition
KESTREL_SET=use_llm=false python local_eval/run_eval.py --harness $H --agent agent/agent.py \
    --games all --repeats 3 --blind --out runs/reflex

# reworded briefs (nothing may depend on the sample games' exact text)
KESTREL_SET=use_llm=false python local_eval/run_eval.py --harness $H --agent agent/agent.py \
    --games all --blind --alt-briefs local_eval/alt_briefs.json --out runs/reflex_alt

# ablate one component, then compare with intervals
KESTREL_SET=use_llm=false,use_lead=false python local_eval/run_eval.py --harness $H --agent agent/agent.py \
    --games all --repeats 3 --blind --out runs/no_lead
python local_eval/compare.py runs/no_lead/results.json runs/reflex/results.json

# with a model: start any OpenAI-compatible server, then
KESTREL_SET='llm_url="http://127.0.0.1:8001",llm_model="flashnext"' python local_eval/run_eval.py ...
# plumbing only, no GPU:  python local_eval/mock_llm.py --port 8001 &
```

`--latency-ms 30` emulates the relay between the two Kaggle containers; `--minutes 2` shortens games; `--lenient` keeps playing after a decision over 90 s (the service ends the game there, and so does `run_eval.py` by default).

To add open games to the pool: put the build under `assets/` of a copy of the dataset, add an entry to its `games.json` (`"published": false`, so identity is withheld), and pass a reader with `--extra-readers` (see `readers_local.install`).

## Submitting

Upload `kestrel_submission.ipynb`; attach the competition data, `dfranzen/pennyroyal-v253`, `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` and `dfranzen/albucino-qwen3-8-flash-next-drafter`; RTX Pro 6000; internet off; Save & Run All; submit that version. Switches are in the CONFIG cell. The reflex variant needs only the competition data and no GPU.
# Evaluation update: merge planner and action timing

The full notebook includes a coach-bound `merge` controller for classic 4x4
arrow-key 2048 boards. It uses screenshot pixels only, expects the classic tile
colours, and needs a board bounding box from the coach. It declines unreadable
bindings rather than guessing a move. This is not a general solver for other
merge rules, themes or board sizes.

Run `python local_eval/bench_merge.py` from this directory for the paired
16-seed rendered-board experiment (500 decisions per seed). Median peak tiles
were 16 for the default two-key cycle, 128 for a three-direction cycle and 256
for the board planner. The fixture supplies the correct box: it tests play,
not whether the real model will recognize a board or bind the correct box.
No leaderboard score follows from these numbers.

Two changes apply beyond this skill: action feedback now compares the
acknowledgement frame to the following frame, even under consecutive inputs;
the turn coach no longer requests a new move while a prior move is queued or
its program is still running. Use the saved executed v3 notebook as the control
for GPU testing. The version logs are commit logs, not hidden-game traces.
