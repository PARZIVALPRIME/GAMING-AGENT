# Prompt for Claude: find the breakthrough for the Kaggle "Generalist Gaming Agent" (target: beat 0.588 public)

You are getting the whole project folder `gamingtest/`. Read this prompt fully before you open anything. It tells
you what exists, what was measured, and what NOT to repeat. Twenty-plus versions were built by "switching
switches" on one architecture; none moved the score beyond noise. We need a real breakthrough: an agent that can
play any browser game in the world, not one more switch.

Work rules (hard):
- Do NOT submit anything to Kaggle. The owner submits, only after you show evidence.
- GPU time is scarce (about 6-9 h left on Kaggle). Do everything that can be done on CPU first (local Chrome,
  offline tests, replays). Every GPU run must have a written hypothesis, a pass/fail rule decided in advance, a
  time cap, and a per-run timeout (see section 7). One GPU run of ours once hung 8 h on a wrong game id.
- Never touch `.env` (secrets) and never print tokens.
- Prefer one big idea tested properly over ten small ones tested badly.

---

## 1. The competition (facts, from `docs/RULES AND OVERVIEW.txt`)

- 32 browser games, each played 10 minutes in a headless Chromium. The agent gets a screenshot (JPEG) and
  replies with an action every 200 ms "grid point" (the game runs at 20 fps and never waits). One decision may
  take up to 90 s, but a slow reply simply lands on a later grid point; the game keeps running.
- Actions: `click`, `press_key`, `sequence` (timed program of key/button/pointer steps, up to 200 steps),
  `skip` (keep the running program), `wait`, `drag`, `scroll`... (`generalist-gaming-agent/gga/protocol.py`).
- Each game gives only a text brief: `description` + `controls`. 28 games are hidden. The 4 public sample games
  (asteroid_capitalist, blarglike, cavebots, off_line) also send `game_id`.
- Score per game = best in-game value reached in the 10 min, mapped to [0, 1] between "do nothing" and a human
  reference, capped. Doing nothing = 0. A game over costs nothing except time: restart at once.
- Public LB = mean over 16 games = 4 samples + 12 hidden. Private LB (the final rank) = the OTHER 16 hidden
  games, no samples. So anything that only helps the samples is worth 0 on the final rank.
- Hardware: 1 x RTX Pro 6000 (96 GB). Internet off. Notebook <= 9 h; server must start serving by 15 min.
- 5 submissions per day. The scored run's logs are NOT visible to us (only the commit run's pre-flight).
- Leaderboard (20 Dec): top 0.588 (frozen since 7 Dec), gold ~0.446, silver ~0.411, bronze ~0.398.

Arithmetic that matters:
- The 4 sample games are solved by public scripted pixel solvers (~0.8-1.0 each). So public = (~3.5 + 12 x h)/16.
- Our hidden-game mean h is ~0.10-0.19. 0.588 public needs h ~0.45; gold needs h ~0.26.
- The private board has no samples: there our real score IS h. A breakthrough must raise h, i.e. the hidden games.

## 2. Model and serving (what everyone uses)

- Qwen3.8-Flash-Next 125B MoE (6B active), W4A16 AutoRound (`dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`)
  or the lighter FP8-PLE mirror (`dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple`, 129 GB vs 185 GB), MTP
  drafter (`dfranzen/albucino-qwen3-8-flash-next-drafter`), SGLang Pennyroyal wheelhouse
  (`dfranzen/pennyroyal-v253`, CPython 3.12 server). Vision input, thinking on/off via chat template.
- Typical: MAXREQ 2 (coach + actor in parallel), CTX 64-96K, speculative decoding 3 steps, prebuilt SM120 cache
  cuts startup to ~6.5 min (`ref_workbooks/gga-0-414-sglang-cache-builder.ipynb`).
- Latencies seen: actor (no thinking, 1 image, ~60 tokens) ~0.3-0.5 s; coach with 2-3K thinking tokens 4-35 s.
- Measured in public (`gga-sample-games-briefs-and-the-cost-of-thinking`): a PERFECT scripted Off Line player
  scores 0.825 with 0 s delay, 0.259 with 0.4 s delay, 0.118 with 1.25 s delay. Reply latency kills real-time play.
  Also: a smaller/faster model (Gemma 26B-A4B) scored lower than a slower bigger one: faster is not automatically better.

## 3. Our agent "Kestrel" and every version we scored

Kestrel = reflex-first: step() answers every grid point in <85 ms from pixels (starter for menus/restarts,
explorer, built-in kernels), while a background VLM "coach" (every ~5-12 s) reads screenshots + brief and either
binds a built-in KERNEL (parameterised controller: field/MPC mover, click, cycle, jump, blocks=Tetris,
merge=2048 expectimax, paddle), writes CODE (a Python controller run at 5 Hz in a sandbox), or plays MODE turns
(one ACT per settled screen). A fast "actor" lane (no thinking, ~1 line/s) plays when no controller does.
Sample games -> public solvers. Source: `kestrel/agent/kestrel/` (current, v14 line + v15/v19 switches, mostly
off), `v12plus/agent/kestrel/` (v12 = best, plus 5 new switches).

| Version | Public LB | What it was |
|---|---|---|
| v01 | 0.352 | first Kestrel |
| v02 | 0.328 | |
| v03 | 0.318 | |
| v05.1 | 0.386 | prompt/scoring baseline later kept "word for word" |
| v07 | 0.352 | menu stack |
| v08 | 0.333 | first real-model build |
| v09 hidden-only | 0.110 | skipped the 4 samples: hidden-12 mean 0.147 |
| v11 | 0.332 | + Tetris blocks kernel, controller hold |
| v11-hybrid | 0.330 | the PUBLIC 0.429 notebook run by us: same code, 0.10 lower |
| **v12** | **0.392** | + 2048 expectimax, kernel stick, paddle kernel (our best) |
| v13 | 0.374 | + score fix, tactic gate, kernel trial (2 slots) |
| v14 (teammate) | 0.356 | v13 + 10 behaviour switches (quick restart, late/menu code, calm guard ...) |
| v16 (teammate) | 0.352 | v14 + coach memory, tried-program table, cut guard |
| v19 candidate | 0.327 | v14b settings + link ban + merge fix, 3 server slots |

All 12 Kestrel scores: mean ~0.35, sd ~0.025. v12/v13 line (0.392, 0.374) vs v14 line (0.356, 0.352, 0.327) is
the only pattern, and it is weak (2 vs 3 samples). Notebooks: `submissions/` (file name carries the score).

Not yet submitted: `drafts/v12plus.ipynb` = v12 + control-contract filter, failure "reflect" notes, cross-game
memory, OBJECTS appearance tracker (`s.see/s.all`), endgame note. GPU lab req_4 vs the same notebook with the
switches off (8 practice games, 3 min): 0.181 vs 0.193, 0 errors, 100% on time (noise-level difference).

## 4. Everything we tried and what it showed (do not repeat without a new reason)

Labs = Kaggle GPU runs on open-source games with score readers (pool of 12 GitHub games, practice pack of 14,
gym of 11, jam set). Logs in `logs/`, digests via `kestrel/local_eval/lab_digest.py`.

| Idea | Result |
|---|---|
| Coach thinking budget 600 / 1200 / 2500 / 3500 | flat (ours and public) |
| No CODE / no actor | worse (lab2: 0.119 / 0.128 vs 0.185) |
| Unstick + jump kernel (v10) | pool equal; T-Rex 0.14 vs 0.05 |
| Tetris blocks kernel (v11) | Tetris 0.86 vs 0.03; all other games equal |
| 2048 expectimax (v12) | 2048 0.71 vs 0.42 |
| Score sensor + 45 s controller contest (v13) | never reliable; contest bugs; shipped off |
| v14 teammate switches | LB 0.356 (lower than v12/v13) |
| v15: game card, looks tracker, skills, code gate, judge, move queue | lab7 worse (0.093 vs 0.196); looks cost 130 ms/step |
| Patient turn lane (use_patient) | no gain |
| v19 "Final A": one stateful model conversation for waiting/slow games | 0.198 vs 0.212 (5 games) |
| v19 basics (evidence-based "in play", tempo classes, watchdog), no model | 0.097 vs 0.107 (14 games) |
| v19 numbered Set-of-Mark boxes for clicks | klondike 0 vs 0.019, blarglike 0.001 vs 0.003 |
| v12+ (section 3) | 0.181 vs 0.193 (8 games), clean |
| Lab noise | identical code differs 0.03-0.07 in a 12-game mean, up to 0.6 on one game |

Lessons:
1. Every layer added on top of "coach + kernels" was neutral or negative when measured. Switch-tuning is exhausted.
2. The only clear wins were CPU game-specific players (Tetris placement, 2048 expectimax, sample solvers). A
   solver turns a 0.03 game into 0.8. The model's play quality and click precision are the bottleneck; the model
   does not play well by itself.
3. High CPU action rate beats model play on clicker / tower-defence games (Canvas TD 0.42 reflex vs 0.28 model).
4. A 12-game lab cannot see a 0.02 change; a single LB submission cannot either (sd ~0.02). Only big effects
   (+0.05 h or more) are detectable, and only those matter for 0.588 anyway.
5. Process failures cost us: wrong game lists, no per-run timeouts, labs that never started the model.

## 5. The public field (reference notebooks, all in `ref_workbooks/`)

Family "ozertuu / kindasomethin Turn Mode v2" (most public scores come from here):
- `gga-agent-0-429.ipynb`, `gga-generalist-agent-baseline.ipynb`, `generalist-gaming-agent-graph-loop.ipynb`:
  public 0.429. Start step (menu bypass) + fast 1-image actor called every ~0.25 s (no thinking, one DSL line) +
  stateful background coach (one conversation per game, 64K ctx, trim at 44K keeping 3 exchanges, ~2K thinking,
  every ~15 s) + coach-written Python controllers at 5 Hz + MODE turns + game-area crop (up to 3x) + 1.5 s
  program commit window (skip while a timed program runs) + input/effect attribution fix (the change seen at the
  next grid point belongs to the PREVIOUS program). Their measured table: start step +0.18 locally; think mode
  detector fails; learned "not running" classifier 0.785 acc (fails); re-aiming on newest frame null.
- `gga-many-versions-no-clear-gain.ipynb`, `gga-18-versions-no-clear-gain-lb-0-414.ipynb`,
  `generalist-gaming-agent-variance-0-332-0-409.ipynb`: 78 submissions of one family, mean 0.364 sd 0.020, best
  single 0.414. Only "looks" (coach boxes OBJECTS; appearance tracker; `s.see/s.all`) cleared their margin bar:
  12-run mean 0.380; exact box 147/158 vs colour 56/158. Nulls: deeper/faster coach, faster actor (318->287 ms),
  stagnation nudge, third controller stream, random opening, turn mode off (0.341, 1 run).
- `gga-0-415-thinking-coach-fast-actor-turn-mode.ipynb`, `gga-rebuild-0-399-credited-kindasomethin.ipynb`:
  0.399-0.415 range; start-step cap (10 s per menu), stall frame (older 384 px frame when stuck), settle timings.
- `gga-0-414-sglang-cache-builder.ipynb`: prebuilt SGLang cache (6.5 min startup); failure notes "REFLECT:
  cause; change" (local 7/10 jam wins).
- `gga-agent-qwen-actor-and-background-coach.ipynb`: parser robustness for digit keys; v70 0.420, v92 0.365.
- `gga-flashnext-v8.ipynb` (our teammate, public 0.411): 0.429 base + cross-game persistent memory, controllers
  for clicker/TD/grid/merge too, control-contract filter, OBJECTS tracker, coach Python TOOL on live pixels,
  96K ctx trim 72K/4 pairs, FP8-PLE checkpoint, endgame push.
- `qwen-you-have-10-minutes-gga.ipynb`: physics reflex (gravity estimate), stall recovery, controller trial/revert.
- `gga-flexv34-predictive-credited-fork-d21..d24`, `gga-v55-predictive-credited`, `how-to-gga-flexonafft-v69-repro`:
  3-frame motion prediction for aiming/dodging, controller trial on current frame, flash resume.
- `how-to-gga-r4-scene-change-gate.ipynb`: controller freezes on >22% frame change, resumes when the field returns.
- `gga-visual-cycle-memory-qwen3-8-flash-next.ipynb`: loop detection on a 30x15 grid (periods 2-7), tactic switch hints.
- `gga-grid-navigation-candidate.ipynb`: early short thinking; start step cuts menu decisions 52-153 -> ~10.
- `gga-real-time-dual-system-offline-vlm-agent.ipynb`, `gga-v56-two-tier-125b.ipynb`, `gga-c3lite-serving-bench.ipynb`:
  dual-system timing; MAXREQ 2 keeps actor independent of coach; MAXREQ 4 serving passes.
- `gga-sample-games-briefs-and-the-cost-of-thinking.ipynb`: the latency table in section 2; brief templates fail
  on 2/4 sample menus.
- `gga-first-agent-qwen-and-pixel-solvers.ipynb`, `gga-baseline-v8-video-3min.ipynb`, `gga-v7-hud-3min-video-check-the-output.ipynb`:
  0.359-level baselines, video/HUD checks.
- `optical-flow-agency-ucb1-for-real-time-pomdps.ipynb`: NO model: optical-flow saliency, agency discovery from
  action->response correlation, UCB1 bandit over control primitives (PD corridor, cursor aim, grid search, UI
  contour targeting), <20 ms per frame. Unexploited by the top stack.
- `gga-starter-drex-max-decision-model.ipynb` (255-option one-pass decision model), `gga-starter-gemma-4-31b-on-transformers.ipynb`
  (Gemma baseline, ~0.14), `lt14-ltcc-siglip2-...`, `r61-segformer-...`, `r62-upernet-...` (vision backbones, not
  agents), `gga-v35-opt4-field-freshness.ipynb` (undocumented).

Conclusion of the field: everyone (us included) sits at 0.35-0.43 with the same recipe "VLM coach + fast actor +
model-written controllers". 0.588 is ~10 sd above that mean. Whoever has 0.588 does something structurally
different. Your job is to find what.

## 6. What we want from you

1. Diagnose (short): why does the common recipe plateau at h ~0.15-0.25? Use the logs in `logs/` (lab logs show
   per-game coach replies, controllers, scores) and the game sets in the local data (section 7) to estimate, per
   game genre, where points are lost: never leaving the menu, wrong controls, slow reactions, no strategy, no
   restart, wrong score target.
2. Consider every kind of game in the world that can appear as a small open-source browser game (js13k entries,
   jam games, classic clones): arcade action, shooters, platformers, runners, flappy, racing, paddle/ball, Tetris,
   2048/merge, match-3, Snake, Minesweeper, Sokoban, solitaire/cards, board games (chess/checkers/reversi/go),
   puzzles (sliding, lights-out, nonograms, sudoku), word games, idle/clicker/incremental, tycoon/management,
   tower defence, RTS-lite, roguelikes/dungeon crawlers, adventure/point-and-click, rhythm, physics/golf/angry-birds,
   typing games, quiz, drawing, fishing, pinball, breakout variants ... For each family: how a generalist gets
   points in 10 minutes, what is detectable from pixels + brief, which part a model must do and which part code can do.
3. Propose ONE architecture that can realistically reach h >= 0.45 (or explain credibly the best achievable and
   why). Candidates to weigh (not prescriptions):
   - A large library of CPU genre solvers/skills (Tetris and 2048 showed 0.03 -> 0.8), with the VLM only
     classifying the genre and binding parameters (board box, keys, colours) once, then code plays at 20 Hz.
     How many families cover most of the games? How to detect the family reliably from brief + first frames?
   - Model-free closed-loop control from pixels (optical-flow agency + bandit over primitives, as in the public
     UCB1 notebook) for all real-time games, so latency is ~0, with the VLM only for menus and goals.
   - Using the 10 minutes as a learning budget: the score is the BEST value reached, deaths are free, so
     systematic exploration / self-play / evolutionary search over controller parameters per game (restart,
     try, keep the best) may beat one-shot reasoning. Search over CODE written by the model, scored by the
     game's own progress signal (score read from the HUD, survival time, screen novelty).
   - A world model / simulator fit online from frames for simple games (grid games, falling objects).
   - Reading the score from the HUD reliably (OCR on the digits region) as the fitness signal for all of the above.
   - Faster perception-action: everything real-time in code at 20 fps; model calls only asynchronously.
4. Plan the evidence: which experiments, on which games, with which sample sizes, detect the effect you predict.
   Use CPU/local Chrome first (the practice pack, gym and jam games run locally with score readers). GPU only for
   model-dependent parts, capped.
5. Build it in the repo (new package is fine, e.g. `agent2/`), with offline tests, a notebook builder that reuses
   the serving cells of `submissions/version-12-0.392.ipynb` (that notebook's model/server/pre-flight cells are
   proven in the scored rerun), and a lab request. Keep the public sample solvers (they are in `v12plus/agent/solvers/`).

Deliverables: `handoff/reviews/v20_breakthrough.md` (diagnosis, game taxonomy, architecture, predicted gains per
family with reasoning, experiment plan), the code, the tests, and the GPU lab request(s). No submission.

## 7. The folder and the tools

```
gamingtest/
  README.md                 scoreboard and labs table
  docs/                     RULES AND OVERVIEW.txt, scoring_logic.png, TO_AGENT.md (older briefing)
  generalist-gaming-agent/  the competition harness: gga/ (protocol.py, game.py, inputs.py, state.py readers),
                            kit/ (Chromium, Playwright wheels), games.json, assets/ (the 4 sample games), kaggle_evaluation/
  submissions/              every scored notebook, score in the file name (best: version-12-0.392.ipynb)
  drafts/                   unscored notebooks (v12plus.ipynb, v12plus-off.ipynb, old v05-v09)
  experiments/              lab notebooks (lab1-lab8, testbeds), base notebooks, run_requests/req_N (GPU lab requests)
  logs/                     Kaggle logs: v02-v16 submissions' commit runs, lab1-lab7, testbed/, v19/ (req1-req4 + lab_runs)
  ref_workbooks/            37 public/team notebooks (section 5)
  v12plus/                  v12 source extracted + 5 switches; build_v12plus.py builds drafts/v12plus*.ipynb
  kestrel/
    agent/kestrel/          current Kestrel source (core, coach, kernels, merge=2048, vis, act, brief, nav, looks,
                            card, judge, ledger, basics, simple, marks, xgraph, wm, turnq ...)
    agent/solvers/          public sample-game solvers (asteroid_capitalist, blarglike, cavebots, off_line)
    build_notebook.py       builds a submission notebook from agent/ (--set k=v, --slots N, --check)
    local_eval/             run_eval.py (harness runner), winrun.py (Windows + Chrome), pool.py (12 GitHub games),
                            practice_twin.py, make_lab.py (Kaggle lab notebooks; --practice/--gym/--samples/--jam,
                            --interleave, --variant tag=k=v, per-run timeout), make_request.py, lab_digest.py,
                            gauntlet_digest.py, test_agent.py (offline hardening suite)
    runs/                   check_*.py offline checks, bench_*.py
    REPORT.md, FINAL_NOTES.md, HANDOFF_*.md   older design notes
  handoff/
    prompts/                earlier prompts to reviewers (v15-v19)
    reviews/                reviewers' answers: v14_design, v15_review, v15b_audit, v151_review, v16_architecture,
                            v18_architecture, v14_ledger_review
    v19_block1/             block-1 report and GPU ledger (tuning vs held-out game split)
    zips/                   packaged handoffs, game zips (gga_games_v19_*.zip = competition/practice/gym+jam games)
    make_zip.py             packages a handoff zip (skips secrets)
  raju_claude/              teammate's daily notes
```

Game data for local runs (also zipped in `handoff/zips/gga_games_v19_*.zip`):
- practice pack (Kaggle dataset `teddybrown414/gga-practice-pack`): 14 games with readers: g2048, black_hole_square,
  radius_raid, zero_volt_x, space_huggers, bounce_back, elematter, canvas_td, a_dark_room, progress_knight,
  klondike, canvas_cruiser, puttlab, pulsegrid.
- gym (`abishek9324/gga-game-gym`): 11 more (e.g. fair_mines, marble_maze, paddle_duel ...).
- jam test set (`alexchilton/gga-open-jam-games-test-set`), pool (12 GitHub classics: 2048, tetris, flappy, t-rex,
  hextris, pong, breakout, pacman, a dark room ...), packed as `experiments/gga_pool_src.zip`.
- Tuning vs held-out split used in v19 (`handoff/v19_block1/GPU_LEDGER.md`): never tune on the held-out games.

Local run (Windows, Chrome): `python kestrel/local_eval/winrun.py --harness generalist-gaming-agent --agent <agent.py>
--games <ids> --minutes N --blind` (set PYTHONPATH to the harness and the agent dir). Offline checks need
`PYTHONPATH=generalist-gaming-agent;<agent dir>`.

Kaggle (owner's machine only; you prepare, the owner runs): `python -m kaggle kernels push -p <dir>`, then poll
`kernels status`, then `kernels output -p <dir>`; live logs are not readable through the proxy. Kernel metadata
template: `handoff/kaggle_templates/`. Machine `NvidiaRtxPro6000`, internet off, datasets pennyroyal + practice +
gym, the two model sources above.

## 8. Final reminders

- The final rank is the private board: 16 hidden games, no samples. Optimise hidden-game play.
- A change is real only if it is large or measured on many games with paired runs. Predict the effect size first.
- Keep what is proven: start step, crop, commit window, attribution fix, sample solvers, Tetris/2048 kernels,
  2 server slots, the v12 serving cells.
- Say clearly what you are unsure about. If 0.588 is not reachable with this hardware and model, say what is.
