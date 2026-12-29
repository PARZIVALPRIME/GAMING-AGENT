# Kestrel v18: build the solver while playing

*Generalist Gaming Agent, 29 December 2026. Written against `gga_handoff_v18.zip`. Analysis and CPU work only: no Kaggle run, no model call.*

Tags: **MEASURED** (I ran it, or read it in your logs or code; file given), **GUESS** (reasoning, not measured), **NOT TESTED** (written, never run on a real game).

---

## 0. The answer on one page

**Verdict.** My central estimate for the design below is **h ≈ 0.29 (public ≈ 0.46)**; the stretch case is **h ≈ 0.48 (public ≈ 0.61)**. (GUESS, table in B6.)

| Target | Needs | My odds (GUESS) |
|---|---|---|
| h ≥ 0.26 (about the top-1% line on 20 Dec: rank 31 of 3,137 sat just under the gold line of 0.446 public) | slow games 0.40, fast games 0.18 | 55% |
| h ≥ 0.33 (public 0.50) | slow 0.55, fast 0.20 | 25% |
| h ≥ 0.45 (public 0.588) | slow 0.75 **and** fast 0.27 | 7% |

0.588 is inside the rules (someone holds it), but no design I can defend reaches it in its central case. The fast games are the gap: 0.27 there is twice the best frontier run (0.142).

**The thesis.** Everything that ever scored for you is a *solver*: a state reader, a model of what inputs do, and a planner.
- The four sample solvers score about 1.0 each.
- 2048 expectimax gave 0.42 → 0.71, Tetris placement 0.03 → 0.86. (MEASURED, your labs.)
- Everything else was a model guessing at pixels, and none of it moved the score.

v18 makes the agent build that triple **during the 10 minutes**, as deep as the game's tempo allows. The model reads, names and proposes rules. The CPU records facts, verifies the rules against them, and searches.

**Where the points are.** 72% of my central gain (+0.107 of +0.149) is in games that wait or are slow. That matches the benchmark: the best frontier run scores 0.818 on the nine slow games and 0.142 on the 23 fast ones (MEASURED, `handoff/benchmark_concentration.py`). You score about 0.13 on the slow kind, below what a plain "look, think, act" loop gets with a weaker model (0.50 for `ds_high`). So the first job is to stop losing the slow games.

**Six ideas that are in none of the reviews:**

| # | Idea | Serves |
|---|---|---|
| I1 | **Experiment graph**: exact memory of what every input did on every settled screen | menus, every waiting game |
| I2 | **Solver synthesis**: the model writes the rules as code, the harness verifies them on logged transitions, the CPU searches | grid, puzzle, turn-based |
| I3 | **System identification + sampling MPC**: one planner for any avatar physics, learnt by acting | every fast game |
| I4 | **One run is one life**: priors carried across the 32 games of a run | all |
| I5 | **Progress menu**: the model picks a CPU-measurable proxy when the score is silent | platformer, adventure, roguelite |
| I6 | **Hindsight distillation**: the model labels past frames with the outcome in view; a tiny per-game student feeds the planner | fast games (a bet) |

**Built this round** (all CPU-checked, switch off by default):
- `xgraph.py` (I1) with hooks in `core.py`, behind `use_xgraph`.
- `wm.py` (the verify-and-search half of I2), not wired in.
- `ledger.py` from the 28 Dec review, which you never received: its `candidates` and `ScoreTrack` are the score filter v18 uses.

---

## A. Diagnosis: ten failure modes, ranked by hidden-mean points

Points lost = games affected (of 16) × (reachable − today) / 16, with the class numbers of B6. Items 5, 7 and 10 are causes inside the others, so the column does not add up.

| # | Failure mode | Games it hits | Evidence | Points (GUESS) |
|---|---|---|---|---|
| 1 | **Waiting games are played blind and slowly**: no text state, no memory of what moves did, 12 moves a minute | turn-based, grid, roguelike | r2 patient Blarglike: 10 plans, 49 moves in 4 min, replies median 16.1 s, score 1 (`logs/testbed/r2_lab_runs/patient/blarglike/agent.log`). r1: "tap ArrowUp ×3" in four replies while the score stood (`r1_lab_runs/base/blarglike/agent.log` lines 14, 18, 19, 21) | 0.038 |
| 2 | **Idle and menu-driven games get one model click per 6–28 s** | idle, clicker, management | elematter: replies of 25.4, 26.0, 28.5 s, ACTs ending "wait 3500–4500" (`r1…/elematter/agent.log` lines 12, 13, 15–18); a_dark_room 0, bubble_merge 0 | 0.033 |
| 3 | **Click puzzles and cards: the same click is sent again, and drags go to click games** | click puzzle, card, board | black_hole_square: the same click on lines 8 and 13, 10 and 16, 15 and 20; drags on lines 4, 7, 19; score 0.083. klondike 0 | 0.027 |
| 4 | **The coach decides "menu" during play** and sends start inputs into a live game | all; worst in mouse games | bounce_back: STATE=menu in 7 of 10 replies; a "quick restart" made of holds and clicks at lines 32 and 34; score 0.000. `core._poll_coach` takes `waiting` from the reply's STATE word | 0.019 |
| 5 | **No progress signal**: the number read as the score never moves | platformer, roguelite | space_huggers: SCORE=100 in 12 of 12 replies, CODE rewritten in 10 of 12, score 0.000. bounce_back: SCORE=1000 throughout | inside 6–8 |
| 6 | **Fast games: nothing competent plays.** Code is rewritten, and it only holds the mouse | shooters, dodge, racing | radius_raid: 7 CODE replies in a row, every ACT "hold Mouse x y", raw 605 against a reference of 40,000 (`results.json`). zero_volt_x 0.030 | 0.018 |
| 7 | **The first reply takes 7–27 s** and nothing sensible plays before it | every real-time game | first look: 21.8 s (asteroid), 22.9 (radius_raid), 26.8 (off_line), 15.9 (bounce_back) | 0.01 |
| 8 | **Timing games score 0** at five decisions a second | one-button, rhythm | Flappy 0 in every lab run; pulsegrid not reached | 0.011 |
| 9 | **Platformers and physics aim have no player at all** | platformer, golf, slingshot | space_huggers 0.000; puttlab not reached | 0.012 |
| 10 | **Crashes and loops** | any | 14 step errors in one 2048 game (`r1…/g2048/agent.log`, fixed); link reloads (fixed) | 0.005 |

Two things your numbers hide:
- **Three-minute runs understate waiting games.** radius_raid's reference is 40,000 over a full game; 3 minutes cannot reach it. Use 5 minutes or more for the waiting class.
- **The patient arm did not fail because of the prompt.** It gave the model four times the thinking and it still wandered (Up ×4, Left ×5, Right ×5, Down ×10). The model cannot plan on a tile map it only sees as pixels. That is a state problem, and D1–D3 of the build fix it.

---

## B. The architecture

### B1. First principles

**What each tempo can buy:**

| Budget | Who | Per game | Good for | Bad for |
|---|---|---|---|---|
| 0.2 s (50 ms inside `sequence`) | CPU | 3,000 decisions, 12,000 frames | tracking, physics rollouts, search in a verified model, exact timing | understanding |
| 0.15–0.5 s | no-think model | about 1,500 calls a slot | reading a crop, picking one of N marks, naming | plans, coordinates |
| 2–20 s | thinking model | 30–100 calls | a rule, a legend, a plan of 8–20 moves, a diagnosis | anything that must land on time |
| 20–90 s | thinking model, only while the game waits or a CPU player holds the game | 5–10 calls | writing the rules as code, solving a level | everything else |

**What "the best value is kept" means for design:**
1. **A waiting game is its own simulator.** Nothing happens between inputs, so every (screen, input) → screen is a fact that costs one move to learn and nothing to reuse. Today each fact is paid for again and again (A3).
2. **Per-attempt scores: explore early, exploit late, restart fast.** Only the best attempt counts.
3. **Survival-time scores: the ceiling falls as the clock runs.** A battle started at 130 s can reach 470 at most. So the safest known player goes first and nobody restarts on purpose.
4. **Cumulative scores never restart.**
5. **The clip at 1** makes a solved game worthless to improve. Nothing to do within a game, but it is why slow games matter: they reach 1.

**Where points are** (MEASURED, benchmark): slow nine, best run 0.818, median 0.64; fast 23, best 0.142, median 0.066. A design must win the slow games outright and take what a CPU can take from the fast ones.

### B2. One loop, three tempos

The tempo is decided by the CPU in the first seconds of play, never by the model's STATE word:

| Tempo | Test (CPU) | Lane |
|---|---|---|
| **WAIT** | with no input for 1.5 s, under 0.5% of pixels outside the HUD change, twice in a row | graph → text state → patient plans → solver synthesis |
| **SLOW** | the screen changes by itself, and the control probe moves no avatar (only clicks or marks do something) | clicker loop + mark picks + build order |
| **FAST** | the probe finds an avatar, a pointer-aimed thing or a scrolling view | tracker → identified physics → MPC, arms by measured progress |

It is re-tested at 60 s and whenever the lane's own evidence fails (for example a WAIT game whose screen starts to move).

```
agent.step(obs) ─► core loop (≤ 25 ms, never raises)
  perceive   vis · tracker (I3) · scoretrack (model crop reads, filtered) · xgraph.observe (I1)
  basics     entry/restart on the graph · control probe · tempo test
  lane       WAIT:  grid text ─► patient plan (stateful) ─► wm: rules as code ─► verify ─► search (I2)
             SLOW:  click loop at 10–20 Hz ─► marks to buy ─► build order from the thinking slot
             FAST:  theory (roles, avatar type, proxy) ─► sysid ─► MPC ─► sequence at 50 ms (I3, I5)
  arena      a few arms per game; every new arm plays within 30 s; best-of-run at the end
  run memory priors from the games already played in this run (I4)
```

### B3. Components and contracts

| Module | Contract | Status |
|---|---|---|
| `xgraph.py` | `observe(view, t, moving)`, `act(cmd, t)`, `is_noop`, `loops`, `suggest`, `report`, `transitions` | **Built, CPU-checked, hooked behind `use_xgraph`** |
| `wm.py` | `compile_model(src)`, `verify(model, log)`, `plan(model, board, actions)` | **Built, CPU-checked, not wired** |
| `ledger.py` | `candidates(text)`, `ScoreTrack.add/gain/resets/trusted` | **Built 28 Dec, CPU-checked, hooks not ported to v18** |
| `grid.py` | lattice by autocorrelation → cell classes by appearance → board text; legend named once by the model on an exemplar sheet | To build (v16 C4 describes it; keep that design) |
| `entry.py` | "in play" test, bounded search over waiting screens, restart memo | To build on `xgraph` and `core._starter` |
| `patient.py` | one conversation per game; plans of up to 12 moves from a fixed input list; executed by `turnq.MoveQueue` | To build on `use_patient` |
| `clicker.py` | click loop, purchase marks | To build (v15.1 D2, v16 lane) |
| `tracker.py` | objects with ids from motion and appearance; optional GPU segmenter behind the same interface | To build; reuses `kernels.S` agency |
| `sysid.py`, `mpc.py` | fit the avatar's response to each input; sampled rollouts; valences from contact events | To build; `FieldKernel` is the fallback |
| `arena.py` | arms, slices, progress from `ScoreTrack` or the proxy | To build; replaces tournament, judge, bandit |
| `runmem.py` | counters kept on the `Agent`, not reset per game | To build |

**Drop from the general path:** coach CODE as the default player, the judge, looks, the code gate, skills, the epoch bandit, the v6 switches, `metric.py` as the authority on the score (B5.2).

### B4. The six ideas

#### I1. Experiment graph (built)

- **Mechanism.** A node is a settled screen (48×48×3 block means). Two screens are the same state when at most one cell differs by more than 10 grey levels. Cells that change while nothing is sent (a cursor, a clock) are learnt and ignored. An edge is (node, input) → node. Clicks within 12 units are one input.
- **What it gives:**
  - `is_noop`: an input tried twice on this exact board that changed nothing is not sent a third time.
  - `loops`: an input known to lead back to a board already visited.
  - `suggest`: an untried input here, else the first step of the shortest known route to a screen with untried inputs. This bounds entry: at most screens × inputs.
  - `report`: the facts, as text in the prompt.
  - `transitions`: the log I2 verifies against.
- **Why it works on unseen games.** It knows nothing about any game. It needs only that the screen holds still between inputs.
- **It is not the judge.** It never ranks players and never delays one. It only refuses a proven no-op.
- **MEASURED (CPU, `runs/check_xgraph.py`):**

  | Check | Result |
  |---|---|
  | Noise joins one board; one changed tile splits it; a blinking cursor is learnt | pass |
  | Cost | 1.3 ms per read of a 1600×1000 screen, one read per settled screen |
  | Menu tree with three dead ends, 10 candidate inputs: inputs to reach play | no memory 71 mean, 200 worst; graph 25 mean, 56 worst |
  | Maze with two pockets, proposer that walks into walls: goal reached in 120 inputs | 19 of 30 without; 30 of 30 with; inputs into walls 57 → 9 |
  | Whole agent: third identical no-op | refused; the prompt lists the fact |
  | Whole-agent grid simulation of `check_move_queue.py` with the graph on | same result as off (12 goals) |

- **NOT TESTED:** any real game. The stand-in proposers are simple by construction; these numbers show the mechanism, not a score.
- **Risk.** Animated backgrounds make every look a new node (then the graph stays empty and harmless; cap 3,000 nodes). A game where the same input on the same board differs by chance: the edge is reported as "different results" and never vetoed.

#### I2. Solver synthesis: rules as code, verified, then searched

- **Mechanism:**
  1. `grid.py` turns the board into text; the model names the legend once.
  2. Normal play logs (board, input, next board).
  3. With 20 or more transitions, the thinking slot writes `step(board, action)`, and optionally `score` and `done` (prompt W1). The game waits, so this call may take 60 s while the patient lane keeps playing on the other slots.
  4. `wm.verify` replays the log. Accept at 95% exact with every input seen three times. Otherwise send up to three counterexamples back (W2), three rounds at most.
  5. `wm.plan` searches in the model, off the step path. The plan is played through the move queue; each step is checked against the model's prediction, and a miss is a new counterexample.
- **Why this is not "coach code" again.** Coach code failed because it had to see pixels and could only be tested by playing. Here the code is a pure function on text, and it never touches the game until it has reproduced every recorded transition.
- **Why it generalises.** It is the pattern of your only measured gains (2048, Tetris) and of the sample solvers, with the hand-written part replaced by a model call and an exact test.
- **MEASURED (CPU, `check_xgraph.py` part 5):** a correct rule passes 30 of 30 logged transitions; a wrong one passes 0 of 30 and returns 3 counterexamples; search solves 20 of 20 scrambled 4×4 lights-out boards in 4.2 inputs, 0.6 s of search each; an `import` is refused by the sandbox.
- **NOT TESTED:** whether the model writes a correct rule from 20–40 transitions; `grid.py` on real art; games with chance (v1 accepts one differing cell and re-plans after every move).
- **Gain (GUESS).** 3.5 waiting games × 0.6 with a lattice × 0.4 where the rule verifies × (0.85 − 0.45) = 0.34 game points = **+0.021**; stretch +0.04.
- **Limit.** Uniform-cost search handles about 10⁴–10⁵ model steps in a few seconds. Deep puzzles need the model's `score` as a heuristic, which `plan` already uses as a fallback.

#### I3. System identification + sampling MPC

- **Mechanism:**
  1. **Avatar** by agency: the thing that moves with the probe's inputs (existing `kernels.S`), kept by the tracker.
  2. **Fit its physics** from the first 5–10 s and onward: for each input, the change in velocity; the drift with no input (gravity, scroll); friction; jump impulse and length; whether left/right turn the sprite and do not move it (rotate-and-thrust). This is recursive least squares on about 10 numbers.
  3. **Other objects** per class: constant velocity, plus gravity if seen.
  4. **Valences from events, with the model's priors:** a class that touches the avatar within 0.3 s of an attempt's end becomes "bad"; one whose contact or disappearance comes with a score rise becomes "good".
  5. **Plan:** every 200 ms sample 64–256 input sequences over the next second, roll the avatar forward under the fitted physics, score them (death risk, pickups, progress proxy, alignment with a target to shoot), and send the first 200 ms as a `sequence` at 50 ms steps.
- **Why it is new here.** `FieldKernel` assumes the player moves at a fixed speed in the direction held. v16 proposed one robot per genre, configured by the model. This is one planner whose physics is measured, so a jump arc, an inertial ship and a paddle are the same code with different fitted numbers.
- **Why it generalises.** It asks the game, not the model, how the avatar moves.
- **Gain (GUESS).** Shooter, dodge, racing and one-button: 5.5 games × about +0.07 = **+0.024**; stretch +0.08.
- **Risk.** It needs object positions. Scrolling platformers need a notion of ground, which v1 lacks (hence 0.07 for that class).
- **NOT TESTED.** Nothing here is built.

#### I4. One run is one life

- **Mechanism.** One `Agent` plays 32 games back to back. A `RunMemory` on the agent, not reset per game, keeps small counters keyed by tempo and input type: which entry move worked (top mark, Space, a click in the centre), which arm won in FAST games of this avatar type, whether the score read was trusted, the reply lag. Each new game starts from those priors, capped at the weight of three games.
- **Why it is allowed.** It learns inside one run from the run's own play. Nothing crosses submissions and nothing identifies a game.
- **Why it helps on unseen games.** The hidden games share authorship conventions (briefs, HUD style, menus) that the practice set may not. By game 10 the agent has seen them.
- **Gain (GUESS).** +0.005 to +0.015, mostly through faster entry and a better first arm.
- **Risk.** One odd early game skews the priors (hence the cap). Run-to-run variance grows a little.

#### I5. Progress menu

- **Mechanism.** When the trusted score has not moved for 20 s, the arena scores arms by a proxy the model picked once from a fixed list of things the CPU can measure: distance the view has scrolled; count of screens never seen before (rooms, levels); another HUD number (level, wave, coins); distance from the avatar to a named mark; number of objects of a class removed.
- **Evidence it is needed.** space_huggers: the "score" read 100 for three minutes. Nothing could tell a good controller from a bad one.
- **Gain (GUESS).** It makes arms comparable in about 4 games: +0.01.
- **Risk.** A proxy that can be farmed (scrolling back and forth). The proxy only ranks arms; the best-of-run phase uses the real score when it has moved at all.

#### I6. Hindsight distillation (a bet)

- **Mechanism.** The planner logs (object features, input sent) at 5 Hz. Every 20 s the spare slot is shown a strip of frames from before a death or a score rise, *with what happened next*, and asked which input would have been right (prompt H1). Judging with the outcome in view is far easier than acting in time. A tiny per-game classifier on object-relative features (not pixels) is fitted to those labels and added to the MPC cost as a prior.
- **Why it might work.** A public measurement: a perfect Off Line player falls from 0.83 to 0.26 with 0.4 s of delay. The model's judgement is worth more when it is not late.
- **Odds.** 25% that it helps (GUESS). Build it only if I3 passes, and kill it if the student agrees with held-out labels on under 70% of frames recorded from practice games.

### B5. The basics of section 4, one by one

**1. Getting in, and staying in.**
- **"In play" is measured, not asked.** The game is in play when the control probe moves something, or the screen moves by itself and the score read changes. The coach's STATE word no longer switches anything (A4).
- **Waiting screens are a bounded search** on the graph: the brief's start input first, then marks ranked by one no-think call (v16's P5), then Space, Enter and a centre click. Each input is tried once per screen; an input that led to a screen with no way forward but "back" is not chosen again.
- **Loading and countdowns:** the picture changes, digits change near the centre, no input does anything → wait.
- **Test:** replay the recorded opening seconds of each practice game through `entry.py` with a stand-in for the mark call. Pass: play reached in a median of 3 s and at most 8 s at p90; zero start inputs sent while in play.

**2. The score.**
- **Reader:** the model's no-think crop read (0.14–0.17 s, "12/12 read" in lab 6) at most once a second, and only when the crop's pixels changed.
- **Filter:** `ledger.candidates` + `ScoreTrack`: every number the reply could mean; never two numbers joined; a jump or a fall waits for the next reading; of several numbers the one that moves is the score; rises only, each seen twice.
- **`metric.py` becomes a cache, not an authority.** It may answer in place of the model only for glyph shapes the model has already read, and it is checked against a model read every tenth reading; one disagreement drops its templates. That keeps its speed where it is right and removes the 48 wrong readings in 257 on small fonts.
- **Scores shown only at game over:** read once on each over screen.
- **Test:** `runs/check_scoretrack.py` (pass). Then readings against the harness truth in `steps.jsonl` from old lab runs: under 1% wrong accepted values.

**3. Game over and restart.**
- **Death** = the avatar stops answering on a still screen for 1 s, or the score falls back, or the graph recognises an over screen.
- **Restart** = the edge that left that screen last time, sent within 1.5 s.
- **Never** while the trusted score rose in the last 8 s or the avatar still answers. An edge that returns to the same screen twice is dropped.
- **Test:** the same replays as in 1, plus a board that looks like the over screen while the score rises (the 28 Dec check did this on the older tree: no restart sent). Pass: zero restarts of a live game.

**4. Controls.**
- A 3 s probe at the start of play: brief keys, arrows, WASD, Space, a click, a pointer move; 150 ms each. It yields which inputs move what.
- Drags are sent only if the brief says "drag" or a drag did something a click did not.
- Every lane switch releases all holds.
- The probe's table goes into every prompt ("ArrowUp moves the yellow square up one cell").
- **Test:** on the practice games, the probe's set of live inputs equals the set that changes the harness state, in 90% of games.

**5. The model in real time.**
- No model call on a 200 ms path.
- WAIT: plans of up to 12 moves and, when I2 holds, search: from 12 moves a minute to 60 or more.
- SLOW: CPU clicks at 10–20 Hz; the model only orders the purchases.
- FAST: the model binds roles once (prompt B1) and reflects after deaths. It writes CODE only when asked: every arm near zero for 60 s.

**6. Variance.**
- Within a game: best-of-run in the last 60–90 s.
- Binding and legend calls at temperature 0.
- Two different finals (D4).

### B6. Every genre and input: who plays, how it is recognised, what to expect

Weights are GUESSES for 16 hidden games. "Now" is calibrated so that h = 0.136, which gives public 0.352: your mean over 10 submissions.

| Class (games of 16) | Recognised by | Who plays | Now | Central | Stretch |
|---|---|---|---|---|---|
| Turn-based, grid puzzle, roguelike (2.0) | WAIT + lattice; keys | model plans on text; CPU search when the rules verify (I1, I2) | 0.15 | 0.45 | 0.75 |
| Click puzzle, card, board, text (1.5) | WAIT, no lattice; marks; text field | model picks marks, graph remembers; typing through `sequence` | 0.06 | 0.35 | 0.60 |
| Idle, clicker, management (1.5) | SLOW; clicks raise a number | CPU click loop; model orders purchases | 0.15 | 0.50 | 0.80 |
| Strategy, tower defence (1.0) | SLOW; map + build marks | model build order; CPU repeats and places | 0.15 | 0.30 | 0.50 |
| Shooter: mouse aim, fixed, scrolling (2.5) | FAST; pointer-aimed or fire key | MPC dodge + aim at lead point; model binds foes | 0.14 | 0.20 | 0.35 |
| Dodge, survival, racing, steering (2.0) | FAST; avatar on a path or among hazards | MPC; safest arm first for survival scores | 0.18 | 0.25 | 0.40 |
| Platformer, real-time adventure (2.0) | FAST; gravity in the fit | MPC with jump arc; progress proxy (I5); replay of a fixed level's prefix | 0.02 | 0.07 | 0.18 |
| One-button, rhythm, timing (1.0) | FAST; one live input | MPC with presses on 50 ms frames | 0.03 | 0.20 | 0.40 |
| Arcade classic: paddle, blocks, maze (1.5) | brief words + lattice or ball | existing kernels, bound by evidence | 0.40 | 0.42 | 0.55 |
| Physics, aim, sports: drag, power (1.0) | WAIT between shots; drag or hold does something | parameter sweep over angle and power, scored by the outcome; the graph keeps what was tried | 0.03 | 0.12 | 0.25 |
| **h** | | | **0.136** | **0.285** | **0.476** |
| **Public, solvers at 4.0 / at 3.14** | | | 0.352 / 0.298 | 0.464 / 0.410 | 0.607 / 0.553 |

Inputs: keys and holds (MPC, move queue); mouse aim (pointer servo to a lead point); click (marks); drag (only when the probe or brief asks; sweep in physics games); combos (the probe tries the brief's combinations; MPC samples them as one input).

**The arithmetic of the targets:**
- Slow classes are 6 games, fast 10. Central: slow 0.41, fast 0.21.
- **h 0.33** = slow 0.55 and fast 0.20. That is I1, the patient lane, the clicker and half of I2 working.
- **h 0.45** = slow 0.75 and fast 0.27. That needs I2 to verify in most grid games and I3 to work as hoped.
- **A top-1% general agent:** the best frontier run in the benchmark is 0.332 over all 32 games. The top-1% line of this leaderboard was about h 0.26 on 20 Dec and was rising about 0.001 public a day, so expect h 0.30–0.33 by 1 March (GUESS).

### B7. The model and the slots

**Keep Qwen3.8-Flash-Next on the current stack.**
- #1 is said to use it.
- A smaller model alone scored 0.036 against 0.091. [PUBLIC]
- Start-up already takes 9 of 15 minutes.
- Your gap is the harness: a weaker model in a plain loop gets 0.50 on the slow nine, you get about 0.13.

**Change how it is used:**
- WAIT games get one growing conversation per game, so the model sees its own moves and their results, and the server reuses the prefix.
- Fixed slot roles: slot 1 thinks; slot 2 reads and picks; slot 3 is the second sample in WAIT and the labeller in FAST.

**One optional second model, and it is not a language model:** a small public promptable video segmenter as the tracker's backend, if one is on Kaggle with a usable licence and a GPU-contention test passes (NOT TESTED; I could not check the hub from here). The interface stays the same without it.

**Rejected:** a second small VLM (no measured gap it closes); an offline-trained policy from pixels (too few games to generalise across 10 genres in 8 weeks); retrieval of game-specific knowledge by matching the brief to known open-source games. That last one is the same as code specific to the hidden games, and I would not ship it.

### B8. What #1 most likely does (GUESS), and how to beat it

- The public notebooks credit the serving stack to an ARC-AGI-3 solution (MEASURED text: the credits quoted in `ref_workbooks/gga-18-versions-no-clear-gain-lb-0-414.ipynb`, in the 28 Dec zip). ARC-AGI-3 is exactly "unseen games that wait, learn the rules by acting".
- So the likeliest picture: a stateful thinking model with long context and systematic exploration that reaches 0.8–0.9 on the slow games, solid entry and restart, and something modest on fast games. 4.5 slow games at 0.9 plus 11.5 fast at 0.27 is 0.45.
- **To beat it rather than copy it:** search in a verified model (I2) plans deeper than any model reply, and measured physics (I3) is a real controller where a model loop is not.

---

## C. Ideas ranked, and your candidates judged

| # | Idea | Classes | Gain in h (GUESS, arithmetic in B4/B6) | Days | Main risk | Test without a submission |
|---|---|---|---|---|---|---|
| 1 | Patient lane on text state with graph facts (I1 + `grid.py` + stateful conversation) | turn, grid, click puzzle, card | +0.05 (3.5 games × +0.25, less I2's share) | 6 | lattice fails on odd art | Blarglike blind, black_hole_square, klondike, fair_mines, 5 min each: moves a minute ≥ 40, repeated no-ops < 2 per 100 |
| 2 | Clicker loop + purchase marks | idle, management | +0.033 | 3 | wrong "main" mark | a_dark_room, bubble_merge, progress_knight; CPU-only part with `use_llm=false` |
| 3 | Entry and restart on the graph; "in play" measured | all | +0.02 | 3 | probe moves nothing in mouse-only games | recorded openings; bounce_back must not see a start input in play |
| 4 | Solver synthesis (I2) | grid, puzzle | +0.021 (stretch +0.04) | 6 | the model cannot write the rule | 2048 with the merge kernel off: rule verified in ≤ 3 rounds, score ≥ 0.30 in 4 min; fair_mines; falling_blocks |
| 5 | Sysid + MPC (I3) | shooter, dodge, racing, one-button | +0.024 (stretch +0.08) | 10 | tracker | Off Line blind: attempts longer than `FieldKernel`'s 15–18 s; Flappy > 0.2; radius_raid 3× |
| 6 | Score filter (`ScoreTrack`) + arena | all real-time | +0.01, and it makes 5 measurable | 3 | sensor load on slot 2 | `check_scoretrack.py`; readings against `steps.jsonl` truth |
| 7 | Progress menu (I5) | platformer, adventure | +0.01 | 2 | farmable proxy | space_huggers: arms now differ in the proxy |
| 8 | Run memory (I4) | all | +0.005 to +0.015 | 2 | order effects | the practice suite in two orders, memory on and off |
| 9 | Hindsight distillation (I6) | fast | +0.01 at 25% | 5 | labels wrong | offline agreement ≥ 70% on recorded frames |

**Your candidates:**

| Candidate | Verdict | Reason |
|---|---|---|
| Self-improving skill library | **No** as code that grows across games; **yes** as run memory (I4) | 10 minutes is too short to improve code, and across runs it is a hand-tuned kernel by another name |
| Play-time program search over `sequence`, scored by the game | **Narrow yes** | A restart is a new level, so open-loop programs do not carry. Search over 2–3 numbers of a trigger rule across 20–40 short attempts does: that is the MPC's cost weights |
| World-model-free planning | **Yes, in WAIT only** | The game is the simulator (I1). In real time there is nothing to plan in |
| In-context replay of the best attempt | **Yes where levels are fixed** | The graph already holds the input path to the best board; replay it at 2–3 inputs a second, checking each node. Not for games with chance |
| Universal action affordance map | **Yes** | The probe (keys) plus the graph (per-screen inputs) is that map |
| A second small fast model | **No** for a VLM; **maybe** a segmenter; I6 as a bet | B7 |
| Curriculum across the 10 minutes | **Yes** | Enter and probe 0–20 s; arms to 150 s; exploit; best-of-run for the last 60–90 s; reversed for survival scores (B1.3) |
| Ensembles of strategies per game | **Yes, small** | 3–4 arms; every new arm plays within 30 s; nothing waits behind a winner |

**The arena's rule, so that it cannot starve learning as the judge did:** slices of 20 s; an arm that has never played goes next, first in first out, at most three waiting; a newer arm never evicts an unplayed one; no rest periods. Only the last 60–90 s are reserved for the best arm.

---

## D. The final-submission build

### D1. Build order and dependencies

| Step | Part | Needs | Proof before the next step |
|---|---|---|---|
| 0 | `use_xgraph` on in turn mode; `ScoreTrack` behind the sensor; tempo test logged in shadow | — | CPU checks (done); 1 lab: no regression on 8 games |
| 1 | `grid.py` + legend call | 0 | board text equals the harness state on 2048, fair_mines, falling_blocks, Blarglike frames: ≥ 95% of cells |
| 2 | `patient.py`: stateful, fixed input list, facts in prompt | 0, 1 | waiting games: ≥ 40 moves a minute; class gain ≥ +0.15 over ≥ 12 pairs |
| 3 | `entry.py` | 0 | openings replay; zero start inputs in play |
| 4 | `clicker.py` | 3 | idle games ≥ +0.25 over ≥ 6 pairs |
| 5 | I2 wired: W1/W2 calls, verify, plan, play | 1, 2 | 2048 without its kernel ≥ 0.30; rule verified in ≥ 2 of 4 grid practice games |
| 6 | `tracker.py`, `sysid.py`, `mpc.py`, valences | 0 | sims; Off Line blind beats `FieldKernel`; Flappy > 0.2 |
| 7 | `arena.py` + progress menu | 0, 6 | every arm offered plays (count in the log); class gain ≥ 0 |
| 8 | `runmem.py`; I6 if 6 passed | 3, 6, 7 | two-order test |
| 9 | Rehearsals: 32 games back to back twice; freeze | all | 0 crashes, 0 timeouts, on-time ≥ 99% |

Steps 1–5 are the slow games and come first because they hold 72% of the gain and the least risk. Step 6 is the long pole; start it in parallel in week 2.

### D2. Proving each part, given the noise

- **Split.** 29 games (14 practice, 11 gym, 4 samples played blind). Tuning set 15, held-out 14, stratified so each class is in both. The held-out set is run only at the proofs above, at most six times.
- **Process numbers first.** They are deterministic or nearly so, and most need no GPU: repeated no-ops per 100 inputs, moves a minute, seconds to play, cells read right, rule verified or not, arms played of arms offered, attempt length in a simulation.
- **Then a class-matched score A/B** in ABBA order (`make_lab.py --interleave`), 5 minutes for waiting games.
  - Per-game paired sd is 0.17, so 12 pairs see +0.14 and 36 pairs see +0.08.
  - **Keep** if the process number moved as named and the paired gain on its class is ≥ +0.08 with at least 65% of pairs won.
  - **Drop** if the process number did not move, or the gain is ≤ 0 after 12 pairs.
  - **Otherwise** one repeat, then drop.
- **Leaderboard.** Use it only for regression: three runs of a candidate against three of the incumbent; promote if the mean is not lower by more than 0.02.

### D3. Risk and fallback

| Part | Risk | Fallback |
|---|---|---|
| `grid.py` | no lattice, isometric or textured boards | the patient lane on marks and the graph alone |
| I2 | the rule never verifies | nothing changes: the patient lane was already playing |
| `entry.py` | "in play" misjudged in games with no avatar and no moving score | after 20 s, one thinking call decides; its answer is checked against the graph |
| Score read | the wrong number is followed | the arena treats all arms alike (neutral); the proxy takes over after 20 s |
| Tracker | objects lost on scrolling views | `FieldKernel` with colour roles |
| MPC | the fitted physics is wrong | compare predicted and seen avatar position each step; above a set error, hand over to `FieldKernel` or the tactician |
| GPU segmenter | contention, start-up time | CPU tracker; never required |
| Run memory | a bad early game | prior capped at three games; switch off |
| `core.py` rewrite | new bugs in the basics | no rewrite: each part is a module behind a switch, and the 2,082-line loop shrinks only by deleting dead switches after step 9 |

### D4. The two finals

One with every proven part on. One with I3's MPC off (`FieldKernel` and the tactician play fast games). They fail in different places, and the better of two draws is worth about +0.02.

---

## E. Code in `v18_package.zip`

| File | What |
|---|---|
| `agent_src/kestrel/agent/kestrel/xgraph.py` | I1, 274 lines |
| `agent_src/kestrel/agent/kestrel/wm.py` | verify and search for I2, 136 lines; uses the controller sandbox |
| `agent_src/kestrel/agent/kestrel/ledger.py` | the 28 Dec module (`candidates`, `ScoreTrack`, `Ledger`) |
| `agent_src/kestrel/agent/kestrel/core.py`, `cfg.py`, `build_notebook.py` | v18 files with the hooks; `patch/v18_xgraph.diff` is the same change as a diff (28 lines added, 1 changed) |
| `agent_src/kestrel/runs/check_xgraph.py`, `check_scoretrack.py` | CPU checks |

**Switch:** `use_xgraph: False` (default). With it on, in turn mode and on waiting screens: `_perceive` feeds the graph, `_send` records each input and refuses a proven no-op (`xgraph_veto`), `_coach_text` adds the facts.

**MEASURED on CPU (Python 3.10):** `check_xgraph.py` and `check_scoretrack.py` pass. With the switch off, `check_move_queue.py` and `local_eval/test_agent.py` pass as before; `test_agent.py` also passes with the switch on.

**NOT TESTED:** the real model, any real game, `build_notebook.py` itself. The `ledger.py` hooks of 28 Dec were written for the older `core.py` and are not ported.

### The exact prompts

**X1. Facts block** (built; appended to the coach's text by `xgraph.report`):

```
FACTS ABOUT THIS EXACT BOARD (#{id}, seen {n} times; recorded by the harness, not guessed):
  {input} -> changed NOTHING ({k} times)
  {input} -> changed the board (to board #{j}, which you had already seen)
  {input} -> gave {m} different results in {k} tries (chance, or timing)
Do not send an input listed as changing nothing.
You keep coming back to this board: your recent moves undo each other. Choose an input that is not listed.
```

**G1. Legend** (slot 2, thinking up to 512 tokens, once per game; the picture is one enlarged example of each cell class, numbered):

```
A game board was cut into cells. The picture shows one example of each kind of cell, numbered.
Brief: "{description}" Controls: "{controls}"
The cell that moved when the keys were pressed is kind {k}.
Give each kind one character and a name, one line each: `<number> <character> <name>`
Use @ for the player, # for walls, . for empty floor. Give different kinds different characters.
```

**P1. Patient turn** (slot 1, thinking up to 4,000 tokens; one conversation per game, this is each new user turn):

```
Board now ({rows}x{cols}; legend: {legend}):
{board text}
Score {value} (best {best}). Time left {remaining_s} s. Inputs you may use: {list from the probe}.
Your last plan: {moves sent} -> {moves that changed the board}; score {before} -> {after}.
{X1 facts block}
Reply with exactly:
GOAL: <what the next moves achieve, one line>
PLAN: <up to 12 inputs from the list, separated by ';'>
STOP_IF: <what would mean the plan went wrong, one line>
```

**W1. Rules as code** (slot 1, thinking up to 8,000 tokens, only while the game waits):

```
You have been playing a game on a grid. Legend: {legend}. Brief: "{description}"
Here are {n} things that really happened, each as: board, input, board after.
{transitions, at most 40, boards as text}
Write the rules as Python:
def step(board, action):   # board: list of strings; action: one of {inputs}. Return the next board as a list
                           # of strings, or None if the input does nothing.
def score(board):          # optional: a number that is higher on better boards
def done(board):           # optional: True when the level is solved
No imports. Plain Python only. Your step() will be run on every example above and must reproduce each one exactly.
Reply with one python block and nothing else.
```

**W2. Repair** (same conversation):

```
Your step() reproduced {right} of {total} examples. It was wrong on:
{up to 3: board, input, the board that really followed, the board your step() returned}
Fix step() so that all examples hold. Reply with the whole corrected python block.
```

**B1. Bind** (slot 1, thinking up to 1,500 tokens, at about 8 s of play in FAST games; the picture has numbered marks on tracked objects):

```
Brief: "{description}" Controls: "{controls}"
Measured: {probe table: what each input moves}. The thing that follows the keys is mark {m}.
Name the marks. Reply with JSON only:
{"player": <mark>, "bad": [<marks that hurt or end the game>], "good": [<marks to collect or reach>],
 "foe": [<marks to shoot>], "fire": "<key|mouse|none>",
 "progress": "<scroll | new_screens | hud:<mark> | approach:<mark> | removed:<mark>>",
 "score_box": <mark or null>}
```

**H1. Hindsight label** (slot 3, no thinking, 8 tokens; the picture is four frames 200 ms apart, the last showing the outcome):

```
Frames 1-4, in order. In frame 4 the player {died | scored | survived}.
Which input should have been held from frame 1? Answer with one of: {inputs} | none
```

Entry (mark pick) and the clicker's purchase list use v16's P5 and P6 unchanged.
