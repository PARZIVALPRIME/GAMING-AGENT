# Kestrel v16: an architecture aimed at 0.588, and an honest view of how far it gets

*Generalist Gaming Agent, 29 December 2026. Written against `gga_handoff_v16.zip`.*

**Tags used throughout:**
- **MEASURED**: I ran it, or read it in your logs or code.
- **GUESS**: reasoning, not yet measured.
- **NOT TESTED**: written, but never run against a real game.

---

## 0. The answer in one page

**The verdict.**
- 0.588 public means a hidden-game mean of about 0.45. My central estimate for the design below is **h ≈ 0.33 (public ≈ 0.49)**, and its stretch case is **h ≈ 0.48 (public ≈ 0.61)** (GUESS, section A6).
- I put P(public ≥ 0.588) at about **12%** and P(h ≥ 0.26, gold level) at about **60%**.
- 0.588 isn't out of reach, but it needs nearly every class to reach its stretch value. **Design for h 0.35, with the upside left open.**

**Why the current family is stuck at 0.36 (from first principles):**
- **The points come from three places:**
  1. near-human play in the ~28% of games that wait for you;
  2. machine-speed play (timing, clicking, aiming) in fast games, where a CPU loop can match or beat a human;
  3. more attempts in per-attempt games, because the harness keeps the **best** value.
- **Kestrel's spend is on none of them.** It pays for a thinking model that writes Python every 8–20 s, and that Python dies in about 4 s (MEASURED, your logs).
- **The benchmark shows a model alone can't get there.** In `handoff/benchmark_concentration.py`, the best of 22 frontier runs *per game* averages **0.423** over 32 games (MEASURED, I ran it).
  - #1 is at h ≈ 0.45, *above that oracle*.
  - So #1 isn't "a better model playing". Something plays the fast games far better than any frontier model (whose best is 0.142 on the 23 fast games), and the slow games come close to human.
  - The arithmetic: 9 slow games at 0.9 plus 23 fast games at 0.27 gives 0.45.

**The design:**
- **Lanes, not a coach.** The game's *class* is decided in the first ~10 s from CPU evidence (does the screen move without input? what do the keys move? is there a lattice?) plus the brief. The class picks a lane:
  - **Patient lane** (waiting games): a thinking model plans 8–20 moves over a text map; the CPU executes and checks them.
  - **Clicker lane** (idle games): a CPU click loop plus Set-of-Mark purchase picks.
  - **Robot lane** (fast games): parametric CPU robots that the model *configures* with a JSON of roles, keys and a few numbers; never Python. They are tuned across attempts by the measured score.
  - **Menu lane** (management, card): Set-of-Mark clicks.
- **The basics as CPU services that every lane uses:**
  - `metric.py`: THE score, read on the CPU. **Written and checked: 11/11 PASS.**
  - `screens.py`: start, game over and restart, from screen memory plus Set-of-Mark picks.
  - `probe.py`: a 3 s control probe.
  - `runmgr.py`: explore, exploit and best-of-run.
- **Drop:** coach CODE as a primary player, the judge, looks, the code gate, skills and the epoch bandit.

**Built in this round:**
- `agent/kestrel/metric.py`, behind `cfg.use_metric_lock` (default off);
- `runs/check_metric.py`: 11/11 PASS on synthetic HUDs with a JPEG round trip, moving sprites over the HUD, three fonts and a 640×640 viewport. 0 wrong values in 1,729 accepted readings; the high-score, speed and countdown traps are all vetoed (MEASURED);
- the exact prompts of the design (Appendix).

---

## A. The architecture

### A1. First principles

**What a game score is here.**
- `scoring.normalize`: (best value − idle floor)/(human − floor), clipped to [0, 1]. Minimize metrics use reference/value.
- `game.Game._merge` keeps the run's best reading across menus and restarts (MEASURED, code).
- **Three consequences:**
  1. **Per-attempt metrics:** every attempt is a lottery ticket and only the max counts. More attempts and fast restarts raise the score even with the same skill: E[max of N] grows like σ√(2 ln N). Going from 20 to 40 attempts adds 0.27σ (computed).
  2. **Cumulative metrics** (money earned, survival seconds of a base): never restart.
  3. **The clip at 1:** a game you already beat a human on is finished. Move effort to the next one.

**What 600 s allows** (computed from your measured latencies):

| Actor | Cadence | Decisions per game | Can do |
|---|---|---|---|
| CPU loop | 200 ms (and 50 ms inside `sequence`) | 3,000 (12,000 frames) | Track, dodge, time jumps, read HUD digits, BFS on a small grid, 2048 expectimax |
| No-think model | 0.15–0.5 s | ~1,700 on one slot | Read a crop, pick a mark, one command |
| Thinking model | 10–36 s | 17–60 | A plan of 8–20 moves, a robot config, a diagnosis of a death |
| Thinking, 90 s cap | up to ~80 s | Only where the screen waits | Deep puzzle reasoning |

**The 3.5 h of notebook slack can't buy thinking time.**
- `lockstep.py`: "a reply counts as received … at the frames a full-speed game would have run since its observation was handed out" (MEASURED, code).
- The only free compute is startup, up to 15 min (of which the server uses ~9).

### A2. Section 5b: which lever carries the score

Shares of expected points in my design (GUESS, from the class table in A6):

| Game class | Coverage (kernels) | Generic CPU robot | Model as player (plans, marks) | Coach programs |
|---|---|---|---|---|
| Turn-based / grid puzzle | 15% (merge, blocks) | 15% (BFS executor) | **70%** | 0 |
| Idle / clicker | 0 | **70%** (click loop) | 30% (what to buy) | 0 |
| Menu / management / card | 0 | 20% | **80%** (marks) | 0 |
| One-button reflex / runner | 20% (jump) | **70%** (predictive timing) | 10% (config) | 0 |
| Shooter / action | 0 | **65%** (aim + dodge) | 30% (config) | 5% |
| Racing / steering | 0 | **70%** (steer) | 25% | 5% |
| Platformer | 0 | 30% | 60% (pause-step, C1) | 10% |
| Arcade classic (paddle, blocks, maze) | **70%** | 20% | 10% | 0 |
| Physics / sports / rhythm / drag | 0 | 40% | 50% | 10% |
| **Overall** | ~10% | ~45% | ~42% | **~3%** |

**Why coach programs drop to ~3%:**
- Code dies in 4 s on Off Line, while the brief-bound planner lasts 15–18 s.
- 59% of replies rewrite the code.
- Every attempt to select or test code better gained nothing: the judge, the gate, the contest, the bandit (all MEASURED in your labs).
- Code still beat having no code (0.185 vs 0.119), but only because nothing else played. In the new design, robots and the actor fill that gap.
- Code stays as one contestant in the explore phase of fast games, at about 10% of explore time. The sandbox refuses `lambda` (`kernels._STRICT_NODES`, line 1953, MEASURED: 20 of 23 refusals). Allow it, or the contestant is handicapped.

**The middle path you asked about is the core of this design.**
- The model picks a robot and fills in a ~10-field JSON: roles by mark or colour, keys from the probe, 2–4 numbers.
- The run manager tunes those numbers by attempt score.
- A JSON can't crash, can't be "rewritten" into something worse, and can be scored by attempts.

### A3. Components and contracts

```
agent.py ─ step(obs) ─► core.Loop (≤ 25 ms CPU, never raises)
   ├─ perceive:  vis (decode, content box, motion)   metric.MetricLock.observe   screens.Screens.observe
   ├─ phase:     screens → {loading, countdown, menu, playing, over, dialog}   (CPU + memo + marks)
   ├─ basics:    screens.leave()  probe.Probe (first 3 s of play)  metric pick/teach (fast slot)
   ├─ classify:  classify.decide(brief, drift test, probe table, lattice, metric kind) → lane   (re-checked at 60 s)
   ├─ lane.step: patient | clicker | robot | menu | actor (fallback)   → Action or sequence
   └─ runmgr:    explore 0:20–4:00 → exploit 4:00–9:00 → best-of-run 9:00–10:00, using metric.attempts()
```

| Module | Contract | Status |
|---|---|---|
| `metric.py` | `observe(rgb, t, playing, acted)`; `need_pick()/pick_request()/on_pick_reply()`; `need_teach()/on_teach_reply()`; `value()`, `signal()` (cash → earned; minimize → −value), `attempts()`, `status()` | **Written, CPU-checked** |
| `screens.py` | `observe(rgb, t)` → phase; `leave()` → Action from the memo (a perceptual hash of the content box plus the layout of its text regions, mapped to the input that left that screen), or a Set-of-Mark request; never presses inside "playing" | To build; wraps `core._starter` and its `exits` memo |
| `probe.py` | `run()` → a `sequence` of 150 ms taps of every candidate input (brief keys ∪ arrows ∪ WASD ∪ Space ∪ click/move) with gaps; `table()` → {input: (region that moved, dx, dy, latency)} | To build; reuses `kernels.S` agency |
| `classify.py` | `decide(brief, drift, probe, lattice, metric)` → lane and robot shortlist; CPU rules first, a model tie-break only when the rules disagree | To build; replaces `card.py` |
| `lanes/patient.py` | thinking plans of 8–20 moves (key moves, or mark clicks); CPU executes each move and checks the screen changed; stops the plan on a no-op or a metric drop | To build; reuses `turnq.py`, `nav.py` |
| `grid.py` | lattice from autocorrelation → cell classes by colour histogram → ASCII map; the model names the legend once | To build |
| `lanes/clicker.py` | `sequence` of 200 clicks at 50 ms on the main target; buy buttons by "became bright"; a mark list from the model every 20–30 s | To build |
| `robots.py` | `Robot(config).step(world)`; robots: dodge (`FieldKernel`), jump (`JumpKernel`), paddle, blocks, merge, **aim_shoot, steer, collect, rhythm** (new); predictive press scheduling (C2) | Refactor plus 4 new |
| `runmgr.py` | successive halving over contestants with `metric.attempts()`; exploit; best-of-run | To build; replaces the attempt tournament and judge |

**Model calls** (one server, 3 slots, fixed roles so nothing starves):

| Slot | Role | Calls | Latency | Cadence |
|---|---|---|---|---|
| 1 "think" | Patient plans; robot config; attempt diagnosis | Prompts P3, P4, P7 | 5–36 s | Waiting games: back to back. Fast games: at t≈8 s, then after each explore round |
| 2 "fast" | Metric pick/teach; screen marks; clicker marks; actor | P1, P2, P5, P6 | 0.15–0.5 s (P1 thinking-light: 3–8 s, once) | On demand; idle otherwise |
| 3 "spare" | A second patient plan sample (temperature 0.7) for the run manager to compare; a parallel config candidate | P3/P4 | as slot 1 | Only in patient lane and explore |

**What runs on the CPU (target ≤ 25 ms per step):**
- vis: 3–8 ms;
- metric: 6.4 ms mean on this 1-CPU sandbox, likely 2–3 ms on Kaggle (GUESS, from your 18 ms p50 step there);
- screens hash: < 1 ms;
- robot step: 2–10 ms;
- grid parse: 5–15 ms, only on change.

**How the class is decided** (CPU evidence first; GUESS on thresholds, to be tuned on dev games):

| Signal | How | Decides |
|---|---|---|
| Drift test | 1.5 s with no input once "playing": frame change outside the HUD | Waiting (< 0.5% of pixels move) vs real time |
| Probe table | What each input moves | Keys vs mouse; one-button; steering (the view scrolls with the input) |
| Lattice | 2-D autocorrelation peak; ≥ 4×4 cells | Grid |
| Metric kind | rising with resets / cumulative / clock / cash | Per-attempt vs cumulative (restart policy) |
| Brief words | "turn", "click", "idle", "upgrade", "aim", "jump", "steer", … | Tie-break only |

**How the 10 minutes are used** (`runmgr.py`):
- **0–20 s:** start, probe, metric pick, classify.
- **20 s–4 min, explore:** successive halving over contestants. In fast games these are robot configs, the actor, one code contestant and pause-step; in waiting games, the plan styles. Each contestant gets ≥ 2 attempts or a 30 s slice, ranked by the metric. Per-attempt metrics use the attempt max; cumulative metrics use the gain rate.
- **4–9 min, exploit:** the winner plays, with one small mutation in 5.
- **9–10 min, best-of-run:**
  - per-attempt metrics: restart as soon as an attempt falls below the median attempt by the same moment (more draws);
  - cumulative metrics: keep exploiting.

**`sequence`, restarts and the best value:**
- Robots emit `sequence` programs at 50 ms resolution, timed from predicted events (C2).
- Restarts come from the screen memo in ≤ 1.5 s.
- The run manager never restarts a cumulative game, and never restarts while `metric.value()` rose in the last 3 s.

### A4. The six basics, one by one

**1. Getting in, and staying in.**
- **Mechanism:**
  - `screens.py` keeps a memo: screen key (16×16 mean-hash of the content box plus the text-region layout from `metric.find_text_regions`) → the input that left it.
  - A new screen gets one Set-of-Mark call (P5): it reads the marks; prefers PLAY/START/CONTINUE/OK and the easiest difficulty; never SETTINGS/CREDITS/QUIT/pause.
  - A countdown or loading screen (frames change, no input moves anything, digits change in the centre) is waited out, never pressed.
  - A revisit plays the memo at once.
- **Cost:** < 1 ms per step; one 0.3–0.5 s fast-slot call per *new* screen.
- **Test:** replay recorded menu sequences from the jam and pool games (frames plus the harness state from `steps.jsonl`) through `screens.py` with the stand-in model. Pass: time to first "playing" median ≤ 2 s and p90 ≤ 6 s; restart after "over" ≤ 1.5 s. Your lab 4 shows 70–225 s hangs.

**2. The score.** `metric.py` (A5).

**3. Game over and restarts.**
- **Death** = a metric reset (`metric._attempt`), OR a memo match to an "over" screen, OR agency lost for > 1 s on a still frame.
- **Restart** = the memo input, learnt with one P5 call the first time.
- **Guard:** never send a restart input while the metric rose in the last 3 s, or while the probe's agent still moves.
- **Cost:** nothing on the CPU.
- **Test:** the same replays. Pass: 0 restarts of a live game; no restart loop longer than 3 tries (Blarglike's "tap Space" loop).

**4. Controls.**
- `probe.py` runs once, in the first 3 s of "playing", as one `sequence` of about 2.5 s: 12 inputs × (150 ms tap + 50 ms gap).
- It diffs the frames around each tap against a no-input baseline.
- The resulting table decides WASD vs arrows, mouse vs keys, and what is "me".
- It feeds every robot config and the patient prompt ("ArrowUp moves the green square up 1 cell").
- **Also:** allow `lambda` in the sandbox (`kernels._STRICT_NODES`), and release all holds on every lane switch (`act.py`).
- **Test:** on 20 jam and pool games, the probe's key set matches the harness's real keys on ≥ 90% (CPU, local Chrome, no model).

**5. Model timing.**
- No model call sits on a 200 ms path.
- Fast games: the model configures robots at t≈8 s and after each explore round. It never steers.
- Waiting games: the model plans 8–20 moves per reply, so 36 replies give 300–700 moves (Blarglike today: one move per 3–10 s).
- Idle games: CPU clicks at 10–20 Hz. Today it is one click per 20–30 s.

**6. Variance.**
- Within a game: best-of-run and more attempts.
- Across runs: configure calls at temperature 0, so the run-to-run spread falls toward the organisers' 0.001–0.01.
- **Final pick:** two *different* designs. That gives E[max] +0.017 from noise alone (computed, σ 0.03), plus class diversity.

### A5. The score reader (`metric.py`): how it finds THE number

1. **Find** (CPU, every 2 s, every 10 s once the lock reads cleanly):
   - strong edges, smeared horizontally, labelled into text-line boxes;
   - boxes that stay in place across searches are the HUD; sprites appear once and are forgotten;
   - half resolution on frames wider than 1000 px.
2. **Pick** (one model call, P1): a Set-of-Mark picture (numbered boxes on the frame plus every box enlarged to 48 px) and the brief's scoring sentence.
   - The model copies every mark's text, then names METRIC, VALUE, KIND (current/best/total/cash/distance/time_alive/timer/level) and DIRECTION.
   - The copies double as **font labels**: each mark's glyphs are learnt one by one.
3. **Read** (CPU, the locked metric every 2nd step, cash games every step):
   - segment the glyphs and match each to its nearest template;
   - an unsure glyph (distance > 0.11) gives **no** reading and, if repeated, one teach call (P2: no-think, 16 tokens, ~0.15 s);
   - a reading whose glyphs are all very close (≤ 0.06) is taken at once; otherwise a change must be read twice;
   - text running past the crop, or a crop whose text height changed (a sprite over it), gives no reading.
4. **Judge** (CPU): every read region gets a behaviour class from its own series.

   | Class | Looks like | Is |
   |---|---|---|
   | rising | goes up, resets on death | **the current score** |
   | never_down / static | never goes down while another number resets | a high score |
   | oscillating | goes up and down | speed, health |
   | timer | falls about 1 per second | a countdown |
   | clock | rises exactly 1 per second | a survival clock: a proxy score for survival games |
   | cash | falls in chunks right after our clicks | money you can spend |

   A pick that behaves like speed, a timer or a high score is vetoed to the best other region, or re-asked with "mark N is NOT the score: it behaves like a timer".
5. **Outputs:** `value()`, `signal()` (cash → money earned = first + Σ rises; minimize → −value), `attempts()` (best of each attempt, split at resets).

**What it fixes from your logs:**
- SCORE=? in 90+ replies: the reading is now CPU, ~1.5 readings per second;
- mph as the score: vetoed;
- the high score as the score: vetoed;
- cash vs earned: `signal()`;
- "12m", "1,250/2,000", "~1200", "**1250**", "$2M", "1:23": parsed (M7);
- "gained 600155 in 45 s": a jump that big has to be read twice, and goes through the font check.

**MEASURED on CPU** (`runs/check_metric.py`, 120 s per scenario, this sandbox: 1 CPU, no cv2):

| Check | Result |
|---|---|
| M1 every HUD number becomes a mark | at 2.4 s |
| M2 locked score, 1,600×1,000, sans bold | reading ≤ 1 s old on 383/384 clear steps; **0 wrong** of 230 fresh values; 15 teach calls in 2 min |
| M2b 16 px serif, yellow on texture, 640×640 | 301/308 current, 0 wrong; 53 teach calls (small fonts need more) |
| M2c proportional font (Carlito) | 395/411 current, 0 wrong |
| M3 vetoes | speed → score at 13.2 s; high score → score at 28.6 s; countdown → score at 8.8 s |
| M4 behaviour classes | timer, oscillating, static, rising: all right |
| M5 cash with spending | earned 4,850 vs 5,200 knowable (−6.7%: buys in the same frame as a gain can't be seen) |
| M6 cost | observe mean 6.4 ms, p50 2.0 ms; HUD search p50 21 ms / p95 71 ms (every 2–10 s) |
| M7 13 HUD formats | parse |

**NOT TESTED:**
- real games;
- outline or shadowed fonts, pixel fonts below 10 px, numbers drawn as sprites, scores shown only on the game-over screen.

**The first real test** (day 2): replay lab frames from pool and jam games against the harness's own score readings in `steps.jsonl`. There is no noise problem: it is truth against reading.

### A6. Per class: expected score and the arithmetic

Weights are GUESSES for 16 hidden games: 10 genres, and the benchmark's 9 of 32 slow games. "Now" is calibrated to your measured h ≈ 0.15.

| Class (weight of 16) | Now | Design | Stretch | Why |
|---|---|---|---|---|
| Turn-based / grid puzzle (2.0) | 0.20 | 0.55 | 0.75 | Frontier median on these columns is about 0.64 (benchmark). Text map plus 8–20 moves per reply plus CPU execution |
| Idle / clicker (1.0) | 0.30 | 0.80 | 0.95 | CPU clicks at 10–20 Hz beat a human's click rate; buy order from marks |
| Menu / management / card (1.5) | 0.20 | 0.40 | 0.60 | Marks instead of coordinates; pause-step for real-time management |
| One-button reflex / runner (2.0) | 0.10 | 0.35 | 0.55 | Predictive `sequence` timing (C2); bimodal: a working robot gives 0.6–1.0 |
| Shooter / action (2.5) | 0.15 | 0.25 | 0.40 | aim_shoot + dodge robots, model-configured |
| Racing / steering (1.5) | 0.10 | 0.25 | 0.40 | steer robot on road colour plus obstacle field |
| Platformer (2.0) | 0.05 | 0.10 | 0.20 | Hardest cell. Pause-step with the model (C1) is the only real lever |
| Arcade classic (1.5) | 0.30 | 0.40 | 0.60 | Existing kernels, bound by class (not by the coach's choice) |
| Physics / sports / rhythm / drag (2.0) | 0.05 | 0.10 | 0.20 | rhythm robot; drag-aim through marks plus a parameter sweep |
| **h** | **0.148** | **0.325** | **0.484** | public 0.36 / 0.49 / 0.61 |

**The gain, by class (design − now):**

| Class | Gain in h |
|---|---|
| Turn-based / grid | +0.044 |
| Idle | +0.031 |
| Reflex | +0.031 |
| Menu | +0.019 |
| Shooter | +0.016 |
| Racing | +0.014 |
| Arcade | +0.009 |
| Platformer | +0.006 |
| Physics | +0.006 |

**Where it falls short:**
- 0.45 needs the slow classes at 0.75 *and* the fast classes at 0.33. Or the slow classes at 0.90 with the fast classes at 0.27 (computed).
- A fast mean of 0.33 is 2.3× the best frontier model on fast games.
- My design case reaches 0.235 on fast games. **The gap is the fast games:** platformers, shooters and physics have no lever I'd bet on beyond pause-step.

### A7. Can a 125B model write controllers that survive?

**Not at the rate needed, and you have measured this three ways:**
1. survival of 4 s against the planner's 15–18 s;
2. 59% rewrites;
3. no selection scheme helped.

**Move the weight to configs.**
- If you want one more try at code, give the model what a human programmer would have: the probe table, a 3 s trace of positions from the tracker, the robot library to call, and the *attempt video summary* (positions at death).
- Accept code only if it beats the current robot on 2 attempts.
- That is the run manager's normal contest, so it costs nothing extra.

### A8. The bold options, judged

| Option | Verdict | Numbers |
|---|---|---|
| Extra small VLM (3–8B) for perception | **No** | The CPU and the 0.15 s no-think read already cover it; VRAM is fine (~7 GB), but there's no measured gap it closes. +0.00–0.01 |
| BC/RL policy trained offline on open games | **No** | ~50 trainable games won't generalise across 10 genres from pixels; ≥ 3 weeks; +0.00–0.02 (GUESS) |
| Learned world model / frame predictor | **No** | Same data problem; the CPU's linear extrapolation (C2) gets the 200 ms horizon that matters |
| Whole-policy program synthesis with self-tests | **No** as a lever; yes as one contestant | MEASURED failure in your labs |
| `sequence` search with restarts as a simulator | **Narrow** | `Math.random` is seeded per page load, so a restart is a new level. Only fixed-level games qualify; keep the existing replay with its divergence check |
| Self-play on the jam set → strategy library | **Yes, small** | Few-shot configs per class in P4; +0.01–0.02; check on held-out only |
| Using the 9 h slack | **Impossible** | Lockstep counts late replies at full-speed frames (MEASURED, `lockstep.py`) |
| Encoding hidden-game statistics into sample-game scores | **Off limits** | It would leak information about the private games through the public board. Don't |
| Merging with a strong team before 22 Feb | **Yes, worth asking** | Non-technical, but it's the cheapest +0.05 there is |

### A9. What #1 is probably doing (GUESS) and how to match it

**What we know:**
- Same model and stack (his own wheels).
- 0.588 since 7 Dec, two weeks after the start: so not a long training effort.
- Above the frontier per-game oracle.

**The likeliest explanation:**
1. Rock-solid basics: start, restart, score.
2. The model plays waiting games with long plans, at near-human level.
3. CPU loops for clicking and timing.
4. Possibly sample solvers, as you have.

**How to match it:** A4 and A5 cover the first point; the patient and clicker lanes the second and third. The rest of the gap, the fast games, is where we would have to *out*-think him: C1 and C2.

### A10. The coverage map and the held-out protocol

| Input × time × objective × view | Lever | Expected | Tested by |
|---|---|---|---|
| Keys, waits, points, grid | Patient + grid.py | 0.55 | Blarglike (blind), 2048, jam grid puzzles |
| Keys, waits, levels, single screen | Patient | 0.5 | Jam puzzle games |
| Click, idle, money/points, menu | Clicker | 0.8 | A Dark Room, jam idle games |
| Click/drag, slow real time, survival, scrolling map | Menu lane + pause-step | 0.4 | Cave Bots (blind) |
| One key, reflex, distance/points, scrolling | Jump robot + C2 | 0.35 | Flappy, T-Rex |
| Keys, real time, survival time, single screen | Dodge robot | 0.3 | Off Line (blind) |
| Keys + mouse aim, real time, money/points, scrolling | aim_shoot | 0.25 | Asteroid Capitalist (blind), Asteroids |
| Keys, real time, distance, scrolling road | steer | 0.25 | Racer |
| Keys, real time, points, falling/paddle/maze | Kernels | 0.4 | Tetris, Breakout, Pong, Pac-Man, Hextris |
| Keys, real time, levels, scrolling platforms | Pause-step | 0.1 | Tiny Platformer |

**Cells nobody covers** (no test game, no lever):
- **drag-to-aim physics** (slingshot, golf power): needs a parameter sweep over drag vectors, scored by the metric;
- **text input** (word or typing games): the brief's words plus a model reply typed through `sequence`;
- **timing-bar sports** (power meters): the rhythm robot could cover it;
- **match-3 / swap puzzles** with click pairs: the patient lane with mark pairs;
- **two-player-style local multiplayer**;
- **mouse-steered real-time games** (snake by mouse).

Find jam or js13k games for the first four in week 1.

**Held-out protocol:**
- **Dev:** the 12 pool games, the 4 samples played blind, and the odd-numbered jam games (16).
- **Held-out:** the even-numbered jam games (17), never used for tuning.
- **Fresh held-out:** 20 js13k entries with hand-written readers. These are open source by rule, all genres, and take 15–30 min each per reader. Used only at milestones.
- **Keep rule:** a component stays if its **class-matched** paired gain on held-out is positive at 2 SE. Effects concentrate in their class: a +0.3 effect needs 3 pairs, +0.15 needs 11, +0.08 needs 36, +0.03 needs 252 (computed, sd 0.17).
- **More variety cheaply:** js13k archives, open-source itch.io HTML5 games, and Phaser example games, which are fast to wrap.

---

## B. Kestrel: keep, delete, rewrite

| Keep | Why |
|---|---|
| `agent.py` step shell, `act.py` DSL → `sequence` (20k-program fuzz), `brief.py` key parsing, `vis.py`, solvers, `local_eval/` (`--interleave`), `turnq.py`, `nav.py` | Measured robust; the lanes build on them |
| `kernels.FieldKernel`, `JumpKernel`/`JumpKernel2`, `BlocksKernel`, `PaddleKernel`, merge expectimax, `ClickKernel` | They become `robots.py` entries, bound by class |
| `core._starter` exits memo, attempt bookkeeping (`_attempt_tick`, `_attempt_end`), replay (`_replay_*`) | Absorbed into `screens.py` and `runmgr.py` |

| Delete | Why |
|---|---|
| `looks.py`, `judge.py`, the code gate (`_try`, `_dry_run`), skills, the epoch bandit (`_epoch_*`), `coach.Sensor`, `card.py` (keep its turn and direction parse, ~30 lines) | Lost or no gain (lab 7, v13, v15.1 review) |
| The v6 switches (`use_fast_turns`, `use_turn_recovery`, `use_live_review`, `use_v6_scoring`) and their code paths | Dead weight in a 2,057-line `core.py` |

| Rewrite | To what |
|---|---|
| `core.py` (2,057 lines) | A ~600-line dispatcher: perceive → phase → basics → lane → runmgr |
| `coach.py` | One module of prompts (Appendix) and reply parsers per lane; no free-form SCREEN/STATE/… protocol |
| `CodeController` | One contestant in the run manager; `lambda` allowed |

---

## C. Out-of-the-box ideas

| # | Idea | Mechanism | Why it generalises | Gain in h (arithmetic) | Days | Risk | Test without a submission |
|---|---|---|---|---|---|---|---|
| C1 | **Pause-step play** | The probe tries `p` and `Escape`: if motion stops and a second press resumes it, the game has a pause. Then: pause → think (slot 1) → unpause → play a 0.4–1 s `sequence` → pause | Most browser games ship a pause key. It turns real-time decisions into waiting ones for the model | Say 40% of fast games pause and gain +0.10: 11.5 × 0.4 × 0.10 / 16 = **+0.029** | 3 | Paused time still uses the 600 s; an overlay hides the screen (take the frame first); P may be an action key; **check the forum on its spirit** (the rules as written allow any game input) | CPU probe on 33 jam + 12 pool games: how many pause, and resume cleanly |
| C2 | **Predictive timing in `sequence`** | Robots predict the next event (gap, obstacle, ball) from tracked velocity and place the press on the exact 50 ms frame, inside a program that runs between decision points | Any reflex game; 5 Hz decisions become 20 Hz actions | Reflex class +0.15 on 2 games = **+0.019** | 2 | A wrong prediction wastes a press | Deterministic CPU sims of flappy and runner physics; pool Flappy and T-Rex (0 today) |
| C3 | **Set-of-Mark everywhere** | Every model click goes through numbered marks (`metric.find_text_regions` plus button blobs); the model answers with ids, never coordinates | Menus, shops, cards and idle games all have marks; VLM coordinates on 1600×1000 are imprecise | +0.10 on 2.5 games = **+0.016**, plus faster starts | 2 | Unboxed icons are missed; add blob marks | Replay recorded menu screens; pick accuracy against the right button |
| C4 | **Pixels → text map** (`grid.py`) | Lattice by autocorrelation → cell classes → ASCII map plus legend; the model plans on text; a CPU BFS executes "go to" moves | Language models plan on text grids far better than on pixels; any grid game | +0.20 on 2 games = **+0.025** | 3 | Non-uniform grids, isometric views | Lattice detection on 2048, Tetris, Blarglike, Pac-Man, Sokoban-like jam frames; held-out grid A/B (δ 0.2 → ~6 pairs) |
| C5 | **Attempt economics** | Per-attempt metrics: abandon an attempt that is below the median at the same moment; restart from the memo in ≤ 1.5 s | Best-of-N is the harness rule for every such game | 20 → 40 attempts gives +0.27σ ≈ +0.04 on ~4 games = **+0.010** | 1 | Misjudging cumulative games (`metric.attempts()` guards it) | Synthetic attempt-score sims; Off Line blind |
| C6 | **Diversified final pair** | Choose two finals with different lanes and settings, not two copies | Private is 16 unseen games: diversity hedges the class mix | E[max] +0.017 from noise alone | 0 | None | Arithmetic |
| C7 | **Few-shot config library** | Configs that won on dev games, distilled per class into P4 | It transfers the class, not the game | +0.01–0.02 | 2 | Overfitting to dev; keep only with a held-out gain | Held-out class A/B |

---

## D. The plan to 1 March

**The test budget:**
- **Labs:** ~24 game pairs per day, class-matched.
- **Submissions:** up to 5 per day, each about 6 h to score.
  - The public board's 12 hidden games give an sd of about 0.025 per run.
  - Four runs per arm give an SE of the difference of 0.0177, so the LB can see about +0.035 public (+0.047 h). Use it for **integration and regression** checks, as weekly A/B blocks: 5 runs of A and 5 of B over two days.
  - Classes with 0–2 games among the 12 public hidden ones are invisible there. They are decided in labs.
- **Per-arm logs:** `make_lab.py --interleave` (v15.1 review) keeps one log per (arm, game).

| Week | Build | Go / no-go (by the end of the week) | Submissions |
|---|---|---|---|
| 1 (29 Dec–4 Jan) | Metric lock in shadow mode, then live; `screens.py`; `probe.py`; dev/held-out split | Metric picks the true number on ≥ 80% of 30 dev games with < 1% wrong values (against harness truth); first play median ≤ 3 s; no LB regression (mean of 3 ≥ v14b − 0.02) | v14b ×3 (baseline), basics ×4 |
| 2 (5–11 Jan) | Patient lane + `grid.py` + marks; clicker lane | Held-out waiting-class paired gain ≥ +0.15 (≥ 8 pairs) | A/B 5+5 |
| 3 (12–18 Jan) | `robots.py` configs (P4) + aim_shoot, steer, collect + C2 timing; `runmgr.py` | Fast-class held-out gain ≥ +0.06 (2 labs, ~40 pairs) | A/B 5+5 |
| 4 (19–25 Jan) | C1 pause-step, C5 attempt economics, rhythm robot | Pause works on ≥ 25% of jam games; class gain on those ≥ +0.10 | A/B 5+5 |
| 5 (26 Jan–1 Feb) | Integration; ablation of every lane on held-out; first use of the fresh held-out set | Full agent ≥ v14b + 0.12 h on held-out | 2 candidates × 4 |
| 6 (2–8 Feb) | Hardening: a 32-game full rehearsal (5.3 h), timeouts, memory; prompt tuning on dev only | 0 timeouts, 0 crashes in 2 rehearsals | 2 × 4 |
| 7 (9–15 Feb) | Bake-off: 3 candidates | Choose 2 *different* finals by held-out plus the LB mean | 3 × 5 |
| 8 (16–22 Feb) | Feature freeze; team-merger decision by 22 Feb | — | Repeats only |
| 9 (23 Feb–1 Mar) | Buffer | — | — |

**The first 72 hours:**
- **Day 1 (29 Dec):**
  - Wire `metric.py` into `core._perceive` in **shadow mode**: log its reading beside the coach's SCORE and the harness truth. It changes no behaviour.
  - Decode at ≤ 1000 px long side with `draft()` for the reader.
  - Build `runs/check_metric_real.py` from recorded lab frames plus `steps.jsonl` truth.
  - Submit v14b ×3.
- **Day 2 (30 Dec):**
  - `screens.py` and `probe.py` (CPU).
  - Lab: shadow metric on 12 pool + 8 jam games, 2.5 min each. This is a measurement lab, not an A/B: pick accuracy and wrong-value rate on real fonts.
  - Submit v14b + shadow metric ×2 (latency, no regression).
- **Day 3 (31 Dec):**
  - Patient lane skeleton on the metric plus marks.
  - Lab: patient lane vs v14b on waiting-class dev games, ABBA, ~16 pairs.
  - Expected effect ≥ +0.2, so 16 pairs decide it.

---

## E. Code

**Files:**
- **`agent/kestrel/metric.py`** (new, ~800 lines): numpy and PIL; scipy's labeller when present, with a pure-numpy fallback.
- **`runs/check_metric.py`** (new): 11/11 PASS. Run it from `agent_src/kestrel` with `python runs/check_metric.py` (2 min per scenario, `--quick` for 60 s).
- **`cfg.py`**: `use_metric_lock: False`.
- `check_v15.py` and `check_looks.py` still pass (MEASURED).

**Integration, NOT TESTED:**
- In `core._perceive`: `self.metric.observe(rgb_reader, g.t, playing=g.phase == "play", acted=<last reply was a click>)`.
- On the fast slot: `need_pick()` → send P1 with `pick_request()`'s picture; `need_teach(t)` → P2.
- Shadow mode logs `metric.status()` every 5 s.

### Appendix: the exact prompts

**P1: metric pick** (fast slot, thinking budget ~512 tokens, once per game plus vetoes). The picture comes from `MetricLock.pick_request()`. The text is `metric.PICK_PROMPT`:

```
You see a game frame with numbered boxes (marks) on text, and below it each mark enlarged.
The game's brief says how it is scored: "{scoring sentence of the brief}"

1. Copy the text of EVERY mark exactly as shown, one line each: `<mark>: <text>` (write `<mark>: -` if it is not text).
2. Then answer, one line each:
METRIC: <the mark showing the number the game is scored on NOW, in this attempt; - if none is shown>
VALUE: <that number exactly as shown>
KIND: <current | best | total | cash | distance | time_alive | timer | level | other>
DIRECTION: <max | min>
Rules: a high score / best / record is not the current score. Speed (mph, km/h), health, lives, ammo, fps and
a countdown are not the score unless the brief scores them. Money: if the brief scores money EARNED and the
screen shows cash you can spend, answer KIND: cash.
[after a veto:] Mark N is NOT the score: its number behaves like a {timer|oscillating|best}.
```

**P2: teach** (fast slot, no thinking, max 24 tokens, stop at a newline). The picture is one crop enlarged to 48 px high:

```
Copy the text in this image exactly, character for character, on one line. Nothing else.
```

**P3: patient plan** (slot 1, thinking up to 4k tokens; slot 3 samples a second plan at temperature 0.7):

```
You are playing a game that waits for your input. Brief: "{description}" Controls: "{controls}"
Score now: {metric.value()} ({metric KIND}); best this run: {best}. Moves made: {n}; time left: {remaining_s} s.
What each input did when tested: {probe table, one line per input}.
{If grid.py found a lattice:} The board as text ({rows}x{cols}), legend: {legend}
{ascii map}
Last plan and what happened: {moves sent} -> {moves that changed the screen}, score {before} -> {after}.
Think about the goal, then give the next moves.
PLAN: <up to 20 moves, comma separated, each one of: {keys from the probe} | click <mark> | wait>
EXPECT: <what the board should look like after the plan, one line>
STOP_IF: <a condition that means the plan went wrong, one line>
```

**P4: classify and configure a robot** (slot 1, thinking up to 1.5k, at t≈8 s and after each explore round). The picture is a Set-of-Mark frame with blob marks:

```
Brief: "{description}" Controls: "{controls}"
Measured: the screen {moves|does not move} without input; the inputs move: {probe table}.
Score: {metric KIND}, {per-attempt|cumulative}. Attempts so far: {list of (robot, score, seconds)}.
Robots you can choose (pick ONE and fill its fields; numbers within the given ranges):
dodge{me, bad[], good[], margin_px 10-80, speed 0.5-2}
jump{key, me, obstacle[], lead_ms 50-400, hold_ms 50-300}
paddle{keys|mouse, paddle, ball, offset_px -40-40}
aim_shoot{move_keys, me, enemy[], fire: hold|click, lead 0-1, keep_dist_px 50-400}
steer{left_key, right_key, road_colour, bad[], lookahead_px 50-400}
collect{me, good[], bad[], margin_px 10-80}
rhythm{key_by_lane{}, hit_line_y, lead_ms 0-200}
blocks{} merge{} click{target, rate_hz 2-20}
Marks and colours refer to the picture. Reply with JSON only:
{"class": "...", "robot": "...", "config": {...}, "why": "<one line>"}
```

**P5: screen** (fast slot, no thinking, ~40 tokens):

```
This screen is not gameplay. Brief: "{description}" Controls: "{controls}"
Which numbered mark starts or continues the game? Prefer PLAY / START / CONTINUE / OK / RETRY and the easiest
difficulty. Never SETTINGS, CREDITS, QUIT, SHARE, LEADERBOARD or pause. If it is a countdown or loading screen, answer WAIT.
Answer: <mark number> | KEY <key> | WAIT
```

**P6: clicker priorities** (fast slot, thinking-light ~256 tokens, every 20–30 s):

```
An incremental game. Score: {metric.value()} ({KIND}), +{rate}/s over the last 30 s. Marks are buttons.
Brief: "{description}"
List the marks to click, best first: the main producer to click repeatedly, then purchases that raise the
rate most for their cost. Never click marks that reset progress (prestige, new game) before minute 8.
MAIN: <mark>
BUY: <marks in order>
NEVER: <marks>
```

**P7: attempt diagnosis** (slot 1, thinking up to 1k tokens, after an attempt that was worse than the best):

```
Robot {robot} with {config} lasted {s} s and scored {v}; the best attempt so far scored {best} with {best_config}.
The pictures are the last 3 frames before the attempt ended (the player is mark 1).
What killed it, in one line, and which ONE config number to change, and to what?
CAUSE: <...>
CHANGE: <field> = <value>
```
