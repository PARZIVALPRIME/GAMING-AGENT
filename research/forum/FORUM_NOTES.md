# Kaggle forum notes: Generalist Gaming Agent (collected 2 Jan 2027)

Collected by us from the public Kaggle discussion pages, because the research agent cannot open Kaggle.
Quotes are short extracts; every item has its thread link. Rank = the poster's rank shown on 2 Jan 2027.

## Host / Kaggle staff statements

- **Daily submission limit is now 1 per day** (was 5). Failed runs count. Staff: MartynaPlomecka.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/771151
- **Human baselines:** "They did test the games on humans - humans perform 70%" (Tong Hui Kang), host Matin Urdu:
  "Correct! ... the performance for this benchmark was measured against a relatively strong baseline."
  Host on adapting: "part of the challenge is online adaptation to the game ... try to play the four public games
  without looking at the brief at a 10 minute time-limit ... it is very easy to perform quite well."
  Benchmark site: https://generalistgaming.org/ (organiser: GARC, Generalist Agent Research Collective).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/765426
- **Sample-game controllers (branching on game_id):** asked, no host ruling yet (thread open since ~1 month).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762534
- **Distillation from a paid API model (DeepSeek via OpenRouter):** asked by **theredbluepill (rank 13)**, no answer yet.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/774266
- Other clarification threads (not read in full): ChatGPT / AI coding assistants
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761341 ; team merge cap
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/771653

## Measured results posted by participants (most useful)

### Run-to-run noise (same code, public LB)
- diegom@rtin (rank 277): kindasomethin 0.388 notebook unchanged: 0.355 / 0.363 / 0.324 (mean 0.347); 0.399/0.415
  notebook unchanged: 0.319 / 0.389; own variant: 0.395 / 0.367 / 0.332; a public notebook 4×: 0.385 / 0.389 / 0.387 /
  0.378. "Per-submission noise for this stack is closer to ±0.035 than ±0.01 ... Compare candidates on the mean of 3+
  replicas ... A public 'Best Score' is a max over many tries." One game, identical agent, 3 runs: 1376 / 2930 / 6586.
- evgendvorkin: four reproductions of the 0.429 architecture: 0.385 / 0.354 / 0.384 / 0.357 (mean 0.370).
- Mark Hall (rank 295): 0.388 notebook averages 0.347, **0.401 notebook averages 0.370** (first real mean-vs-mean gap).
- Planto (rank 52): identical code 0.406 and 0.371.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295 ,
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766900

### Things that HURT on the leaderboard (measured)
- **Pixel reflexes overriding the model** (static-screen nudge, unstick) firing while the model was healthy:
  0.305 vs ~0.36 baseline (**−0.06**). They replaced ~12% of model actions in one game.
- **Game-over detector + restart** (3 s static screen + model "is this game over?" check, then brief restart keys):
  **0.227 and 0.219** (vs ~0.36). Helped one local game (100 → 1400), crashed on LB "likely from false positives on
  slow/puzzle games plus extra model calls stealing actor time". kindasomethin reports a learned restart handler as
  null (0.547 vs 0.547, local).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295
- **Lower coach thinking caps** (1500 tokens) caused controller code cut-offs: 0.374. Planto keeps floors of 2400
  (discovery) and 1200 (cruise).
- **Specialised solvers** raised a local 10-game score 64.5% → 82.1% but the public LB went slightly down
  (evgendvorkin): "developing specialized solvers leads to overfitting on the local benchmark".
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/765426
- A synthetic-arena controller tuned to collect 30% more items: won 1, lost 4, tied 1 on real games; dropped.

### Things that helped or look promising
- **Planto (rank 52), "APC" supervisor, 7 public scores 0.392–0.406:** game-agnostic supervisor over actor + coach +
  20 Hz controller. Priorities: survival > actor latency (EMA ≤ 420 ms) > score velocity. Per-controller **KPI
  ledger + rollback** (if a controller stalls 18–36 s or keeps resetting, one KPI line goes into the coach context and
  the coach can restore the best earlier controller). "Clean current-life stagnation breaker": parse the current-life
  score, ignore static best-score labels, one nudge only after 60 s and 3 flat readings. Flash auto-resume (0.4–10 s).
  128K/96K KV prefix caching; extra output fields hurt cache hits and coach quality. Paired cloud-lab: 14-game mean
  0.139 → 0.171; 11-game 0.139 → 0.191.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766900
- **phnghiapro (rank 44):** best public 0.458, mean ~0.42 over 3 runs, ~0.40 over last 5; uses the public sample-game
  solvers; LLM agent plays the rest. Has a 22-game dev set and a simulator; judges changes on repeated runs;
  **model-free pilot for one-button flying games: 0.97 locally where the LLM agent scores 0.**
- **Bryan Brown:** new version 1.0 twice on a 2048-style game (submitted version 0.34); falling-block 0.81 vs 0.02
  (one session).
- **Mark Hall:** hand-built model-free control for aiming, dodging, steering: "about 2 to 20 times my LLM agent on five
  games" (local, hand-tuned).
- **yuji y (rank 282, 0.411):** public LLM agent + small fast controller; OFF LINE steering 335 vs 47 on the same
  course; three other layouts 321 / 296 / 321; "the controller is narrow" on 4 of 20 unseen games.
- **JunHan Sun:** "Small programs react on every tick, and a model writes them on the spot for each new game";
  96 GB GPU running ~120 full games/day; plans expert iteration (model writes programs for ~30 practice games, keep the
  best, teach the model on them).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/770671 ,
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766682

### Timing, startup, engineering
- SGLang ready times on RTX Pro 6000: 554, 707, 721, 937 s. Declare ready by 840 s and play degraded until the model
  is up. `wait` without `duration_ms` is rejected.
- Model load speed varies by machine: ~1 in 4 sessions reads weights slowly (one 14 MB/s; one took ~25 min). Load in a
  background thread; model-free fallback plays meanwhile. A program's last state is held 10 s after a `sequence` ends:
  end every plan with an empty step to release keys.
- Planning advice (Vignesh B S): separate look-ahead from commitment; commit 0.6–1 s when the screen changes fast,
  2–4 s in predictable stretches; **replan early when the frame changes more than expected, score/health moves, or the
  agent is not where predicted**; log how often and why plans are cut.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/774751
- To hit the next 200 ms grid point a reply must arrive within 199 / 149 / 99 ms for a handout lag of 0 / 1 / 2 frames.
  Full 1600×1000 JPEG decode 20.9 ms with Pillow; 1/8 grey draft decode 2.3 ms.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762744

### Models tried
- Lumine2 (https://huggingface.co/LumineResearch/Lumine2-EN): trained on human actions with ~100 ms lag; "mostly
  generates blank actions", cannot start games; SFT + RL "still works bad".
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/764170
- Gemma 4 12B vision planner: 0.072 public (one team). Suggested: MiniCPM-o-5_5.
- "Smaller Qwen4 local model" used by Mark Hall for fast local iteration.

## Papers, benchmarks, datasets linked from the forum (for the research agent to read)
- AutoPILOT: A Visual Agent Harness for Real-Time Gameplay: https://autopilot-harness.github.io/ (pdf:
  https://autopilot-harness.github.io/assets/autopilot.pdf)
- miHoYo: A Generalist Vision-Language-Action Foundation Model for Long-Horizon Real-Time Game Agent (slow + fast
  reasoner, streaming): https://mihoyo-gamer.github.io/
- LightDecision (fast structured-head decision model): https://lightdecision.github.io/
- Speculative Self-Distillation enables Efficient Knowledge Internalization: https://arxiv.org/abs/2611.12016
- AutoFA: Towards Targeted AI Improvement (NVIDIA): https://huggingface.co/blog/nvidia/autofa
- QuickGameBench (1-minute games, thinking fast; public games + repo): https://quickgamebench.com/
- Generalist Gaming benchmark site (organisers): https://generalistgaming.org/
- GGA game gym (24 offline games, 13 new; paired-comparison script with 90% interval):
  https://www.kaggle.com/datasets/abishek9324/gga-game-gym (we have it: `gga_v22/data/gga-game-gym.zip`)
- hengck23's workflow: record human play → have Claude read replays and write agent code → log bottlenecks → repeat;
  prompt "hypothesis → verification"; a "play/cheat skills" file (how to trap enemies, how to shoot).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761749

### The most important numbers in the forum (solver-free scores)
- **Madjou:** the public "GGA Agent 0.429+" with its 4 sample-game solvers **switched off** averages **0.187** public
  over 3 identical submissions (0.181 / 0.194 / 0.186). With solvers the same stack averages ~0.37. **So ~0.18–0.20 of
  a typical public score comes from the sample-game solvers, and the generalist part scores ~0.19 public (≈ 0.25 mean
  on the 12 hidden public games).** Our v12 also contains sample solvers (`use_solvers`, branches on `game_id`).
- Same agent, same game, two runs: Crumble Invaders 66,943 vs 2,035; Zero Volt X 17,100 vs 2,425; 2048 6,628 vs 1,792.
  In Crumble Invaders the good run discovered early that "bonding with invaders multiplies the score"; the bad run knew
  the command but judged it "not yet needed". **Strategy discovery, not control, made the 30× difference.**
- Rejected by Madjou (failed pre-set criteria): telling the coach the score is stuck; restarting coach context
  (Klondike 0.08 vs 0.14); turn mode for keyboard games; loop detection from screenshots; **model writes the game's
  rules then searches (0 valid simulators of 18)**; input-delay compensation; immediate repair of rejected controllers
  (3 of 549 rejected); reminding the coach of unused commands; pre-launch controller checks on past frames.
  EXP7 silently drops digit keys (`tap 1`).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/774937
- **Daniel Andres Miranda (no solvers):** "The harness matters more than the backbone. The same 125B model scored 0.098
  in our agent and around 0.39 in public stacks." Gemma 4 E4B alone 0.027; Lumine2-EN at 5 Hz 0.092; Lumine2 + Gemma 4
  31B coach 0.114; + CPU perception layer 0.123; Qwen4-35B-A3B + multi-turn memory 0.036.
  Frozen-screen rule that worked in replay: after any motion ≥ 0.15%, if the screen stays < 0.02% changed for 12 turns,
  press the brief's start key; judge restart success over a 2-turn window (games react one turn late). Replayed over
  92 runs: fired 30 times, never while the score was changing.
  Bench hygiene: `bounce_back`, `pulsegrid`, `a_dark_room` score 0 for any agent; the open jam set contains copies of
  sample games (e.g. `off_line`).
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/769714
- Level seeds matter: a deterministic bot scored 5 / 16 / 5 (racer) and 83 / 90 / 125 (platformer) when only
  `GGA_SEED` changed. The kit's runner has `--salt` to seed games as the evaluation does. Pair runs by game and seed;
  with a 90% interval, 4 games give ~12% false "different", 8+ games 6–7%. Add games before repeats.
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762902
- Victor Neves (rank 55): stall alerts and context restarts "looked good, but neither showed a gain". On ARC-AGI-3
  comparisons: GGA is real-time, "tokens per second is a crucial variable".
  https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/775679

### What this implies (our arithmetic)
- Public = (4 × sample mean + 12 × hidden mean) / 16. With sample solvers near 0.8–1.0, a public 0.39 means a hidden
  mean of ~0.19–0.25. The leader's 0.620 means a hidden mean of **≥ 0.49** even with perfect samples.
- **The private board has no sample games.** For most public-stack teams the private score will be ~0.19–0.25.
  A team with a generalist at 0.30 hidden would beat nearly everyone on private.

## Threads seen in the list but not yet read (titles + links)
- Sharing my code: a public repo for a small agent with no model (MIT): https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/773819
- GGA Practice Pack: three of the 14 games may score 0 for any agent: https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766155
- Play the public games here (Tong Hui Kang): https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761698
- Maybe Useful test set (alex chilton): https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761671
- Maybe useful materials (OsakanaTeishoku): https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761501
- Training data on public games: https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766753
- Whats the deal with blarglike?: https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/764736
- Do all evaluation games fit their window?: https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/772840

## What the forum does NOT show
No top-10 team (Daniel Franzen 0.620, Preferred Gaming Agent 0.598, insuperabilehart, Glenn D, Keith Tyser ...) has
posted their method. The best documented public means are ~0.37–0.42. Ranks 13 and 21 are asking about distillation
and sample-game controllers, which hints at what they work on.
