# Kestrel v14: design for unseen games (external review, 28 Dec 2026, as received)

Note from the team (29 Dec): the `ledger.py`, `check_ledger.py` and `HISTORY_NOTES.md` this review refers to were never delivered to us and are not in the repo. The `read_number` bug in section 1 (R1) is confirmed: `coach.read_number` removes spaces, so "600 155" reads as 600155.

---

Labels: **[MEASURED]** = file and line given; **[PUBLIC]** = a public notebook's claim, not re-verified; **[GUESS]**; **[NOT TESTED]**.

**The answer in four sentences.**
1. Kestrel today is an unmeasured rewriter: the coach sends a new controller about every 25 s, the newest one always plays, and nothing reliable says whether play is working.
2. The agent should be a measured learner: CPU skills play, the fast model lane points and chooses, the slow lane reflects after a failure, and one ledger decides who keeps playing.
3. The first step is built and tested on CPU (`use_ledger`, default off).
4. No change in this document has a measured score gain yet, and the lab as it is run today could not show one below about 0.10.

## 1. Diagnosis

**R1. The agent explores for the whole game and never exploits, because it has no progress signal it can trust.**
- **Lab 6, 48 games:** 1,091 coach replies, 471 with new CODE. Leaving out the games a kernel holds, 464 of 785 replies (59%) carry new CODE: about one new controller per 25 s.
- **The newest controller is usually not the best.** On Off Line played blind, the brief planner lasted up to 30.6 s per attempt; the coach's code lasted 3.6–7.6 s.
- **The signal that should arbitrate was corrupt.** "gained 600155 in 45s" came from a reply holding two numbers: `read_number` removes spaces, and two such readings confirm each other in `_poll_sensor`.
- **Four separate rules act on the score,** each with its own filter: `_tournament`, the hold in `_offer`, `_in_trial`, `_epoch_next`.
- **False restarts.** A restart input is replayed whenever a still screen resembles a past game-over screen. On 2048 this ended 10 attempts after 1.6–46 s each.

**R2. The model is asked for its weakest skill at its slowest setting, and is barred from the games that wait for it.**
- **First reply:** median 17.2 s, p90 31.5 s.
- **The CODE cannot see.** In public logs `s.me()` found the player in 0 of 22 requests. A colour search found it in 56 of 158 frames; an appearance learned from a box the model drew found it in 147 of 158 [PUBLIC].
- **Turn mode:** median 3.3 s per reply with 1–4 taps per reply, and the fast lane is excluded there. Blind Blarglike: 2 against 902.

**R3. We tuned and measured on the wrong instrument.**
- The only real gains are classic kernels on their own classic games.
- Identical code differs by 0.026–0.074 in pool mean (sd 0.051 for a difference of two runs), so one run per arm detects only differences of about 0.10.

**What we are wrong about:**

| Belief | Why it is wrong or unproven |
|---|---|
| A restart replays the same level | `Math.random` is seeded once per document, so an in-game restart continues the random stream. Replay lost on Off Line: 0.086 vs 0.129. |
| Hidden mean = (LB×16 − 4)/12 | This assumes the solvers score 4.0. A solver-only public notebook scored 0.196, which is 3.14. The only direct measure of the hidden mean is v9: 0.147. "v12 is our best" is not established. |
| CODE and the actor each help (lab 2) | 0.185 vs 0.119 and 0.128, one run each: a difference of 0.06 against an sd of 0.05. Not established. |
| The score contest did not help (lab 6) | Never really tested: its readings were corrupt. |
| A CPU digit reader is needed | The model sensor reads in 0.14–0.17 s; the reading was fine, the bookkeeping was not. |

**Extra fact:** a page reload is the only true reset to frame 0 with the same seed, and the harness keeps the best score across it. Using it relies on a recovery path [NOT TESTED]; ask the organisers first.

## 2. Target design

**The pipeline:**
- **Game card:** a text-only model call on the brief gives the kind (live or turns), the metric, the start and restart inputs, the keys and the roles.
- **Perceive (CPU):** blobs with ids, motion, agency, a screen signature.
- **Bind:** 1–3 model calls per game on a picture with numbered marks ("player = 3, hazard = 5 7").
- **Skills (CPU):** go-to, avoid, aim-fire; timed presses at 50 ms through `sequence`; click lists; grid walk.
- **Tactician:** a no-think call (0.3–0.6 s) that picks a skill and a target, or plans up to 8 moves.
- **Reflector:** a thinking call on a death or a stall, at most 1 per 20 s. It changes one parameter, and writes CODE only when every arm has been near 0 for 60 s.
- **Ledger (CPU):** one rule for who plays, fed by the score sensor.

**By genre:**

| Genre | Who plays | Progress signal | Main risk |
|---|---|---|---|
| Menus | brief inputs, then `@button`, then the tactician clicking a mark | screen change | clicking the wrong menu item |
| Action, shooter | planner skill bound by marks | score sensor | player not found |
| Racing, dodge | planner with a path role | attempt length or sensor | inertia and rotation break the velocity model |
| Platformer | hold toward the goal plus timed jump; replay prefix | new screens, sensor | no readable progress |
| Puzzle, grid | tactician plans 8 moves, CPU presses and checks each | sensor, level change | reasoning quality |
| Roguelike | the same, plus grid walk to a mark | sensor | moves that cost a resource |
| Strategy, tower defence | tactician click lists; reflector sets the build order | sensor (money, time) | slow start |
| Idle, clicker | click-list skill at full rate; tactician buys upgrades | sensor | none large |
| Rhythm, one button | timed-press skill at 50 ms | sensor, attempt length | 200 ms decision lag |

## 3. Ideas ranked by expected gain per day (GUESSES)

| # | Idea | Gain in hidden mean |
|---|---|---|
| 1 | Ledger: a trusted score and one rule for who plays | +0.02 to +0.04 |
| 2 | A better instrument: hidden-only submissions (`play_published: false`), a jam pool, 2+ runs per arm, process numbers in lab tables | indirect |
| 3 | Coach contract: bind first, CODE only on request, short routine replies | +0.01 to +0.03 |
| 4 | Turn executor: plans of 8 checked moves, the fast lane allowed in turn mode | +0.02 to +0.03 |
| 5 | Marks binding | +0.02 to +0.04 |
| 6 | Reflector | +0.01 to +0.02 |
| 7 | Timed-press skill | +0.00 to +0.02 |
| 8 | Replay prefix, only where levels are fixed | +0.00 to +0.02 |

**Rejected:**
- a smaller, faster vision model: 0.036 vs 0.091 [PUBLIC];
- a different large model;
- more classic kernels and prompt tactics;
- a CPU digit reader.

## 4–5. Plan and deletions (summary)

- **Decision rule:** each change is judged by a process number named before the lab (controllers installed, first-reply time, moves per minute, player found), plus the pooled score over 4 or more runs per arm.
- **Class probes:** submissions that play only one class of games. The reviewer itself says the team must agree this use of the leaderboard is acceptable.
- **Delete:**
  - the epoch bandit, the score-rate tournament, the hold and the kernel trial (the ledger replaces them);
  - the v6 switches;
  - the classic kernels from the general path;
  - the tactics block in the prompt;
  - `use_replay` as it is.

## 6. Ledger rule (summary)

- `candidates(text)` never joins two numbers. `ScoreTrack` follows the number that continues the series and credits rises only, each seen twice.
- **Who plays:**
  - The coach's first controller plays at once; later ones are challengers. A challenger plays a 40 s slice and stays only at 1.25× the gain rate.
  - After two losing challengers the best arm plays longer between trials.
  - A record run that is still gaining is not interrupted.
  - After 25 s with no gain, a waiting challenger plays.
  - In the last 150 s the best arm plays to the end.
  - Without a trusted score the only rule is 40 s between controller changes.
- **Restarts:** a known waiting screen is not left while the score rose in the last 8 s.
- **CPU results:** with a good controller and a worse challenger every 12 s, the good one played 20% of the time with the v12 hold, 16% with the v13 contest and 73% with the ledger. NOT TESTED with the model or on a real game.
