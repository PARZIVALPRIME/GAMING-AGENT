# V5 REPORT — Generalist Gaming Agent: what can double our unseen-game score

Research round v5, 2 January 2027. Companion files in this folder: `V5_WHAT_WE_KNOW.md`, `v5_S.md`, `v5_E1.md` … `v5_E8.md`, `V5_BRIEF_FOR_ENGINEER.md`, `V5_SOURCES.md`.

## 0. What I could not access (read first)
- **Kaggle pages** (by design): Tufa's and Turducken's ARC-AGI-3 write-ups on Kaggle, any GGA notebook by a top-10 team (none appears to be public), forum threads beyond `FORUM_NOTES.md`.
- **Web pages seen only in part**: AutoPILOT (project page, not the PDF); Continual Harness (abstract and a course summary, not the PDF); Turducken paper *Abundant Tokens, General Tools* (title and blog summary only); PRO-LONG (news summary only); generalistgaming.org per-game data file (not fetched).
- **Our folder, not read**: `kestrel/runs/frames_*` (≈ 5,200 images), `generalist-gaming-agent/kit` and `assets` (binaries), `handoff/zips`, `experiments/*.ipynb` lab notebooks (their logs in `logs/` were read instead), `drafts/`, `experiments/gga_pool_src.zip`, the executed req_211/212 notebooks (their reports were read), most of the 28 older `ref_workbooks` (headers only). `.env` was never opened.
- No public method from a top-10 GGA team exists; section 7 is inference from public footprints.

## 1. Top line
1. **The top of the board is the ARC-AGI-3 field.** The leader won ARC-AGI-3 Milestone 2 and publishes the serving stack every public notebook (ours included) runs; Preferred ARC, Tufa Labs, Turducken's Keith Tyser, Majkel and insuperabilehart are ARC-3 alumni; Tyser: "a lot of the ARC-AGI-3 work translates well". The leader reached 0.588 five days after launch with ≤ 25 entries — a ported harness, not board tuning.
2. **Their shared recipe is a discovery-first agent**: the model keeps one long conversation with its reasoning, inspects frames with tools (differences, objects, death frames), **runs small experiments to find what scores**, writes down verified facts, and only then commits code.
3. **Our logs show exactly that gap**: tower_guard never started a wave in 6 minutes; brick_breaker read a best-score label; v12 is at or below a random agent on 5 of 24 gym games; 40% of runs stop improving for the last half of the game; the coach forgets its own reasoning every three turns.
4. **Idea most likely to double unseen scores:** a **discovery protocol** (model-free input census in the first ~20 s → coach hypotheses with explicit tests → harness-run verification → verified notes) on top of a **persistent, cache-stable coach conversation**, with the **league** choosing among measured controllers. Estimated Δ +0.10 to +0.25 per unseen game combined (C; failures it targets are measured, A).
5. **Confirmation:** a paired 12-game, 10-minute GPU lab with a noise arm shows Δ ≥ +0.04 with the 90% interval above zero, and the CPU census finds the scoring input in ≥ 14 of 18 gym games.

## 2. Stuck problems (full answers in `v5_S.md`)
| # | What is really going on | Answer |
|---|---|---|
| S1 | Top 10 ≈ ARC-AGI-3 harness alumni; hidden mean ≈ 0.51 for the leader | Ranked hypotheses (§7); H1 testable now |
| S2 | sd 0.021 per submission + solver variance + poor local→Kaggle transfer | Hidden-only submissions; paired lab with noise arm; low-variance intermediate metrics; failure detectors on logs |
| S3 | Scoring input never performed; wrong number read | E1 discovery protocol |
| S4 | Four different causes share one symptom (frozen screen, best label, controller ceiling, missing start input) | Frozen-screen rule only for restarts; strategy rotation for the rest (E3) |
| S5 | 192 installs, hold trusts best labels, best of first 5 programs = 1.62× average | League + score-kind gate + parallel variants |
| S6 | Per-game causes differ; two general tools cover most | Census + a coach that can compute (grids, solvers, animation frames) |
| S7 | Start step mostly works | Census at start; frozen rule; log time-to-first-play |
| S8 | 80% exact where a number exists | Discovery picks a proxy with a trust check |
| S9 | 2 slots; coach 1.5–31.5 s | 4 slots with priorities; cache-stable prompt; thinking floors |
| S10 | No stronger open model fits | Keep Flash-Next; bound with a 27B sensitivity run; distillation only with a ruling |
| S11 | Clicks unverified; model cannot compute in play | Click verification; solver code; macros |
| S12 | Per-game log-ratio sd 0.78 | 3-arm decomposition (same seed twice + new seed) |
| S13 | +0.18–0.20 public, 0 private | Keep unless the host rules against; judge changes on hidden-only runs |
| S14 | Cache-hostile coach history; hold trusts best labels; stale 20–30 s replies; no diversity arm; requests without noise arm | Fixed by E5, E3, E2 and the test design |

## 3. Best single next submission
**Resubmit v12 with one setting changed: `KESTREL_CONFIG["play_published"] = False`** (cell 1 of `submissions/version-12-0.392.ipynb`).
- *Why:* it turns the public board into a direct estimate of our **unseen-game mean** (public × 16/12), the only quantity the private board rewards, free of sample-solver variance. It is the baseline every later hidden-only candidate is compared with (v09 measured 0.147 this way on older code).
- *Risk:* no public-rank gain that day; one read has ≈ ±0.047 uncertainty on the hidden mean, so it measures level, not small differences. Everything after it should also be hidden-only until the final two selections (which keep the solvers).

## 4. Master ranked table
Δ is per unseen game (private board); public effect ≈ Δ × 12/16. Transfer test: (a) no simulator (b) ≤ 200 ms or off the critical path (c) unseen game from pixels + brief (d) one GPU offline (e) not in C3/C4.

| Rank | Idea | Mechanism | Δ per unseen game | Δ public | Grade | Key sources | Transfer (a–e) | In v12 / 0.429? | Where it goes | Cost | How it fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Discovery protocol** (E1) | Model-free input census → hypotheses with tests → harness-run verification → verified notes | +0.05 to +0.15 | +0.04 to +0.11 | C (failures: A) | EMPA; Duck; Franzen M2; Tufa final; AutoPILOT; req_221 logs | all yes | no / no | new `kestrel/census.py`; `core._decide`, `_coach_text`, `_maybe_act`; `brief.py` | ~1 week + 1 GPU lab | probing pauses the game; lag attribution wrong; model ignores table |
| 2 | **Persistent thinking context, cache-stable** (E5) | Append-only per-game conversation with reasoning, byte-exact resend, notes, league table | +0.02 to +0.06 | +0.02 to +0.05 | B/C | Franzen M2 ("large regression" without thinking); Turducken cache fix; 0.429 `CoachConvo` | all yes | no / yes | `kestrel/coach.py` `Coach._run`, history | 1–2 days | slower replies if cache misses; context poisoning |
| 3 | **League + score-kind gate + parallel variants** (E3/S5) | Keep the measured best controller; 2–3 variants per coach cycle in parallel streams | +0.02 to +0.05 | +0.02 to +0.04 | A-lab/C | v24/v25 lab; raju 1.62×; Planto ledger; ARC throughput data | yes | partly (league built, off) / partly | `atlas/league.py`, coach slots | rebase req_251 | wrong readings; variants slow the coach |
| 4 | **Safe stagnation policy** (E3) | Restarts only by the frozen-screen rule; flat current score → rotate strategy, never restart | +0.02 to +0.05 | +0.02 to +0.04 | B/A-forum | forum frozen rule (92 runs); AutoPILOT retries; Luby | yes (replay-tested) | no / no | `core._starter`; league | 2–3 days + replay test | rotation hurts slow growers |
| 5 | **Coach that can compute** (S6/S11) | Grid/component extraction + model-written solver code; click verification; animation frames | +0.02 to +0.05 | +0.02 to +0.04 | C/B | AutoPILOT Trichromat; Franzen animations; Duck REPL | yes | no / no | `CodeController` helpers, `vis.py`, coach images | ~1 week | grid extraction wrong on stylised art |
| 6 | **Primitive library + diversity babbler arm** (E2) | Generic, census-bound primitives as league arms | +0.02 to +0.06 | +0.02 to +0.04 | C/A(random ≥ v12 on 5/24) | v12 kernels; forum pilots; EA SEED | yes (arms, not overrides) | partly / partly | `kernels.py`, league | 1–2 weeks | mis-bound primitive plays the wrong objective |
| 7 | **Verified helper library across games** (E6) | Keep helpers that passed a live check; few-shot templates by mechanic | +0.01 to +0.04 | +0.01 to +0.03 | B/C | Voyager; Continual Harness; host design (memory across games) | yes | no / no | coach prompt, new `library.py` | ~1 week + practice runs | stale/wrong helper reused |
| 8 | **Serving: 4 slots, cache hygiene, later expert pruning** (E4) | More useful tokens per second for discovery and variants | +0.01 to +0.04 | +0.01 to +0.03 | B | Tyser blog; Franzen serving | yes | partly / partly | serving cell flags | days | KV eviction collapse |
| 9 | Distillation from API teacher traces (E6) | SFT on discovery/controller traces | 0 to +0.05 | same | B mixed | Tufa teacher tools; QuickGameBench negative | needs ruling | no / no | offline | weeks | no transfer; ruling |
| — | Not recommended: model swap; VLA/decision models; learned world models; game restart on stagnation; per-game solvers for unseen games | | ≤ 0 | | B/A | C3/C4; forum; E4/E7 | | | | | |

**Arithmetic for rank 1:** if 4 of 24 games that now stall on a missing input (tower_guard type) gain +0.4 → +0.07; if 8 more reach their scoring mechanic earlier for +0.1 each → +0.03; total ≈ +0.10. **Combined ranks 1–4** (overlapping, not additive): +0.10 to +0.25 → unseen mean from ≈ 0.20 to 0.30–0.45. Reaching ≥ 0.45 requires ranks 1–2 near the top of their ranges; I found no single idea with evidence of +0.10 alone at grade A or B.

## 5. E1 discovery protocol — summary (full text `v5_E1.md`)
Phase 0 (0–3 s) parse the brief into inputs, start keys, score description and named modifiers → Phase 1 (~20 s) model-free census: pulse each input, measure what moved, what changed in the HUD and the score box, with lag-1 attribution → Phase 2 first coach look returns `SCORE_BOX`, `SCORE_KIND`, ≤ 4 `HYPOTHESES` with `TEST`/`EXPECT`, and a first controller → Phase 3 (25–90 s) the harness runs the tests and records verdicts in notes → Phase 4 (90–120 s) the league commits; discovery reopens only after 60 s flat with ≥ 3 readings.

## 6. Other sections — summaries
- **E2 primitives (`v5_E2.md`)**: 10 primitives (field dodge, aim-lead, paddle, one-button timing, steering, grid BFS, frontier explorer, click economy, board planners, diversity babbler), each with detection, parameters, live check and drop rule; arms, never overrides.
- **E3 attempt policy (`v5_E3.md`)**: restart only by the frozen-screen rule; rotate strategy on flat current score; 15% diversity budget; replay test with zero firings within 20 s of a score increase.
- **E4 model (`v5_E4.md`)**: keep Flash-Next W4A16 + MTP on Pennyroyal; 4 slots; append-only cache-stable coach; actor ≤ 350 ms, discovery ≤ 15 s, routine 3–8 s; expert pruning only after a paired lab.
- **E5 coach (`v5_E5.md`)**: append-only thinking context, fixed system prompt, verified notes, retained helpers, league table, thinking floors; why past-frame checks fail (recorded frames do not react to inputs).
- **E6 learning (`v5_E6.md`)**: no-go on weight training now; conditional go on API-teacher SFT (ruling first); go on an in-context library of verified generic templates.
- **E7 adjacent fields (`v5_E7.md`)**: 17-row table; strongest transfers are ARC-3 harnesses, theory-based exploration, skill libraries and inference engineering.
- **E8 top teams (`v5_E8.md`)**: H1 discovery harness > H2 cross-game memory > H3 throughput > H4 distillation > H5 board probing.

## 7. Top-team hypotheses — summary
See `v5_E8.md`. 0.50 per unseen game means moving roughly 6–8 of 24 games from < 0.1 to ≥ 0.5: a discovery and competence change. Public footprints point to ARC-AGI-3-style harnesses (H1); Tufa Labs (the Duck's authors) now at 0.444, rank 65, shows the harness alone is not sufficient, which makes the real-time pieces (controllers, league, stagnation policy) part of the answer.

## 8. Tests that would settle each top idea (no schedule)
All: 12 non-sample gym games × 10 min, same salt, arms = v12, v12 again (noise), candidate; decision on the paired per-game difference with a 90% bootstrap over games; raw-score ties count as 0.
| Idea | Pre-written pass criterion |
|---|---|
| 1 Discovery | (CPU first) census attributes the scoring input correctly in ≥ 14/18 eligible games and falsely in ≤ 4/24; (GPU) mean Δ ≥ +0.04, interval > 0, time-to-first-score shorter on ≥ 8/12 |
| 2 Persistent context | Δ ≥ +0.02 with interval > 0; cache hit ≥ 70%; coach p50 latency not above v12's + 20% |
| 3 League + variants | ≥ 6/12 runs show two controllers differing ≥ 1.5× in rate; mean ≥ higher v12 arm + noise |
| 4 Stagnation policy | replay test: 0 firings within 20 s of a score rise; GPU: stuck-run count below both v12 arms, mean not below lower v12 arm |
| 5 Computing coach | on fair_mines, ice_slide, weigh_house, echo_vault: ≥ 3 of 4 better, none worse by > 50% |
| 6 Primitives | leave-one-game-out per family in the lab, then Δ ≥ +0.02 on GPU with no game worse by > 50% |
| 7 Library | built on 13 gym originals, tested on 11 open-source gym + practice pack: Δ ≥ +0.03, interval > 0 |
| 8 Serving | aggregate tokens/s +20% with unchanged scores (paired), zero KV-eviction collapses in 10-h run |
Then one hidden-only submission per accepted bundle; accept on the board only if hidden mean ≥ v12 hidden-only + 0.05 (one read cannot show less).

## 9. Questions for the host
1. Are sample-game solvers that branch on the published `game_id` allowed?
2. Is supervised fine-tuning on traces produced by a paid API model (e.g., played on public practice games) acceptable under the Reasonableness Standard?
3. Is the per-game seed salt the same for every submission (are repeated submissions played on identical levels)?
4. May the agent carry files/helpers it writes from one game to the next within a run (the benchmark site says memories are kept across games)?
5. Are public open-source browser games acceptable for offline development if some might resemble hidden games, and is there a list to avoid?
6. Is the human baseline per game a 10-minute best reading by one strong player, and is the floor exactly idle play?

## 10. Self-check
- [x] Read the folder and wrote `V5_WHAT_WE_KNOW.md` before using web results (exceptions listed in §0).
- [x] S1–S14 each have a solution, a way to find out, or a reason (`v5_S.md`).
- [x] Nothing recommended is in C3/C4: no restarts on stagnation, no overriding reflexes, no per-game solvers for unseen games, no mandatory simulator, no pre-launch checks on past frames (E5 explains why those fail).
- [x] E1 is a concrete first-120-seconds protocol with code locations and tests.
- [x] Every ranked idea has Δ per unseen game, grade, sources, transfer test, code location and failure mode (§4).
- [x] E1–E8 each list ≥ 10 candidate sources in their files; E4 draws on 11 (Franzen, Tyser, six model-comparison pages, AutoPILOT, LightDecision, miHoYo, host benchmark).
- [x] Next submission is one exact change (§3).
- [x] No schedules.
- [x] +0.10 per unseen game: the discovery protocol is estimated at +0.05 to +0.15 alone (grade C) and +0.10 to +0.25 combined with ranks 2–4; no idea reaches +0.10 at grade A/B on its own evidence — stated plainly.
- [x] Unreadable items listed at the top (§0).
