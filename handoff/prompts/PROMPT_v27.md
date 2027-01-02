# Prompt v27 for Claude: research results and what to build next

This replaces `PROMPT_v26.md` if you have not acted on it yet, and adds to it if you have. Everything in
`BREAKTHROUGH_PROMPT_v20.md` and `PROMPT_v21.md` to `PROMPT_v26.md` still holds (target, loop, safety rules, your
freedom of method, USD 200 for this round, the owner running any Kaggle notebook you need).

Attached in `gga_handoff_v27.zip`:
- `research/forum/FORUM_NOTES.md`: what the Kaggle forum has measured (we read it; you cannot).
- `research/agent_report/`: a research pass over our whole folder plus 67 web sources. Start with `V5_REPORT.md`,
  then `V5_WHAT_WE_KNOW.md`, `v5_S.md`, `v5_E1.md`, `V5_BRIEF_FOR_ENGINEER.md`.
- `research/lb/leaderboard.csv` and `ref_workbooks/new_2027-01-02/` (the newest public notebooks, incl. the 0.429 base).

## 1. What changed in our understanding

1. **The sample-game solvers hide the real level.** The public 0.429 stack with its 4 sample solvers switched off
   averages **0.187** public over 3 submissions (with them ~0.37). v12 has the same solvers. Our level on unseen games
   is about **0.19–0.25**; the private board is only unseen games. The leader (0.620) must be at **≥ 0.49** per unseen
   game.
2. **Measured on the leaderboard by other teams, these hurt:** pixel reflexes overriding a healthy model (−0.06); a
   game-over detector + restart (0.36 → 0.22); lower coach token caps. **No gain:** telling the coach the score is
   stuck, restarting its context, input-delay compensation, model-written simulators (0 of 18 valid). Your v23
   watchdog is close to the restart that hurt; do not ship it as it is.
3. **Submissions are now 1 per day**, single-run noise about ±0.02–0.035. Only paired local tests can show small gains.
4. **The top of the board is largely ARC-AGI-3 teams** (Daniel Franzen, whose serving stack every public notebook uses;
   Preferred ARC; Tufa Labs; Keith Tyser, who says "a lot of the ARC-AGI-3 work translates well"). Their shared style:
   one long coach conversation that keeps its own reasoning, tools to inspect the screen (frame differences, the frame
   before a death), and small experiments to find what scores before committing. This is inference (grade C), but the
   timing fits: 0.588 five days after launch with ≤ 25 entries.
5. **Our own logs show the gap** (recomputed from req_221): in tower_guard the agent never started a wave in 6 minutes;
   in brick_breaker the coach read the "best score" label instead of the live score; v12 scored at or below a random
   input agent on 5 of 24 games; in 40% of runs the best score stopped improving for the whole second half.
6. **v12's coach keeps only its last 6 messages (`self.history[-6:]`, text only, reasoning dropped).** The public
   0.429 base keeps one running conversation with reasoning (`CoachConvo`). We checked both in the code.

## 2. What we ask you to build (in this order; your design, judged by your lab)

The research brief for you is `research/agent_report/V5_BRIEF_FOR_ENGINEER.md`. In short:

1. **Persistent, cache-stable coach:** replace `history[-6:]` with an append-only per-game conversation that keeps
   each reply's reasoning, resent byte-exact (images only in the newest turn; trim in one block near the context
   limit). Take what works from the 0.429 `CoachConvo`. Pass: cache hits ≥ 70%, coach latency ≤ v12 + 20%, lab gain
   with an interval above zero.
2. **Discovery protocol for the first ~2 minutes** (`v5_E1.md`): a model-free input census (pulse each input named
   in the brief, record what moved, what changed in the HUD, whether the score changed), then the coach writes
   hypotheses about what scores, the harness tests them, and verified notes stay in the conversation. Also tell the
   coach which number is the live score (not BEST/HI labels). **First check on CPU only:** does the census find the
   scoring input in ≥ 14 of the 18 gym games where one input can change the score, with ≤ 4 false attributions?
3. **League, revised:** only current-life score readings count; optionally 2 controller variants in parallel on spare
   slots. Keep its premise rule.
4. **Stagnation without restarts:** only the safe frozen-screen rule (motion ≥ 0.15% seen, then < 0.02% for 12
   decisions → the brief's start key, judged over 2 decisions, at most 1 per 20 s); a flat live score for ≥ 60 s
   switches strategy, never restarts. Prove it on saved traces first: 0 firings within 20 s of a real score increase.

Do not build: restarts on stagnation, reflexes that override a scoring controller, per-game solvers, model swaps.

## 3. How we will judge

- **Every submission from now on uses `play_published = False`** (the setting already exists in v12's config). The
  score then measures the 12 hidden public games, which is what the private board rewards. Our first one will be v12
  itself, as the baseline.
- Lab first: 12 non-sample gym games × 10 minutes, same salt, **v12 twice** as the noise arm, 90% bootstrap over games,
  pass criteria written before the run. Then one GPU request that tests builds 1 and 2 (and 3/4 if ready) against two
  v12 arms.
- Sample solvers: we keep them out of the measurements. Whether they stay in the final two submissions depends on a
  host ruling that has not come yet.

## 4. Deliverables

In `gga_v27/`: `handoff/reviews/v27_report.md` (start with the CPU census result and the persistent-coach
measurements), the agent, the lab results, and the GPU request with its decision rules written in advance.
