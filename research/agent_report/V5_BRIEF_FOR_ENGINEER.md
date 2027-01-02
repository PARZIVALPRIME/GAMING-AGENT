# V5 brief for the engineer (one page)

Base: v12 (`submissions/version-12-0.392.ipynb`; same code as `gga_v21/agent2/kestrel`). Atlas arms stay off. Every build is judged first in the lab (12 non-sample gym games × 10 min, same salt, v12 twice as noise arm, 90% bootstrap over games), then by **hidden-only** submissions (`play_published=False`).

**0. Today (no code):** submit v12 with `KESTREL_CONFIG["play_published"]=False`. This is the unseen-game baseline.

**1. Persistent, cache-stable coach (1–2 days).** `kestrel/coach.py` `Coach._run`: replace `self.history[-6:]` (text only, thinking dropped, 2,500-char cuts) with an append-only per-game list that keeps each reply's `reasoning_content`, resent byte-exact; images only in the newest turn; trim in one block at ~100k → ~55k tokens. Source: 0.429 `CoachConvo` (`ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb`), Franzen M2 write-up, Turducken cache fix. **Pass:** cache hit ≥ 70%, coach p50 latency ≤ v12 + 20%, lab Δ ≥ +0.02 with interval > 0.

**2. Discovery protocol (≈ 1 week).** New `kestrel/census.py` (model-free input census: pulse each brief input 400 ms with 2 neutral grid points around it, lag-1 attribution, record moved component / HUD change / score-box change / full-screen transition; ≤ 25 s, skip pause/menu keys). Hook in `core.KestrelAgent._decide` right after `_starter` hands over. Prompt: add `EFFECTS`, HUD crops at 2×, difference image; new fields `SCORE_BOX`, `SCORE_KIND`, `HYPOTHESES … TEST … EXPECT`; the harness runs tests from `_maybe_act` (≤ 1 per 8 s) and writes verdicts into `g.notes`. Spec: `v5_E1.md`. **Pass (CPU first):** census finds the scoring input in ≥ 14 of 18 eligible gym games, ≤ 4 false attributions in 24. **Pass (GPU):** Δ ≥ +0.04, interval > 0, time-to-first-score shorter in ≥ 8/12.

**3. League with score-kind gate + 2 parallel variants (3–4 days).** Rebase v25 `atlas/league.py` onto builds 1–2; only current-life readings count (ignore BEST/HI labels and values that survive a death unchanged); each coach cycle may request 2 extra controller variants on spare slots (`--max-running-requests 4`). **Pass:** premise (two controllers ≥ 1.5× apart) in ≥ 6/12 runs; mean ≥ higher v12 arm + noise.

**4. Stagnation policy (2–3 days).** `core._starter`: replace "defer to coach when the screen is frozen" with the forum's frozen-screen rule (motion ≥ 0.15% then < 0.02% for 12 decisions → brief start key, judged over 2 decisions, ≤ 1 per 20 s). Flat current score ≥ 60 s with ≥ 3 readings → league rotation, never a restart. **Pass (replay on saved traces before any GPU):** 0 firings within 20 s of a true-score increase; fires on ≥ 80% of game-over screens lasting ≥ 5 s.

**Do not build:** restarts on stagnation, pixel reflexes that override a scoring controller, per-game solvers, model swaps, mandatory world-model search.
