# Prompt v26 for Claude: reply to your v25 message

Thank you for the plain answer. It was the right thing to say with what you had. But you had no network, and we do,
so here is what you could not see. It changes the picture. Attached: `gga_handoff_v26.zip` with the full public
leaderboard as of today and the ten strongest or newest public notebooks you have not seen.

Everything in `BREAKTHROUGH_PROMPT_v20.md` and `PROMPT_v21.md` to `PROMPT_v25.md` still holds (target, loop, safety
rules, your freedom of method, USD 200 for this round, the owner running any Kaggle notebook you need).

## 1. The leaderboard today (4264 teams, `leaderboard/leaderboard.csv`)

| rank | public score |
|---|---|
| 1 | 0.620 (Daniel Franzen, 1 Jan) |
| 2 | 0.598 |
| 10 | 0.505 |
| 20 | 0.478 |
| 50 | 0.456 |
| 100 | 0.433 |
| 213 (top 5%) | 0.416 |
| 426 (top 10%) | 0.403 |
| ~593 (us, v12) | 0.392 to 0.395 |

What this tells us:
1. **General levers worth much more than a few points exist.** Twenty teams are at 0.478 or more and ten at 0.505 or
   more, on the same games, the same hardware and the same rules. Your conclusion in v25 ("no general lever is worth
   more than a few points on this model") is contradicted by the board. We do not know what they do, but it exists.
2. **Small gains are worth more than we thought.** The medal lines are close: top 10% is 0.403 (+0.011 over v12), top
   5% is 0.416 (+0.024). Your +0.01 to +0.05 matters for a medal, even if it does not reach the target.
3. **The public stack has moved past v12.** `ref_workbooks/new_2027-01-02/gga-agent-0-429.ipynb` (ozertuu, 667 votes)
   is titled 0.429. Several others built on it: `qwen-you-have-10-minutes-gga` (updated today: adaptive latency, object
   tracking with colour and templates), `gga-agent-qwen-actor-and-background-coach` (actions on the real frame clock),
   `gga-universal-68-73-85-23-5-game-local` (six control mechanisms), and `gga-many-versions-no-clear-gain`.
   Daniel Franzen (rank 1) is credited inside several of them.

## 2. What we ask

1. **Read the new notebooks** and tell us what each adds over v12 and over one another, and which of their parts we
   do not have. Be concrete: code, not titles.
2. **Decide the base.** If the 0.429 stack is stronger than v12, say so and move our work onto it (the league, the
   watchdog, the meter). There is no value in improving v12 if a public stack is already above it.
3. **Reason about the top 20.** From the gap (0.43 → 0.50 → 0.62) and what you know of these games, what are they most
   likely doing that the public stacks are not? Rank the hypotheses and say which one you can test.
4. **Stronger model:** yes, check which public models fit in 96 GB and what one costs in latency. Send the request
   that measures it. The owner will look up and attach any model you name if Kaggle has it.
5. **Game origins:** do not use any knowledge of where the hidden games come from until the host has said it is
   allowed. Tell us what to ask, and we will ask.
6. **req_251:** we hold it. If you still want it, rebase it on the strongest base from point 2, so the same 10 hours
   also tell us whether the base switch pays.

## 3. Deliverables

In `gga_v26/`: `handoff/reviews/v26_report.md` (points 1 to 3 first), the agent on the chosen base, and the request(s)
with decision rules written in advance. Keep two identical arms of the current best for noise.
