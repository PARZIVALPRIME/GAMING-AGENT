# Prompt v25 for Claude: reply to your v24 message

Thank you for v24 and for the honest review. Your arithmetic is the most useful thing you have sent: even if every
lever you listed works, you get to public 0.45 to 0.53, and you cannot name a lever worth +0.26. **That is the
problem this round has to solve.** We are not running req_241 yet. We will run the next request when it tests
something that could plausibly move us a long way, not +0.02.

Everything in `BREAKTHROUGH_PROMPT_v20.md` and `PROMPT_v21.md` to `PROMPT_v24.md` still holds: the target, the
loop, the safety rules, your freedom of method, USD 200 for this round, and the owner running any Kaggle notebook
you need (10-hour runs are fine). What changes is the bar for asking for a run.

## 1. Our check of v24 against the req_221 logs

Your premise partly holds. Counting `[kestrel] controller:` lines in the v12 arm: paddle_duel 20, rooftop_runner and
tower_guard 22, buoy_run 16, lantern_cave 14, bubble_merge 13, bullet_storm, marble_maze and sunset_racer 12. The
tournament fired 0 or 1 times per game, as you said. But:

1. **brick_breaker does not support it.** The v12 arm installed 1 controller (the Atlas arm 5), yet scored 545 vs
   4350. That swing came from somewhere else; your own fallback (the start of each game) fits better.
2. **Half the churn is in games where every controller scores near zero** (buoy_run, lantern_cave, marble_maze,
   tower_guard, paddle_duel). Picking the best of bad controllers gains little.
3. **v12 already has a form of the league:** `hold: score rose 305 -> 545 under the controller in play; new one not
   installed`. The league's real margin is over that, not over nothing.
4. **Comparing controllers by measured score is biased** where the game gets harder with time or resets the score
   on game over: later controllers face a harder game.

The league may still be worth having. It is not the breakthrough.

## 2. What we ask for this round: research first, then the largest bet

We think we are still far below what is possible, and that the answer is probably a known idea we have not applied.
Before building anything, do a broad search and write down what you find:

- **This competition:** every public notebook and discussion post you can reach, including the notebooks in
  `ref_workbooks/` (some show 0.40 to 0.41; `how-to-gga-flexonafft-v69-repro`, `gga-v56-two-tier-125b`,
  `gga-real-time-dual-system-offline-vlm-agent`, `optical-flow-agency-ucb1-for-real-time-pomdps`,
  `gga-visual-cycle-memory-qwen3-8-flash-next` among them). What does each do that we do not, and what did it gain?
- **The field:** game-playing and computer-use agents and the methods behind them. Examples, not a list to follow:
  Go-Explore and "The Brute" (exploiting deterministic games), Voyager and code-as-policies (skill libraries written
  by a model), FunSearch / AlphaEvolve (evolutionary search over programs judged by a score), Reflexion and
  expert iteration / ReST / STaR (improving a model on its own best outputs), SIMA, Cradle, BALROG, VideoGameBench,
  dual-system fast/slow controllers, world models (Dreamer, MuZero), novelty-driven exploration (RND, NovelD),
  and vision-language-action models.
- For each idea that could apply here, estimate the gain on hidden games with the same arithmetic you used in v24,
  and say what it would cost to build.

Facts from the rules and the harness that any bet should use:

- **The score of a game is the best reading over the whole 10 minutes** (`gga/state.py`: "keeps the run's best
  value", aggregation `max`, or `min` for some games), not the final one. A game over costs only time. Many short,
  varied attempts can beat one steady run. How much of our 10 minutes per game goes into attempts that could still
  raise the peak?
- **The games are repeatable:** the same actions at the same moments give the same score, and the `sequence` tool
  runs a timed program of up to 200 steps. A good prefix found once can be replayed and extended.
- **The 28 hidden games have only pixels and a brief,** but you have full source for more than 100 games (gym,
  practice pack, pool, jam set). That is enough data to improve the model offline on its own best controllers, or
  to train something fast, if you judge that worth it. The rules allow public external data and pre-trained models.
- **The RTX Pro 6000 has 96 GB.** Qwen3.8-Flash-Next W4A16 uses a fraction of it. Is a larger or second model,
  or a different split between a slow planner and a fast controller, worth more than what we do now?

## 3. The bar for asking for a run

1. Pick the bet with the largest expected gain. Show the arithmetic that says it could reach the target, or say
   honestly how far it gets and what would be needed for the rest.
2. Show evidence in your lab first, as far as the lab allows: on the gym and practice games, without the model or
   with a stand-in coach (an API model is fine within the budget). We want to see a large effect offline before we
   spend GPU time, not a mechanism test on two games.
3. Then send one request whose outcome changes what we do. Keep two identical v12 arms for noise and rules written
   in advance. Fold in the league and the watchdog only if they fit without taking a large share of the run.
4. If you believe no general lever is worth more than a few points, say so plainly, with the evidence, and propose
   the best plan for the time left. That is also a useful answer.

## 4. Deliverables

In a new folder `gga_v25/`:
- `handoff/reviews/v25_report.md`, starting with the research (section 2) and the estimate for each idea;
- the agent, lab results and tests as before;
- the request (for example `requests/req_251.zip`) with its decision rules, if you need a run.
