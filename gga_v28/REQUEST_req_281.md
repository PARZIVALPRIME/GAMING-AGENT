# req_281 (GPU): v28 builds 1-4 against two v12 arms, the 24 gym games

GPU (RTX Pro 6000), internet off, the same inputs as req_221 (competition data, `dfranzen/pennyroyal-v253`,
`teddybrown414/gga-practice-pack`, `abishek9324/gga-game-gym`, the Flash-Next W4A16 model and its drafter; see
`kernel-metadata.json`). Do not submit this notebook.

## Arms (one agent, one notebook; the arms differ only by `KESTREL_SET`; Atlas is off in all four)

| Arm | What plays | Switches |
|---|---|---|
| `v12a` | Kestrel v12 | `log_usage`, `log_deaths` (log lines only) |
| `v12b` | Kestrel v12 again: the noise arm | same as `v12a` |
| `b1` | + build 1, the persistent coach | `use_convo`, `use_neutral_tactics` |
| `b4` | + builds 2, 3, 4 | `b1` + `use_fast_first`, `use_attempt_notes`, `use_noop_memory` |

24 gym games x 6 game minutes x 4 arms = 96 runs. req_221 took 376 s per 6-minute run, so about 10.0 h plus
about 10 min of start-up. The arm order rotates per game (each arm goes first 6 times). No new run starts after
11.0 h, so the readout always runs. Same salt in every arm. Two repeats do not fit: that would be 20 h.

Why these four and not one arm per build: six arms would need 15 h. `b1` isolates the change with the strongest
outside evidence (retained reasoning); `b4` measures the bundle, and builds 2-4 are judged on the mechanism each
one targets, which the readout measures per arm.

## What this run can and cannot show (computed before the run)

Per-run noise with the model is sd 0.06-0.09 per game (v6_S_DEEP S2). Against the mean of the two v12 arms the
paired difference has sd 0.07-0.11, so over 24 games the smallest mean gain this run detects (one-sided 10%,
power 0.8) is **+0.03 to +0.05**. Under no effect at all, "better in >= 14 of 24" happens 27% of the time, so the
score rule is always paired with the mechanism rules below.

## Decision rules (written before the run; the last cell applies them and prints SUBMIT)

1. **Build 1 (`b1`) passes** if all of: (a) better than the mean of `v12a` and `v12b` in >= 14 of 24 games, a tie
   (|diff| < 0.01) counting half; (b) mean paired difference > 0; (c) cache (T1, T4): the median cached share of
   coach calls after the 2nd call of a game is >= 80%, and <= 5% of those calls are below 50% (the first call
   after a trim excluded); (d) coach latency p50 <= 1.5 x the v12 arms' p50.
2. **The bundle (`b4`) passes** if it meets 1(a)-(d) itself, its mean is not below `b1`'s by more than 0.01, the
   repeated coach inputs actually sent (same command as one of the last 3, same score reading) are <= 5% and below
   the v12 arms' rate (T3), and the median time to the first coach controller is >= 5 s earlier than in the v12
   arms (build 2).
3. **Submit**: `b4` if rule 2 passes; else `b1` if rule 1 passes; else nothing from this run. Every submission
   uses `play_published = False`.
4. **Noise guard**: if the two v12 arms differ by more than 0.03 on the mean, the score rules are void; decide on
   the mechanisms only and repeat the score test.
5. **Mechanism failure first**: if the cache rule fails (T4), build 1 is not judged on score; the log line
   `coach: reasoning probe ...` and the `coach usage` lines say why (server dropped reasoning, trims, misses).
6. Reported, not a gate: T2, in games with >= 4 deaths, how often attempts 4+ last longer than attempts 1-3, per
   arm; the number of NOTE lines written; blocked repeats; trims.

## What to send back

The whole notebook log (the last cell prints `READOUT_JSON` and `SUBMIT`), `lab.json`, `v28_readout.json`,
`lab_runs/*/agent.log` (four files) and `paired.jsonl`.
