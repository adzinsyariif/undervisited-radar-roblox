# Undervisited Radar — Roblox Breakout Forecaster

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/adzinsyariif/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/adzinsyariif/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty **Undervisited Radar: Rank the Next Roblox
Breakout**. The program reads one snapshot of game records from
`/input/<id>.in` and writes a ranked list of at most 10 eligible game ids
(under 25,000 total visits) predicted to pass 100,000 visits within the next
30 days to `/output/<id>.out`.

## Approach

- Per-game features from the 14 daily visit counts (recent level, log-linear
  growth with shrinkage, drawdown from peak, spike shape, consistency), plus
  favorites rate and session length as staying-power signals, and an
  exponential 30-day projection.
- A ridge regression on log(next-30-days visits), fitted offline on the 12
  public practice snapshots, converted to a breakout probability against each
  game's remaining headroom to 100,000 visits.
- Platform drift (median week-over-week change among established games)
  identifies the kind of week: viral weeks blend in a logistic breakout model;
  weeks drifting down hard enough are answered with an empty list.
- Games whose peak is days old with a deep drawdown, or whose recent trend is
  falling, are demoted — in the practice data those shapes never break out.

Pure Python standard library, deterministic, no network. Input and output
directories can be overridden with `INPUT_DIR` / `OUTPUT_DIR` (defaults
`/input` and `/output`).
