# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/adzinsyariif/undervisited-radar-roblox/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/adzinsyariif/undervisited-radar-roblox/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". It reads one snapshot of game records (`/input/<id>.in`) and writes a
ranked shortlist (`/output/<id>.out`) of the games under 25,000 visits most
likely to pass 100,000 visits within the following 30 days.

## Approach

- **Platform drift** (median log growth of established games) identifies the
  kind of week: deeply negative drift means a no-breakout week, answered with
  an empty list; strongly positive drift means a viral week, answered with a
  full list of ten.
- **Two fitted models**, trained offline on the 12 public practice snapshots:
  a ridge regression on log(next-30-day visits) converted to a breakout
  probability against each game's headroom to 100k, blended 50/50 with a
  logistic regression on the breakout label. Hyperparameters (blend, list
  threshold, per-week list caps) were chosen by leave-one-snapshot-out
  validation.
- **Features** cover level, momentum, log-slopes, peak/drawdown shape, spike
  share, favorite rate, session length, age, headroom, drift, geometric
  30-day growth projections, and interactions.
- **Demotions** for shapes that almost never break out in practice: faded
  spikes, falling recent trends, and single last-day spikes on flat histories.

Standard library only (Python 3.13), deterministic, no network.
`INPUT_DIR` / `OUTPUT_DIR` environment variables override the default
`/input` and `/output` directories for local testing.
