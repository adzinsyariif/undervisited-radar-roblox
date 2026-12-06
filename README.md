# Undervisited Radar Forecaster

[![Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/adzinsyariif/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/adzinsyariif/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty on make.fun.

## What it does

Reads one snapshot JSON from `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: up to 10 eligible games (under 25,000 visits) ranked by how
likely they are to pass 100,000 visits within the next 30 days.

## Approach

- **Features** per game: recent visit levels (raw, trimmed, median, and
  regression-denoised), growth slopes over all/nonzero/recent days with
  history-length shrinkage, growth consistency (R² of the log-linear fit —
  smooth growers keep growing, noisy ones do not), spike/drawdown shape,
  favorites rate and session length (staying-power proxies), age/newness,
  headroom to 100k, several geometric 30-day projections, and the platform
  drift (median log growth of established games), which identifies the kind
  of week.
- **Model**: gradient-boosted regression trees on log(next-30-day visits),
  fitted offline on the 12 public practice snapshots (shipped as
  `weights.json`), converted to a breakout probability with a normal CDF on
  the residual scale. Leave-one-snapshot-out validation was used to pick the
  model and hyperparameters.
- **Decision rule**: ranks by probability and chooses the list length by
  expected DCG score, using a week-kind prior on the number of breakouts
  (from platform drift) blended with the model's expected breakout count.
  Weeks whose drift is deeply negative are treated as no-breakout weeks and
  answered with an empty list unless a candidate is overwhelmingly likely.

Python 3.13, standard library only, deterministic, no network.
