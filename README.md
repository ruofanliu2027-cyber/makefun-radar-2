[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ruofanliu2027-cyber/makefun-radar-2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ruofanliu2027-cyber/makefun-radar-2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A growth-persistence forecaster for the make.fun bounty "Undervisited
Radar: Rank the Next Roblox Breakout". The program reads one snapshot
of Roblox game records from `/input/<id>.in` and writes a ranked
shortlist of at most 10 game ids to `/output/<id>.out`: the games
under 25,000 total visits it expects to pass 100,000 visits within
the 30 days after the snapshot, likeliest first. Pure Python 3.13
standard library, deterministic, and far under the 2-second per-case
cap (about 0.06 s on the public examples).

## Approach

A game breaks out when its visits plus its next-30-days visits reach
100,000, so the forecaster estimates, for every eligible game, the
probability that its daily visits grow fast enough for long enough.

* **Smooth trajectories (4+ days of history).** A log-linear fit of
  the 14 daily counts gives a slope, a residual scatter, and a slope
  standard error. The future daily growth rate is centred near 0.47
  of the observed slope (growth decays), nudged up by the game's
  favorites share (staying power), with the slope first shrunk toward
  zero by its own standard error. Trajectories with large scatter
  around the fit — one-day spikes, fading launches — essentially
  never break out and are driven to zero. The rate a game *needs*
  follows from its recent daily level and the visits it still lacks;
  its breakout chance is the normal tail probability of clearing
  that rate.
* **Brand-new launches (under 4 days of history)** carry no usable
  slope, so they are scored as lottery tickets: a prior chance of
  being a real grower — rising with the launch's first-day size and
  the week's heat, adjusted by favorites share, session length, and
  the direction of the days already visible — times the chance that
  a grower's rate clears the rate the launch needs.
* **Week kind.** The drift of the established games' daily totals
  and the share of smooth growers among eligible games reveal the
  kind of week. When both say the week is dead, the answer is the
  empty list (the only passing answer for a no-breakout week). In a
  hot week every smooth game's centre rate is lifted with the
  drift, since growing games grow faster platform-wide.
* **How many picks.** A Poisson-binomial distribution over the
  number of breakouts, blended with a week-kind prior, feeds an
  expected-DCG calculation: each candidate list length is scored
  against that distribution, the empty list included, and the best
  length wins — with a small conservatism margin in quiet weeks,
  where extra picks mostly inflate the score's denominator.

The model was calibrated on the kit's 12 public practice snapshots
(whose breakouts and 30-day outcomes are published) and passes all
13 public examples, including the three no-breakout weeks and the
brief's example, which it answers with the single correct game.

## Layout

* `main.py` — the whole forecaster (the entry point the grader runs).
* `.makefun/owner.json` — the entrant wallet claim file.
* `LICENSE` — MIT.
