#!/usr/bin/env python3
"""Undervisited Radar: rank the games likeliest to pass 100,000 visits
within the 30 days after the snapshot.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or from argv[1] when given) and writes
{"ranked": [ids]} to /output/<id>.out (or argv[2]).  Stdlib only,
deterministic, far under the 2-second cap.

Method (calibrated on the 12 public practice snapshots, whose
breakouts and 30-day outcomes the kit publishes):

* A game breaks out when its visits plus its next-30-days visits reach
  100,000.  For a game with a smooth log-linear trajectory, its future
  daily growth rate is centred near 0.47 of its observed slope (growth
  decays), nudged up by its favorites share (staying power), with a
  spread of about 0.045.  The rate a game needs follows from its
  recent daily level and the visits it still lacks, so its breakout
  chance is a normal tail probability.  Slopes from few or noisy
  points are shrunk toward zero by their own standard error, and
  trajectories with large scatter around the log-linear fit (one-day
  spikes, fading launches) essentially never break out, so their
  chance is driven to zero.
* Brand-new launches (under 4 days of history) carry no usable slope,
  so they are scored as lottery tickets: a prior chance of being a
  real grower -- rising with the launch's first-day size and with the
  week's heat, mildly adjusted by favorites share and session length
  -- times the chance that a grower's growth rate clears the rate
  the launch needs.
* The week's kind is read off the snapshot itself: the drift of the
  established games' daily totals and the share of smooth growers
  among eligible games.  When both say the week is dead, nothing
  breaks out and the answer is the empty list.  In a hot week the
  whole platform grows faster, so every smooth game's centre rate
  is lifted with the drift, and launches get longer odds.
* Otherwise the number of picks maximises the expected DCG score:
  a Poisson-binomial distribution over the number of breakouts
  (from the summed chances) is blended with a week-kind prior read
  off the grower share, and each candidate list length is scored
  against the blend, the empty list included.
"""

import json
import math
import os
import sys

TARGET = 100000          # visits a breakout must reach
CAP_VISITS = 25000       # eligibility: strictly below this
HORIZON = 30             # days after the snapshot

# --- smooth-trajectory model (fit on the practice snapshots) ---
RATE_A = -0.020          # future daily growth rate intercept
RATE_B = 0.465           # ... times the (shrunk) observed log-slope
RATE_FAV = 0.084         # ... plus this times the favorites share
RATE_SD = 0.049          # spread of the future rate around its centre
HEAT_LIFT = 0.030        # centre lift in the hottest week (drift-led)
TAU = 0.06               # prior sd of true slopes, for shrinkage
SLOPE_CAP = 0.35         # shrunk slopes above this count as this
RESID_HARD = 0.35        # scatter at/above this: never a breakout
RESID_SOFT = 0.25        # soft scatter penalty starts here
RESID_PEN = 8.0
FLOOR_P = 0.003          # every smooth game keeps this floor chance

# --- launch lottery model ---
GROWER_MU = 0.13         # a real grower launch's future daily rate
GROWER_SD = 0.05
LAUNCH_Q = (             # grower prior by first-day size bucket,
    (200.0, 0.012),      # scaled by the week's heat below
    (800.0, 0.045),
    (float("inf"), 0.16),
)
HEAT_Q = (0.0, 0.65, 1.0, 1.9)   # prior scale by week-heat quartile

# --- week-kind gates ---
EMPTY_FRAC = 0.075       # grower share at/below this ...
EMPTY_DRIFT = 0.95       # ... and drift at/below this: empty list


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def future_visits(level, rate):
    """Visits over the next HORIZON days at a constant daily `rate` of
    growth from today's daily `level`."""
    if abs(rate) < 1e-9:
        return HORIZON * level
    return level * (1.0 + rate) * ((1.0 + rate) ** HORIZON - 1.0) / rate


def required_rate(level, gap):
    """Daily growth rate at which `level` gains `gap` visits in HORIZON
    days (bisection; 0.31 when even 30%/day is not enough)."""
    if level <= 0:
        return 9.9
    if gap <= 0:
        return -0.5
    if future_visits(level, 0.30) < gap:
        return 0.31
    lo, hi = -0.5, 0.30
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if future_visits(level, mid) < gap:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def trajectory(daily):
    """Log-linear fit of one game's daily counts.

    Returns (slope, scatter, n_points, slope_se, recent_level): the
    OLS slope of log counts on day index over the non-zero days, the
    residual scatter around that fit, how many non-zero days there
    are, the slope's standard error, and the mean of the last three
    daily counts."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    n = len(pts)
    recent = sum(daily[-3:]) / float(len(daily[-3:])) if daily else 0.0
    if n < 2:
        return 0.0, 0.0, n, 0.10, recent
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return 0.0, 0.0, n, 0.10, recent
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    if n >= 3:
        inter = my - slope * mx
        scatter = math.sqrt(
            sum((p[1] - (inter + slope * p[0])) ** 2 for p in pts) / n
        )
        se = scatter / math.sqrt(den)
    else:
        scatter, se = 0.0, 0.10
    return slope, scatter, n, se, recent


def week_heat(games, eligible_feats):
    """Two week-kind statistics: the drift of the established games'
    daily totals (last 3 days over first 3) and the share of smooth
    eligible games whose slope clears 0.05."""
    first = last = 0.0
    for g in games:
        if (g.get("visits") or 0) >= CAP_VISITS:
            d = g.get("daily_visits") or []
            if len(d) >= 6:
                first += sum(d[:3])
                last += sum(d[-3:])
    drift = (last / first) if first > 0 else 1.0
    smooth = [f for f in eligible_feats if f["n"] >= 4 and f["scatter"] < 0.30]
    growers = sum(1 for f in smooth if f["slope"] > 0.05)
    frac = growers / float(len(smooth)) if smooth else 0.0
    return drift, frac


def heat_band(drift, frac):
    """Crude week-heat score in [0, 3]: dead, quiet, normal, viral."""
    score = 0.0
    score += min(1.0, max(0.0, (drift - 0.88) / 0.35))
    score += min(1.0, max(0.0, (frac - 0.05) / 0.20))
    score += 1.0 if frac > 0.24 else 0.0
    return score


def game_features(g):
    daily = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    slope, scatter, n, se, recent = trajectory(daily)
    shrink = TAU * TAU / (TAU * TAU + se * se)
    return {
        "id": g.get("id"),
        "visits": visits,
        "slope": slope,
        "slope_eff": slope * shrink,
        "scatter": scatter,
        "n": n,
        "level": recent,
        "last_day": daily[-1] if daily else 0,
        "fav": (g.get("favorites") or 0) / max(1, visits),
        "sess": g.get("avg_session_min") or 0.0,
        "need": required_rate(recent, TARGET - visits),
    }


def smooth_chance(f, lift=0.0):
    """Breakout chance for a game with at least 4 days of history."""
    if f["scatter"] >= RESID_HARD:
        return 0.0
    sl = min(f["slope_eff"], SLOPE_CAP)
    centre = RATE_A + RATE_B * sl + RATE_FAV * f["fav"] + lift
    p = norm_cdf((centre - f["need"]) / RATE_SD)
    if f["scatter"] > RESID_SOFT:
        p *= math.exp(-RESID_PEN * (f["scatter"] - RESID_SOFT))
    return max(p, FLOOR_P)


def launch_chance(f, band):
    """Breakout chance for a launch with under 4 days of history."""
    fd = f["last_day"]
    q = LAUNCH_Q[-1][1]
    for bound, prior in LAUNCH_Q:
        if fd < bound:
            q = prior
            break
    q *= HEAT_Q[min(3, int(band))]
    if f["n"] >= 2:
        # Two or three days of history already lean one way: a fading
        # launch is a worse ticket, a climbing one a better one.
        q *= min(2.2, max(0.35, math.exp(1.5 * f["slope"])))
    if f["fav"] >= 0.08:
        q *= 1.6
    elif f["fav"] < 0.04:
        q *= 0.6
    if f["sess"] >= 20:
        q *= 1.5
    elif f["sess"] < 10:
        q *= 0.7
    q = min(q, 0.85)
    level = fd if fd > 0 else f["level"]
    need = required_rate(level, TARGET - f["visits"])
    return q * norm_cdf((GROWER_MU - need) / GROWER_SD)


def dcg_weights(n):
    return [1.0 / math.log2(i + 2) for i in range(n)]


def choose_picks(scored, probs_all, frac):
    """Choose how many of the top-scored games to emit.

    `scored` is the eligible games sorted by chance, best first;
    `probs_all` holds every eligible game's chance.  The number of
    breakouts B is modelled as a blend of a Poisson-binomial over
    probs_all and a Poisson prior centred on the week-kind estimate
    52 * frac - 3 (both capped at 12): the per-game chances are
    calibrated one game at a time and understate how many breakouts
    a hot week produces together.  Each list length k is scored by
    its expected DCG against the blended distribution, and k = 0
    (the empty list) scores P(B = 0)."""
    dist = [1.0]
    for p in probs_all:
        nxt = [0.0] * (min(len(dist) + 1, 13))
        for b, pb in enumerate(dist):
            nxt[b] += pb * (1.0 - p)
            if b + 1 < len(nxt):
                nxt[b + 1] += pb * p
        dist = nxt
    dist += [0.0] * (13 - len(dist))
    centre = min(16.0, max(0.0, 48.0 * frac - 3.0))
    prior = [math.exp(-centre) * centre ** b / math.factorial(b)
             for b in range(13)]
    # The prior earns its weight only when the per-game chances
    # already say the week might be hot; in a quiet week the
    # Poisson-binomial is trusted almost on its own.
    hot = sum(dist[8:])
    w_prior = 0.05 + 0.65 * hot
    dist = [(1.0 - w_prior) * dist[b] + w_prior * prior[b]
            for b in range(13)]
    w = dcg_weights(12)
    denom = [0.0] * 13
    for m in range(13):
        denom[m] = sum(w[:m])
    top = [p for p, _ in scored[:10]]
    vals = [dist[0]]
    for k in range(1, len(top) + 1):
        num = sum(top[i] * w[i] for i in range(k))
        val = 0.0
        for b, pb in enumerate(dist):
            d = denom[max(k, min(b, 10))]
            if d > 0:
                val += pb * num / d
        vals.append(val)
    # In a quiet week the breakout count is small, so each extra
    # pick mostly inflates the score's denominator: there a longer
    # list must win by a clear margin, not a hair, and the shortest
    # list within 1.5% of the best expected score is taken.  In a
    # hot week extra picks are cheap and the plain argmax stands.
    if frac < 0.20:
        best_val = max(vals)
        for k, val in enumerate(vals):
            if val >= 0.985 * best_val:
                return k
        return 0
    return vals.index(max(vals))


def rank_snapshot(snapshot):
    games = [g for g in (snapshot.get("games") or [])
             if isinstance(g.get("id"), str)]
    feats = [game_features(g) for g in games
             if (g.get("visits") or 0) < CAP_VISITS]
    if not feats:
        return []
    drift, frac = week_heat(games, feats)
    if frac <= EMPTY_FRAC and drift <= EMPTY_DRIFT:
        return []
    band = heat_band(drift, frac)
    lift = HEAT_LIFT * min(1.0, max(0.0, (drift - 1.15) / 0.4))
    scored = []
    for f in feats:
        p = (smooth_chance(f, lift) if f["n"] >= 4
             else launch_chance(f, band))
        scored.append((p, f["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = choose_picks(scored, [p for p, _ in scored], frac)
    return [gid for _, gid in scored[:k]]


def find_paths(argv):
    if len(argv) >= 3:
        return argv[1], argv[2]
    try:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        ins = []
    if ins:
        return (os.path.join("/input", ins[0]),
                os.path.join("/output", ins[0][:-3] + ".out"))
    if len(argv) >= 2:
        return argv[1], "/dev/stdout"
    return None, None


def main():
    in_path, out_path = find_paths(sys.argv)
    if in_path is None:
        snapshot = json.load(sys.stdin)
        sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n")
        return
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    text = json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n"
    if out_path == "/dev/stdout":
        sys.stdout.write(text)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
