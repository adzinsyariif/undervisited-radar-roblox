"""Undervisited Radar forecaster (make.fun entry).

Reads one snapshot JSON per input file from the input directory and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25000) predicted to
pass 100,000 visits within 30 days, likeliest first, to the matching output
file. Pure standard library, deterministic, no network.

Model: ridge regression on log(next-30-days visits) fitted offline on the 12
public practice snapshots, converted to a breakout probability against each
game's headroom to 100k. In viral weeks (platform drift high) the probability
is averaged with a recalibrated logistic breakout model. Weeks whose platform
drift marks them as no-breakout weeks answer with an empty list.
"""

import json
import math
import os
import statistics

# Feature order used by both fitted models.
KEYS = [
    "lvl3", "mom", "slope", "slope_recent_diff", "drawdown", "peak_age",
    "spike_share", "last_spike", "fav_rate", "sess", "qual", "slope_x_qual",
    "age_log", "visits_log", "drift", "young", "slope_x_drift",
    "qual_x_young", "m_log", "ups", "fade", "slope_shrunk", "proj_log",
]

# Fitted offline on the 12 practice snapshots (standardized ridge + logistic).
MU = [4.750243, -0.017726, 0.015986, -0.000694, 0.665732, 5.462796, 0.205903,
      0.808609, 0.052467, 2.557692, 3.082364, 0.054281, 3.651685, 8.060291,
      -0.003409, 0.095484, 0.003598, 0.292886, 2.466810, 0.466865, 0.282151,
      0.012977, 9.432334]
SD = [1.560170, 0.298772, 0.100175, 0.107341, 0.223249, 4.712191, 0.183199,
      0.471552, 0.029847, 0.557381, 0.780284, 0.319266, 1.480906, 1.314990,
      0.131841, 0.293882, 0.013432, 0.936677, 0.510765, 0.181322, 0.450046,
      0.068020, 1.732483]
RIDGE_BETA = [8.009470, 1.342347, 0.346442, -0.214722, -0.520786, 0.374518,
              -0.011881, 0.059978, -0.143561, 0.036743, 0.022433, 0.030079,
              0.254338, -0.230543, 0.018043, 0.079818, -0.260408, 0.135550,
              0.309533, 0.310002, 0.200436, 0.067827, -0.054368, 0.124244]
LOGIT_BETA = [-3.725055, 1.283465, 0.356061, -0.196320, -1.007898, 0.605546,
              0.080697, 0.411338, -0.715489, 0.488196, 0.115730, 0.269411,
              -0.221239, -0.646951, 0.017396, 1.071668, -0.613818, 0.059344,
              0.422950, 0.723089, 0.196437, -1.850497, 0.343164, 0.954291]
SIGMA = 0.637459
SHIFT = -3.426569

GATE_DRIFT = -0.115   # at or below: treat as a no-breakout week
VIRAL_DRIFT = 0.12    # above: blend in the logistic model
TAU = 0.12            # minimum breakout probability to list a game


def slope_log(vals):
    m = len(vals)
    if m < 2:
        return 0.0
    ys = [math.log1p(v) for v in vals]
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    den = sum((i - mx) ** 2 for i in range(m))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def snapshot_drift(games):
    ratios = []
    for g in games:
        daily = g.get("daily_visits") or []
        if g.get("visits", 0) >= 25000 and len(daily) >= 14:
            first7 = sum(daily[:7]) / 7.0
            last7 = sum(daily[-7:]) / 7.0
            if first7 > 5:
                ratios.append(math.log((last7 + 1) / (first7 + 1)))
    return statistics.median(ratios) if ratios else 0.0


def game_features(g, drift):
    daily = list(g.get("daily_visits") or [])
    n = len(daily)
    age = g.get("days_since_release", n)
    if not isinstance(age, (int, float)) or age is None:
        age = n
    age = int(age)
    start = max(0, n - age) if age < n else 0
    act = daily[start:] if daily else [0]
    m = len(act)
    visits = int(g.get("visits", 0))
    fav = g.get("favorites", 0) or 0
    sess = g.get("avg_session_min", 0) or 0
    last3a = sum(act[-3:]) / min(3, m)
    last7a = sum(act[-7:]) / min(7, m)
    sl = slope_log(act)
    sl7 = slope_log(act[-7:]) if m >= 3 else sl
    sl_shrunk = sl * m / (m + 3.0)
    peak = max(act)
    peak_age = m - 1 - act.index(peak)
    drawdown = last3a / peak if peak else 1.0
    total_act = sum(act)
    spike_share = peak / total_act if total_act else 0.0
    prev_med = statistics.median(act[:-1]) if m >= 2 else act[0]
    last_spike = act[-1] / (prev_med + 1)
    fav_rate = fav / visits if visits else 0.0
    need = 100000 - visits
    young = 1.0 if age <= 3 else 0.0
    if m >= 2:
        ups = sum(1 for i in range(1, m) if act[i] > act[i - 1]) / (m - 1)
    else:
        ups = 0.5
    qual = fav_rate * 10 + math.log1p(sess)
    fade = 1.0 if (peak_age >= 3 and drawdown < 0.6) else 0.0
    growth = max(-0.05, min(0.30, sl_shrunk))
    cur = max(last3a, 1.0)
    future = 0.0
    for _ in range(30):
        cur *= math.exp(growth)
        future += cur
    proj_total = visits + future
    x = {
        "lvl3": math.log1p(last3a),
        "mom": math.log1p(last3a) - math.log1p(last7a),
        "slope": sl,
        "slope_recent_diff": sl7 - sl,
        "slope_shrunk": sl_shrunk,
        "proj_log": math.log(proj_total),
        "drawdown": drawdown,
        "peak_age": float(peak_age),
        "spike_share": spike_share,
        "last_spike": math.log1p(last_spike),
        "fav_rate": fav_rate,
        "sess": math.log1p(sess),
        "qual": qual,
        "slope_x_qual": sl * qual,
        "age_log": math.log1p(age),
        "visits_log": math.log1p(visits),
        "drift": drift,
        "young": young,
        "slope_x_drift": sl * drift,
        "qual_x_young": qual * young,
        "m_log": math.log1p(m),
        "ups": ups,
        "fade": fade,
    }
    aux = {"peak_age": peak_age, "drawdown": drawdown, "slope7": sl7, "m": m}
    return x, need, aux


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def linear(beta, x):
    total = beta[0]
    for i, key in enumerate(KEYS):
        total += beta[i + 1] * (x[key] - MU[i]) / SD[i]
    return total


def predict_picks(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = snapshot_drift(games)
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = g.get("visits", 0)
        if not isinstance(visits, (int, float)) or visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        x, need, aux = game_features(g, drift)
        yhat = linear(RIDGE_BETA, x)
        prob = phi((yhat - math.log(max(need, 1))) / SIGMA)
        if drift > VIRAL_DRIFT:
            logit = linear(LOGIT_BETA, x) + SHIFT
            p_log = 1.0 / (1.0 + math.exp(-logit))
            prob = 0.5 * prob + 0.5 * p_log
        # Shapes that never break out in the practice data: a peak days old
        # with a deep drawdown (faded spike), or a clearly falling recent
        # trend. Demote rather than exclude, in case the hidden weeks differ.
        if aux["peak_age"] >= 3 and aux["drawdown"] < 0.6:
            prob *= 0.2
        if aux["slope7"] < -0.05 and aux["m"] >= 7:
            prob *= 0.3
        scored.append((gid, prob, aux))
    scored.sort(key=lambda t: (-t[1], t[0]))
    ranked = [gid for gid, _, _ in scored]
    if drift < GATE_DRIFT:
        # No-breakout week: only an overwhelming candidate overrides the gate.
        if scored and scored[0][1] > 0.6:
            return [gid for gid, prob, _ in scored if prob > 0.3][:3]
        return []
    if drift > 0.10:
        # Viral week: more than 10 breakouts, so a full list costs nothing.
        return ranked[:10]
    picks = [gid for gid, prob, _ in scored if prob > TAU][:10]
    if not picks and ranked and drift > -0.05:
        picks = ranked[:1]
    return picks


def main():
    in_dir = os.environ.get("INPUT_DIR") or os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("OUTPUT_DIR") or os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        picks = []
        try:
            with open(os.path.join(in_dir, name), "rb") as fh:
                snapshot = json.loads(fh.read().decode("utf-8-sig"))
            picks = predict_picks(snapshot)
        except Exception:
            picks = []
        payload = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(payload)


if __name__ == "__main__":
    main()
