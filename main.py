"""Undervisited Radar: rank games under 25k visits likeliest to pass 100k in 30 days.

Model: ridge regression on log(next-30-day visits) blended 50/50 with a logistic
regression on the breakout label, both fitted offline on the 12 public practice
snapshots (leave-one-snapshot-out used to pick the blend, threshold and caps).
Features cover level, momentum, log-slopes, peak/drawdown shape, spike share,
favorite rate, session length, age, headroom to 100k, platform drift (median log
growth of established games), geometric 30-day growth projections, and a few
interactions. Shapes that almost never break out in practice (faded spike,
falling recent trend, single last-day spike) are demoted multiplicatively.
Weeks whose platform drift is deeply negative are treated as no-breakout weeks
and answered with an empty list unless a candidate is overwhelmingly likely.

Reads /input/<id>.in, writes /output/<id>.out as {"ranked": [...]}.
INPUT_DIR / OUTPUT_DIR environment variables override the directories for
local testing. Standard library only; deterministic.
"""

import json
import math
import os
import statistics
import sys

# --- fitted coefficients (ridge on standardized features) ---
MU = [4.712229, 4.624823, 4.727516, 1.081104, 0.179148, 0.123526, 5.462796, 0.677333, 0.640609, 0.205437, 0.464593, 0.052467, 13.89871, 0.867821, 8.060291, 3.572775, 7.995613, 11.446982, 11.931613, 0.087406, 0.601462, -0.003642, 0.941911, 0.012113, 0.142304, 0.022579, 0.165161, 5.790997, 0.015986, 0.434624, 4.388164, 0.151562, 0.243266, 0.960332, 10.007678, 8.643864, 9.481318, -1.439304, 0.204102]
SD = [1.546112, 1.50224, 1.571009, 1.931331, 0.414739, 0.204319, 4.712191, 0.269529, 0.217632, 0.182625, 0.520005, 0.029847, 7.748136, 0.8429, 1.31499, 1.581743, 1.544612, 0.071477, 4.02776, 0.399649, 1.713925, 0.133482, 2.32695, 0.291402, 0.178069, 0.629896, 0.371326, 1.573843, 0.100175, 0.189707, 1.578901, 0.502278, 0.164138, 2.198283, 4.368877, 2.618525, 4.191439, 4.370219, 0.496597]
W_RIDGE = [0.166843, 0.197925, 0.521336, -0.105979, 0.086275, -0.227527, -0.123553, 0.034989, 0.293303, -0.066182, -0.559824, 0.074771, 0.102432, -0.086962, -0.065828, -0.030848, 0.364217, 0.046855, -0.085576, -0.098521, -0.116361, 0.107053, -0.472513, 0.052632, 0.743187, -0.274412, 0.059103, 0.247894, -0.149085, 0.099133, -0.246438, 0.062987, 0.032745, 0.046026, 0.056197, 0.662105, -0.126006, 0.055413, 0.345197]
YMEAN = 8.00946972607484
SIGMA = 0.6421532464793639
W_LOG = [0.183456, 0.184067, 0.258927, -0.060914, -0.086293, -0.201332, -0.063299, 0.376747, 0.254907, 0.0276, -0.156052, 0.121687, 0.174469, -0.069336, 0.13048, -0.20605, 0.176472, 0.14791, 0.00074, 0.017842, -0.073782, 0.413315, -0.05601, 0.24261, 0.291507, -0.263561, -0.050176, 0.177868, 0.19304, 0.274372, -0.181671, 0.140877, 0.245647, 0.032421, 0.016216, 0.365772, 0.009951, 0.013792, -0.077291]
B_LOG = -4.701619209769646

TAU = 0.15          # minimum blended probability to list a pick
GATE = -0.115       # drift at/below this => no-breakout week (empty list)
VIRAL = 0.12        # drift above this => viral week (always list 10)
W_LOGISTIC = 0.5    # blend weight of the logistic model


def ols_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def drift_of(games):
    """Platform drift: median log growth (last half vs first half) of established games."""
    vals = []
    for g in games:
        if g["visits"] >= 25000 and len(g["daily_visits"]) >= 14:
            d = g["daily_visits"]
            a = sum(d[:7]) / 7.0
            b = sum(d[7:]) / 7.0
            if a > 0 and b > 0:
                vals.append(math.log(b / a))
    if not vals:
        for g in games:
            if g["visits"] >= 25000 and len(g["daily_visits"]) >= 4:
                d = g["daily_visits"]
                h = len(d) // 2
                a = sum(d[:h]) / h
                b = sum(d[h:]) / (len(d) - h)
                if a > 0 and b > 0:
                    vals.append(math.log(b / a))
    return statistics.median(vals) if vals else 0.0


def spike_flag(g):
    """True when the last day alone is >5x the mean of the other nonzero days."""
    d = g["daily_visits"]
    nz = [x for x in d if x > 0]
    if len(nz) < 4:
        return False
    last1 = d[-1]
    others = nz[:-1] if nz[-1] == last1 else nz
    if not others:
        return False
    mo = sum(others) / len(others)
    return mo > 0 and last1 > 5 * mo


def geo_proj(base, slope, decay=1.0):
    s = max(min(slope, 0.35), -0.1)
    tot = 0.0
    for k in range(1, 31):
        tot += base * math.exp(min(s * k, 20.0)) * (decay ** k)
    return math.log(tot + 1)


def features(g, drift):
    d = g["daily_visits"]
    n = len(d)
    last1 = d[-1]
    m3 = sum(d[-3:]) / len(d[-3:])
    k7 = min(7, n)
    m7 = sum(d[-k7:]) / k7
    mall = sum(d) / n
    h = n // 2
    m_first = sum(d[:h]) / h if h else mall
    m_second = sum(d[h:]) / (n - h)
    mom = math.log((m_second + 1) / (m_first + 1))
    slope7 = ols_slope([math.log(x + 1) for x in d[-k7:]])
    slope_all = ols_slope([math.log(x + 1) for x in d])
    peak = max(d)
    peak_age = n - 1 - d.index(peak)
    dd = (last1 / peak) if peak > 0 else 0.0
    l3pk = (m3 / peak) if peak > 0 else 0.0
    spike = peak / (sum(d) + 1)
    seg = d[-k7:]
    mu = sum(seg) / k7
    sd = math.sqrt(sum((x - mu) ** 2 for x in seg) / k7)
    cv = sd / (mu + 1)
    fav_rate = g["favorites"] / max(g["visits"], 1)
    sess = float(g["avg_session_min"])
    qual = fav_rate * sess
    log_visits = math.log(g["visits"] + 1)
    log_age = math.log(max(g["days_since_release"], 1))
    log_m3 = math.log(m3 + 1)
    log_m7 = math.log(m7 + 1)
    log_last1 = math.log(last1 + 1)
    proj = math.log(m7 * 30 + 1)
    headroom = math.log(max(100000 - g["visits"], 1))
    nz = sum(1 for x in d if x > 0)
    rec = math.log((m3 + 1) / (m7 + 1))
    if n >= 6:
        prev3 = sum(d[-6:-3]) / 3.0
        accel = math.log((m3 + 1) / (prev3 + 1))
    else:
        accel = 0.0
    last_share = last1 / (sum(d) + 1)
    nzvals = [x for x in d if x > 0]
    if len(nzvals) >= 2:
        mo = sum(nzvals[:-1]) / len(nzvals[:-1]) if nzvals[-1] == last1 else sum(nzvals) / len(nzvals)
        last_vs_prev = math.log((last1 + 1) / (mo + 1))
    else:
        last_vs_prev = 0.0
    is_new = 1.0 if g["days_since_release"] <= 7 else 0.0
    sum3 = math.log(sum(d[-3:]) + 1)
    slope_nz = ols_slope([math.log(x + 1) for x in nzvals]) if len(nzvals) >= 2 else 0.0
    seg7 = d[-k7:]
    inc = sum(1 for i in range(1, len(seg7)) if seg7[i] > seg7[i - 1]) / max(len(seg7) - 1, 1)
    srt = sorted(seg7)
    trim_m7 = sum(srt[:-1]) / max(len(srt) - 1, 1) if len(srt) > 1 else m7
    log_trim = math.log(trim_m7 + 1)
    g7 = geo_proj(m3, slope7)
    gnz = geo_proj(m3, slope_nz)
    gdec = geo_proj(m3, slope7, 0.97)
    return [
        log_m3, log_m7, log_last1, mom, slope7, slope_all, float(peak_age), dd,
        l3pk, spike, cv, fav_rate, sess, qual, log_visits, log_age, proj,
        headroom, float(nz), rec, accel, drift, slope7 * log_m7, mom * drift,
        last_share, last_vs_prev, is_new, sum3, slope_nz, inc, log_trim,
        qual * slope7, fav_rate * log_m7, is_new * log_last1,
        g7, gnz, gdec, g7 - headroom, slope7 * slope7,
    ]


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(g, drift):
    x = features(g, drift)
    xs = [(x[i] - MU[i]) / SD[i] for i in range(len(x))]
    pred = sum(xs[i] * W_RIDGE[i] for i in range(len(xs))) + YMEAN
    need_log = math.log(max(100000 - g["visits"], 1))
    p_ridge = phi((pred - need_log) / SIGMA)
    z = sum(xs[i] * W_LOG[i] for i in range(len(xs))) + B_LOG
    z = max(min(z, 30.0), -30.0)
    p_log = 1.0 / (1.0 + math.exp(-z))
    p = (1.0 - W_LOGISTIC) * p_ridge + W_LOGISTIC * p_log
    d = g["daily_visits"]
    peak = max(d)
    peak_age = len(d) - 1 - d.index(peak)
    m3 = sum(d[-3:]) / 3.0
    if peak_age >= 3 and peak > 0 and m3 / peak < 0.6:
        p *= 0.2  # faded spike: 0 of 656 broke out in practice
    k7 = min(7, len(d))
    s7 = ols_slope([math.log(v + 1) for v in d[-k7:]])
    if s7 < -0.05:
        p *= 0.3  # falling recent trend: 1 of 444 broke out in practice
    if spike_flag(g):
        p *= 0.25  # single last-day spike on a flat history
    return p


def rank_snapshot(games):
    drift = drift_of(games)
    cands = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        cands.append((g["id"], breakout_prob(g, drift)))
    cands.sort(key=lambda t: (-t[1], t[0]))
    if not cands:
        return []
    if drift <= GATE:
        if cands[0][1] > 0.6:
            picks = [c for c, p in cands if p > 0.6][:10]
            return picks if picks else [cands[0][0]]
        return []
    if drift > VIRAL:
        return [c for c, _ in cands[:10]]
    # Cap list length by week kind: quiet weeks have 2-4 breakouts, normal 4-8,
    # and every extra wrong pick dilutes the DCG denominator.
    cap = 4 if drift < -0.02 else 7
    picks = [c for c, p in cands if p >= TAU][:cap]
    if not picks and drift > -0.05:
        picks = [cands[0][0]]
    return picks


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap["games"])
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
