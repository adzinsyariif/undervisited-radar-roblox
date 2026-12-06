"""Undervisited Radar: rank games under 25k visits likeliest to pass 100k in 30 days.

Model: gradient-boosted regression trees on log(next-30-day visits), fitted
offline on the 12 public practice snapshots and shipped in weights.json,
converted to a breakout probability with a normal CDF on the residual scale.
Features cover recent visit levels (raw, trimmed, median, and
regression-denoised), growth slopes with history-length shrinkage, growth
consistency (R^2 of the log-linear fit), spike/drawdown shape, favorites rate
and session length (staying-power proxies), age/newness, headroom to 100k,
geometric 30-day projections, and the platform drift (median log growth of
established games), which identifies the kind of week.

The list length is chosen by expected DCG score. Because the score's
denominator only grows once the list is longer than the true number of
breakouts, the expected score is averaged over a small spread of breakout
counts around the estimate (a week-kind prior from platform drift blended
with the model's expected breakout count, scaled up because the model's
probabilities under-count breakouts in aggregate) instead of trusting one
rounded count: under-counting breakouts truncates the list early and forfeits free
picks, while the spread keeps that uncertainty priced in. Weeks whose drift
is deeply negative are treated as no-breakout weeks and answered with an
empty list unless a candidate is overwhelmingly likely.

Robustness: malformed game rows are sanitized or skipped rather than
crashing the run, probabilities are NaN-guarded, a zero ridge scale cannot
divide by zero, one bad input file cannot zero the other cases, and if
weights.json is unreadable a small projection heuristic ranks instead.

Reads /input/<id>.in, writes /output/<id>.out as {"ranked": [...]}.
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (or INPUT_DIR / OUTPUT_DIR) environment
variables override the directories, as the grader sets them.
Standard library only; deterministic.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
W = [1.0 / math.log2(i + 2) for i in range(10)]
WSUM = [sum(W[:k]) for k in range(11)]


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def ols(ys):
    """Slope and R^2 of the least-squares line through ys (x = 0..n-1)."""
    n = len(ys)
    if n < 2:
        return 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0, 0.0
    slope = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (i - mx))) ** 2 for i, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def _num(v, default=0.0):
    """Finite number or the default; booleans are not numbers here."""
    if isinstance(v, bool):
        return default
    if isinstance(v, (int, float)) and math.isfinite(v):
        return v
    return default


def sanitize_game(g):
    """A game row with every field the model reads, or None to skip the row.

    Well-formed rows pass through unchanged; malformed fields fall back to
    safe defaults so one bad row cannot crash the whole snapshot.
    """
    if not isinstance(g, dict):
        return None
    gid = g.get("id")
    if gid is None:
        return None
    daily = g.get("daily_visits")
    if not isinstance(daily, list) or not daily:
        daily = [0]
    else:
        daily = [max(_num(x, 0), 0) for x in daily]
    return {
        "id": str(gid),
        "visits": max(_num(g.get("visits"), 0), 0),
        "favorites": max(_num(g.get("favorites"), 0), 0),
        "avg_session_min": max(_num(g.get("avg_session_min"), 0.0), 0.0),
        "days_since_release": max(_num(g.get("days_since_release"), 1), 1),
        "daily_visits": daily,
    }


def drift_of(games):
    """Platform drift: median log growth (second half vs first half) of established games."""
    vals = []
    for g in games:
        if g["visits"] >= 25000:
            d = g["daily_visits"]
            n = len(d)
            if n >= 8:
                h = n // 2
                a = sum(d[:h]) / h
                b = sum(d[h:]) / (n - h)
                if a > 0 and b > 0:
                    vals.append(math.log(b / a))
    return median(vals) if vals else 0.0


def geo_sum(base, slope, decay=1.0, days=30):
    s = max(min(slope, 0.30), -0.05)
    tot = 0.0
    for k in range(1, days + 1):
        tot += base * math.exp(min(s * k, 12.0)) * (decay ** k)
    return tot


def features(g, drift):
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    age = g["days_since_release"]
    last1 = d[-1]
    m3 = sum(d[-3:]) / len(d[-3:])
    k7 = min(7, n)
    seg7 = d[-k7:]
    m7 = sum(seg7) / k7
    h = n // 2
    first_half = sum(d[:h]) / h if h else m7
    second_half = sum(d[h:]) / (n - h)
    nz = [x for x in d if x > 0]
    srt7 = sorted(seg7)
    trim7 = sum(srt7[:-1]) / max(len(srt7) - 1, 1) if len(srt7) > 1 else m7
    med5 = median(d[-5:])
    peak = max(d)
    peak_age = n - 1 - d.index(peak)
    total = sum(d)
    slope_all, r2_all = ols([math.log(x + 1) for x in d])
    slope7, r2_7 = ols([math.log(x + 1) for x in seg7])
    slope_nz, r2_nz = ols([math.log(x) for x in nz]) if len(nz) >= 2 else (0.0, 0.0)
    if len(nz) >= 3:
        ly = [math.log(x) for x in nz]
        mx = (len(ly) - 1) / 2.0
        my = sum(ly) / len(ly)
        resid_sd = math.sqrt(
            sum((y - (my + slope_nz * (i - mx))) ** 2 for i, y in enumerate(ly)) / len(ly))
    else:
        resid_sd = 0.5
    slope_first, _ = ols([math.log(x + 1) for x in d[:h]]) if h >= 2 else (0.0, 0.0)
    fav_rate = g["favorites"] / max(visits, 1)
    sess = float(g["avg_session_min"])
    qual = fav_rate * sess
    log_need = math.log(max(100000 - visits, 1))
    need_ratio = math.log((max(100000 - visits, 1) / 30.0 + 1) / (m3 + 1))
    proj_flat = math.log(m7 * 30 + 1) - log_need
    proj_geo = math.log(geo_sum(m3, slope_nz) + 1) - log_need
    proj_geo7 = math.log(geo_sum(m3, slope7) + 1) - log_need
    proj_dec = math.log(geo_sum(m3, slope_nz, 0.97) + 1) - log_need
    proj_shrunk = math.log(geo_sum(m3, slope_nz * max(r2_nz, 0.0)) + 1) - log_need
    proj_shrunk7 = math.log(geo_sum(m3, slope7 * max(r2_7, 0.0)) + 1) - log_need
    # history-length shrinkage: slopes/R2 from 2-3 points are noise
    nzn = len(nz)
    shrink = nzn / (nzn + 3.0)
    slope_nz_s = slope_nz * shrink
    r2_nz_adj = r2_nz * max(nzn - 2, 0) / max(nzn, 1)
    med_nz = median(nz) if nz else 0.0
    proj_shrunk_s = math.log(geo_sum(m3, slope_nz_s * max(r2_nz_adj, 0.0)) + 1) - log_need
    proj_med = math.log(geo_sum(med_nz, slope_nz_s * max(r2_nz_adj, 0.0)) + 1) - log_need
    # denoised current level from log-linear fit on nonzero days (fitted value at last day)
    if len(nz) >= 2:
        ly = [math.log(x) for x in nz]
        my = sum(ly) / len(ly)
        fit_level = math.exp(my + slope_nz * ((len(ly) - 1) / 2.0))
    else:
        fit_level = m3
    if len(seg7) >= 2:
        ly7 = [math.log(x + 1) for x in seg7]
        my7 = sum(ly7) / len(ly7)
        fit_level7 = math.exp(my7 + slope7 * ((len(ly7) - 1) / 2.0)) - 1
    else:
        fit_level7 = m3
    proj_fit = math.log(geo_sum(fit_level, slope_nz * max(r2_nz, 0.0)) + 1) - log_need
    proj_fit7 = math.log(geo_sum(fit_level7, slope7 * max(r2_7, 0.0)) + 1) - log_need
    up_frac = sum(1 for i in range(1, len(seg7)) if seg7[i] > seg7[i - 1]) / max(len(seg7) - 1, 1)
    sd7 = math.sqrt(sum((x - m7) ** 2 for x in seg7) / k7)
    cv7 = sd7 / (m7 + 1)
    is_new = 1.0 if age <= 7 else 0.0
    first_nz = math.log(nz[0] + 1) if nz else 0.0
    log_m3 = math.log(m3 + 1)
    return [
        log_m3, math.log(m7 + 1), math.log(last1 + 1), math.log(trim7 + 1),
        math.log(med5 + 1), math.log(peak + 1),
        slope_all, slope7, slope_nz, r2_nz,
        math.log((m3 + 1) / (sum(d[-6:-3]) / 3 + 1)) if n >= 6 else 0.0,
        math.log((second_half + 1) / (first_half + 1)),
        slope7 - slope_first, up_frac, cv7,
        float(peak_age), (m3 / peak) if peak > 0 else 0.0,
        peak / (total + 1), last1 / (total + 1),
        math.log((last1 + 1) / (median(seg7) + 1)),
        fav_rate, sess, qual,
        math.log(visits + 1), math.log(max(age, 1)), is_new, float(len(nz)), first_nz,
        log_need, need_ratio, proj_flat, proj_geo, proj_geo7, proj_dec,
        drift,
        slope_nz * qual, slope7 * log_m3, is_new * math.log(last1 + 1), is_new * slope_nz,
        log_m3 * log_m3 / 10.0, need_ratio * need_ratio / 10.0,
        r2_7, resid_sd, slope_nz * r2_nz, slope7 * r2_7,
        proj_shrunk, proj_shrunk7, slope_nz * r2_nz * qual,
        math.log(fit_level + 1), math.log(fit_level7 + 1), proj_fit, proj_fit7,
        slope_nz_s, r2_nz_adj, slope_nz_s * r2_nz_adj,
        math.log(med_nz + 1), peak / (med_nz + 1), med_nz / (m3 + 1),
        proj_shrunk_s, proj_med,
    ]


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _safe_p(p):
    """A probability in [0, 1]; NaN or infinity from bad arithmetic reads as 0."""
    if p is None or not math.isfinite(p):
        return 0.0
    return min(max(p, 0.0), 1.0)


def bin_index(edges, x):
    """Index of the bin containing x, matching numpy searchsorted(edges, x, 'right') - 1 clipped."""
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return max(0, min(lo - 1, max(len(edges) - 2, 0)))


def tree_value(node, bins):
    while node[0] == "n":
        node = node[3] if bins[node[1]] <= node[2] else node[4]
    return node[1]


class Forecaster:
    def __init__(self, weights):
        self.gbm = weights.get("gbm")
        self.ridge = weights.get("ridge")
        self.alpha = weights.get("alpha", 1.0)  # weight on the GBM probability
        self.need_idx = weights["need_idx"]

    def prob(self, x):
        need = x[self.need_idx]
        p = None
        if self.gbm is not None:
            bins = [bin_index(e, v) for e, v in zip(self.gbm["edges"], x)]
            pred = self.gbm["init"]
            for tree in self.gbm["trees"]:
                pred += self.gbm["lr"] * tree_value(tree, bins)
            p = phi((pred - need) / self.gbm["sigma"])
        if self.ridge is not None:
            r = self.ridge
            pred = r["ym"] + sum(
                (x[i] - r["mu"][i]) / (r["sd"][i] or 1.0) * r["w"][i]
                for i in range(len(x)))
            p_ridge = phi((pred - need) / r["sigma"])
            p = p_ridge if p is None else self.alpha * p + (1.0 - self.alpha) * p_ridge
        return _safe_p(p)


def fallback_prob(g):
    """Breakout odds from a plain geometric projection; used only if weights fail to load."""
    d = g["daily_visits"]
    m3 = sum(d[-3:]) / len(d[-3:])
    slope7, _ = ols([math.log(x + 1) for x in d[-7:]])
    need = math.log(max(100000 - g["visits"], 1))
    proj = math.log(geo_sum(m3, slope7) + 1) - need
    return _safe_p(phi(proj / 1.5))


def kind_T(drift):
    if drift <= -0.115:
        return 0
    if drift < -0.015:
        return 3
    if drift <= 0.10:
        return 6
    return 14


def expected_score(cum, k, t_hat):
    """Expected DCG score of a k-pick list, averaged over breakout counts near t_hat.

    The denominator grows only once k passes the true breakout count, so a
    single rounded estimate either truncates the list early (under-count) or
    pads it with picks that cost points (over-count). Averaging over a
    triangular spread of counts prices that uncertainty in.
    """
    tot, wsum = 0.0, 0.0
    base = int(round(t_hat))
    for dt, w in ((-2, 1.0), (-1, 2.0), (0, 3.0), (1, 2.0), (2, 1.0)):
        t = min(max(base + dt, 0), 10)
        den = WSUM[max(k, t)]
        tot += w * (cum / den if den > 0 else 0.0)
        wsum += w
    return tot / wsum if wsum else 0.0


def rank_snapshot(games, model):
    clean = [s for s in (sanitize_game(g) for g in games) if s is not None]
    drift = drift_of(clean)
    cands = []
    for g in clean:
        if g["visits"] >= 25000:
            continue
        if model is not None:
            p = model.prob(features(g, drift))
        else:
            p = fallback_prob(g)
        cands.append((g["id"], p))
    cands.sort(key=lambda t: (-t[1], t[0]))
    if not cands:
        return []
    if drift <= -0.115:
        # No-breakout week: empty list unless a candidate is overwhelmingly likely.
        return [c for c, p in cands if p > 0.6][:10]
    # The model's probabilities under-count breakouts in aggregate (on every
    # practice week the summed probability fell short of the true breakout
    # count), so the expected count is scaled up before blending with the
    # week-kind prior; 1.75 sits mid-plateau of the values that help.
    t_hat = 0.5 * kind_T(drift) + 0.5 * 1.75 * sum(p for _, p in cands)
    best_k, best_s, cum = 0, -1.0, 0.0
    for k in range(1, 11):
        if k > len(cands):
            break
        cum += W[k - 1] * cands[k - 1][1]
        s = expected_score(cum, k, t_hat)
        if s > best_s:
            best_s, best_k = s, k
    if best_k == 0:
        return [cands[0][0]] if drift > -0.05 else []
    return [c for c, _ in cands[:best_k]]


def load_model():
    try:
        with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as f:
            return Forecaster(json.load(f))
    except Exception:
        return None  # rank_snapshot falls back to the projection heuristic


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("OUTPUT_DIR", "/output")
    model = load_model()
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as f:
                snap = json.load(f)
            games = snap.get("games") if isinstance(snap, dict) else None
            ranked = rank_snapshot(games if isinstance(games, list) else [], model)
        except Exception:
            ranked = []  # one bad case must not zero the rest
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
