"""AI direction 3 — Uncertainty: probabilities from a driver's history.

1. Reliability (Bayesian estimation, Beta-Bernoulli).
   Before we know a driver, we assume most drivers come: prior Beta(4, 1).
   Each arrival is a success, each expired booking (no-show) a failure.
   Posterior mean  P(show) = (4 + shows) / (5 + shows + no_shows).
   The same is done for "on time" (within 5 minutes of the promised time).

2. No-show probability of an active booking (Bayes' rule).
   p0 = 1 - P(show) is the prior that this driver will not come.
   If they will come, the chance that they have NOT arrived yet after t
   minutes is S(t) = 1 - F(t), where F is the arrival-time distribution
   (centred on the promised time, or on 20 minutes if none was given).
       P(no-show | not arrived yet) = p0 / (p0 + (1 - p0) * S(t))
   The longer a driver is late, the higher this probability becomes.

3. Camera uncertainty is handled in knowledge.py: below 80% confidence,
   security must confirm the plate.
"""
import math
import zlib

import numpy as np

PRIOR_SHOW = (4.0, 1.0)
PRIOR_ONTIME = (3.0, 1.0)
ON_TIME_MIN = 5
DEFAULT_ETA = 20     # minutes, when the driver gave no arrival time
SPREAD = 6.0         # minutes: how widely real arrivals scatter around the expected time


def reliability(history):
    """history: past bookings of one driver (dicts with status, eta_at, arrived_at)."""
    shows = sum(1 for b in history if b["arrived_at"])
    no_shows = sum(1 for b in history if b["status"] == "expired")
    with_eta = [b for b in history if b["arrived_at"] and b["eta_at"]]
    on_time = sum(1 for b in with_eta if (b["arrived_at"] - b["eta_at"]) / 60 <= ON_TIME_MIN)
    late = len(with_eta) - on_time
    a, b = PRIOR_SHOW
    p_show = (a + shows) / (a + b + shows + no_shows)
    a2, b2 = PRIOR_ONTIME
    p_on_time = (a2 + on_time) / (a2 + b2 + on_time + late)
    score = round(100 * (0.7 * p_show + 0.3 * p_on_time))
    return {"p_show": p_show, "p_on_time": p_on_time, "score": score,
            "shows": shows, "no_shows": no_shows, "late": late}


def arrival_cdf(minutes, eta_minutes):
    """F(t): probability that a driver who will come has arrived by minute t (logistic)."""
    centre = eta_minutes if eta_minutes is not None else DEFAULT_ETA
    return 1 / (1 + math.exp(-(minutes - centre) / SPREAD))


def no_show_probability(p_show, minutes_since_booking, eta_minutes):
    p0 = 1 - p_show
    not_yet = 1 - arrival_cdf(minutes_since_booking, eta_minutes)
    return p0 / (p0 + (1 - p0) * not_yet)


def release_minute(p_show, eta_minutes, threshold=0.9, limit=60):
    """First minute after the booking at which a no-show is at least `threshold` likely (or None)."""
    for m in range(limit + 1):
        if no_show_probability(p_show, m, eta_minutes) >= threshold:
            return m
    return None


def kept_minutes(p_show, eta_minutes, threshold=0.9, limit=60, wait=15):
    """How long after the booking a spot stays with its driver, whoever is waiting for it: at least `wait`
    minutes past the time they gave (the time we ask of them when our promise is late), and until a no-show is
    `threshold` likely. A driver at the wheel cannot answer a question, so silence plays no part in it."""
    late = release_minute(p_show, eta_minutes, threshold, limit)
    return min(limit, max(limit if late is None else late, (eta_minutes if eta_minutes is not None else DEFAULT_ETA) + wait))


def sample_arrival_minutes(rng, n, now_min, eta_minutes):
    """n arrival minutes (since the booking) of a driver who will come but is not here at now_min:
    the logistic arrival distribution, conditioned on 'later than now'."""
    centre = eta_minutes if eta_minutes is not None else DEFAULT_ETA
    f_now = arrival_cdf(now_min, eta_minutes)
    u = np.clip(f_now + (1 - f_now) * rng.random(n), 1e-9, 1 - 1e-9)
    return centre + SPREAD * np.log(u / (1 - u))


# ---------------------------------------------------------------------------
# 5. Camera + expectation: Bayes' rule at the gate
# ---------------------------------------------------------------------------
UNEXPECTED_WEIGHT = 1 / 8      # assumption: a car nobody expects is 8 times less likely to stand at the gate now


def fuse_camera(probs, expected, none_label="none"):
    """The network says how much the picture looks like each car; we also know who is expected.
        P(car | picture, expectations)  is proportional to  P(car | picture) * weight(car)
    (Bayes' rule: the network was trained with balanced classes, so its output is the likelihood
    part). weight = 1 for a car with a held spot, less for a promise still waiting, 1/8 for a car
    nobody expects; the empty lane needs no booking (1). A clear picture still decides alone; an
    unclear one is resolved by who is expected; and a confident mistake (a warm lamp turns the blue
    truck red) drops below 80%, so the guard is asked instead of the barrier opening for the wrong car.
    probs: {label: softmax}, expected: {label: 0..1}. Returns {label: probability}."""
    raw = {}
    for lab, p in probs.items():
        w = 1.0 if lab == none_label else UNEXPECTED_WEIGHT + (1 - UNEXPECTED_WEIGHT) * expected.get(lab, 0.0)
        raw[lab] = p * w
    total = sum(raw.values()) or 1.0
    return {lab: v / total for lab, v in raw.items()}


# ---------------------------------------------------------------------------
# 4. Will there be a spot for me at time T?  Approximate inference by sampling.
# ---------------------------------------------------------------------------
def stream(seed, *key):
    """A random stream of its own for every car, promise and hour ("common random numbers").
    The same question asked twice, or asked with one more promise in the yard, is then answered by
    looking at the same imagined futures: the chance shown in the offer, the chance of the promise and
    the later risk agree, and a difference between two answers comes from the facts, never from luck."""
    return np.random.default_rng([seed & 0xFFFFFFFF] + [zlib.crc32(repr(k).encode()) for k in key])


def unknown_share(rate, known, hour, now):
    """The usual number of drivers in an hour (ML) includes those who have already told us that they are
    coming. They are simulated one by one, so they are taken out of the average: nobody is counted twice.
    known: [(arrival, P(comes))]. A driver who arrives within 30 minutes counts less: most of such drivers
    have claimed their spot before now, and availability() has left them out already."""
    usual = rate(hour) * (hour + 3600 - max(hour, now)) / 60
    k = sum(p * min(1.0, (t - now) / 1800) for t, p in known if hour <= t < hour + 3600 and t > now)
    return max(0.0, 1 - k / usual) if usual > 0 else 1.0


CORRECTION = (0.694, 0.612, -0.488)      # learned by calibrate.py from 4980 stated chances in 56 simulated days
MEASURED_H = 16                          # how far ahead they were stated; further away the correction stays the same


def corrected(p, lead_min):
    """The sampled chance, made true (calibration). The imagined futures are too sure of themselves, most of all
    about tomorrow: they know the usual day, and the real one is never quite usual. In simulated days "92%, for
    tomorrow" came true in only 66 of 100 cases. Logistic regression on what was said and what then happened
    (Platt scaling) learns the way back:
        logit P(true) = a + b * logit(p) + c * ln(1 + hours ahead)
    The order of the chances does not change; 0% and 100% are never said."""
    a, b, c = CORRECTION
    p = min(.995, max(.005, p))
    z = a + b * math.log(p / (1 - p)) + c * math.log(1 + min(MEASURED_H, max(0.0, lead_min / 60)))
    return 1 / (1 + math.exp(-z))


def availability(world, now, my_types, times, seed=0, n=400, wait_min=5, lead_min=15, extra=None, raw=False):
    """P(a spot this driver may use is free by T + wait) for every T in `times`.

    The future is uncertain in many ways at once, so instead of a formula we
    imagine n possible futures (Monte Carlo sampling, as in CS50 "Uncertainty")
    and count in how many of them a spot is there. In each future:
      - every parked car leaves at a time drawn from the ML departure model;
      - every booked driver comes with their Bayes probability, at a time drawn
        around the promised time, and then stays; a no-show frees the spot when
        the no-show chance reaches the release threshold;
      - promises already given claim their spots first, 15 minutes before their
        time (they have priority);
      - other drivers keep arriving at the historical rate and take free spots; a driver
        who books "now" holds the spot for a while before arriving (0-30 min), so they
        claim it that much earlier.
    world: spots {id: type},
           parked   [(spot, key, leave(rng, n) -> timestamps)],
           holds    [(spot, key, p_come, arrive(rng, n) -> timestamps, stay(rng, n) -> minutes, free_if_noshow)],
           promises [(T, types, key, p_come, stay(rng, n) -> minutes)], the earlier given first,
           rate(ts) per minute, walkin_stay(rng, ts, n) in minutes,
           known [(arrival, P(comes))]: the promised and booked drivers, see unknown_share.
    extra: one more promise (same tuple) treated as given last; its own success is the last number.
    raw: the plain shares, without the correction (only to learn it).
    Returns {"p": [P for each T], "promises": [the chance that each promise is kept]}.
    """
    import heapq
    lead, wait = lead_min * 60, wait_min * 60
    times = list(times)
    promises = list(world["promises"]) + ([extra] if extra else [])
    last = max(times + [p[0] for p in promises], default=now) - lead           # nothing after this moment matters
    # when each spot becomes free, in all n futures at once
    free_at = {}
    for sid, key, leave in world["parked"]:
        free_at[sid] = leave(stream(seed, "car", key), n)
    for sid, key, p_come, arrive, stay, free_if_noshow in world["holds"]:
        rng = stream(seed, "hold", key)
        comes = rng.random(n) < p_come
        free_at[sid] = np.where(comes, arrive(rng, n) + stay(rng, n) * 60, free_if_noshow)
    yard = {}
    for sid, typ in world["spots"].items():
        yard.setdefault(typ, []).append(np.maximum(now, free_at[sid]) if sid in free_at else np.full(n, float(now)))
    yard = {typ: np.sort(np.array(rows), axis=0).T.tolist() for typ, rows in yard.items()}   # sorted = already a heap
    # competing drivers: a Poisson count for every clock hour, spread evenly inside it
    walkins = [[] for _ in range(n)]
    hour = now - now % 3600
    while hour < last + 30 * 60:
        rng = stream(seed, "hour", int(hour))
        counts = rng.poisson(world["rate"](hour) * 60, n)
        m = int(counts.sum())
        arrive = hour + rng.random(m) * 3600
        claim = arrive - rng.random(m) * 30 * 60
        leave = arrive + world["walkin_stay"](rng, hour, m) * 60
        if world.get("known"):                              # some of the usual drivers are already on our list
            keep = stream(seed, "known", int(hour)).random(m) < unknown_share(world["rate"], world["known"], hour, now)
            claim = np.where(keep, claim, np.inf)
        for f, c, l in zip(np.repeat(np.arange(n), counts).tolist(), claim.tolist(), leave.tolist()):
            if now <= c <= last:                            # claims before now are already bookings we can see
                walkins[f].append((c, 1, l))
        hour += 3600
    # what each promised driver will do, if the spot is there
    plans = []
    for T, types, key, p_come, stay in promises:
        rng = stream(seed, "promise", key)
        comes, arrive = rng.random(n) < p_come, T + rng.normal(2, 6, n) * 60
        plans.append((comes.tolist(), arrive.tolist(), (stay(rng, n) * 60).tolist()))
    fixed = [(p[0] - lead, 0, i) for i, p in enumerate(promises)] + [(T - lead, 2, j) for j, T in enumerate(times)]
    hits, kept = [0] * len(times), [0] * len(promises)
    for f in range(n):
        heaps = {typ: rows[f] for typ, rows in yard.items()}
        regular = heaps.get("regular")
        for claim, kind, x in sorted(fixed + walkins[f]):   # kind: 0 promise, 1 other driver, 2 question
            if kind == 1:
                if regular and regular[0] <= claim:
                    heapq.heapreplace(regular, x)           # x: when that driver leaves again
                continue
            T, types = (promises[x][0], promises[x][1]) if kind == 0 else (times[x], my_types)
            best = min((heaps[t] for t in types if heaps.get(t)), key=lambda h: h[0], default=None)
            if best is None or best[0] > T + wait:
                continue                                    # in this future there is no spot in time
            if kind == 2:
                hits[x] += 1
                continue
            kept[x] += 1
            comes, arrive, stay = plans[x]
            start = max(best[0], claim)
            # a promised driver who does not come: the spot is released about 25 min after T
            heapq.heapreplace(best, max(start, arrive[f]) + stay[f] if comes[f] else start + 40 * 60)
    fix = (lambda share, T: share) if raw else (lambda share, T: corrected(share, (T - now) / 60))
    return {"p": [fix(h / n, T) for h, T in zip(hits, times)], "promises": [fix(k / n, p[0]) for k, p in zip(kept, promises)]}
