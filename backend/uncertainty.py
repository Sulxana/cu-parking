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


def sample_arrival_minute(rng, now_min, eta_minutes):
    """Arrival minute (since the booking) of a driver who will come but is not here at now_min:
    the logistic arrival distribution, conditioned on 'later than now'."""
    centre = eta_minutes if eta_minutes is not None else DEFAULT_ETA
    f_now = arrival_cdf(now_min, eta_minutes)
    u = f_now + (1 - f_now) * rng.random()
    u = min(max(u, 1e-9), 1 - 1e-9)
    return centre + SPREAD * math.log(u / (1 - u))


# ---------------------------------------------------------------------------
# 4. Will there be a spot for me at time T?  Approximate inference by sampling.
# ---------------------------------------------------------------------------
def availability(world, now, my_types, times, rng, n=400, wait_min=5, lead_min=15, extra_promise=None):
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
    world: spots {id: type}, parked [(spot, leave_sampler)],
           holds [(spot, p_come, arrive_sampler, stay_sampler, free_if_noshow)],
           promises [(T, types, p_come, stay_sampler)], rate(ts) per minute,
           walkin_stay(rng, ts) in minutes.
    extra_promise: (T, types, p_come, stay_sampler) treated like a given promise
           (to check that accepting it keeps the earlier promises safe).
    Returns {"p": [P for each T], "promises": [success share of each given promise]}.
    """
    import heapq
    times = list(times)
    horizon = max(times + [p[0] for p in world["promises"]] + [extra_promise[0] if extra_promise else now]) + wait_min * 60
    promises = list(world["promises"]) + ([extra_promise] if extra_promise else [])
    hits = [0] * len(times)
    kept = [0] * len(promises)
    # competing arrivals: a Poisson count per hour bucket, uniform inside it
    buckets = []
    t = now
    while t < horizon - lead_min * 60:
        end = min(horizon - lead_min * 60, (t // 3600 + 1) * 3600)
        buckets.append((t, end, world["rate"](t) * (end - t) / 60))
        t = end
    for _ in range(n):
        occupied = {}                                       # spot -> when it becomes free in this future
        for sid, leave_sampler in world["parked"]:
            occupied[sid] = leave_sampler(rng)
        for sid, p_come, arrive_sampler, stay_sampler, free_if_noshow in world["holds"]:
            if rng.random() < p_come:
                a = arrive_sampler(rng)
                occupied[sid] = a + stay_sampler(rng, a) * 60
            else:
                occupied[sid] = free_if_noshow
        heaps = {}
        for sid, typ in world["spots"].items():
            heaps.setdefault(typ, []).append(max(now, occupied.get(sid, now)))
        for h in heaps.values():
            heapq.heapify(h)
        events = []                                         # (claim time, order, kind, index)
        for i, (T, types, p_come, stay_sampler) in enumerate(promises):
            events.append((T - lead_min * 60, 0, "promise", i))
        for a, b, lam in buckets:
            for _ in range(rng.poisson(lam)):
                arrive = a + rng.random() * (b - a)
                events.append((arrive - rng.random() * 30 * 60, 1, "walkin", arrive))
        for j, T in enumerate(times):
            events.append((T - lead_min * 60, 2, "ask", j))
        events.sort()
        for claim, _, kind, i in events:          # i: promise/ask index, or a walk-in's arrival time
            if kind == "ask":
                T = times[i]
                best = min((heaps[t][0] for t in my_types if heaps.get(t)), default=None)
                if best is not None and best <= T + wait_min * 60:
                    hits[i] += 1
                continue
            if kind == "walkin":
                h = heaps.get("regular")
                if h and h[0] <= claim:
                    heapq.heapreplace(h, i + world["walkin_stay"](rng, i) * 60)
                continue
            T, types, p_come, stay_sampler = promises[i]
            cands = [t for t in types if heaps.get(t)]
            if not cands:
                continue
            typ = min(cands, key=lambda t: heaps[t][0])
            free_at = heaps[typ][0]
            if free_at > T + wait_min * 60:
                continue                                    # this promise fails in this future
            kept[i] += 1
            start = max(free_at, claim)
            if rng.random() < p_come:
                a = max(start, T + rng.normal(2, 6) * 60)
                end = a + stay_sampler(rng, a) * 60
            else:
                end = start + 40 * 60                       # a no-show is released about 25 min after T
            heapq.heapreplace(heaps[typ], end)
    return {"p": [h / n for h in hits], "promises": [k / n for k in kept]}
