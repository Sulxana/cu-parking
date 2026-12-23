"""AI direction 5 — Optimization: hourly prices from the demand forecast.

Problem: choose a price for every open hour (1.00-3.00 GEL, steps of 0.10)
so that the yard is well used but not overfull, and prices do not jump.

Model of drivers in two sentences (multinomial logit: a choice with softmax):
  1. A driver who would come at hour h may also come up to 3 hours earlier or
     later, or not at all; every hour of shifting and every GEL above the
     table price makes an option less attractive, and softmax turns this into
     probabilities.
  2. At the table prices every driver keeps their own hour, so the demand is
     exactly the forecast, and a driver moves only when another option has
     become better compared with that hour.

In formulas. Utility of coming at hour k for a driver of hour h:
    u(k | h) = -A * |k - h| - B * (price_k - table_k)       u(not coming) = -C
The forecast is already the result of this choice: its F_h drivers knew the
table prices, compared the options and chose hour h. So the old softmax
weights e^u stay with hour h, and only the growth of a weight attracts them:
    saving(h, k)    = (price_h - table_h) - (price_k - table_k)
    growth(h, k)    = e^(-A * |k - h|) * (e^(B * saving) - 1), or 0 if nothing is saved
    P(moves h -> k) = growth(h, k) / (all old weights + all growths of hour h)
    P(keeps hour h) = all old weights / (the same sum)
    demand at k     = F_k * P(keeps hour k) + sum over other hours h of F_h * P(moves h -> k)
("Not coming" has the weight e^(-C) and no price. This is the logit result for
drivers whose personal taste stays the same while the prices change: exact for
who stays, a close approximation for where the others go;
tests/test_optimize.py compares it with simulated drivers.)

A, B and C are our assumption, not a measurement: there is no data on how CU
drivers react to prices. They are chosen so that a price 0.50 GEL above the
table moves about 13% of the drivers of a midday hour: of 100 drivers about
87 stay, 8 come one hour earlier or later, 2 come two or three hours away and
2-3 do not come (at 08:00 and 21:00, with one side only, about 9% move). One
hour of shifting weighs as much as 2.50 GEL. For comparison: in the SFpark
project in San Francisco the average elasticity was -0.4, so a price 25%
higher (like 2.00 -> 2.50) meant about 10% fewer cars (Pierce and Shoup,
2013). The real values can only be learned from real price changes.

Simplifications: nobody new comes because of a low price, so the total never
exceeds the forecast. The forecast counts the cars in the yard hour by hour,
so a car that stays three hours counts as three choices, also in the "moved"
and "lost" numbers of the report.

Cost to minimise (D_h = expected demand at hour h):
    sum over hours of (D_h - TARGET)^2              keep the yard ~85% full
  + OVERFLOW * sum of (D_h - 40)^2 when D_h > 40    never overfull
  + SMOOTH * sum of (price_h - price_{h-1})^2       no sudden price jumps
  + ANCHOR * sum of (price_h - table_h)^2           stay near the tariff table

Algorithm: hill climbing with random restarts (CS50 "Optimization").
Start from a price list, try every neighbour (one hour +/- 0.10 GEL), move to
the best neighbour while it lowers the cost, stop at a local minimum; repeat
from random starts and keep the best result. One price changes the demand of
several hours, so the climbs end in different local minima and the restarts
pick the best of them. All neighbours are rows of one numpy array and are
evaluated together.

Hours whose price the administrator typed in are fixed: the climb never changes them, it only chooses the other
hours around them.
"""
import random
from functools import lru_cache
from functools import lru_cache

import numpy as np

MIN_P, MAX_P, STEP = 1.0, 3.0, 0.1
CAPACITY, TARGET = 40, 34
WINDOW = 3                      # hours: how far from their own hour drivers may move
A, B, C = 1.5, 0.6, 2.0         # utility lost: per hour of shifting, per GEL above the table, by not coming
OVERFLOW, SMOOTH, ANCHOR = 6.0, 40.0, 25.0


@lru_cache(maxsize=None)
def table_weights(n):
    """Softmax weights e^u at the table prices. Row: the driver's own hour; column: the option
    (one per hour, the last one is "not coming")."""
    shift = np.abs(np.arange(n)[:, None] - np.arange(n))
    hours = np.where(shift <= WINDOW, np.exp(-A * shift), 0.0)
    return np.column_stack([hours, np.full(n, np.exp(-C))])


def choices(forecast, prices, base):
    """What the drivers of every hour do at these prices (expected numbers): (switch, keep).
    switch[h, k]: they leave hour h for option k (the last column: they do not come); keep[h]: they stay at hour h.
    `prices` is one price list, or many (one per row): then there is one such answer for each."""
    n = len(base)
    old = table_weights(n)
    pull = np.ones(np.shape(prices)[:-1] + (n + 1,))                 # e^(-B * GEL above the table); not coming: 1
    pull[..., :n] = np.exp(-B * np.subtract(prices, base))
    growth = old * np.maximum(pull[..., None, :] / pull[..., :n, None] - 1, 0)     # e^(B * saving) - 1, never below 0
    stay = old.sum(axis=1)                                           # the old weights stay with the own hour
    per_weight = np.asarray(forecast) / (stay + growth.sum(axis=-1))               # softmax: drivers per unit of weight
    return growth * per_weight[..., None], stay * per_weight


def demand(forecast, prices, base):
    """Expected number of drivers at every hour. At the table prices it is exactly the forecast."""
    switch, keep = choices(forecast, prices, base)
    return keep + switch[..., :-1].sum(axis=-2)


def cost(prices, forecast, base):
    """The number to minimise: for one price list (numpy array), or for many at once (one per row)."""
    d = demand(forecast, prices, base)
    jumps = prices[..., 1:] - prices[..., :-1]
    return (((d - TARGET) ** 2).sum(axis=-1) + OVERFLOW * (np.maximum(d - CAPACITY, 0) ** 2).sum(axis=-1)
            + SMOOTH * (jumps ** 2).sum(axis=-1) + ANCHOR * ((prices - base) ** 2).sum(axis=-1))


def neighbours(prices, free=None):
    """Every price list that differs from this one by one step in one hour (one per row).
    free: which hours may change (None: all of them)."""
    free = np.ones(len(prices), dtype=bool) if free is None else free
    step = STEP * np.eye(len(prices))[free]
    rows = np.round(np.concatenate([prices - step, prices + step]), 2)
    return rows[((rows >= MIN_P) & (rows <= MAX_P))[:, free].all(axis=1)]


def hill_climb(start, forecast, base, free=None):
    """Move to the best neighbour while it lowers the cost. Returns (prices, cost, number of steps)."""
    current, current_cost, steps = start, cost(start, forecast, base), 0
    while True:
        rows = neighbours(current, free)
        if not len(rows):
            return current, current_cost, steps
        costs = cost(rows, forecast, base)
        best = costs.argmin()
        if costs[best] > current_cost - 1e-9:            # no neighbour is better: a local minimum
            return current, current_cost, steps
        current, current_cost, steps = rows[best], costs[best], steps + 1


def optimise(forecast, base, restarts=6, seed=1, fixed=None):
    """See _optimise. The same question has the same answer, so it is remembered (a demo restart is quicker)."""
    prices, report = _optimise(tuple(map(float, forecast)), tuple(map(float, base)), restarts, seed,
                               None if fixed is None else tuple(map(bool, fixed)))
    return list(prices), dict(report)


@lru_cache(maxsize=32)
def _optimise(forecast, base, restarts, seed, fixed):
    """forecast, base: lists for the same hours; fixed: the hours (True/False) that keep their table price,
    whatever it is, because a person typed it in. Returns the prices and a short report: the cost before and
    after, the steps of the best climb, the demand as a share of the yard hour by hour before and after (more than
    1: more cars than spots), and how many
    drivers a day come at another hour ("moved") or do not come ("lost") because of the prices."""
    forecast, base = np.array(forecast, dtype=float), np.array(base, dtype=float)
    rnd = random.Random(seed)
    table = np.round(np.round(np.clip(base, MIN_P, MAX_P) / STEP) * STEP, 2)      # first start: the table prices
    fixed = np.zeros(len(base), dtype=bool) if fixed is None else np.array(fixed, dtype=bool)
    starts = [table] + [np.array([round(rnd.uniform(MIN_P, MAX_P), 1) for _ in base]) for _ in range(restarts)]
    starts = [np.where(fixed, base, s) for s in starts]
    table = starts[0]
    prices, c, steps = min((hill_climb(s, forecast, base, ~fixed) for s in starts), key=lambda result: result[1])
    switch, _ = choices(forecast, prices, base)
    moved, lost = switch[:, :-1].sum(), switch[:, -1].sum()
    load = lambda cars: [round(d / CAPACITY, 2) for d in cars.tolist()]
    return prices.tolist(), {"cost_before": round(float(cost(table, forecast, base))), "cost_after": round(float(c)),
                             "steps": steps, "restarts": restarts,
                             "load_before": load(forecast), "load_after": load(demand(forecast, prices, base)),
                             "moved": round(float(moved), 1), "lost": round(float(lost), 1)}
