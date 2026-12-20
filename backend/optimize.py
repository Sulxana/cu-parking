"""AI direction 5 — Optimization: hourly prices from the demand forecast.

Problem: choose a price for every open hour (1.00-3.00 GEL, steps of 0.10)
so that the lot is well used but not overfull, and prices do not jump.

Model of drivers (assumed): at price p, the demand forecast for hour h
changes as  D_h(p) = F_h * (p / base_h) ** (-ELASTICITY)
(a higher price sends some drivers to other hours or other transport).

Cost to minimise:
    sum over hours of (D_h(p_h) - TARGET)^2      keep the lot ~85% full
  + OVERFLOW * sum of (D_h(p_h) - 40)^2 when D > 40    never overfull
  + SMOOTH * sum of (p_h - p_{h-1})^2             no sudden price jumps
  + ANCHOR * sum of (p_h - base_h)^2              stay near the tariff table

Algorithm: hill climbing with random restarts (CS50 "Optimization").
Start from a price list, try every neighbour (one hour +/- 0.10 GEL),
move to the best neighbour while it lowers the cost, stop at a local
minimum; repeat from random starts and keep the best result.
"""
import random

MIN_P, MAX_P, STEP = 1.0, 3.0, 0.1
CAPACITY, TARGET = 40, 34
ELASTICITY = 0.8
OVERFLOW, SMOOTH, ANCHOR = 6.0, 40.0, 25.0


def demand(forecast, price, base):
    return forecast * (price / base) ** (-ELASTICITY)


def cost(prices, forecast, base):
    total = 0.0
    for i, p in enumerate(prices):
        d = demand(forecast[i], p, base[i])
        total += (d - TARGET) ** 2 + OVERFLOW * max(0.0, d - CAPACITY) ** 2 + ANCHOR * (p - base[i]) ** 2
        if i:
            total += SMOOTH * (p - prices[i - 1]) ** 2
    return total


def hill_climb(start, forecast, base):
    current, current_cost, steps = list(start), cost(start, forecast, base), 0
    while True:
        best, best_cost = None, current_cost
        for i in range(len(current)):
            for delta in (-STEP, STEP):
                p = round(current[i] + delta, 2)
                if MIN_P <= p <= MAX_P:
                    cand = current[:i] + [p] + current[i + 1:]
                    c = cost(cand, forecast, base)
                    if c < best_cost:
                        best, best_cost = cand, c
        if best is None:
            return current, current_cost, steps
        current, current_cost, steps = best, best_cost, steps + 1


def optimise(forecast, base, restarts=6, seed=1):
    """forecast, base: lists for the same hours. Returns prices and a short report."""
    rnd = random.Random(seed)
    starts = [[min(MAX_P, max(MIN_P, b)) for b in base]]
    starts += [[round(rnd.uniform(MIN_P, MAX_P), 1) for _ in base] for _ in range(restarts)]
    best = None
    for s in starts:
        prices, c, steps = hill_climb(s, forecast, base)
        if best is None or c < best[1]:
            best = (prices, c, steps)
    prices, c, steps = best
    return prices, {"cost_before": round(cost(starts[0], forecast, base)), "cost_after": round(c),
                    "steps": steps, "restarts": restarts,
                    "load_before": [round(min(f, CAPACITY) / CAPACITY, 2) for f in forecast],
                    "load_after": [round(min(demand(f, p, b), CAPACITY) / CAPACITY, 2)
                                   for f, p, b in zip(forecast, prices, base)]}
