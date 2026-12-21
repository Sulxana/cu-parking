"""Prices: the parking rate by hour of day, and the reservation (hold) rate.

Agreed rules:
- A booking is a rental of the spot from the moment of booking; there is no end time.
- Before arrival the driver pays the hold rate, after arrival the parking rate.
- Hold rate = parking price x load % (120% empty lot .. 200% full lot)
  x duration multiplier (x1, x1.5, x2, x3 for each 15 minutes).
  Holding always costs more than parking for the same time: the spot stands
  empty and earns nothing while the driver is on the way, so the hold pays for it.
- After 60 minutes without arrival the booking is cancelled.
- Cancelling within the first minute is free. After 2 free cancellations in a
  day the driver can book again only 30 minutes later (then the count restarts).
- The hold rate is fixed at the moment of booking; parking is billed per
  minute, each minute at the price of its own hour.
"""
from datetime import datetime

MAX_HOLD_MIN = 60
FREE_CANCEL_MIN = 1
FREE_CANCEL_LIMIT = 2       # free cancellations before a pause
CANCEL_PAUSE_MIN = 30       # how long the driver then waits to book again
NIGHT_PRICE = 0.5  # fallback; the night row 22:00-08:00 in the tariff table is a fixed 0.50 GEL/hour


def park_price(tariffs, ts):
    hour = datetime.fromtimestamp(ts).hour
    for t in tariffs:
        s, e = t["start_h"], t["end_h"]
        if (s <= hour < e) if s < e else (hour >= s or hour < e):   # the night row wraps past midnight
            return t["price"]
    return NIGHT_PRICE


def hold_pct(load):
    """Share of the parking price charged while holding, by lot load 0..1.

    Always above 1, so an hour on the way costs more than an hour parked.
    """
    return 1.20 + 0.80 * max(0.0, min(1.0, load))


def hold_mult(minute):
    if minute < 15:
        return 1.0
    if minute < 30:
        return 1.5
    if minute < 45:
        return 2.0
    return 3.0


def hold_cost(base_rate, minutes):
    """Cost of holding for `minutes` whole minutes at `base_rate` GEL/hour."""
    minutes = int(min(minutes, MAX_HOLD_MIN))
    return sum(base_rate / 60 * hold_mult(m) for m in range(minutes))


def park_cost(price_at, start_ts, end_ts):
    """Per-minute parking cost; price_at(ts) gives the hourly price of each minute."""
    total, t = 0.0, start_ts
    while t + 60 <= end_ts:
        total += price_at(t) / 60
        t += 60
    return total
