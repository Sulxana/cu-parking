"""Prices: the parking rate by hour of day, and the reservation (hold) rate.

Agreed rules:
- A booking is a rental of the spot from the moment of booking; there is no end time.
- Before arrival the driver pays the hold rate, after arrival the parking rate.
- Hold rate = parking price x load % (30% empty lot .. 80% full lot)
  x duration multiplier (x1, x1.5, x2, x3 for each 15 minutes).
- After 60 minutes without arrival the booking is cancelled.
- Cancelling within the first 2 minutes is free.
- A driver who books again within an hour of a booking that ended without an arrival (cancelled, expired, handed
  over) goes on from the minute where it ended. Otherwise "cancel and book again" would hold a spot all day at x1.
- The hold rate is fixed at the moment of booking; parking is billed per
  minute, each minute at the price of its own hour.
"""
from datetime import datetime

MAX_HOLD_MIN = 60
MAX_ETA_MIN = 45   # a spot can be held for a driver who comes this soon (15 minutes to spare); for later there is the promise
FREE_CANCEL_MIN = 2
NIGHT_PRICE = 0.5  # fallback; the night row 22:00-08:00 in the tariff table is a fixed 0.50 GEL/hour


def tariff_row(tariffs, hour):
    """The row of the tariff table for this hour of the day (None: no row covers it)."""
    for t in tariffs:
        s, e = t["start_h"], t["end_h"]
        if (s <= hour < e) if s < e else (hour >= s or hour < e):   # the night row wraps past midnight
            return t


def park_price(tariffs, ts):
    row = tariff_row(tariffs, datetime.fromtimestamp(ts).hour)
    return row["price"] if row else NIGHT_PRICE


def hold_pct(load):
    """Share of the parking price charged while holding, by lot load 0..1."""
    return 0.30 + 0.50 * max(0.0, min(1.0, load))


def hold_mult(minute):
    if minute < 15:
        return 1.0
    if minute < 30:
        return 1.5
    if minute < 45:
        return 2.0
    return 3.0


def hold_cost(base_rate, minutes, before=0):
    """Cost of holding for `minutes` whole minutes at `base_rate` GEL/hour, after `before` minutes already held."""
    minutes = int(min(minutes, MAX_HOLD_MIN))
    return sum(base_rate / 60 * hold_mult(before + m) for m in range(minutes))


def park_cost(price_at, start_ts, end_ts):
    """Per-minute parking cost; price_at(ts) gives the hourly price of each minute."""
    total, t = 0.0, start_ts
    while t + 60 <= end_ts:
        total += price_at(t) / 60
        t += 60
    return total
