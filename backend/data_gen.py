"""Synthetic history for the demo (clearly simulated, not real CU data).

1. Past bookings of the demo drivers, so Uncertainty can estimate how
   reliable each driver is (arrivals, lateness, no-shows).
2. Eight weeks of hourly lot occupancy, so Machine Learning can learn
   demand patterns: weekday, hour, exam weeks and rain.
"""
import math
import random
from datetime import datetime, timedelta

# per demo driver: (number of past bookings, chance to come, mean minutes late)
DRIVER_HABITS = {1: (12, .95, 1), 2: (10, .9, 6), 3: (14, .98, -2), 4: (8, .9, 3), 6: (9, .55, 12)}

TOTAL_SPOTS = 40


def seed_driver_history(conn, now, rnd):
    for uid, (n, p_come, late) in DRIVER_HABITS.items():
        plate = conn.execute("SELECT plate FROM users WHERE id=?", (uid,)).fetchone()[0]
        for k in range(n):
            created = now - (k + 2) * 86400 - rnd.randint(0, 6) * 3600
            eta = created + rnd.choice([10, 15, 20, 30]) * 60 if rnd.random() < .7 else None
            if rnd.random() < p_come:
                arrive = (eta or created + 20 * 60) + rnd.gauss(late, 4) * 60
                arrive = max(arrive, created + 60)
                left = arrive + rnd.randint(40, 200) * 60
                conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at,"
                             " base_rate, arrived_at, left_at, hold_cost, park_cost) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                             (uid, plate, "B1", "history", "done", created, eta, .9, arrive, left, .3, 2.5))
            else:
                conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at,"
                             " base_rate, left_at, hold_cost) VALUES (?,?,?,?,?,?,?,?,?,?)",
                             (uid, plate, "B1", "history", "expired", created, eta, .9, created + 3600, 1.3))


def demand(weekday, hour, exam, rain, rnd):
    """How many of the 40 spots are busy: lectures peak 10-14, quiet weekends."""
    if hour < 8 or hour >= 22:
        return rnd.randint(0, 3)
    base = 6 + 26 * math.exp(-((hour - 11.5) ** 2) / 8) + 10 * math.exp(-((hour - 16) ** 2) / 6)
    day = [1.0, 1.0, .95, 1.0, .85, .45, .15][weekday]
    value = base * day * (1.15 if exam else 1) * (1.12 if rain else 1) + rnd.gauss(0, 2.2)
    return int(max(0, min(TOTAL_SPOTS, round(value))))


def seed_occupancy(conn, now, rnd, days=56):
    conn.execute("CREATE TABLE IF NOT EXISTS occupancy (ts REAL, weekday INTEGER, hour INTEGER,"
                 " exam INTEGER, rain INTEGER, busy INTEGER)")
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    for d in range(days, 0, -1):
        day = today - timedelta(days=d)
        exam = int(d <= 14)                     # the last two weeks are exam weeks
        rain = int(rnd.random() < .3)
        for hour in range(24):
            ts = (day + timedelta(hours=hour)).timestamp()
            conn.execute("INSERT INTO occupancy VALUES (?,?,?,?,?,?)",
                         (ts, day.weekday(), hour, exam, rain, demand(day.weekday(), hour, exam, rain, rnd)))


def seed(conn, now):
    rnd = random.Random(42)
    seed_driver_history(conn, now, rnd)
    seed_occupancy(conn, now, rnd)
