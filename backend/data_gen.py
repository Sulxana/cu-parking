"""Synthetic history for the demo (clearly simulated, not real CU data).

One simulated world, from which every learning part takes its data:

1. Eight weeks of visits. Cars arrive around lecture starts (students),
   in the morning (staff) or during the day (guests), and stay as long as
   their role suggests: students for one to three lecture blocks, staff for
   a working day, guests for a meeting. The yard has 40 spots: a car that
   finds it full is turned away (that is demand we could not serve).
2. Hourly occupancy is counted from those visits   -> ML forecast (ml.Forecaster)
3. Visit lengths                                    -> ML departure model (ml.StayModel)
4. Arrival attempts per hour                        -> availability simulation (uncertainty.py)
5. Past bookings of the demo drivers                -> Uncertainty: reliability

The lecture timetable below is an assumption for the simulation.
"""
import math
import random
from datetime import datetime, timedelta

TOTAL_SPOTS = 40
BLOCK_MIN = 95                                   # one lecture (80 min) + break
LECTURES = [(9, 0), (10, 35), (12, 10), (13, 45), (15, 20), (16, 55), (18, 30)]
STUDENTS_PER_LECTURE = [12, 17, 16, 13, 10, 7, 4]  # students who drive to each start (weekday)
STAFF_PER_DAY, GUESTS_PER_DAY = 11, 5
DAY_FACTOR = [1.0, 1.0, .95, 1.0, .85, .40, .12]  # Mon .. Sun

# per demo driver: (times they came, times they did not come, mean minutes late, role, lecture blocks they stay)
# fixed counts, so every demo starts with the same characters: Luka is the unreliable one
DRIVER_HABITS = {1: (11, 0, 1, "student", 2), 2: (9, 1, 3, "student", 1), 3: (14, 0, -2, "staff", 0),
                 4: (8, 0, 2, "student", 2), 6: (5, 4, 14, "student", 1), 7: (3, 0, 3, "student", 1)}


def student_stay(rnd, blocks=None):
    """Minutes from arrival to departure for a student who arrived ~15 min before a lecture."""
    blocks = blocks or rnd.choices([1, 2, 3], weights=[30, 47, 23])[0]
    return 15 + blocks * BLOCK_MIN + max(2.0, rnd.gauss(9, 6))


def staff_stay(rnd):
    return max(240.0, rnd.gauss(7.4 * 60, 70))


def guest_stay(rnd):
    return max(25.0, rnd.gauss(75, 25))


def stay_for(role, rnd, blocks=None):
    if role == "staff":
        return staff_stay(rnd)
    if role in ("guest", "vip"):
        return guest_stay(rnd)
    return student_stay(rnd, blocks)


def day_demand(day, exam, rain, rnd):
    """All cars that want to park on `day`: list of (arrival datetime, role, stay minutes)."""
    k = DAY_FACTOR[day.weekday()] * (1.15 if exam else 1.0) * (1.12 if rain else 1.0)
    want = []
    for (h, m), n in zip(LECTURES, STUDENTS_PER_LECTURE):
        start = day.replace(hour=h, minute=m)
        for _ in range(_poisson(rnd, n * k)):
            arrive = start - timedelta(minutes=max(1.0, rnd.gauss(15, 7)))
            want.append((arrive, "student", student_stay(rnd)))
    for _ in range(_poisson(rnd, STAFF_PER_DAY * min(1.0, k))):
        arrive = day.replace(hour=8, minute=30) + timedelta(minutes=max(-20.0, rnd.gauss(35, 25)))
        want.append((arrive, "staff", staff_stay(rnd)))
    for _ in range(_poisson(rnd, GUESTS_PER_DAY * k)):
        arrive = day.replace(hour=10) + timedelta(minutes=rnd.uniform(0, 7 * 60))
        want.append((arrive, "guest", guest_stay(rnd)))
    return sorted(want)


def _poisson(rnd, lam):
    """Poisson random number (Knuth); fine for the small rates used here."""
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rnd.random()
        if p <= limit:
            return k
        k += 1


def simulate_day(want, capacity=TOTAL_SPOTS):
    """Let the cars in, in arrival order: (visits that parked, number turned away per hour)."""
    parked, visits, away = [], [], {}
    for arrive, role, stay in want:
        parked = [t for t in parked if t > arrive]          # cars that left before this arrival
        if len(parked) >= capacity:
            away[arrive.hour] = away.get(arrive.hour, 0) + 1
            continue
        leave = arrive + timedelta(minutes=stay)
        parked.append(leave)
        visits.append((arrive, leave, role))
    return visits, away


def seed_world(conn, now, rnd, days=56):
    """Visits, turned-away counts, hourly occupancy and arrival attempts for the past `days` days."""
    conn.execute("CREATE TABLE IF NOT EXISTS occupancy (ts REAL, weekday INTEGER, hour INTEGER,"
                 " exam INTEGER, rain INTEGER, busy INTEGER)")
    conn.execute("CREATE TABLE IF NOT EXISTS visits (arrive_ts REAL, leave_ts REAL, weekday INTEGER,"
                 " role TEXT, user_id INTEGER, exam INTEGER, rain INTEGER, real INTEGER DEFAULT 0)")      # real: happened in this yard
    conn.execute("CREATE TABLE IF NOT EXISTS attempts (day TEXT, weekday INTEGER, hour INTEGER,"
                 " exam INTEGER, tried INTEGER, away INTEGER)")
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    for d in range(days, 0, -1):
        day = today - timedelta(days=d)
        exam = int(d <= 14)                              # the last two weeks are exam weeks
        rain = int(rnd.random() < .3)
        want = day_demand(day, exam, rain, rnd)
        visits, away = simulate_day(want)
        conn.executemany("INSERT INTO visits VALUES (?,?,?,?,?,?,?,0)",
                         [(a.timestamp(), l.timestamp(), day.weekday(), role, None, exam, rain)
                          for a, l, role in visits])
        tried = {}
        for arrive, _, _ in want:
            tried[arrive.hour] = tried.get(arrive.hour, 0) + 1
        for hour in range(24):
            conn.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?)",
                         (day.strftime("%Y-%m-%d"), day.weekday(), hour, exam, tried.get(hour, 0), away.get(hour, 0)))
            # average occupancy over the hour (six looks, every 10 minutes)
            looks = [day + timedelta(hours=hour, minutes=5 + 10 * i) for i in range(6)]
            busy = round(sum(sum(1 for a, l, _ in visits if a <= t < l) for t in looks) / 6)
            conn.execute("INSERT INTO occupancy VALUES (?,?,?,?,?,?)",
                         ((day + timedelta(hours=hour)).timestamp(), day.weekday(), hour, exam, rain, busy))


def seed_driver_history(conn, now, rnd):
    """Past bookings of the demo drivers (reliability) and their visits (their own typical stay)."""
    for uid, (came, missed, late, role, blocks) in DRIVER_HABITS.items():
        plate = conn.execute("SELECT plate FROM users WHERE id=?", (uid,)).fetchone()[0]
        outcomes = [True] * came + [False] * missed
        rnd.shuffle(outcomes)
        for k, comes in enumerate(outcomes):
            day = datetime.fromtimestamp(now - (k + 2) * 86400).replace(second=0, microsecond=0)
            h, m = rnd.choice(LECTURES[:4]) if role == "student" else (8, 50)
            start = day.replace(hour=h, minute=m) - timedelta(minutes=15)
            created = start.timestamp() - rnd.choice([10, 15, 20, 30]) * 60
            eta = start.timestamp() if rnd.random() < .7 else None
            if comes:
                arrive = max((eta or start.timestamp()) + rnd.gauss(late, 3) * 60, created + 60)
                stay = stay_for(role, rnd, blocks or None)
                left = arrive + stay * 60
                conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at,"
                             " base_rate, arrived_at, left_at, hold_cost, park_cost, role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (uid, plate, "B1", "history", "done", created, eta, .9, arrive, left, .3, 2.5, role))
                wd = datetime.fromtimestamp(arrive).weekday()
                conn.execute("INSERT INTO visits VALUES (?,?,?,?,?,?,?,0)", (arrive, left, wd, role, uid, 1, 0))
            else:
                conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at,"
                             " base_rate, left_at, hold_cost, role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (uid, plate, "B1", "history", "expired", created, eta, .9, created + 3600, 1.3, role))


def seed(conn, now):
    seed_world(conn, now, random.Random(42))
    seed_driver_history(conn, now, random.Random(7))      # own generator: the drivers do not change with the world
