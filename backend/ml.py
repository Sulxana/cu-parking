"""AI direction 4 — Machine Learning: forecasting how busy the lot will be.

Supervised learning (regression). Each training example is one past hour:
    features: hour of day, day of week, exam week (0/1), rain (0/1)
    label:    how many of the 40 spots were busy
The model is k-nearest neighbours (as in CS50 "Learning"): to predict an
hour, it finds the k most similar past hours and averages their occupancy.
Features are scaled so that "similar" means: same time of day, same kind
of day, same exam/rain situation.

We hold out the last 7 days, measure the mean absolute error (MAE) there,
then retrain on everything. Tomorrow's rain is unknown, so the forecast
is the expected value: 0.7 * forecast(no rain) + 0.3 * forecast(rain).

The training data is simulated (backend/data_gen.py), not real CU data.
"""
from datetime import datetime, timedelta

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

K = 7
RAIN_CHANCE = 0.3
OPEN_HOURS = range(8, 22)


def features(hour, weekday, exam, rain):
    # hour on a circle (23:00 is close to 00:00); weekday split into weekday/weekend and day index
    return [np.sin(2 * np.pi * hour / 24) * 3, np.cos(2 * np.pi * hour / 24) * 3,
            (1.0 if weekday >= 5 else 0.0) * 3, weekday / 6, exam * 1.5, rain * 1.0]


class Forecaster:
    def __init__(self):
        self.model, self.mae, self.n = None, None, 0

    def fit(self, rows):
        """rows: dicts with ts, weekday, hour, exam, rain, busy (from the occupancy table)."""
        rows = sorted(rows, key=lambda r: r["ts"])
        X = np.array([features(r["hour"], r["weekday"], r["exam"], r["rain"]) for r in rows])
        y = np.array([r["busy"] for r in rows], dtype=float)
        split = len(rows) - 7 * 24                       # last week is the test set
        test = KNeighborsRegressor(n_neighbors=K, weights="distance").fit(X[:split], y[:split])
        self.mae = float(np.mean(np.abs(test.predict(X[split:]) - y[split:])))
        self.model = KNeighborsRegressor(n_neighbors=K, weights="distance").fit(X, y)
        self.n = len(rows)
        return self

    def predict(self, hour, weekday, exam):
        dry = self.model.predict([features(hour, weekday, exam, 0)])[0]
        wet = self.model.predict([features(hour, weekday, exam, 1)])[0]
        return (1 - RAIN_CHANCE) * dry + RAIN_CHANCE * wet

    def day(self, date, exam=1):
        """Forecast for every open hour of `date` (a datetime)."""
        wd = date.weekday()
        return [{"hour": h, "busy": round(float(self.predict(h, wd, exam)), 1)} for h in OPEN_HOURS]


def tomorrow(now_ts):
    return (datetime.fromtimestamp(now_ts) + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


# ---------------------------------------------------------------------------
# Departure model: how long will this car stay?
# ---------------------------------------------------------------------------
ROLES = ("student", "staff", "guest")


def role_of(role):
    return "guest" if role in ("guest", "vip") else role if role in ROLES else "student"


def visit_features(arrive_ts, role, exam=1):
    d = datetime.fromtimestamp(arrive_ts)
    h = d.hour + d.minute / 60
    r = role_of(role)
    return [np.sin(2 * np.pi * h / 24) * 3, np.cos(2 * np.pi * h / 24) * 3, (2.0 if d.weekday() >= 5 else 0.0),
            *(2.0 if r == x else 0.0 for x in ROLES), exam * 0.5]


class StayModel:
    """Supervised learning again, but the answer is a whole distribution.

    Each past visit is an example: features = arrival time of day (on a
    circle), weekend, role, exam period; label = how many minutes the car
    stayed. For a car that is parked now we take the K most similar past
    visits (k-NN) and keep their stays: that list *is* the prediction.
    Students leave at the end of a lecture block, so the list has several
    peaks (one, two or three lectures) that one average would hide.

    A driver with at least MIN_OWN past visits is predicted from their own
    visits. A car that has already stayed t minutes can only leave later, so
    stays shorter than t are dropped (the distribution is conditioned on it).
    Accuracy is measured on the last week, against a baseline that always
    says "the usual stay".
    """
    K = 25
    MIN_OWN = 5

    def __init__(self):
        self.nn, self.y, self.own, self.mae, self.mae_base, self.n = None, None, {}, None, None, 0

    def fit(self, visits):
        from sklearn.neighbors import NearestNeighbors
        visits = sorted(visits, key=lambda v: v["arrive_ts"])
        X = np.array([visit_features(v["arrive_ts"], v["role"], v["exam"]) for v in visits])
        y = np.array([(v["leave_ts"] - v["arrive_ts"]) / 60 for v in visits])
        cut = visits[-1]["arrive_ts"] - 7 * 86400                     # last week = test set
        train = np.array([v["arrive_ts"] < cut for v in visits])
        nn = NearestNeighbors(n_neighbors=self.K).fit(X[train])
        idx = nn.kneighbors(X[~train], return_distance=False)
        pred = np.median(y[train][idx], axis=1)
        self.mae = float(np.mean(np.abs(pred - y[~train])))
        self.mae_base = float(np.mean(np.abs(np.median(y[train]) - y[~train])))
        self.nn, self.y, self.n = NearestNeighbors(n_neighbors=self.K).fit(X), y, len(visits)
        self.own = {}
        for v, stay in zip(visits, y):
            if v.get("user_id"):
                self.own.setdefault(v["user_id"], []).append(stay)
        return self

    def pool(self, arrive_ts, role, user_id=None):
        """Stays (minutes) of the most similar past visits, or of this driver's own visits."""
        own = self.own.get(user_id) if user_id else None
        if own and len(own) >= self.MIN_OWN:
            return np.array(own)
        idx = self.nn.kneighbors([visit_features(arrive_ts, role)], return_distance=False)[0]
        return self.y[idx]

    @staticmethod
    def remaining(pool, elapsed_min):
        """The stays still possible for a car that has been parked `elapsed_min` minutes."""
        return pool[pool > elapsed_min + 1]

    def sample_leaves(self, pool, arrive_ts, now, rng, n, declared=None):
        """n possible departure times (timestamps) for a car parked since arrive_ts."""
        left = np.sort(self.remaining(pool, (now - arrive_ts) / 60))
        u, noise = rng.random(n), rng.normal(0, 5, n)
        if len(left) < 3:                                             # stayed longer than nearly everyone
            t = now - 30 * 60 * np.log(1 - u)                         # exponential, 30 minutes on average
        else:
            t = arrive_ts + (left[(u * len(left)).astype(int)] + noise) * 60
        if declared and declared > now:                               # the driver told us; people are a bit late
            told = rng.random(n) < .85
            t = np.where(told, declared + rng.normal(4, 8, n) * 60, t)
        return np.maximum(now + 60, t)

    def predict_leave(self, pool, arrive_ts, now, declared=None):
        """Median departure and an 80% interval (timestamps), for the map and the dashboard."""
        if declared and declared > now:
            return {"median": declared, "low": declared - 8 * 60, "high": declared + 15 * 60, "declared": True}
        left = self.remaining(pool, (now - arrive_ts) / 60)
        if len(left) < 3:
            return {"median": now + 30 * 60, "low": now + 5 * 60, "high": now + 70 * 60, "declared": False}
        q = np.percentile(left, [10, 50, 90])
        return {"median": arrive_ts + q[1] * 60, "low": arrive_ts + q[0] * 60, "high": arrive_ts + q[2] * 60,
                "declared": False}


class ArrivalRates:
    """How many cars try to park per hour (history average by weekday and hour, exam weeks scaled up).
    This is the competing demand in the availability simulation."""

    def __init__(self):
        self.rate, self.exam_ratio = {}, 1.0

    def fit(self, attempts):
        acc = {}
        for r in attempts:
            acc.setdefault((r["weekday"], r["hour"]), []).append(r["tried"])
        self.rate = {k: float(np.mean(v)) for k, v in acc.items()}
        ex = [r["tried"] for r in attempts if r["exam"]]
        no = [r["tried"] for r in attempts if not r["exam"]]
        all_mean = np.mean([r["tried"] for r in attempts]) or 1
        self.exam_ratio = float(np.mean(ex) / all_mean) if ex and no else 1.0
        return self

    def per_minute(self, ts, exam=1):
        d = datetime.fromtimestamp(ts)
        return self.rate.get((d.weekday(), d.hour), 0.0) * (self.exam_ratio if exam else 1.0) / 60
