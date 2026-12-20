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
