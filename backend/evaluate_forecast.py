"""Which method forecasts the load best? The comparison behind forecast.py.

    .venv/Scripts/python backend/evaluate_forecast.py            (about a minute)

Eight simulated histories of 56 days that the app never uses (other random numbers than data_gen.seed). In each of
them the last 28 days are forecast one by one, every day only from the days before it (rolling origin); the rain
of that day is not given to anybody. Errors are cars in the open hours 08-22.

  floor    the error of somebody who knows the simulated world itself: 100 other days of the same kind, their median.
           The rest is chance, no method can do better
  demand   the same test against the cars that wanted to come (the generator knows them, the yard does not)
"""
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np

import data_gen
from forecast import CAPACITY, OPEN, OPEN_HOURS, Forecaster

SEEDS, DAYS, TEST = range(101, 109), 56, 28
TODAY = datetime(2026, 12, 24)
HOURS = np.array(OPEN_HOURS)


def looks(visits, day):
    """Average occupancy of every hour (six looks, as in data_gen)."""
    return np.array([sum(sum(a <= t < l for a, l, _ in visits) for t in
                         (day + timedelta(hours=h, minutes=5 + 10 * i) for i in range(6))) / 6 for h in range(24)])


def world(seed):
    """One history: a list of days with everything that the yard knows (busy, away, visits) and the true demand."""
    rnd, days = random.Random(seed), []
    for d in range(DAYS, 0, -1):
        day, exam, rain = TODAY - timedelta(days=d), int(d <= 14), int(rnd.random() < .3)
        want = data_gen.day_demand(day, exam, rain, rnd)
        visits, away = data_gen.simulate_day(want)
        days.append({"day": day, "wd": day.weekday(), "exam": exam, "rain": rain, "busy": np.round(looks(visits, day)),
                     "visits": visits, "away": away, "demand": looks(data_gen.simulate_day(want, 10 ** 6)[0], day)})
    return days


# ---- the methods: (past days, the day to forecast) -> cars in every open hour

def yesterday(past, d):
    return past[-1]["busy"][OPEN]


def last_week(past, d):
    return past[-7]["busy"][OPEN]


def weekday_average(past, d):
    return np.mean([p["busy"][OPEN] for p in past if p["wd"] == d["wd"]], axis=0)


def table(past):
    X = np.array([[h, p["wd"], p["exam"], p["rain"]] for p in past for h in range(24)], dtype=float)
    return X, np.concatenate([p["busy"] for p in past])


def both_weathers(model, make, d):
    """The rain of the day is unknown: 70% dry, 30% wet."""
    dry, wet = (model.predict(make(np.array([[h, d["wd"], d["exam"], r] for h in HOURS], dtype=float))) for r in (0, 1))
    return .7 * dry + .3 * wet


def old_knn(past, d):
    """The first version of the project: 7 nearest single hours."""
    from sklearn.neighbors import KNeighborsRegressor

    def make(X):
        a = 2 * np.pi * X[:, 0] / 24
        return np.c_[np.sin(a) * 3, np.cos(a) * 3, (X[:, 1] >= 5) * 3, X[:, 1] / 6, X[:, 2] * 1.5, X[:, 3]]
    X, y = table(past)
    return both_weathers(KNeighborsRegressor(7, weights="distance").fit(make(X), y), make, d)


def poisson(past, d):
    """Regression with a coefficient for every weekday-hour, exam and rain."""
    from sklearn.linear_model import PoissonRegressor

    def make(X):
        return np.c_[np.eye(168)[(X[:, 1] * 24 + X[:, 0]).astype(int)], X[:, 2:]]
    X, y = table(past)
    return both_weathers(PoissonRegressor(alpha=1e-3, max_iter=400).fit(make(X), y), make, d)


def forest(past, d):
    from sklearn.ensemble import RandomForestRegressor
    X, y = table(past)
    return both_weathers(RandomForestRegressor(60, min_samples_leaf=3, random_state=0).fit(X, y), lambda X: X, d)


def boosting(past, d):
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y = table(past)
    return both_weathers(HistGradientBoostingRegressor(max_iter=80, min_samples_leaf=8, random_state=0).fit(X, y), lambda X: X, d)


def fit_ours(past):
    rows = [{"ts": (p["day"] + timedelta(hours=h)).timestamp(), "hour": h, "exam": p["exam"], "busy": p["busy"][h]} for p in past for h in range(24)]
    away = [{"day": p["day"].strftime("%Y-%m-%d"), "hour": h, "away": n} for p in past for h, n in p["away"].items()]
    visits = [{"arrive_ts": a.timestamp(), "leave_ts": l.timestamp()} for p in past for a, l, _ in p["visits"]]
    return Forecaster().fit(rows, away, visits, test=False)


METHODS = {"same as yesterday": yesterday, "same day last week": last_week, "average of the weekday": weekday_average,
           "k-NN over hours (first version)": old_knn, "Poisson regression": poisson, "random forest": forest,
           "gradient boosting": boosting}


def floor_table(n=100):
    out = {}
    for wd in range(7):
        for exam in (0, 1):
            rnd, day = random.Random(10 * wd + exam), TODAY + timedelta(days=(wd - TODAY.weekday()) % 7)
            out[wd, exam] = np.median([np.round(looks(data_gen.simulate_day(
                data_gen.day_demand(day, exam, int(rnd.random() < .3), rnd))[0], day))[OPEN] for _ in range(n)], axis=0)
    return out


def spoilt(past):
    """The same history with three broken days: a holiday (the same weekday a week ago), a counter stuck at 40 and a
    day with impossible values."""
    past = [dict(p) for p in past]
    for back, value in ((7, 0), (15, CAPACITY), (21, -99)):
        past[-back]["busy"] = np.full(24, float(value))
    return past


def judge(seed):
    warnings.filterwarnings("ignore")
    days, floor, err, inside = world(seed), floor_table(), {}, []
    for i in range(DAYS - TEST, DAYS):
        past, d = days[:i], days[i]
        truth = d["busy"][OPEN]

        def note(name, guess, real=truth):
            err.setdefault(name, []).append(guess - real)
        for name, method in METHODS.items():
            note(name, method(past, d))
        ours = fit_ours(past).day(d["day"], d["exam"])
        get = lambda k: np.array([f[k] for f in ours])
        note("SIMILAR DAYS (forecast.py)", get("busy"))
        inside.append((get("low") <= truth) & (truth <= get("high")))
        note("floor (knows the simulation)", floor[d["wd"], d["exam"]])
        bad = spoilt(past)
        note("3 broken days: k-NN over hours", old_knn(bad, d))
        note("3 broken days: average of the weekday", weekday_average(bad, d))
        note("3 broken days: SIMILAR DAYS", [f["busy"] for f in fit_ours(bad).day(d["day"], d["exam"])])
        note("demand: occupancy as it is", get("busy"), d["demand"][OPEN])
        note("demand: SIMILAR DAYS + turned away", get("demand"), d["demand"][OPEN])
    return err, inside


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(judge, SEEDS))
    print(f"{len(SEEDS)} histories, {len(SEEDS) * TEST} forecast days, open hours 08-22\n")
    print(f"{'':38}{'MAE':>6}{'RMSE':>7}{'bias':>7}{'10-14h':>8}   worst / best history")
    for name in results[0][0]:
        e = np.array([row for err, _ in results for row in err[name]])
        each = [np.abs(err[name]).mean() for err, _ in results]
        print(f"{name:38}{np.abs(e).mean():6.2f}{np.sqrt((e ** 2).mean()):7.2f}{e.mean():+7.2f}{np.abs(e[:, 2:6]).mean():8.2f}   {max(each):.2f} / {min(each):.2f}")
    print(f"\nthe stated band (8 of 10) held in {np.mean([row for _, ins in results for row in ins]):.0%} of the hours")
