"""AI direction 4 — Machine Learning: how busy will the yard be tomorrow, hour by hour?

Method: similar days (nearest neighbours, as in CS50 "Learning"). One training example is a whole past day:
its curve of 24 hourly occupancies. To predict tomorrow we look for the past days that are most like it and
average their curves; the more alike a day is, the more it counts:

    weight(day) = exp(-(distance / SCALE)^2)
    distance    = how many cars, on average, days of these two kinds differed in the past
                  (weekday against weekday, plus exam weeks against ordinary weeks)

So the distance is learned from the data and it has a meaning: Monday and Tuesday are about 1 car apart, a
Thursday and a Sunday more than 20. Nobody has to tell the model that Saturday is not a working day.

Why not single hours? The first version was a k-NN over hours (hour, weekday, exam, rain; k = 7). Measured
properly it was worse than the plain average of the same weekday (evaluate_forecast.py): seven neighbours are
few, some of them were neighbouring hours with another load, and it was tested with the true rain of the day,
which nobody knows the evening before.

Demand is not occupancy. A full yard hides how many drivers wanted to come: the count stops at 40. But we know
how many were turned away in every hour, and how long cars usually stay. Adding them back gives the demand:
    demand(h) = occupancy(h) + sum over earlier hours j of turned_away(j) * P(a car of hour j still stands at h)
The prices are optimised for the demand; the drivers are told the occupancy.

Honest accuracy: rolling origin. Every one of the last TEST_DAYS days is predicted from the days before it only
(also the distances are learned from those), as it happens every night in real use; only the open hours 08-22
count, because the empty night would flatter the error. Next to it: the same number for the plain average of
the same weekday, and how often the truth was inside the stated band.

Dirty data: impossible values count as missing, a missing hour is simply not averaged, a day with too few known
hours or an unusual one (a holiday, a broken counter) is not used as an example.

The history is simulated (data_gen.py) and grows by every finished day of this yard (record_days).
"""
import math
from datetime import datetime, timedelta

import numpy as np

CAPACITY = 40
OPEN_HOURS = range(8, 22)
OPEN = slice(8, 22)
SCALE = 2.5              # cars: a day of a kind this different still counts 37%. Chosen on other simulated histories
                         # (evaluate_forecast.py): from 2 to 4 the error hardly changes
TEST_DAYS, MIN_HISTORY = 28, 14
MIN_KNOWN = 10           # of the 14 open hours
BAND = (.1, .9)          # the stated band: 8 days of 10 should be inside


def number(v):
    """The value as a float, or NaN if it is not an occupancy that the yard can have."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return math.nan
    return v if 0 <= v <= CAPACITY else math.nan


class Days:
    """The history as whole days: busy[day, hour], NaN = not known."""

    def __init__(self, rows, attempts=()):
        curves, kind = {}, {}
        for r in rows:
            try:
                day, hour = datetime.fromtimestamp(r["ts"]).date(), int(r["hour"])
            except (TypeError, ValueError, OSError, OverflowError):
                continue
            if 0 <= hour < 24:
                curves.setdefault(day, np.full(24, math.nan))[hour] = number(r["busy"])     # the same hour twice: the last one
                kind[day] = 1 if r["exam"] else 0
        self.dates = sorted(curves)
        self.busy = np.array([curves[d] for d in self.dates]).reshape(-1, 24)
        self.weekday = np.array([d.weekday() for d in self.dates], dtype=int)
        self.exam = np.array([kind[d] for d in self.dates], dtype=int)
        self.away = np.zeros_like(self.busy)
        index = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(self.dates)}
        for r in attempts:
            if r["day"] in index and 0 <= r["hour"] < 24:
                self.away[index[r["day"]], r["hour"]] = max(0, r["away"] or 0)
        self.left_out = 0

    def __len__(self):
        return len(self.dates)

    def only(self, keep):
        """The same history with some of the days (a mask or indices)."""
        new = object.__new__(Days)
        new.dates = list(np.array(self.dates, dtype=object)[keep])
        for k in ("busy", "weekday", "exam", "away"):
            setattr(new, k, getattr(self, k)[keep])
        new.left_out = self.left_out
        return new

    def usable(self):
        """Without the days that would teach something wrong: too few known hours, or a load far from the other
        days of the same weekday. Two such weekdays in a row are not an accident but a new habit (the semester
        has ended): they stay."""
        known = np.isfinite(self.busy[:, OPEN])
        hours = known.sum(axis=1)
        enough = hours >= MIN_KNOWN
        level = np.where(known, self.busy[:, OPEN], 0).sum(axis=1) / np.maximum(hours, 1)      # cars, average of the open hours
        strange = np.zeros(len(self), dtype=bool)
        for wd in range(7):
            i = np.where((self.weekday == wd) & enough)[0]
            if len(i) >= 3:
                usual = np.median(level[i])
                spread = 1.48 * np.median(np.abs(level[i] - usual))
                far = np.abs(level[i] - usual) > np.clip(4 * spread, .35 * usual + 3, .6 * usual + 3)
                alone = far & ~np.r_[False, far[:-1]] & ~np.r_[far[1:], False]
                strange[i[alone]] = True
        out = self.only(enough & ~strange)
        out.left_out = int(len(self) - len(out))
        return out


def still_there(visits):
    """S[j, k]: the share of cars that came in hour j and still stand k hours later (hours with few cars lean on
    the whole day). From the finished visits."""
    came, stayed = np.zeros(24), np.zeros((24, 24))
    for v in visits:
        hours = (v["leave_ts"] - v["arrive_ts"]) / 3600
        if 0 < hours < 48:
            j = datetime.fromtimestamp(v["arrive_ts"]).hour
            came[j] += 1
            stayed[j] += hours > np.arange(24)
    if not came.sum():
        return np.tile(np.arange(24) < 2, (24, 1)).astype(float)           # nothing known: two hours
    whole = stayed.sum(axis=0) / came.sum()
    return (stayed + 5 * whole) / (came + 5)[:, None]


def with_the_turned_away(busy, away, stay):
    """Demand: the cars that stood in the yard plus those that would have, had there been a spot."""
    out = busy.copy()
    for j in range(24):
        for k in range(24 - j):                      # a car turned away in hour j would have stood half of that hour
            out[:, j + k] += away[:, j] * (stay[j, k] if k else .5)
    return out


def quantile(values, weights, q):
    """The value below which the share q of the weight lies."""
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(np.interp(q, (total - weights[order] / 2) / total[-1], values[order]))


class Forecaster:
    def __init__(self):
        self.days, self.demand = None, None
        self.mae = self.base = self.cover = None
        self.tested = self.n = self.left_out = 0

    def fit(self, rows, attempts=(), visits=(), test=True):
        days = Days(rows, attempts).usable()
        self.days, self.n, self.left_out = days, len(days), days.left_out
        self.demand = with_the_turned_away(days.busy, days.away, still_there(visits))
        if test:
            self.mae = self.base = self.cover = None
            self.tested = 0
            self._measure()
        return self

    # ---- how alike are two days

    @staticmethod
    def _distances(days, weekday, exam):
        """How many cars per open hour each past day may differ from a day of this kind."""
        curves = {}
        for wd in range(7):
            same = days.busy[days.weekday == wd][:, OPEN]
            if len(same) and np.isfinite(same).any(axis=0).all():
                curves[wd] = np.nanmean(same, axis=0)
        gap = np.zeros(7)
        for wd in range(7):
            if weekday in curves and wd in curves:
                gap[wd] = np.abs(curves[wd] - curves[weekday]).mean()
            else:                                    # a weekday never seen: like the other working days, or like the weekend
                gap[wd] = 0 if (wd >= 5) == (weekday >= 5) else 3 * SCALE
        effect = []
        for wd in curves:
            a, b = (days.busy[(days.weekday == wd) & (days.exam == e)][:, OPEN] for e in (0, 1))
            if len(a) and len(b):
                a, b = (np.where(np.isfinite(x).any(axis=0), np.nansum(x, axis=0) / np.maximum(1, np.isfinite(x).sum(axis=0)), np.nan)
                        for x in (a, b))
                diff = np.abs(a - b)
                if np.isfinite(diff).any():
                    effect.append(np.nanmean(diff))
        return gap[days.weekday] + (np.mean(effect) if effect else 0) * (days.exam != exam)

    @classmethod
    def _weights(cls, days, weekday, exam):
        d = cls._distances(days, weekday, exam)
        return np.exp(-((d - d.min()) / SCALE) ** 2)             # the most similar day always counts fully

    @staticmethod
    def _average(curves, weights):
        known = np.isfinite(curves)
        total = (weights[:, None] * known).sum(axis=0)
        return np.where(total > 0, (weights[:, None] * np.where(known, curves, 0)).sum(axis=0) / np.maximum(total, 1e-12), np.nan)

    # ---- the honest test

    def _measure(self):
        """Rolling origin: predict each of the last days from the days before it."""
        days, err, plain, inside = self.days, [], [], []
        for i in range(max(MIN_HISTORY, len(days) - TEST_DAYS), len(days)):
            past, truth = days.only(np.arange(i)), days.busy[i, OPEN]
            w = self._weights(past, days.weekday[i], days.exam[i])
            guess = self._average(past.busy, w)[OPEN]
            same = past.busy[past.weekday == days.weekday[i]]
            usual = self._average(same, np.ones(len(same)))[OPEN] if len(same) else guess
            band = [self._band(past.busy[:, h], w) for h in OPEN_HOURS]
            err.append(np.abs(guess - truth))
            plain.append(np.abs(usual - truth))
            inside.append([lo <= t <= hi for (lo, hi), t in zip(band, truth) if math.isfinite(t)])
        if err:
            self.mae, self.base = float(np.nanmean(err)), float(np.nanmean(plain))
            self.cover = float(np.mean([x for row in inside for x in row]))
            self.tested = len(err)

    @staticmethod
    def _band(values, weights):
        known = np.isfinite(values)
        if not known.any():
            return 0, CAPACITY
        return (math.floor(quantile(values[known], weights[known], BAND[0])),
                math.ceil(quantile(values[known], weights[known], BAND[1])))

    def report(self):
        """What the dashboard says about the model."""
        r = lambda x, n=2: None if x is None else round(x, n)
        return {"mae": r(self.mae), "mae_base": r(self.base), "cover": r(self.cover), "tested": self.tested,
                "days": self.n, "left_out": self.left_out}

    # ---- the forecast

    def exam_now(self):
        """Exam weeks or not: as on the last recorded day (there is no academic calendar in the demo)."""
        return int(self.days.exam[-1]) if self.n else 0

    def day(self, date, exam=None):
        """Forecast for every open hour of `date` (a datetime): the expected number of cars (busy), the band
        (low, high) and the demand, which may be more than the yard has. No history: an empty list."""
        if not self.n:
            return []
        w = self._weights(self.days, date.weekday(), self.exam_now() if exam is None else exam)
        busy, demand = self._average(self.days.busy, w), self._average(self.demand, w)
        out = []
        for h in OPEN_HOURS:
            if math.isfinite(busy[h]):
                low, high = self._band(self.days.busy[:, h], w)
                out.append({"hour": h, "busy": round(float(busy[h]), 1), "low": low, "high": high,
                            "demand": round(float(max(busy[h], demand[h])), 1)})
        return out if len(out) == len(OPEN_HOURS) else []


# ---------------------------------------------------------------------------
# The history grows: every finished day of this yard becomes an example
# ---------------------------------------------------------------------------

def record_days(conn, now, first=None):
    """Write the days that have ended since the last recorded one into the history: the occupancy counted from the
    real arrivals and departures, the drivers who came and the drivers who were turned away. A day on which
    nothing was recorded at all is not a day with an empty yard, it is a gap. Returns how many days were added."""
    last = conn.execute("SELECT MAX(ts), exam FROM occupancy").fetchone()
    if last[0] is None:
        return 0
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    day = datetime.fromtimestamp(last[0]).replace(hour=0) + timedelta(days=1)
    day, added = max(day, today - timedelta(days=60)), 0
    while day < today:
        t0, t1 = day.timestamp(), (day + timedelta(days=1)).timestamp()
        cars = conn.execute("SELECT plate, arrived_at, COALESCE(left_at, ?) AS left_at FROM bookings WHERE arrived_at IS NOT NULL "
                            "AND created_by != 'history' AND arrived_at<? AND COALESCE(left_at, ?)>?", (now, t1, now, t0)).fetchall()
        came = [datetime.fromtimestamp(c["arrived_at"]).hour for c in cars if c["arrived_at"] >= t0]
        inside = {c["plate"] for c in cars}          # refused first, but came after all: served, not turned away
        away = [r["hour"] for r in conn.execute("SELECT * FROM refused WHERE day=?", (day.strftime("%Y-%m-%d"),))
                if r["plate"] not in inside]
        if came or away:
            for h in range(24):
                looks = [t0 + h * 3600 + (5 + 10 * i) * 60 for i in range(6)]
                busy = sum(sum(c["arrived_at"] <= t < c["left_at"] for c in cars) for t in looks) / 6
                conn.execute("INSERT INTO occupancy VALUES (?,?,?,?,?,?)",
                             (t0 + h * 3600, day.weekday(), h, last[1], 0, round(min(busy, CAPACITY))))
                conn.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?)",
                             (day.strftime("%Y-%m-%d"), day.weekday(), h, last[1], came.count(h) + away.count(h), away.count(h)))
            added += 1
        day += timedelta(days=1)
    return added


def refuse(conn, wanted, plate):
    """There was no spot for this car at the time it was wanted. One car counts once a day, however often it asks."""
    d = datetime.fromtimestamp(wanted)
    conn.execute("INSERT OR REPLACE INTO refused VALUES (?,?,?)", (d.strftime("%Y-%m-%d"), plate, d.hour))
