"""Learns the correction of the stated chances (uncertainty.CORRECTION) and checks it. Run by hand:

    python backend/calibrate.py            learn: 56 simulated days with the plain chances (about 5 minutes)
    python backend/calibrate.py check      check: 24 other days with the corrected chances (about 1 minute)

Learning: every chance stated during the simulated days is one example (what was said, how many hours ahead, did it
happen); logistic regression fits the three numbers. Before they are printed, each quarter of the days is predicted
from the other three (4-fold cross-validation). Checking uses days that the learning never saw.
"""
import os
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

PROCESSES = 4
BINS = (0, .4, .8, .9, .95, 1.01)


def days_of(job):
    """One process: some weekdays, played with promises. Returns rows (said, happened, minutes ahead)."""
    seed, count, raw = job
    import db
    db.DB_PATH = os.path.join(tempfile.mkdtemp(), "calibrate.db")
    import clock
    import parking
    import promises
    import simulate
    now = clock.SimClock().now()
    conn = db.connect()
    db.init(conn, now)
    models, table = promises.Models().fit(conn), parking.tariffs(conn)
    day, rows, k = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0), [], 0
    while k < count:
        day += timedelta(days=1)
        if day.weekday() < 5:
            drivers = simulate.make_drivers(day, random.Random(seed * 100 + k))
            rows += simulate.run(drivers, "promises", models, table, np.random.default_rng(seed * 100 + k), raw=raw)[1]
            k += 1
    conn.close()
    return np.array(rows, dtype=float)


def features(rows):
    import uncertainty
    p, hours = np.clip(rows[:, 0], .005, .995), np.minimum(rows[:, 2] / 60, uncertainty.MEASURED_H)
    return np.column_stack([np.log(p / (1 - p)), np.log1p(hours)])


def table(name, said, true):
    print(f"{name}: Brier {np.mean((said - true) ** 2):.4f}, {len(said)} chances")
    for low, high in zip(BINS, BINS[1:]):
        g = (said >= low) & (said < high)
        if g.any():
            print(f"   said {said[g].mean():.0%}, true {true[g].mean():.0%}  (n={g.sum()})")


if __name__ == "__main__":
    check = "check" in sys.argv
    jobs = [(seed, 6, False) for seed in (11, 12, 13, 14)] if check else [(seed, 14, True) for seed in (1, 2, 3, 4)]
    with ProcessPoolExecutor(PROCESSES) as pool:
        parts = list(pool.map(days_of, jobs))
    every = np.vstack(parts)
    table("as stated by the system" if check else "plain chances", every[:, 0], every[:, 1])
    if not check:
        fit = lambda rows: LogisticRegression(C=1e6).fit(features(rows), rows[:, 1])
        held_out = [fit(np.vstack(parts[:i] + parts[i + 1:])).predict_proba(features(part))[:, 1] for i, part in enumerate(parts)]
        table("corrected, on days left out", np.concatenate(held_out), every[:, 1])
        model = fit(every)
        print("CORRECTION =", tuple(round(float(v), 3) for v in (*model.intercept_, *model.coef_[0])))
