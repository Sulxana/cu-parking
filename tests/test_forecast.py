"""The forecast of the load (backend/forecast.py): honest measuring, hidden demand, dirty data, a growing history."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from test_app import A, c, free_regular  # noqa: F401  (c is the fixture)
import forecast as F
import optimize

MONDAY = datetime(2026, 11, 2)
SHAPE = np.array([0] * 8 + [5, 20, 32, 36, 34, 33, 28, 30, 26, 20, 17, 11, 6, 4] + [0] * 2, dtype=float)


def history(days=42, noise=2.0, start=MONDAY, exam_from=None, seed=3):
    """Rows as in the table occupancy: working days alike, a quiet Saturday, an empty Sunday."""
    rnd, rows = np.random.default_rng(seed), []
    for d in range(days):
        day = start + timedelta(days=d)
        level = {5: .4, 6: .1}.get(day.weekday(), 1.0)
        exam = int(exam_from is not None and d >= exam_from)
        for h in range(24):
            busy = np.clip(SHAPE[h] * level * (1.1 if exam else 1) + (rnd.normal(0, noise) if SHAPE[h] else 0), 0, 40)
            rows.append({"ts": (day + timedelta(hours=h)).timestamp(), "weekday": day.weekday(), "hour": h,
                         "exam": exam, "rain": 0, "busy": round(float(busy))})
    return rows


def busy_of(model, day, **kw):
    return np.array([f["busy"] for f in model.day(day, **kw)])


# ---- learning

def test_it_learns_by_itself_which_days_are_alike():
    m = F.Forecaster().fit(history())
    monday, saturday, sunday = (busy_of(m, MONDAY + timedelta(days=42 + d)) for d in (0, 5, 6))
    assert np.abs(monday - SHAPE[8:22]).mean() < 1 and np.abs(saturday - .4 * SHAPE[8:22]).mean() < 1.5
    assert sunday.max() < 7
    w = m._weights(m.days, 0, 0)
    assert w[m.days.weekday < 5].min() > .5 and w[m.days.weekday >= 5].max() < .05


def test_exam_weeks_count_more_when_the_exams_are_on():
    m = F.Forecaster().fit(history(noise=.5, exam_from=28))
    day = MONDAY + timedelta(days=42)
    assert m.exam_now() == 1 and np.allclose(busy_of(m, day), busy_of(m, day, exam=1))
    assert busy_of(m, day, exam=1).sum() > busy_of(m, day, exam=0).sum()


def test_the_accuracy_is_measured_without_looking_ahead():
    """Rolling origin: the forecast of a test day must not change when that day and all later days change."""
    rows = history()
    day = MONDAY + timedelta(days=35)
    past = [r for r in rows if r["ts"] < day.timestamp()]
    full, cut = F.Days(rows).usable(), F.Days(past).usable()
    a = full.only(np.arange(35))
    assert np.array_equal(a.busy, cut.busy)
    m = F.Forecaster().fit(rows)
    assert m.tested == 28 and 0 < m.mae <= m.base * 1.05 and .7 <= m.cover <= .97


def test_on_the_demo_history_it_beats_the_plain_average_and_the_band_is_true(c):
    assert A.forecaster.tested == 28 and A.forecaster.n >= 54
    assert A.forecaster.mae < A.forecaster.base and A.forecaster.mae < 3.2
    assert .7 <= A.forecaster.cover <= .95


# ---- demand that a full yard hides

def test_turned_away_cars_are_added_back_for_as_long_as_they_would_have_stayed():
    rows = history(noise=0)
    away = [{"day": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d"), "hour": 11, "away": 6} for r in rows if r["hour"] == 11]
    visits = [{"arrive_ts": (MONDAY + timedelta(hours=11, minutes=5)).timestamp(),
               "leave_ts": (MONDAY + timedelta(hours=13, minutes=5)).timestamp()}] * 50                 # everybody stays two hours
    f = {x["hour"]: x for x in F.Forecaster().fit(rows, away, visits).day(MONDAY + timedelta(days=42))}
    assert f[10]["demand"] == f[10]["busy"] and f[11]["demand"] == pytest.approx(f[11]["busy"] + 3, abs=.2)
    assert f[12]["demand"] == pytest.approx(f[12]["busy"] + 6, abs=.2) and f[14]["demand"] == pytest.approx(f[14]["busy"], abs=.2)
    assert f[12]["busy"] <= 40 < f[12]["demand"] + 3


def test_prices_answer_the_demand_and_not_the_full_yard(c):
    s = c.get("/api/state?role=admin").get_json()
    rows = s["prices_tomorrow"]
    peak = max(rows, key=lambda r: r["demand"])
    assert peak["demand"] > 40 >= peak["forecast"] and peak["price"] > peak["base"]
    after = s["opt"]["load_after"][rows.index(peak)] * 40
    assert after < peak["demand"] - 3
    assert optimize.optimise([r["forecast"] for r in rows], [r["base"] for r in rows])[0][rows.index(peak)] <= peak["price"]


# ---- dirty data

@pytest.mark.parametrize("bad", [None, "x", -5, 99, float("nan"), float("inf")])
def test_impossible_values_are_missing_values(bad):
    rows = history(noise=0)
    good = busy_of(F.Forecaster().fit(rows), MONDAY + timedelta(days=42))
    for r in rows[::11]:
        r["busy"] = bad
    m = F.Forecaster().fit(rows)
    assert np.abs(busy_of(m, MONDAY + timedelta(days=42)) - good).max() < .5 and m.mae is not None


@pytest.mark.parametrize("value", [0, 40])
def test_a_holiday_or_a_broken_counter_is_not_an_example(value):
    rows = history()
    clean = busy_of(F.Forecaster().fit(rows), MONDAY + timedelta(days=42))
    for r in rows[35 * 24:36 * 24]:                      # last Monday
        r["busy"] = value
    m = F.Forecaster().fit(rows)
    assert m.left_out == 1 and np.abs(busy_of(m, MONDAY + timedelta(days=42)) - clean).max() < 2.5


def test_a_lasting_change_is_not_an_accident():
    """The semester ended: two weeks of an almost empty yard are the new habit and must be learned."""
    rows = history()
    for r in rows[28 * 24:]:
        r["busy"] = round(r["busy"] * .1)
    m = F.Forecaster().fit(rows)
    assert m.left_out == 0


def test_missing_days_doubles_and_little_history():
    rows = history()
    day = MONDAY + timedelta(days=42)
    gaps = [r for r in rows if not (5 * 24 <= rows.index(r) < 9 * 24)]
    assert len(F.Forecaster().fit(gaps).day(day)) == 14
    assert np.allclose(busy_of(F.Forecaster().fit(rows + rows), day), busy_of(F.Forecaster().fit(rows), day))
    few = F.Forecaster().fit(rows[:3 * 24])                # Monday to Wednesday only
    assert few.mae is None and len(few.day(day)) == 14 and len(few.day(day + timedelta(days=5))) == 14
    assert F.Forecaster().fit([]).day(day) == [] and F.Forecaster().fit(rows[8:12]).day(day) == []


# ---- the server: nights pass, history grows

def test_every_night_the_day_becomes_an_example_and_tomorrow_gets_prices(c):
    n = A.forecaster.n
    s = c.get("/api/state?role=admin").get_json()
    announced = {r["hour"]: r["price"] for r in s["prices_tomorrow"]}
    c.post("/api/admin/clock", json={"jump": 24 * 60})
    s = c.get("/api/state?role=admin").get_json()
    assert {r["hour"]: r["price"] for r in s["prices_today"]} == announced          # what the drivers were shown stays
    assert len(s["prices_tomorrow"]) == 14
    day = datetime.fromtimestamp(A.clock.now() - 86400)
    rows = [dict(r) for r in A.conn.execute("SELECT * FROM occupancy WHERE ts>=? ORDER BY ts", (day.replace(hour=0, minute=0, second=0, microsecond=0).timestamp(),))]
    assert len(rows) == 24 and rows[10]["busy"] >= 15 and rows[3]["busy"] == 0
    assert A.conn.execute("SELECT SUM(tried) FROM attempts WHERE day=?", (day.strftime("%Y-%m-%d"),)).fetchone()[0] >= 18
    assert A.forecaster.n in (n, n + 1)
    A.recompute()
    assert A.conn.execute("SELECT COUNT(*) FROM occupancy WHERE ts>=?", (rows[0]["ts"],)).fetchone()[0] == 24      # not twice


def test_a_day_without_any_record_is_a_gap_and_not_an_empty_yard(c):
    A.conn.execute("DELETE FROM bookings")
    before = A.conn.execute("SELECT COUNT(*) FROM occupancy").fetchone()[0]
    c.post("/api/admin/clock", json={"jump": 2 * 1440})
    c.get("/api/state?role=admin")
    assert A.conn.execute("SELECT COUNT(*) FROM occupancy").fetchone()[0] == before


def test_the_hours_that_are_over_keep_their_prices(c):
    before = A.conn.execute("SELECT price FROM prices ORDER BY day, hour LIMIT 1").fetchone()[0]
    A.conn.execute("UPDATE prices SET price=9 WHERE hour=8 AND day=(SELECT MIN(day) FROM prices)")
    c.post("/api/admin/clock", json={"jump": 14 * 60})                               # past midnight
    c.get("/api/state?role=admin")
    assert A.conn.execute("SELECT price FROM prices ORDER BY day, hour LIMIT 1").fetchone()[0] == 9 != before


def test_a_full_yard_is_remembered_once_per_car(c):
    today = datetime.fromtimestamp(A.clock.now())
    for spot in free_regular(c):
        c.post("/api/guard/register", json={"plate": f"FL-{100 + int(spot[1:]):03d}-{spot[0]}X", "spot_id": spot})
    for _ in range(3):
        r = c.post("/api/guard/register", json={"plate": "ZZ-900-ZZ"})
        assert r.status_code == 400 and r.get_json() == {"ok": False, "error": "lot_full"}
    c.post("/api/guard/register", json={"plate": "ZZ-901-ZZ"})
    rows = [tuple(r) for r in A.conn.execute("SELECT * FROM refused ORDER BY plate")]
    assert rows == [(today.strftime("%Y-%m-%d"), p, today.hour) for p in ("ZZ-900-ZZ", "ZZ-901-ZZ")]
    c.post("/api/admin/clock", json={"jump": 24 * 60})
    c.get("/api/state?role=admin")
    assert A.conn.execute("SELECT SUM(away) FROM attempts WHERE day=?", (today.strftime("%Y-%m-%d"),)).fetchone()[0] == 2


def test_without_history_the_table_prices_apply(c):
    A.conn.execute("DELETE FROM occupancy")
    A.recompute()
    s = c.get("/api/state?role=admin").get_json()
    assert s["prices_tomorrow"] == [] and s["park_price"] > 0
    q = c.post("/api/promise/quote", json={"user_id": 1, "hhmm": "12:00", "day": 1}).get_json()
    assert q["ok"]
