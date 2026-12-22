"""Tests of the hourly prices and of the model of drivers behind them (backend/optimize.py).

    .venv/Scripts/python -m pytest -q tests/test_optimize.py
"""
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import optimize as O  # noqa: E402

TABLE = [1.5, 1.5, 2, 2, 2, 2, 1.5, 1.5, 1.5, 1, 1, 1, 1, 1]          # the tariff table, 08:00 ... 21:00
DAYS = {    # cars in the yard at 08:00 ... 21:00: real answers of ml.Forecaster on the simulated history
    "monday": [5.9, 27.5, 35.6, 35.4, 34.3, 35.6, 27.6, 32.4, 28.7, 24.9, 21.7, 12.9, 4.5, 2.2],
    "wednesday": [6.0, 24.1, 34.9, 38.3, 30.8, 28.6, 23.7, 26.2, 23.1, 20.6, 17.6, 13.8, 6.6, 4.6],
    "thursday": [3.0, 15.9, 28.8, 32.7, 32.3, 34.3, 26.5, 29.8, 28.9, 26.7, 25.2, 18.6, 9.8, 5.1],
    "friday": [5.0, 23.0, 35.4, 37.8, 32.8, 32.9, 27.7, 29.2, 25.3, 20.5, 18.7, 15.0, 7.5, 4.8],
    "saturday": [1.7, 6.1, 11.9, 15.2, 18.5, 19.0, 14.6, 13.3, 10.1, 7.9, 6.3, 4.1, 2.5, 1.7],
}
BUSY_DAYS = [d for d in DAYS if max(DAYS[d]) > O.TARGET]
NOON, AFTERNOON = 4, 6                                                # places of 12:00 and 14:00 in the lists


def table_with(hour, extra):
    prices = np.array(TABLE, dtype=float)
    prices[hour] += extra
    return prices


# ---------------- the model of drivers ----------------

@pytest.mark.parametrize("forecast", [*DAYS.values(), [0, 40, 0, 0, 40, 40, 0, 5, 0, 0, 30, 0, 0, 0]])
def test_at_the_table_prices_demand_is_exactly_the_forecast(forecast):
    assert np.allclose(O.demand(forecast, TABLE, TABLE), forecast)
    switch, keep = O.choices(forecast, TABLE, TABLE)
    assert switch.sum() == 0 and np.allclose(keep, forecast)          # nobody changes the plan


def test_a_dearer_hour_sends_its_drivers_mostly_to_the_next_hours():
    """12:00 costs 0.50 GEL more than in the table; every hour has 30 drivers."""
    forecast = np.full(14, 30.0)
    change = O.demand(forecast, table_with(NOON, 0.5), TABLE) - forecast
    left = -change[NOON]
    assert 0.10 * 30 <= left <= 0.20 * 30                             # our assumption: 10-20% of that hour's drivers
    one, two, three = (change[NOON - d] + change[NOON + d] for d in (1, 2, 3))
    assert one > left / 2 and one > two > three > 0                   # most of them come one hour earlier or later
    assert np.allclose(np.delete(change, range(NOON - 3, NOON + 4)), 0)       # nobody moves further than 3 hours
    assert -left < change.sum() < 0                                   # some do not come, so the total goes down


def test_a_cheaper_hour_attracts_drivers_only_from_the_hours_around_it():
    """The app says "come at 14:00, it is cheaper": 14:00 gains exactly what the hours around it lose."""
    forecast = np.array(DAYS["monday"])
    change = O.demand(forecast, table_with(AFTERNOON, -0.5), TABLE) - forecast
    assert change[AFTERNOON] > 1 and change.sum() == pytest.approx(0)          # from other hours, not from nowhere
    assert change[5] < change[4] < change[3] < 0 and change[7] < change[8] < change[9] < 0
    assert np.allclose(change[:3], 0) and np.allclose(change[10:], 0)


def test_only_price_differences_move_drivers_between_hours():
    forecast = DAYS["friday"]
    switch, _ = O.choices(forecast, np.array(TABLE) + 0.5, TABLE)     # everything is dearer: no hour is better now,
    assert switch[:, :-1].sum() == pytest.approx(0) and switch[:, -1].sum() > 0       # but some drivers do not come
    assert np.allclose(O.demand(forecast, np.array(TABLE) - 0.5, TABLE), forecast)    # all cheaper: no reason to move


def test_total_demand_never_exceeds_the_forecast():
    rows = np.random.default_rng(1).integers(10, 31, size=(200, 14)) / 10             # 200 random price lists
    for forecast in DAYS.values():
        demand = O.demand(forecast, rows, TABLE)
        assert demand.min() >= 0 and (demand.sum(axis=1) <= sum(forecast) + 1e-9).all()


def test_the_formula_agrees_with_simulated_drivers():
    """Drivers one by one: each has a personal taste for every option (Gumbel noise, this is what softmax stands
    for). Take those who choose their own hour at the table prices, change the prices and let them choose again."""
    rng = np.random.default_rng(5)
    prices, _ = O.optimise(DAYS["friday"], TABLE)
    switch, keep = O.choices(np.ones(14), prices, TABLE)              # one driver per hour: probabilities
    above_table = np.append(np.subtract(prices, TABLE), 0)
    for h in (0, 3, 6):                                               # drivers of 08:00, 11:00 and 14:00
        with np.errstate(divide="ignore"):
            utility = np.log(O.table_weights(14)[h])                  # minus infinity: too far
        taste = rng.gumbel(size=(200_000, 15))
        planned = (utility + taste).argmax(axis=1) == h
        now = (utility - O.B * above_table + taste)[planned].argmax(axis=1)
        simulated = np.bincount(now, minlength=15) / planned.sum()
        expected = switch[h].copy()
        expected[h] = keep[h]
        assert np.abs(simulated - expected).max() < 0.005


# ---------------- the optimisation ----------------

@pytest.mark.parametrize("day", DAYS)
def test_prices_stay_in_range_on_the_grid_and_the_cost_never_grows(day):
    prices, report = O.optimise(DAYS[day], TABLE)
    assert len(prices) == 14 and all(O.MIN_P <= p <= O.MAX_P for p in prices)
    assert all(p * 10 == pytest.approx(round(p * 10)) for p in prices)
    assert report["cost_after"] <= report["cost_before"]


@pytest.mark.parametrize("day", BUSY_DAYS)
def test_the_busiest_hour_gets_relief_when_it_is_above_the_target(day):
    forecast = np.array(DAYS[day])
    prices, report = O.optimise(forecast, TABLE)
    after, busiest = O.demand(forecast, prices, TABLE), forecast.argmax()
    assert prices[busiest] > TABLE[busiest]
    assert after[busiest] < forecast[busiest] and after.max() < forecast.max()        # no other hour takes its place
    assert report["load_after"][busiest] < report["load_before"][busiest]


def test_the_result_is_a_local_minimum():
    forecast, table = np.array(DAYS["friday"]), np.array(TABLE, dtype=float)
    prices = np.array(O.optimise(forecast, table)[0])
    rows = O.neighbours(prices)
    assert np.allclose(np.abs(rows - prices).sum(axis=1), O.STEP)     # a neighbour: one hour, one step
    assert O.cost(rows, forecast, table).min() >= O.cost(prices, forecast, table) - 1e-9


def test_random_restarts_escape_local_minima():
    def best_cost(forecast, restarts):
        prices, _ = O.optimise(forecast, TABLE, restarts=restarts)
        return O.cost(np.array(prices), np.array(forecast), np.array(TABLE))
    gain = [best_cost(f, restarts=0) - best_cost(f, restarts=6) for f in DAYS.values()]
    assert min(gain) >= -1e-9 and max(gain) > 0.1                     # never worse, on some days better


def test_many_price_lists_at_once_cost_the_same_as_one_by_one():
    forecast, table = np.array(DAYS["monday"]), np.array(TABLE, dtype=float)
    rows = np.random.default_rng(2).integers(10, 31, size=(20, 14)) / 10
    assert np.allclose(O.cost(rows, forecast, table), [O.cost(row, forecast, table) for row in rows])


def test_the_report_is_complete_and_agrees_with_the_model():
    forecast = DAYS["monday"]
    prices, report = O.optimise(forecast, TABLE)
    assert set(report) >= {"cost_before", "cost_after", "steps", "restarts",
                           "load_before", "load_after", "moved", "lost"}
    demand = O.demand(forecast, prices, TABLE)
    assert report["load_before"] == pytest.approx(np.divide(forecast, O.CAPACITY), abs=0.0051)
    assert report["load_after"] == pytest.approx(demand / O.CAPACITY, abs=0.0051)
    assert report["moved"] > 0 and report["lost"] == pytest.approx(sum(forecast) - demand.sum(), abs=0.051)
    assert O.optimise(forecast, TABLE) == (prices, report)            # the same day always gets the same prices
    json.dumps([prices, report])                                      # the app sends it to the browser


@pytest.mark.parametrize("table", [[0] * 14, [1.25] * 14, [20] * 14, [0, 5] * 7])
def test_unusual_tariff_tables_do_not_break_it(table):
    """The administrator may type any table price from 0 to 20 GEL; the hourly prices still follow the rules."""
    prices, report = O.optimise(DAYS["friday"], table)
    assert all(O.MIN_P <= p <= O.MAX_P and p * 10 == pytest.approx(round(p * 10)) for p in prices)
    assert report["cost_after"] <= report["cost_before"]


def test_optimise_is_fast():
    """It runs twice at every recompute. The best of three runs: other programs may slow one of them down."""
    def seconds():
        start = time.perf_counter()
        O.optimise(DAYS["friday"], TABLE)
        return time.perf_counter() - start
    assert min(seconds() for _ in range(3)) < 0.5
