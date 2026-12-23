"""A driver with a promise comes early (rule G8): in, if a free spot is left that no earlier promise needs.

    .venv/Scripts/python -m pytest -q tests/test_early_promise.py
"""
import pytest

from test_app import A, c, fill_lot, insert_promise  # noqa: F401  (first: it sets up the test database)
from test_promises_edge import active, balance, gate, jump, quiet_yard

NINO, PLATE = 2, "BB-002-BB"


def in_minutes(m):
    return A.clock.now() + m * 60


def test_early_driver_gets_a_free_spot_at_once(c):
    quiet_yard(free=2)
    insert_promise(in_minutes(40))
    r = gate(c, "enter", PLATE)
    assert r["open"] and r["spot"] and "G8" in r["why"]
    assert r["diff"] == -40
    row, = active(PLATE)                                       # the promise itself became the stay: nothing is left behind
    assert row["status"] == "parked" and row["kind"] == "promise" and row["hold_cost"] == 0


def test_early_driver_pays_only_for_the_time_inside_and_no_failure_is_paid_later(c):
    quiet_yard(free=1)
    insert_promise(in_minutes(40))
    before = balance(NINO)
    assert gate(c, "enter", PLATE)["open"]
    jump(c, 90)                                                # past the promised time and its grace time
    out = gate(c, "exit", PLATE)
    assert out["open"] and out["total"] > 0
    assert balance(NINO) == pytest.approx(before - out["total"])


def test_full_yard_the_early_driver_waits_and_keeps_the_promise(c):
    fill_lot(c)
    insert_promise(in_minutes(40))
    r = gate(c, "enter", PLATE)
    assert not r["open"] and r["reason"] == "promise_wait"
    assert [b["status"] for b in active(PLATE)] == ["promise"]


def test_the_last_spot_stays_for_an_earlier_promise(c):
    quiet_yard(free=1)
    insert_promise(in_minutes(40))
    insert_promise(in_minutes(30), user_id=1, plate="AA-001-AA")
    r = gate(c, "enter", PLATE)
    assert not r["open"] and r["reason"] == "promise_wait"
    assert gate(c, "enter", "AA-001-AA")["open"]               # and the one it was kept for may come early


def test_one_more_free_spot_is_enough_for_both(c):
    quiet_yard(free=2)
    insert_promise(in_minutes(40))
    insert_promise(in_minutes(30), user_id=1, plate="AA-001-AA")
    a, b = gate(c, "enter", PLATE), gate(c, "enter", "AA-001-AA")
    assert a["open"] and b["open"] and a["spot"] != b["spot"]


def test_a_later_promise_does_not_stop_the_early_driver(c):
    quiet_yard(free=1)
    insert_promise(in_minutes(40))
    insert_promise(in_minutes(90), user_id=1, plate="AA-001-AA")
    assert gate(c, "enter", PLATE)["open"]


def test_a_promise_for_tomorrow_is_not_used_up_today(c):
    quiet_yard(free=2)
    insert_promise(in_minutes(24 * 60))
    r = gate(c, "enter", PLATE)
    assert not r["open"] and r["reason"] == "promise_wait"
    assert [b["status"] for b in active(PLATE)] == ["promise"]
    A.conn.execute("UPDATE bookings SET eta_at=? WHERE status='promise'", (in_minutes(A.parking.EARLY_MIN),))
    assert gate(c, "enter", PLATE)["open"]


def test_unsure_camera_asks_the_guard_and_changes_nothing_until_then(c):
    quiet_yard(free=2)
    insert_promise(in_minutes(40))
    r = gate(c, "enter", PLATE, confidence=.55)
    assert not r["open"] and r["reason"] == "confirm" and r["spot"]
    assert [b["status"] for b in active(PLATE)] == ["promise"]
    assert gate(c, "enter", PLATE, confidence=.55, confirmed=True)["open"]


def test_barrier_camera_opens_for_an_early_driver(c, monkeypatch):
    quiet_yard(free=2)
    insert_promise(in_minutes(40), user_id=1, plate="AA-001-AA")
    assert A.expected_cars("enter")["car1"] == 1.0
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": 0.99, "top": []}
    monkeypatch.setattr(A.recogniser, "model", object())
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    assert c.post("/api/camera", json={"image": "x", "gate": "enter"}).get_json()["gate"]["open"]


def test_car_without_a_booking_hears_the_same_reason_as_before(c):
    r = gate(c, "enter", PLATE)
    assert r["reason"] == "no_booking" and r["why"] == ["has_hold"]


def test_demo_story_is_unchanged(c):
    """10:20 with a promise for 11:00: no spot is free, so the gate waits; the handover still opens it."""
    c.post("/api/admin/demo", json={})
    c.post("/api/admin/clock", json={"speed": 1})
    assert c.post("/api/promise", json={"user_id": NINO, "hhmm": "11:00"}).get_json()["ok"]
    assert gate(c, "enter", PLATE)["reason"] == "promise_wait"
    for _ in range(27):
        jump(c, 1)
        c.get("/api/state?user_id=2&role=driver")
    assert gate(c, "enter", PLATE)["open"]
