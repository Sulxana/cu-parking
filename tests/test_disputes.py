"""'Somebody stands on my spot': a new place for the driver, and a repaired record of the yard."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_app import A, c, fill_lot, free_regular  # noqa: E402,F401
from test_promises_edge import gate, guest_leaves, jump, my, say  # noqa: E402

import disputes  # noqa: E402


def enter(c, uid, plate, spot):
    assert c.post("/api/book", json={"user_id": uid, "spot_id": spot}).get_json()["ok"]
    assert gate(c, "enter", plate)["open"]


def taken(c, uid, plate=None):
    return c.post("/api/spot/taken", json={"user_id": uid, "plate": plate}).get_json()


def spot_of(plate):
    r = A.conn.execute("SELECT spot_id FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    return r and r[0]


def two_in_a_full_yard(c):
    """Nino (sent to one spot) finds Giorgi's car on it; Giorgi was sent to another; the rest is full."""
    fill_lot(c)
    a = guest_leaves(c)
    enter(c, 1, "AA-001-AA", a)
    b = guest_leaves(c)
    enter(c, 2, "BB-002-BB", b)
    return a, b


def test_known_car_the_two_spots_are_swapped_even_in_a_full_yard(c):
    a, b = two_in_a_full_yard(c)
    r = taken(c, 2, "aa-001-aa")["result"]
    assert (r["from"], r["to"], r["own_spot"]) == (b, a, True) and r["why"] == ["T1", "T2", "T3"]
    assert spot_of("AA-001-AA") == b and spot_of("BB-002-BB") == a            # both records are right now
    mine = c.get("/api/state?user_id=2").get_json()["my"]
    assert mine["route"] and mine["status"] == "parked"                       # the way from there


def test_nearest_free_spot_is_chosen_from_where_the_driver_stands(c):
    spots = disputes._spots(A.conn)
    free = free_regular(c)
    enter(c, 2, "BB-002-BB", free[0])
    left = [s for s in free_regular(c)]
    r = taken(c, 2)["result"]
    assert r["to"] == min(left, key=lambda s: disputes.search.between(spots, free[0], s)[0])
    assert next(s for s in c.get("/api/state").get_json()["spots"] if s["id"] == free[0])["status"] == "parked"


def test_unknown_car_goes_to_the_guard_who_repairs_the_map(c):
    free = free_regular(c)
    enter(c, 2, "BB-002-BB", free[0])
    assert taken(c, 2)["ok"]
    case = c.get("/api/state?role=guard").get_json()["cases"][0]
    assert case["spot"] == free[0] and len(case["suspects"]) == 3
    assert "cases" not in c.get("/api/state?user_id=2").get_json()             # drivers never see plates
    first, second = case["suspects"][:2]
    saw = lambda spot, empty: c.post("/api/guard/saw", json={"case": case["id"], "spot_id": spot, "empty": empty}).get_json()
    assert saw(first["spot"], False)["ok"]
    left = c.get("/api/state?role=guard").get_json()["cases"][0]["suspects"]
    assert first["spot"] not in [x["spot"] for x in left] and left[0]["spot"] == second["spot"]
    assert saw(second["spot"], True)["result"]["solved"]
    assert spot_of(second["plate"]) == free[0] and second["spot"] in free_regular(c)
    assert c.get("/api/state?role=guard").get_json()["cases"] == []


def test_full_yard_and_unknown_car_asks_for_the_plate(c):
    two_in_a_full_yard(c)
    assert taken(c, 2)["error"] == "no_other_spot"


@pytest.mark.parametrize("plate", ["BB-002-BB", "'; DROP", "ა" * 50, 5, ["x"]])
def test_bad_plate_is_refused(c, plate):
    two_in_a_full_yard(c)
    assert not taken(c, 2, plate)["ok"] and spot_of("BB-002-BB")


def test_only_soon_after_entering_and_at_most_twice(c):
    free = free_regular(c)
    enter(c, 2, "BB-002-BB", free[0])
    assert taken(c, 2)["ok"] and taken(c, 2)["ok"]
    assert taken(c, 2)["error"] == "report_late"
    enter(c, 1, "AA-001-AA", free_regular(c)[0])
    jump(c, 16)
    assert not my(c, 1)["can_report"] and taken(c, 1)["error"] == "report_late"
    assert taken(c, 3)["error"] == "not_parked"


def test_price_does_not_change(c):
    enter(c, 2, "BB-002-BB", free_regular(c)[0])
    before = my(c, 2)
    taken(c, 2)
    after = my(c, 2)
    assert (after["arrived_at"], after["hold_cost"]) == (before["arrived_at"], before["hold_cost"])


def test_by_text_only_after_confirmation(c):
    a, b = two_in_a_full_yard(c)
    r = say(c, 2, "ჩემს ადგილზე AA-001-AA დგას")
    assert r["confirm"] == "taken" and r["params"]["plate"] == "AA-001-AA"
    assert spot_of("BB-002-BB") == b                                           # nothing has moved yet
    assert say(c, 3, "ჩემს ადგილზე სხვა დგას")["reply"] == "e_not_parked"
