"""What the administrator decides by hand: prices that the AI must not change, drivers, cars and VIP guests."""
from datetime import datetime

import pytest

from test_app import A, c, free_regular, optimize  # noqa: F401  (test_app sets up a temporary database first)
from test_promises_edge import ask_at, balance, gate, jump, my, quiet_yard, visit

admin = lambda c: c.get("/api/state?role=admin").get_json()
hour = lambda ts: datetime.fromtimestamp(ts).hour


# ---------------- a price typed in by hand wins over dynamic pricing ----------------

def save(c, **price):  # noqa: F811
    """Save the whole table, as the form does, with some prices changed: save(c, t2=3.5)."""
    rows = [{"id": t["id"], "price": price.get(f"t{t['id']}", t["price"])} for t in admin(c)["tariffs"]]
    assert c.post("/api/admin/tariffs", json={"tariffs": rows}).get_json()["ok"]


def test_a_typed_price_is_the_price(c):  # noqa: F811
    """10:00-14:00 is set to 3.50 by hand: that is what a driver pays, although dynamic pricing is on and its own
    limit is 3.00. The hours nobody touched stay with the AI."""
    ai_before = {r["hour"]: r["price"] for r in admin(c)["prices_tomorrow"]}
    save(c, t2=3.5)
    s = admin(c)
    assert s["dynamic"] and [t["manual"] for t in s["tariffs"]] == [0, 1, 0, 0, 0]
    tomorrow = {r["hour"]: r for r in s["prices_tomorrow"]}
    assert all(tomorrow[h]["price"] == 3.5 for h in range(10, 14))
    others = [h for h in tomorrow if not 10 <= h < 14]
    assert any(tomorrow[h]["price"] != tomorrow[h]["base"] for h in others)             # still optimised
    assert all(1 <= tomorrow[h]["price"] <= 3 for h in others) and set(ai_before) == set(tomorrow)
    jump(c, 15)                                                                         # 10:05
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    assert admin(c)["park_price"] == 3.5
    assert visit(c, "AA-001-AA", 60)["park_cost"] == pytest.approx(3.5, abs=.0051)
    r = ask_at(c, 2, "11:00", 1, "/api/promise/quote")
    assert r["result"]["price"] == 3.5


def test_the_hours_can_be_given_back_to_the_ai(c):  # noqa: F811
    save(c, t2=3.5)
    t2 = {"id": 2, "price": 3.5, "manual": False}
    assert c.post("/api/admin/tariffs", json={"tariffs": [t2]}).get_json()["ok"]
    s = admin(c)
    assert not any(t["manual"] for t in s["tariffs"]) and s["tariffs"][1]["price"] == 2.0       # the usual table again
    assert any(r["price"] != 2.0 for r in s["prices_tomorrow"] if 10 <= r["hour"] < 14)
    c.post("/api/admin/tariffs", json={"tariffs": [{"id": 2, "price": 2.0, "manual": True}]})       # the same number, on purpose
    assert all(r["price"] == 2.0 for r in admin(c)["prices_tomorrow"] if 10 <= r["hour"] < 14)


def test_a_new_price_does_not_change_the_hours_already_used(c):  # noqa: F811
    """Giorgi is inside since 09:51. At 11:30 the 10:00-14:00 price is raised: his 10 o'clock hour keeps its price."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    assert gate(c, "enter", "AA-001-AA")["open"]
    jump(c, 100)
    before, now = my(c, 1)["bill"], A.clock.now()
    old = {r["hour"]: r["price"] for r in admin(c)["prices_today"]}
    save(c, t2=20)
    new = {r["hour"]: r["price"] for r in admin(c)["prices_today"]}
    assert new[9] == old[9] and new[10] == old[10] and new[11] == new[12] == 20
    minutes_of_this_hour = datetime.fromtimestamp(now).minute
    assert my(c, 1)["bill"]["park_cost"] <= before["park_cost"] + (minutes_of_this_hour + 1) / 60 * 20


def test_fixed_hours_in_the_optimiser():
    base, busy = [1.5, 1.5, 2, 7.25, 0, 1.5], [10, 20, 39, 40, 40, 30]
    fixed = [False, False, False, True, True, False]
    prices, report = optimize.optimise(busy, base, fixed=fixed)
    assert prices[3:5] == [7.25, 0] and all(1 <= p <= 3 for p, f in zip(prices, fixed) if not f)
    assert report["cost_after"] <= report["cost_before"]
    prices, _ = optimize.optimise(busy, base, fixed=[True] * 6)
    assert prices == base


# ---------------- drivers and their cars ----------------

post = lambda c, url, **b: c.post(url, json=b).get_json()
user = lambda c, uid: next(u for u in admin(c)["users"] if u["id"] == uid)


def test_a_new_driver_can_do_everything_a_driver_can(c):  # noqa: F811
    r = post(c, "/api/admin/driver", name="საბა", plate="sb 100 sb", role="student")
    uid = r["result"]["id"]
    u = user(c, uid)
    assert (u["name"], u["plate"], u["role"], u["balance"], u["cars"]) == ("საბა", "SB-100-SB", "student", 20.0, [])
    spot = free_regular(c)[0]
    assert post(c, "/api/book", user_id=uid, spot_id=spot)["ok"]
    assert gate(c, "enter", "SB-100-SB")["open"] and my(c, uid)["status"] == "parked"
    assert post(c, "/api/admin/driver/remove", user_id=uid)["error"] == "driver_active"      # their car is inside
    jump(c, 30)
    assert gate(c, "exit", "SB-100-SB")["open"] and balance(uid) < 20
    assert post(c, "/api/admin/driver/remove", user_id=uid)["ok"]
    assert all(x["id"] != uid for x in admin(c)["users"]) and c.get(f"/api/state?user_id={uid}").status_code == 200
    again = post(c, "/api/admin/driver", name="სხვა", plate="SB-100-SB", role="staff")["result"]["id"]
    assert again > uid and user(c, again)["reliability"]["shows"] == 0                       # not the old driver's history


@pytest.mark.parametrize("url,data,error", [
    ("/api/admin/driver", {"name": " ", "plate": "SB-100-SB"}, "bad_name"), ("/api/admin/driver", {"name": "ს", "plate": "!"}, "bad_plate"),
    ("/api/admin/driver", {"name": "ს", "plate": "AA-001-AA"}, "plate_taken"), ("/api/admin/driver", {"name": "ს", "plate": "SB-100-SB", "role": "king"}, "bad_input"),
    ("/api/admin/driver", {"plate": "SB-100-SB"}, "bad_input"), ("/api/admin/driver/remove", {"user_id": 99}, "not_found"),
    ("/api/admin/car", {"user_id": 1, "plate": "BB-002-BB"}, "plate_taken"), ("/api/admin/car", {"user_id": 99, "plate": "SB-100-SB"}, "not_found"),
    ("/api/admin/car/remove", {"plate": "AA-001-AA"}, "not_found"), ("/api/admin/guest/cancel", {"id": 1}, "not_found"),
    ("/api/admin/guest", {"name": "ს", "plate": "AA-001-AA", "hhmm": "12:00"}, "plate_taken"), ("/api/admin/guest", {"name": "ს", "plate": "SB-100-SB", "hhmm": "08:00"}, "bad_time"),
    ("/api/admin/guest", {"name": "ს", "plate": "SB-100-SB", "hhmm": "25:00"}, "bad_time"), ("/api/admin/guest", {"name": "", "plate": "SB-100-SB", "hhmm": "12:00"}, "bad_name")])
def test_wrong_data_adds_nobody(c, url, data, error):  # noqa: F811
    n = [A.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("users", "cars", "bookings")]
    assert post(c, url, **data)["error"] == error
    assert n == [A.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("users", "cars", "bookings")]


def test_the_other_car_of_the_same_driver(c):  # noqa: F811
    """Giorgi booked with AA-001-AA and comes with his second car: the barrier opens and the booking is for that car.
    While it is inside, the first one is a car without a booking."""
    assert post(c, "/api/admin/car", user_id=1, plate="ZZ-111-ZZ")["ok"] and user(c, 1)["cars"] == ["ZZ-111-ZZ"]
    spot = free_regular(c)[0]
    post(c, "/api/book", user_id=1, spot_id=spot)
    r = c.post("/api/gate/enter", json={"plate": "ZZ-111-ZZ", "confidence": .5}).get_json()["result"]
    assert r["reason"] == "confirm" and user(c, 1)["plate"] == "AA-001-AA"                   # not sure yet: nothing changes
    r = gate(c, "enter", "ZZ-111-ZZ")
    assert r["open"] and r["spot"] == spot
    assert (user(c, 1)["plate"], user(c, 1)["cars"], my(c, 1)["plate"]) == ("ZZ-111-ZZ", ["AA-001-AA"], "ZZ-111-ZZ")
    assert admin(c)["lanes"]["enter"]["name"] == "ჟიური N1"
    assert gate(c, "enter", "AA-001-AA")["reason"] == "no_booking"
    guest = post(c, "/api/guard/register", plate="AA-001-AA", name="")["result"]
    assert guest["kind"] == "guest" and my(c, 1)["plate"] == "ZZ-111-ZZ"                     # pays in cash, like any other car
    jump(c, 20)
    assert gate(c, "exit", "ZZ-111-ZZ")["open"]
    assert post(c, "/api/admin/car/remove", plate="AA-001-AA")["ok"] and user(c, 1)["cars"] == []


def test_the_other_car_keeps_a_promise_and_the_guard_knows_it(c):  # noqa: F811
    quiet_yard(free=3)
    post(c, "/api/admin/car", user_id=1, plate="ZZ-111-ZZ")
    post(c, "/api/promise", user_id=1, **{"in": 60})
    assert gate(c, "enter", "ZZ-111-ZZ")["open"]                                             # early, and a spot is to spare
    post(c, "/api/admin/car", user_id=2, plate="YY-222-YY")
    r = post(c, "/api/guard/register", plate="YY-222-YY", name="")["result"]                 # her phone is dead
    assert r["kind"] == "no_phone" and my(c, 2)["plate"] == "YY-222-YY"


# ---------------- an invited VIP guest ----------------

def test_an_invited_guest_gets_a_vip_spot_for_free(c):  # noqa: F811
    r = post(c, "/api/admin/guest", name="ელჩი", plate="DP-001-DP", hhmm="11:00")
    assert r["ok"]
    p, = [x for x in admin(c)["promises"] if x["invited"]]
    assert (p["name"], p["plate"], p["status"]) == ("ელჩი", "DP-001-DP", "promise")
    jump(c, 60)                                                                         # 10:50: the spot is kept since 10:45
    p, = [x for x in admin(c)["promises"] if x["invited"]]
    kind = {s["id"]: s["type"] for s in admin(c)["spots"]}
    assert p["status"] == "hold" and kind[p["spot"]] == "vip"
    jump(c, 60)                                                                         # 11:50: late, but a guest is waited for
    g = gate(c, "enter", "DP-001-DP")
    assert g["open"] and g["spot"] == p["spot"] and admin(c)["lanes"]["enter"]["name"] == "ელჩი"
    c.post("/api/admin/live", json={"on": True})
    jump(c, 600)                                                                        # a guest's car does not leave by itself
    out = gate(c, "exit", "DP-001-DP")
    assert out["open"] and out["method"] == "free" and out["total"] == 0


def test_an_invited_guest_in_a_full_yard(c):  # noqa: F811
    """No VIP spot is left: a regular one is kept, still free of charge; and a promise given later may not take it."""
    quiet_yard(free=1)
    A.conn.execute("UPDATE spots SET type='staff' WHERE type='vip'"); A.conn.commit()
    post(c, "/api/admin/guest", name="ელჩი", plate="DP-001-DP", **{"in": 40})
    q = post(c, "/api/promise/quote", user_id=1, **{"in": 40})["result"]
    assert not q["ok"]
    jump(c, 30)
    p, = [x for x in admin(c)["promises"] if x["invited"]]
    assert p["status"] == "hold"
    assert gate(c, "enter", "DP-001-DP")["open"]
    jump(c, 60)
    assert gate(c, "exit", "DP-001-DP")["method"] == "free"


def test_an_invitation_for_next_week_and_its_cancellation(c):  # noqa: F811
    before = post(c, "/api/promise/quote", user_id=1, hhmm="12:30", day=1)["result"]["p"]
    r = post(c, "/api/admin/guest", name="ელჩი", plate="DP-001-DP", hhmm="12:00", day=5)["result"]
    assert post(c, "/api/promise/quote", user_id=1, hhmm="12:30", day=1)["result"]["p"] == before      # days away: nobody loses a chance
    assert gate(c, "enter", "DP-001-DP")["reason"] == "promise_wait"                         # today is another visit
    assert post(c, "/api/admin/guest", name="ისევ", plate="DP-001-DP", hhmm="12:00", day=6)["error"] == "plate_active"
    assert post(c, "/api/admin/guest/cancel", id=r["id"])["ok"]
    assert not [x for x in admin(c)["promises"] if x["invited"]] and gate(c, "enter", "DP-001-DP")["reason"] == "no_booking"
    assert "invited" not in str(c.get("/api/state?user_id=1").get_json())                    # no driver hears about it


def test_the_guard_lets_an_early_guest_in(c):  # noqa: F811
    post(c, "/api/admin/guest", name="ელჩი", plate="DP-001-DP", hhmm="18:00")
    g = gate(c, "enter", "DP-001-DP")
    assert g["reason"] == "promise_wait" and g["suggest"]
    r = post(c, "/api/guard/register", plate="DP-001-DP", name="")["result"]
    assert r["guest"] == "ელჩი" and r["spot"] == g["suggest"]
    jump(c, 60)
    assert gate(c, "exit", "DP-001-DP")["method"] == "free"


# ---------------- the journal is in the order of the clock ----------------

def test_the_journal_is_ordered_by_time(c):  # noqa: F811
    """After a jump the server writes some past events late (a hold that ended at 10:20 is noticed at 10:30).
    The journal shows them where they belong, not where they were written."""
    now = admin(c)["now"]
    for ago in (60, 1800, 600):                              # written in this order
        A.db.log(A.conn, now - ago, "tariffs")
    A.conn.commit()
    times = [e["ts"] for e in admin(c)["events"]]
    assert times == sorted(times, reverse=True) and now - 60 in times
