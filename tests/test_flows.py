"""All parts of the app together.

1. A long random day: hundreds of actions of drivers, the guard, the camera and the administrator in any order, good
   and bad ones, with the clock jumping ahead. After every single action the rules that must always hold are checked:
   one car on one spot, no debts, every tetri accounted for, an open barrier only when nothing is left to pay.
2. Many requests at the same moment: two drivers and one spot, two guards and one car.
3. Requests from another website are refused.

    .venv/Scripts/python -m pytest -q tests/test_flows.py
"""
import random
import threading

import pytest

from test_app import A, c, free_regular  # noqa: F401  (first: it sets up the test database)
from test_promises_edge import active, balance, quiet_yard

PLATES = ["AA-001-AA", "BB-002-BB", "CC-003-CC", "DD-004-DD", "VV-100-VV", "GG-111-GG", "HH-222-HH", "??", "X"]
SAY = ["ადგილი მინდა", "30 წუთში მოვალ", "2 საათში მოვალ", "ხვალ 10-ზე მოვალ", "10 წუთით ვაგვიანებ", "გააუქმე", "რა ღირს", "14:00-მდე ვრჩები",
       "ჩემს ადგილზე სხვა დგას", "დაცვა დამიძახე", "book a spot in zone B", "11-ზე ვერ მოვალ, 12-ზე მოვალ", "?!", "სად არის ჩემი ადგილი"]
q = lambda sql, *a: A.conn.execute(sql, a).fetchall()


def rules_hold(what):
    """What must be true at every moment, whatever happened before."""
    for r in q("SELECT spot_id, COUNT(*) AS n FROM bookings WHERE status IN ('hold','parked') GROUP BY spot_id"):
        assert r["spot_id"] and r["n"] == 1, f"{what}: {r['n']} cars on {r['spot_id']}"
    for col in ("user_id", "plate"):
        for r in q(f"SELECT {col} AS who, COUNT(*) AS n FROM bookings WHERE status IN ('hold','parked','promise') AND {col} IS NOT NULL GROUP BY {col}"):
            assert r["n"] == 1, f"{what}: {r['who']} has {r['n']} active bookings"
    for r in q("SELECT name, balance FROM users"):
        assert r["balance"] > -1e-6, f"{what}: {r['name']} owes {r['balance']}"
    for r in q("SELECT b.*, COALESCE((SELECT SUM(amount) FROM payments p WHERE p.booking_id=b.id), 0) AS taken FROM bookings b WHERE created_by != 'history'"):
        assert abs((r["paid"] or 0) - r["taken"]) < .006, f"{what}: booking {r['id']} says {r['paid']}, the payments {r['taken']}"
        if r["status"] == "done" and r["sim_leave"] is None and r["created_by"] != "report":
            assert abs(r["hold_cost"] + r["park_cost"] - r["paid"]) < .02, f"{what}: left with {r['paid']} of {r['hold_cost'] + r['park_cost']} paid"
        if r["status"] in ("done", "parked") and r["arrived_at"]:
            assert (r["left_at"] or r["arrived_at"]) >= r["arrived_at"], f"{what}: left before it came"


def money():
    """Everything the drivers had and got, and everything that was taken from them."""
    have = q("SELECT SUM(balance) AS s FROM users")[0]["s"]
    got = q("SELECT COALESCE(SUM(compensation), 0) AS s FROM bookings WHERE user_id IS NOT NULL AND created_by != 'history'")[0]["s"]
    paid = q("SELECT COALESCE(SUM(amount), 0) AS s FROM payments WHERE method='balance'")[0]["s"]
    holds = q("SELECT COALESCE(SUM(hold_cost), 0) AS s FROM bookings WHERE status IN ('cancelled','expired','released') AND user_id IS NOT NULL AND created_by != 'history'")[0]["s"]
    return have - got + paid + holds


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_a_random_day_breaks_no_rule(c, seed):  # noqa: F811
    rnd = random.Random(seed)
    c.post("/api/admin/live", json={"on": rnd.random() < .5})
    if seed % 2:                                                       # half of the days start with an almost full yard
        quiet_yard(free=3)
    start, topped, opened = money(), 0.0, 0
    for n in range(260):
        s = c.get("/api/state?role=admin").get_json()
        uid, plate, spot = rnd.randint(1, 7), rnd.choice(PLATES + [p["plate"] for p in s["parked_list"][:4]]), rnd.choice(s["spots"])["id"]
        path, data = rnd.choice([
            ("/api/book", {"user_id": uid, "spot_id": spot, "eta": rnd.choice([None, 5, 20, 45, 99])}),
            ("/api/book", {"user_id": uid, "spot_id": rnd.choice([x["id"] for x in s["spots"] if x["status"] == "free"] or [spot])}),
            ("/api/cancel", {"user_id": uid}),
            ("/api/promise", {"user_id": uid, "in": rnd.choice([12, 30, 60, 200, 1300, 5000])}),
            ("/api/promise/move", {"user_id": uid, "in": rnd.choice([30, 90, 150])}),
            ("/api/eta", {"user_id": uid, "minutes": rnd.choice([5, 10, 60, -5])}),
            ("/api/leave", {"user_id": uid, "in": rnd.choice([10, 60, 3000])}),
            ("/api/spot/taken", {"user_id": uid, "plate": rnd.choice([None, plate if plate not in ("??", "X") else None])}),
            ("/api/problem", {"user_id": uid, "done": rnd.random() < .5}),
            ("/api/topup", {"user_id": uid, "amount": rnd.choice([1, 5, 10, -3])}),
            ("/api/cash", {"user_id": uid, "on": rnd.random() < .7}),
            ("/api/gate/enter", {"plate": plate, "confidence": rnd.choice([None, .5, .95]), "confirmed": rnd.random() < .3}),
            ("/api/gate/enter", {"plate": plate}),
            ("/api/gate/check", {"plate": plate}),
            ("/api/gate/exit", {"plate": plate}),
            ("/api/gate/exit", {"plate": plate, "pay": rnd.choice(["cash", "balance"]), "amount": rnd.choice([None, 0, 1.5])}),
            ("/api/guard/register", {"plate": plate, "name": "სტუმარი", "spot_id": rnd.choice([None, spot])}),
            ("/api/guard/saw", {"case": rnd.choice([x["id"] for x in s["cases"]] or [1]), "spot_id": spot, "empty": rnd.random() < .5}),
            ("/api/guard/gone", {"plate": plate}),
            ("/api/admin/guest", {"name": "სტუმარი", "plate": rnd.choice(["GG-111-GG", "HH-222-HH"]), "in": rnd.choice([5, 40, 600])}),
            ("/api/admin/spot", {"spot_id": spot, "type": rnd.choice(["regular", "vip", "staff", "disabled"])}),
            ("/api/admin/car", {"user_id": uid, "plate": rnd.choice(["ZZ-900-ZZ", "ZZ-901-ZZ"])}),
            ("/api/admin/dynamic", {"on": rnd.random() < .5}),
            ("/api/nlp", {"user_id": uid, "text": rnd.choice(SAY)}),
            ("/api/admin/clock", {"jump": rnd.choice([1, 5, 15, 40, 90])}),
            ("/api/admin/clock", {"jump": rnd.choice([1, 3, 10])})])
        data = {k: v for k, v in data.items() if v is not None}
        due = {p["plate"]: p["due"] for p in s["parked_list"]}
        r = c.post(path, json=data)
        what = f"seed {seed}, step {n}, {path} {data}"
        assert r.status_code in (200, 400), f"{what}: {r.status_code}"
        j = r.get_json()
        if path == "/api/topup" and j["ok"]:
            topped += data["amount"]
        g = j.get("result") if path in ("/api/gate/exit", "/api/gate/check") else (j.get("result") or {}).get("gate") if path == "/api/topup" else None
        if g and g.get("open") and g.get("kind") != "enter":
            opened += 1
            assert g["due"] == 0 and (g["free"] or g["total"] == g["paid"] or g["method"] == "free"), f"{what}: opened with a debt, {g} {due.get(g['plate'])}"
        rules_hold(what)
        assert abs(money() - start - topped) < .05, f"{what}: {money() - start - topped:+.2f} GEL from nowhere"
        mine = c.get(f"/api/state?user_id={uid}").get_json()
        assert not {"lanes", "parked_list", "events", "calls", "cases"} & set(mine) and all("plate" not in x for x in mine["spots"]), what
    # whatever happened during the day, no car is stuck: each one can pay and leave, and the barrier opens only then
    c.post("/api/guard/register", json={"plate": "EE-555-EE", "name": "სტუმარი"})         # on some days the yard is empty by the evening
    inside = [p["plate"] for p in c.get("/api/state?role=guard").get_json()["parked_list"]]
    assert inside, f"seed {seed}: nobody left to check"
    for plate in inside:
        what = f"seed {seed}, evening, {plate}"
        if plate.startswith("?"):                                      # a car nobody could name: the guard closes the record
            assert c.post("/api/guard/gone", json={"plate": plate}).get_json()["ok"], what
        else:
            g = c.post("/api/gate/exit", json={"plate": plate, "pay": "cash"}).get_json()["result"]
            assert g["open"] and g["due"] == 0 and (g["free"] or g["method"] == "free" or g["total"] == g["paid"]), f"{what}: {g}"
            opened += 1
        rules_hold(what)
    assert opened and not c.get("/api/state?role=guard").get_json()["parked_list"], f"seed {seed}"
    assert abs(money() - start - topped) < .05, f"seed {seed}: {money() - start - topped:+.2f} GEL from nowhere"


def test_a_car_that_left_unseen_frees_its_spot_and_opens_nothing(c):  # noqa: F811
    spot = free_regular(c)[0]
    c.post("/api/book", json={"user_id": 1, "spot_id": spot})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    c.post("/api/admin/clock", json={"jump": 120})
    before = balance(1)
    r = c.post("/api/guard/gone", json={"plate": "aa001aa"}).get_json()["result"]
    assert r["spot"] == spot and r["unpaid"] > 0 and balance(1) == before and spot in free_regular(c)
    s = c.get("/api/state?role=guard").get_json()
    assert not s["lanes"]["exit"].get("open") and s["events"][0]["kind"] == "gone" and s["events"][0]["unpaid"] == r["unpaid"]
    assert c.post("/api/guard/gone", json={"plate": "AA-001-AA"}).get_json()["error"] == "not_parked"
    assert c.get("/api/state?user_id=1").get_json()["my"]["status"] == "done"


def test_an_unknown_car_that_nobody_finds_can_be_closed(c):  # noqa: F811
    spot = free_regular(c)[0]
    c.post("/api/book", json={"user_id": 1, "spot_id": spot})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    assert c.post("/api/spot/taken", json={"user_id": 1}).get_json()["ok"]
    assert c.get("/api/state?role=guard").get_json()["cases"]
    assert c.post("/api/guard/gone", json={"plate": "?" + spot}).get_json()["ok"]
    assert c.get("/api/state?role=guard").get_json()["cases"] == [] and spot in free_regular(c)


# ---- "cancel and book again" ----
def test_booking_again_does_not_start_the_price_from_the_beginning(c):  # noqa: F811
    a, b = free_regular(c)[:2]
    mine = lambda: c.get("/api/state?user_id=1").get_json()["my"]
    c.post("/api/book", json={"user_id": 1, "spot_id": a})
    c.post("/api/admin/clock", json={"jump": 40})
    assert mine()["mult"] == 2
    c.post("/api/cancel", json={"user_id": 1})
    assert 39 < c.get("/api/state?user_id=1").get_json()["held_before"] < 41
    assert c.post("/api/book", json={"user_id": 1, "spot_id": b}).get_json()["ok"]
    assert mine()["mult"] == 2 and mine()["cancel_cost"] == 0 and mine()["live_minutes"] == 0            # nothing was held yet
    c.post("/api/admin/clock", json={"jump": 10})
    m = mine()
    assert m["mult"] == 3 and m["live_cost"] == pytest.approx(A.pricing.hold_cost(m["base_rate"], 10, m["held_before"])) == pytest.approx(m["cancel_cost"])
    assert m["live_cost"] > 2 * A.pricing.hold_cost(m["base_rate"], 10)


@pytest.mark.parametrize("between", ["a mistake", "an hour", "a visit"])
def test_an_honest_new_booking_starts_from_the_beginning(c, between):  # noqa: F811
    a, b = free_regular(c)[:2]
    c.post("/api/book", json={"user_id": 1, "spot_id": a})
    if between == "a mistake":                                         # cancelled within two minutes: free, and still free
        c.post("/api/admin/clock", json={"jump": 1})
        c.post("/api/cancel", json={"user_id": 1})
    elif between == "an hour":
        c.post("/api/admin/clock", json={"jump": 30})
        c.post("/api/cancel", json={"user_id": 1})
        c.post("/api/admin/clock", json={"jump": 61})
    else:
        c.post("/api/admin/clock", json={"jump": 30})
        c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
        c.post("/api/gate/exit", json={"plate": "AA-001-AA"})
    b = next(s for s in free_regular(c))
    assert c.post("/api/book", json={"user_id": 1, "spot_id": b}).get_json()["ok"]
    m = c.get("/api/state?user_id=1").get_json()["my"]
    assert m["mult"] == 1 and m["held_before"] < 1.2 and m["cancel_cost"] == 0


# ---- other websites, other people ----
def test_another_website_cannot_press_our_buttons(c):  # noqa: F811
    spot = free_regular(c)[0]
    for path in ("/api/admin/reset", "/api/admin/demo", "/api/topup", "/api/guard/register"):
        r = c.post(path, data="", headers={"Origin": "https://evil.example"})
        assert r.status_code == 403 and r.get_json()["error"] == "other_site"
    ok = c.post("/api/book", json={"user_id": 1, "spot_id": spot}, headers={"Origin": "http://localhost"})
    assert ok.get_json()["ok"]                                         # our own page (the test client is "localhost")
    r = c.get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "frame-ancestors" in r.headers["Content-Security-Policy"]


def test_a_driver_does_not_receive_the_plates_of_others(c):  # noqa: F811
    s = c.get("/api/state?user_id=2")
    text = s.get_data(as_text=True)
    assert "BB-002-BB" in text and not any(p in text for p in ("AA-001-AA", "CC-003-CC", "DD-004-DD"))


def test_a_question_by_text_counts_as_demand_too(c):  # noqa: F811
    A.conn.execute("DELETE FROM refused")
    quiet_yard(free=0)
    c.post("/api/nlp", json={"user_id": 1, "text": "30 წუთში მოვალ, ადგილი მინდა"})
    assert [r["plate"] for r in q("SELECT * FROM refused")] == ["AA-001-AA"]


def test_a_spot_that_does_not_exist_is_answered_with_another(c):  # noqa: F811
    r = c.post("/api/nlp", json={"user_id": 1, "text": "დამიჯავშნე B99"}).get_json()
    assert r["reply"] == "nlp_other_spot" and r["params"]["want"] == "B99" and active("AA-001-AA") == []


def together(n, call):
    """n requests at the same moment, each from its own phone."""
    out, gate = [None] * n, threading.Barrier(n)

    def go(i):
        client = A.app.test_client()
        gate.wait()
        out[i] = call(client, i).get_json()
    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return out


def test_one_spot_many_drivers_at_the_same_moment(c):  # noqa: F811
    spot = free_regular(c)[0]
    out = together(4, lambda cl, i: cl.post("/api/book", json={"user_id": i + 1, "spot_id": spot}))
    assert sum(r["ok"] for r in out) == 1 and {r["error"] for r in out if not r["ok"]} == {"spot_busy"}
    rules_hold("four drivers, one spot")


def test_one_driver_presses_many_times(c):  # noqa: F811
    spots = free_regular(c)
    out = together(8, lambda cl, i: cl.post("/api/book", json={"user_id": 1, "spot_id": spots[i]}))
    assert sum(r["ok"] for r in out) == 1 and len(active("AA-001-AA")) == 1


def test_two_guards_and_one_car_pay_once(c):  # noqa: F811
    spot = free_regular(c)[0]
    c.post("/api/book", json={"user_id": 1, "spot_id": spot})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    c.post("/api/admin/clock", json={"jump": 90})
    before = balance(1)
    out = together(6, lambda cl, i: cl.post("/api/gate/exit", json={"plate": "AA-001-AA"}))
    opened = [r["result"] for r in out if r["result"]["open"]]
    assert len(opened) == 1 and opened[0]["paid"] > 0
    assert balance(1) == pytest.approx(before - opened[0]["paid"]) and len(q("SELECT * FROM payments WHERE plate='AA-001-AA'")) == 1


def test_top_ups_at_the_same_moment_are_all_counted(c):  # noqa: F811
    before = balance(2)
    together(10, lambda cl, i: cl.post("/api/topup", json={"user_id": 2, "amount": 1}))
    assert balance(2) == pytest.approx(before + 10)


def test_bookings_and_promises_for_the_last_spot_together(c):  # noqa: F811
    """Whoever is first gets the spot; a promise for later is a chance and may be given beside it, but nobody has two."""
    quiet_yard(free=1)
    spot = free_regular(c)[0]
    together(6, lambda cl, i: cl.post("/api/promise", json={"user_id": i // 2 + 1, "in": 30}) if i % 2 else
             cl.post("/api/book", json={"user_id": i // 2 + 1, "spot_id": spot}))
    rules_hold("bookings and promises for the last spot")
    assert len(q("SELECT * FROM bookings WHERE status='hold'")) <= 1 <= len(q("SELECT * FROM bookings WHERE status IN ('hold','promise')"))
