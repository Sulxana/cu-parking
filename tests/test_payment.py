"""Leaving and paying: the exit barrier never opens before the money is confirmed.

    .venv/Scripts/python -m pytest -q tests/test_payment.py
"""
import pytest

from test_app import A, c, free_regular  # noqa: F401  (first: it sets up the test database)
import parking as P

GUEST = "GG-777-GG"


def post(c, url, **b):
    return c.post(url, json=b).get_json()


def jump(c, m):
    post(c, "/api/admin/clock", jump=m)


def balance(uid=1):
    return A.conn.execute("SELECT balance FROM users WHERE id=?", (uid,)).fetchone()[0]


def payments(plate):
    return [(r["method"], r["amount"]) for r in A.conn.execute("SELECT * FROM payments WHERE plate=? ORDER BY id", (plate,))]


def inside(plate):
    return A.conn.execute("SELECT 1 FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone() is not None


def driver_in(c, minutes=60, uid=1, plate="AA-001-AA"):
    assert post(c, "/api/book", user_id=uid, spot_id=free_regular(c)[0])["ok"]
    assert post(c, "/api/gate/check", plate=plate)["result"]["open"]          # a booking: the barrier opens by itself
    jump(c, minutes)


def guest_in(c, minutes=60):
    r = post(c, "/api/guard/register", plate=GUEST)["result"]
    assert r["open"]
    jump(c, minutes)
    return r


def lanes(c, role="guard"):
    return c.get(f"/api/state?role={role}&user_id=1").get_json()["lanes"]


# ---------------- letting cars in ----------------

def test_booked_car_enters_by_itself_and_the_guard_sees_who(c):
    driver_in(c, 0)
    x = lanes(c)["enter"]
    assert x["open"] and x["name"] == "ჟიური N1" and x["plate"] == "AA-001-AA" and x["spot"]
    assert c.get("/api/state?role=guard").get_json()["moves"][0]["name"] == "ჟიური N1"


def test_car_without_booking_is_let_in_by_plate_and_the_meter_starts(c):
    r = post(c, "/api/gate/check", plate="gg777gg")["result"]
    assert r["kind"] == "enter" and not r["open"] and r["suggest"] and r["plate"] == GUEST
    now = A.clock.now()
    assert guest_in(c, 0)["spot"] == r["suggest"]
    b = A.conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (GUEST,)).fetchone()
    assert b["created_by"] == "guard" and abs(b["arrived_at"] - now) < 60


@pytest.mark.parametrize("typed", ["aa001aa", " AA 001 AA", "aa-001-aa", "აა001აა", "АА001АА", "AA_001_AA"])
def test_the_plate_may_be_typed_in_any_way(typed):
    assert P.clean_plate(typed) == "AA-001-AA"


@pytest.mark.parametrize("bad", ["", "-", "A", "AA-001-AA-001-AA", "12;DROP", "🚗🚗🚗"])
def test_a_wrong_plate_is_refused(c, bad):
    assert post(c, "/api/gate/check", plate=bad)["error"] == "bad_plate"


def test_car_already_inside_is_not_let_in_twice(c):
    guest_in(c)
    assert post(c, "/api/guard/register", plate=GUEST)["error"] == "plate_active"
    assert post(c, "/api/gate/check", plate=GUEST)["result"]["kind"] == "exit"      # the panel shows its bill instead


# ---------------- leaving ----------------

def test_guest_leaves_only_after_the_guard_confirms_cash(c):
    guest_in(c)
    r = post(c, "/api/gate/exit", plate=GUEST)["result"]
    assert not r["open"] and r["reason"] == "pay" and r["due"] > 0 and r["minutes"] == 60 and not r["can_balance"]
    assert inside(GUEST) and payments(GUEST) == []
    ok = post(c, "/api/gate/exit", plate=GUEST, pay="cash", amount=r["due"])["result"]
    assert ok["open"] and ok["method"] == "cash" and ok["total"] == r["due"]
    assert payments(GUEST) == [("cash", r["due"])] and not inside(GUEST)
    assert c.get("/api/state?role=guard").get_json()["cash"] == {"sum": r["due"], "n": 1}


def test_looking_at_the_bill_opens_and_charges_nothing(c):
    driver_in(c)
    b = balance()
    r = post(c, "/api/gate/check", plate="AA-001-AA")["result"]
    assert r["reason"] == "pay" and r["can_balance"] and not r["open"]
    assert inside("AA-001-AA") and balance() == b


def test_app_balance_is_charged_at_the_exit_and_then_the_barrier_opens(c):
    driver_in(c)
    b = balance()
    r = post(c, "/api/gate/exit", plate="AA-001-AA")["result"]
    assert r["open"] and r["method"] == "balance" and balance() == pytest.approx(b - r["total"])
    assert payments("AA-001-AA") == [("balance", r["total"])]


def test_driver_with_an_empty_balance_stays_until_cash(c):
    driver_in(c)
    A.conn.execute("UPDATE users SET balance=0.1 WHERE id=1")
    r = post(c, "/api/gate/exit", plate="AA-001-AA")["result"]
    assert not r["open"] and r["reason"] == "pay" and not r["can_balance"]
    assert not post(c, "/api/gate/exit", plate="AA-001-AA", pay="balance")["result"]["open"]
    assert balance() == pytest.approx(.1)                                       # no debt any more
    assert post(c, "/api/gate/exit", plate="AA-001-AA", pay="cash")["result"]["open"]
    assert balance() == pytest.approx(.1)


def test_nobody_can_pay_before_the_exit(c):
    """No early payment: the meter runs until the car is at the barrier, and it is charged there once, for all the time."""
    driver_in(c)
    assert c.post("/api/pay", json={"user_id": 1}).status_code in (404, 405)
    early = post(c, "/api/gate/check", plate="AA-001-AA")["result"]["due"]
    jump(c, 60)
    r = post(c, "/api/gate/exit", plate="AA-001-AA")["result"]
    assert r["open"] and r["total"] > early and payments("AA-001-AA") == [("balance", r["total"])]


def test_top_up_in_front_of_the_barrier_charges_and_opens_by_itself(c):
    driver_in(c)
    A.conn.execute("UPDATE users SET balance=0 WHERE id=1")
    due = post(c, "/api/gate/exit", plate="AA-001-AA")["result"]["due"]
    assert c.get("/api/state?role=driver&user_id=1").get_json()["my"]["at_exit"]
    r = post(c, "/api/topup", user_id=1, amount=round(due / 2, 2))["result"]
    assert not r["gate"]["open"] and inside("AA-001-AA") and not payments("AA-001-AA")       # not enough yet
    r = post(c, "/api/topup", user_id=1, amount=10)["result"]
    assert r["gate"]["open"] and not inside("AA-001-AA") and lanes(c)["exit"]["open"]
    assert payments("AA-001-AA") == [("balance", r["gate"]["total"])]


def test_top_up_on_the_spot_charges_nothing(c):
    driver_in(c)
    assert post(c, "/api/topup", user_id=1, amount=10)["result"] == {}
    assert inside("AA-001-AA") and not payments("AA-001-AA")


def test_top_up_while_the_guard_only_looks_at_the_bill(c):
    """The guard may open the bill of a car that still stands on its spot: nothing is charged, only the card is new."""
    driver_in(c)
    A.conn.execute("UPDATE users SET balance=0 WHERE id=1")
    assert not post(c, "/api/gate/check", plate="AA-001-AA")["result"]["can_balance"]
    assert not c.get("/api/state?role=driver&user_id=1").get_json()["my"]["at_exit"]
    post(c, "/api/topup", user_id=1, amount=10)
    assert lanes(c)["exit"]["can_balance"] and inside("AA-001-AA") and not payments("AA-001-AA")
    assert post(c, "/api/gate/exit", plate="AA-001-AA", pay="balance")["result"]["open"]


def short_of_money(c, amount=.05):
    driver_in(c)
    A.conn.execute("UPDATE users SET balance=? WHERE id=1", (amount,))


def test_choosing_cash_only_tells_the_guard(c):
    short_of_money(c)
    assert post(c, "/api/cash", user_id=1)["ok"]
    assert c.get("/api/state?role=driver&user_id=1").get_json()["my"]["cash_chosen"]
    row, = [p for p in c.get("/api/state?role=guard").get_json()["parked_list"] if p["plate"] == "AA-001-AA"]
    assert row["cash_chosen"]
    r = post(c, "/api/gate/exit", plate="AA-001-AA")["result"]                    # the camera sees the car: still shut
    assert not r["open"] and r["cash_chosen"] and inside("AA-001-AA") and not payments("AA-001-AA")
    r = post(c, "/api/gate/exit", plate="AA-001-AA", pay="cash", amount=r["due"])["result"]
    assert r["open"] and payments("AA-001-AA") == [("cash", r["total"])] and balance() == pytest.approx(.05)


def test_choosing_cash_at_the_barrier_reaches_the_guard_at_once(c):
    short_of_money(c)
    due = post(c, "/api/gate/exit", plate="AA-001-AA")["result"]["due"]
    before = lanes(c)["exit"]
    post(c, "/api/cash", user_id=1)
    now = lanes(c)["exit"]
    assert now["cash_chosen"] and not now["open"] and now["due"] == due and now["n"] > before["n"]
    assert c.get("/api/state?role=driver&user_id=1").get_json()["my"]["at_exit"]


def test_top_up_after_choosing_cash_pays_once_from_the_balance(c):
    short_of_money(c)
    post(c, "/api/cash", user_id=1)
    post(c, "/api/gate/exit", plate="AA-001-AA")
    r = post(c, "/api/topup", user_id=1, amount=20)["result"]["gate"]
    assert r["open"] and payments("AA-001-AA") == [("balance", r["total"])]
    assert post(c, "/api/gate/exit", plate="AA-001-AA", pay="cash")["result"]["reason"] == "already_left"


def test_choosing_cash_can_be_taken_back(c):
    short_of_money(c)
    post(c, "/api/cash", user_id=1)
    assert not post(c, "/api/cash", user_id=1, on=False)["result"]["cash_chosen"]
    post(c, "/api/cash", user_id=1)
    post(c, "/api/topup", user_id=1, amount=.01)
    assert not c.get("/api/state?role=driver&user_id=1").get_json()["my"]["cash_chosen"]


def test_cash_is_not_offered_when_the_balance_is_enough_or_nobody_is_parked(c):
    assert post(c, "/api/cash", user_id=1)["error"] == "not_parked"
    driver_in(c)
    assert post(c, "/api/cash", user_id=1)["error"] == "balance_enough"


def test_old_demo_database_gets_the_new_column_and_keeps_its_data(tmp_path, monkeypatch):
    import db
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old.db"))
    conn = db.connect()
    db.reset(conn, 1_800_000_000)
    conn.execute("ALTER TABLE bookings DROP COLUMN cash_chosen")
    conn.execute("UPDATE users SET balance=7.77 WHERE id=1")
    conn.commit()
    db.init(conn, 1_800_000_100)
    assert conn.execute("SELECT balance FROM users WHERE id=1").fetchone()[0] == 7.77
    assert conn.execute("SELECT SUM(cash_chosen) FROM bookings").fetchone()[0] == 0


def test_the_second_press_charges_nothing(c):
    guest_in(c)
    post(c, "/api/gate/exit", plate=GUEST, pay="cash")
    r = post(c, "/api/gate/exit", plate=GUEST, pay="cash")["result"]
    assert not r["open"] and r["reason"] == "already_left" and len(payments(GUEST)) == 1


def test_an_old_or_invented_amount_does_not_open_the_barrier(c):
    guest_in(c)
    for amount in (0, .01, 500):
        r = post(c, "/api/gate/exit", plate=GUEST, pay="cash", amount=amount)["result"]
        assert not r["open"] and r["changed"]
    due = r["due"]
    jump(c, 10)                                                    # the driver looks for coins: the told amount holds
    assert post(c, "/api/gate/exit", plate=GUEST, pay="cash", amount=due)["result"]["open"]
    guest_in(c, 60)
    due = post(c, "/api/gate/check", plate=GUEST)["result"]["due"]
    jump(c, 30)                                                    # half an hour later it does not
    assert post(c, "/api/gate/exit", plate=GUEST, pay="cash", amount=due)["result"]["changed"]
    assert inside(GUEST)


def test_vip_spot_leaves_without_paying(c):
    post(c, "/api/guard/register", plate=GUEST, spot_id="E1")
    jump(c, 60)
    r = post(c, "/api/gate/exit", plate=GUEST)["result"]
    assert r["open"] and r["method"] == "free" and r["total"] == 0


def test_a_typing_mistake_at_the_exit_is_recognised(c):
    guest_in(c)
    r = post(c, "/api/gate/exit", plate="GG-771-GG")["result"]
    assert r["reason"] == "not_inside" and r["similar"][0]["plate"] == GUEST


def test_a_guest_never_drives_away_without_paying(c):
    """The "live yard" simulation moves anonymous cars, never the ones the guard let in."""
    post(c, "/api/admin/live", on=True)
    guest_in(c, 12 * 60)
    c.get("/api/state?role=guard")
    assert inside(GUEST)


@pytest.mark.parametrize("bad", ["free", "sim", 5, True])
def test_unknown_payment_method_is_refused(c, bad):
    guest_in(c)
    assert post(c, "/api/gate/exit", plate=GUEST, pay=bad)["error"] == "bad_input"
    assert inside(GUEST)


def test_a_driver_never_sees_the_gate_or_the_cash(c):
    guest_in(c)
    s = c.get("/api/state?role=driver&user_id=1").get_json()
    assert not {"lanes", "moves", "cash"} & set(s)
