"""Edge cases of the promise rules (backend/promises.py): one short test per rule.

    .venv/Scripts/python -m pytest -q tests/test_promises_edge.py -rx

The fixture and helpers come from test_app.py, so both files share one app and one temporary
database. Each docstring is the rule that the test protects.
"""
import pytest

from test_app import A, c, fill_lot, free_regular, insert_promise  # noqa: F401  (first: it sets up the test database)
import parking as P
import pricing
import promises


# ---------------- helpers ----------------

def jump(c, minutes):
    c.post("/api/admin/clock", json={"jump": minutes})


def ask(c, user_id, minutes, url="/api/promise"):
    """Ask for a promise `minutes` from now (with another url: for a quote, or to move the promise)."""
    return c.post(url, json={"user_id": user_id, "in": minutes}).get_json()


def ask_at(c, user_id, hhmm, day, url="/api/promise"):
    """The same with a clock time; day: 0 today, 1 tomorrow."""
    return c.post(url, json={"user_id": user_id, "hhmm": hhmm, "day": day}).get_json()


def say(c, user_id, text):
    return c.post("/api/nlp", json={"user_id": user_id, "text": text}).get_json()


def my(c, user_id):
    """The driver's latest booking, as their phone shows it (looking also brings the promises up to date)."""
    return c.get(f"/api/state?role=admin&user_id={user_id}").get_json()["my"]


def gate(c, way, plate, **more):
    return c.post(f"/api/gate/{way}", json={"plate": plate, **more}).get_json()["result"]


def visit(c, plate, minutes):
    """The car enters, stays and leaves; returns the receipt of the exit gate."""
    entered = gate(c, "enter", plate)
    assert entered["open"], entered
    jump(c, minutes)
    return gate(c, "exit", plate)


def balance(user_id):
    return A.conn.execute("SELECT balance FROM users WHERE id=?", (user_id,)).fetchone()[0]


def active(plate):
    """Every active row of this car: the rule allows at most one."""
    return A.conn.execute("SELECT * FROM bookings WHERE plate=? AND status IN ('promise','hold','parked')", (plate,)).fetchall()


def quiet_yard(free):
    """A yard where the chance of a spot is exactly 0 or 1, on any day of the week: nobody else comes,
    everybody inside is staff who arrived at 08:30 and stay for hours, and `free` regular spots are left.
    The car on spot A1 has the plate ST-A1, and so on."""
    A.models.rates.rate = {}                             # no other arrivals (the next reset learns them again)
    A.conn.execute("DELETE FROM bookings WHERE status IN ('hold','parked')")
    since = A.clock.now() - 80 * 60
    spots = [r["id"] for r in A.conn.execute("SELECT id FROM spots ORDER BY type='regular', id")]   # special ones first
    for spot in spots[:len(spots) - free]:
        A.conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at, arrived_at, base_rate, role)"
                       " VALUES (?,?,'app','parked',?,?,0,'staff')", ("ST-" + spot, spot, since, since))
    A.conn.commit()


def guest_leaves(c):
    """In a yard filled by fill_lot one guest drives out of a regular spot; returns that spot."""
    g = A.conn.execute("SELECT b.plate, b.spot_id FROM bookings b JOIN spots s ON s.id=b.spot_id WHERE b.status='parked'"
                       " AND b.created_by='guard' AND s.type='regular' LIMIT 1").fetchone()
    assert gate(c, "exit", g["plate"], pay="cash")["open"]
    return g["spot_id"]


def late_luka(c):
    """A full yard in which Luka (user 6) booked a spot 40 minutes ago, "there in 10 minutes", and has
    not come: almost surely a no-show. Returns his spot."""
    fill_lot(c)
    spot = guest_leaves(c)
    A.conn.execute("UPDATE users SET balance=15 WHERE id=6")
    P.book(A.conn, A.clock.now() - 40 * 60, 6, spot, 10)
    return spot


# ---------------- the spot at T - 15 ----------------

def test_vip_promise_becomes_a_free_vip_spot(c):
    """Leadership gets a VIP spot at T-15, and the hold and the parking are free of charge."""
    assert ask(c, 5, 40)["ok"]                           # with a balance of 0: VIP spots cost nothing
    jump(c, 26)
    mine = my(c, 5)
    assert mine["status"] == "hold" and mine["spot_id"] in ("E1", "E2") and mine["free"]
    assert visit(c, "VV-100-VV", 90)["total"] == 0 and balance(5) == 0


def test_accessible_status_promise_becomes_the_accessible_spot(c):
    """A driver with accessible status gets C1 at T-15, not just any free spot."""
    assert ask(c, 4, 40)["ok"]
    jump(c, 26)
    mine = my(c, 4)
    assert mine["status"] == "hold" and mine["spot_id"] == "C1"


def test_jump_past_the_grace_time_still_gives_a_free_spot(c):
    """A promise fails only when there is no spot: after a jump past T+15 a free spot is assigned."""
    t = ask(c, 1, 20)["result"]["t"]
    jump(c, 40)
    assert A.clock.now() > t + promises.GRACE_MIN * 60
    mine = my(c, 1)
    assert mine["status"] == "hold" and mine["spot_id"] and mine["compensation"] == 0


def test_waiting_promise_survives_a_restart(c):
    """After a server restart the demo clock continues and the promise still gets its spot at T-15."""
    t = ask(c, 1, 40)["result"]["t"]
    jump(c, 10)
    before = A.clock.now()
    A.clock.reset()                                      # what a fresh server process would do
    A.restore_clock()
    assert A.clock.now() >= before - 1
    mine = my(c, 1)
    assert mine["status"] == "promise" and mine["eta_at"] == t
    jump(c, 16)
    assert my(c, 1)["status"] == "hold"


# ---------------- time limits, moving, being late ----------------

def test_promise_is_possible_until_tomorrow_22(c):
    """The last arrival time is tomorrow 22:00; five minutes later is too far."""
    late = ask_at(c, 1, "22:05", 1)
    assert not late["ok"] and late["error"] == "too_far"
    assert ask_at(c, 1, "22:00", 1)["ok"]


def test_refused_move_keeps_the_old_promise(c):
    """Moving to a time that cannot be promised (too far, or no spot then) leaves the old promise as it was."""
    ask(c, 1, 40)
    old = active("AA-001-AA")[0]
    assert ask_at(c, 1, "22:30", 1, "/api/promise/move")["error"] == "too_far"
    quiet_yard(free=0)                                   # full, and nobody leaves in the next hours
    assert ask(c, 1, 60, "/api/promise/move")["error"] == "low_chance"
    kept = active("AA-001-AA")
    assert len(kept) == 1
    assert all(kept[0][k] == old[k] for k in ("id", "status", "eta_at", "locked_rate", "left_at"))


def test_late_moves_the_assignment_of_a_waiting_promise(c):
    """"I'm 10 minutes late" moves T: at the old T-15 it is still a promise, at the new T-15 it gets a spot."""
    t = ask(c, 1, 40)["result"]["t"]
    r = c.post("/api/eta", json={"user_id": 1, "minutes": 10}).get_json()
    assert r["ok"] and r["result"]["eta"] == t + 10 * 60, r
    jump(c, 26)                                          # one minute after the old T-15
    assert my(c, 1)["status"] == "promise"
    jump(c, 10)                                          # one minute after the new T-15
    assert my(c, 1)["status"] == "hold"


# ---------------- money ----------------

def test_cancelling_a_promise_follows_the_hold_rules(c):
    """Free before the spot is assigned and for 2 minutes after; later the hold is charged."""
    quiet_yard(free=2)
    for waited in (None, 1, 12):                         # None: before the assignment; else minutes after it
        assert ask(c, 1, 40)["ok"]
        if waited is not None:
            jump(c, (active("AA-001-AA")[0]["eta_at"] - 15 * 60 - A.clock.now()) / 60)
            assert my(c, 1)["status"] == "hold"
            jump(c, waited)
        before = balance(1)
        assert c.post("/api/cancel", json={"user_id": 1}).get_json()["ok"]
        mine = my(c, 1)
        due = pricing.hold_cost(mine["base_rate"], 12) if waited == 12 else 0         # to the minute, since T - 15
        assert mine["status"] == "cancelled" and mine["hold_cost"] == pytest.approx(due), waited
        assert balance(1) == pytest.approx(before - due), waited
    assert due > 0


def test_failed_promise_is_compensated_only_once(c):
    """No spot by T+15: the driver gets 1 GEL, once, however often the state is polled afterwards."""
    quiet_yard(free=0)
    before = balance(2)
    insert_promise(A.clock.now() + 5 * 60)
    jump(c, 25)
    for _ in range(10):
        assert my(c, 2)["status"] == "failed"
    jump(c, 60)
    s = c.get("/api/state?role=admin&user_id=2").get_json()
    assert balance(2) == pytest.approx(before + promises.COMPENSATION)
    assert [e["kind"] for e in s["events"]].count("promise_failed") == 1


def test_promised_price_survives_a_price_change(c):
    """The promise fixes the price of the arrival hour: a later price change does not touch it."""
    price = ask(c, 1, 40)["result"]["price"]             # T = 10:30
    jump(c, 26)
    assert my(c, 1)["status"] == "hold"                  # 10:16
    A.conn.execute("UPDATE prices SET price = price + 5")
    assert visit(c, "AA-001-AA", 20)["park_cost"] == pytest.approx(price * 20 / 60, abs=.0051)


def test_late_into_another_hour_pays_that_hours_price(c):
    """The fixed price belongs to its hour: promised for 13:50 (2.00/h) and 20 minutes late, the driver
    pays the 14:00 price (1.50/h) at 14:10, like everybody else."""
    c.post("/api/admin/dynamic", json={"on": False})     # the plain tariff table: 2.00 until 14:00, then 1.50
    insert_promise(A.clock.now() + 240 * 60)             # 13:50, with the price fixed at 2.00
    c.post("/api/eta", json={"user_id": 2, "minutes": 20})
    jump(c, 260)
    assert my(c, 2)["status"] == "hold"                  # 14:10
    assert visit(c, "BB-002-BB", 30)["park_cost"] == pytest.approx(1.50 / 2, abs=.0051)      # the total is in whole tetri


# ---------------- one booking per driver, the guard and the camera ----------------

def test_parked_driver_cannot_make_a_promise(c):
    """One active booking or promise per driver: a parked car counts too."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    assert gate(c, "enter", "AA-001-AA")["open"]
    assert ask(c, 1, 60)["error"] == "one_booking"
    assert [b["status"] for b in active("AA-001-AA")] == ["parked"]


def test_guard_entry_replaces_a_waiting_promise(c):
    """A driver with a promise arrives with a dead phone: the guard's entry replaces the promise free of
    charge, and the old promise never takes a second spot."""
    ask(c, 2, 40)
    g = c.post("/api/guard/register", json={"plate": "BB-002-BB"}).get_json()["result"]
    assert g["open"] and g["kind"] == "no_phone"
    old = A.conn.execute("SELECT * FROM bookings WHERE user_id=2 AND kind='promise'").fetchone()
    assert old["status"] == "cancelled" and old["hold_cost"] == 0 and balance(2) == 20
    jump(c, 30)                                          # past the old T-15
    assert my(c, 2)["status"] == "parked"
    assert [(b["status"], b["spot_id"]) for b in active("BB-002-BB")] == [("parked", g["spot"])]


def test_guard_gives_a_driver_their_own_kind_of_spot_first(c):
    """A driver's own special spot comes first (as in "Best spot" and in promises), also when the guard
    enters them: Ana, whose promise would have become C1, gets C1."""
    ask(c, 4, 40)
    assert c.post("/api/guard/register", json={"plate": "DD-004-DD"}).get_json()["result"]["spot"] == "C1"


def test_barrier_camera_alone_gives_a_due_promise_its_spot(c, monkeypatch):
    """At T-14 the driver is at the barrier and nobody has the app open: the camera must open, like the typed plate does."""
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": 0.99, "top": []}
    monkeypatch.setattr(A.recogniser, "model", object())
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    ask(c, 1, 40)
    jump(c, 26)
    result = c.post("/api/camera", json={"image": "x", "gate": "enter"}).get_json()["gate"]
    assert result["open"], result


# ---------------- late drivers and the handover ----------------

def test_late_spot_is_handed_over_only_when_a_promise_needs_it(c):
    """Luka is almost surely a no-show, but his spot stays his while nobody waits, and also when the
    waiting promise finds another free spot."""
    A.conn.execute("UPDATE users SET balance=15 WHERE id=6")
    now = A.clock.now()
    P.book(A.conn, now - 40 * 60, 6, free_regular(c)[0], 10)
    s = c.get("/api/state?role=admin&user_id=6").get_json()
    assert s["my"]["status"] == "hold"
    assert next(h for h in s["holds"] if h["plate"] == "LL-006-LL")["p_noshow"] >= promises.RELEASE_P
    insert_promise(now + 10 * 60)                        # Nino's promise is due, and the yard has free spots
    assert my(c, 2)["status"] == "hold" and my(c, 6)["status"] == "hold"


def test_driver_who_says_they_are_late_keeps_the_spot(c):
    """"I'm late" is an answer: the no-show chance falls, so a waiting promise does not get this spot."""
    late_luka(c)
    assert c.post("/api/eta", json={"user_id": 6, "minutes": 15}).get_json()["ok"]
    insert_promise(A.clock.now() + 10 * 60)
    assert my(c, 2)["status"] == "promise" and my(c, 6)["status"] == "hold"


def test_a_late_driver_who_answers_keeps_or_frees_the_spot(c):
    """Asked "are you still coming?": yes keeps the spot, no frees it at once for the waiting promise."""
    spot = late_luka(c)
    insert_promise(A.clock.now() + 10 * 60)
    assert my(c, 6)["kept_until"] > A.clock.now()
    assert c.post("/api/eta", json={"user_id": 6, "minutes": 10}).get_json()["ok"]           # yes, in 10 minutes
    jump(c, 6)
    mine = my(c, 6)
    assert mine["status"] == "hold" and "kept_until" not in mine and my(c, 2)["status"] == "promise"
    assert c.post("/api/cancel", json={"user_id": 6}).get_json()["ok"]                        # no after all
    assert my(c, 2)["spot_id"] == spot


def test_nobody_is_asked_without_a_reason(c):
    """No question while no promise waits, or while a free spot is there for it."""
    late_luka(c)
    assert "kept_until" not in my(c, 6)
    guest_leaves(c)
    insert_promise(A.clock.now() + 25 * 60)
    assert "kept_until" not in my(c, 6)


def test_silence_does_not_cost_the_spot(c):
    """A driver at the wheel cannot answer. Giorgi is 12 minutes late and says nothing while a promise waits:
    the spot stays his, and he drives in. Only his own time + 15 minutes at least can end it."""
    fill_lot(c)
    spot = guest_leaves(c)
    P.book(A.conn, A.clock.now() - 32 * 60, 1, spot, 20)
    A.conn.execute("UPDATE bookings SET asked_at=? WHERE user_id=1 AND status='hold'", (A.clock.now() - 8 * 60,))
    insert_promise(A.clock.now() + 10 * 60)
    mine = my(c, 1)
    assert mine["status"] == "hold" and mine["kept_until"] >= mine["eta_at"] + 15 * 60
    jump(c, 2)
    assert my(c, 2)["status"] == "promise" and gate(c, "enter", "AA-001-AA")["spot"] == spot


def test_even_an_unreliable_driver_has_fifteen_minutes(c):
    """The spot is never handed over earlier than 15 minutes after the driver's own time, whatever Bayes says."""
    from uncertainty import kept_minutes
    assert kept_minutes(.05, 10) == 25 and kept_minutes(.05, None) == 35
    assert kept_minutes(.97, 10) > 35 and kept_minutes(.97, 45) == 60            # a reliable driver: longer, up to the hour


def test_the_server_lives_through_the_time_nobody_looked(c):
    """Nobody has the app open from 10:00 to 15:00: the promise got its spot 15 minutes before its time, and
    the booking ended an hour later; the journal has the real times."""
    assert ask(c, 1, 60)["ok"]
    T = active("AA-001-AA")[0]["eta_at"]
    jump(c, 5 * 60)
    A.catch_up()                                         # what the server's own clock does every second
    mine = A.conn.execute("SELECT * FROM bookings WHERE user_id=1 ORDER BY id DESC LIMIT 1").fetchone()
    assert mine["status"] == "expired" and 0 <= mine["converted_at"] - (T - 15 * 60) <= 90
    ts = {r["kind"]: r["ts"] for r in A.conn.execute("SELECT kind, ts FROM events")}
    assert ts["expired"] - ts["promise_ready"] == pytest.approx(3600)


def test_driver_after_a_handover_enters_and_pays_only_for_parking(c):
    """Rule G7: the late driver whose spot was handed over still gets in when a spot is free. The hold was
    charged at the handover, so at the exit they pay only for parking."""
    spot = late_luka(c)
    insert_promise(A.clock.now() + 10 * 60)
    my(c, 2), jump(c, 6)                                 # he is asked, and stays silent
    assert my(c, 2)["spot_id"] == spot                   # Nino's due promise got Luka's spot
    before = balance(6)
    assert before < 15                                   # his hold has been charged
    new_spot = guest_leaves(c)
    entered = gate(c, "enter", "LL-006-LL")
    assert entered["open"] and entered["after_release"] and entered["spot"] == new_spot
    jump(c, 60)
    out = gate(c, "exit", "LL-006-LL")
    assert out["hold_cost"] == 0 and out["total"] == out["park_cost"] > 0
    assert balance(6) == pytest.approx(before - out["park_cost"])


def test_handover_opens_the_gate_only_once(c):
    """After that one late visit the driver needs a booking again, like everybody else."""
    late_luka(c)
    insert_promise(A.clock.now() + 10 * 60)
    my(c, 2), jump(c, 6)
    assert my(c, 6)["status"] == "released"
    guest_leaves(c)
    assert visit(c, "LL-006-LL", 30)["open"]
    assert not gate(c, "enter", "LL-006-LL")["open"]


def test_vip_spot_is_free_of_charge_after_a_handover_too(c):
    """VIP spots cost nothing, also for a VIP driver who comes after their spot was handed over."""
    quiet_yard(free=0)
    now = A.clock.now()
    A.conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, released_at, base_rate,"
                   " role) VALUES (5, 'VV-100-VV', 'E1', 'app', 'released', ?, ?, 0, 'vip')", (now - 40 * 60, now))
    assert gate(c, "exit", "ST-E2", pay="cash")["open"]              # the other VIP spot becomes free
    assert visit(c, "VV-100-VV", 60)["total"] == 0


# ---------------- never more promises than spots ----------------

def test_same_time_promises_are_given_only_while_each_is_safe(c):
    """Three drivers want the same time and two spots will be free: nobody gets a promise below the
    threshold, and everybody who got one gets a spot."""
    quiet_yard(free=2)
    asked = {u: ask(c, u, 40) for u in (1, 2, 3)}
    given = [u for u, r in asked.items() if r["ok"]]
    assert 1 <= len(given) <= 2
    assert all(asked[u]["result"]["p"] >= promises.THRESHOLD for u in given)
    assert all(r["error"] in ("low_chance", "promises_full") for r in asked.values() if not r["ok"])
    jump(c, 26)
    assert all(my(c, u)["status"] == "hold" for u in given)


def test_new_promise_must_not_take_the_spot_of_an_earlier_one(c):
    """The only spot is promised to Nino, so Giorgi cannot get it for a time 20 minutes before hers."""
    quiet_yard(free=1)
    insert_promise(A.clock.now() + 60 * 60)
    assert ask(c, 1, 40)["error"] == "promises_full"


def test_last_free_spot_can_be_promised_to_one_driver(c):
    """One spot is certainly free at T: the first driver gets the promise the quote offered (100%), the second is refused."""
    quiet_yard(free=1)
    assert ask(c, 1, 40, "/api/promise/quote")["result"]["p"] > .95        # free now: as sure as it ever says (never 100%)
    first, second = ask(c, 1, 40), ask(c, 2, 40)
    assert first["ok"], first
    assert not second["ok"]


def test_a_failing_promise_does_not_block_other_times(c):
    """Earlier promises must not become less safe; one that is lost anyway says nothing against tomorrow evening."""
    quiet_yard(free=0)
    insert_promise(A.clock.now() + 20 * 60)              # nobody leaves for hours: this promise will fail
    r = ask_at(c, 1, "21:00", 1)
    assert r["ok"], r


# ---------------- the quote and the promise must agree ----------------

def test_shortest_notice_in_the_quote_can_be_promised(c):
    """At 09:51:30 "in 10 minutes" is offered with a high chance, so accepting that offer must work."""
    jump(c, 1.5)
    q = ask(c, 1, 10, "/api/promise/quote")["result"]
    r = c.post("/api/promise", json={"user_id": 1, "t": q["t"]}).get_json()
    assert q["ok"] and r["ok"], r


def test_quote_does_not_offer_a_time_after_tomorrow_22(c):
    """The quote has the same limit as the promise: the app must not offer a time it will then refuse."""
    q = ask_at(c, 1, "23:30", 1, "/api/promise/quote")
    assert not q["ok"] or not q["result"]["ok"]


def test_moving_a_promise_does_not_compete_with_itself(c):
    """The only free spot is promised to Nino. If she asks for another time her promise moves, so the chance is still 100%."""
    quiet_yard(free=1)
    insert_promise(A.clock.now() + 40 * 60)
    assert ask(c, 2, 60, "/api/promise/quote")["result"]["p"] > .95        # free now: as sure as it ever says (never 100%)


# ---------------- the same rules by text (NLP) ----------------

def test_nlp_refuses_a_promise_after_tomorrow_22(c):
    """"Tomorrow at 23:30" is too far, and nothing is booked."""
    r = say(c, 1, "ხვალ 23:30-ზე")
    assert not r["ok"] and r["reply"] == "e_too_far" and not active("AA-001-AA")


def test_nlp_books_now_when_it_is_soon_and_a_spot_is_free(c):
    """"I'll come at 11", written at 10:20 with free spots in the yard: a normal booking now, not a promise."""
    jump(c, 30)
    r = say(c, 1, "11-ზე მოვალ")
    assert r["reply"] == "nlp_booked" and r["params"]["eta"] == 40
    mine = my(c, 1)
    assert mine["status"] == "hold" and mine["kind"] == "now" and mine["spot_id"] == r["params"]["spot"]


def test_nlp_says_too_far_for_the_day_after_tomorrow(c):
    """The day after tomorrow is too far, however busy the yard will be: another hour would not help."""
    quiet_yard(free=0)
    A.conn.execute("INSERT OR REPLACE INTO settings VALUES ('promise_threshold', '1.01')")   # as on a busy day: no time is safe
    assert say(c, 1, "ზეგ 11:00-ზე დამიჯავშნე")["reply"] == "e_too_far"


def test_late_promise_moves_only_to_a_safe_time(c):
    """"I'm late" on a waiting promise is checked like a new one; if it is not safe, the old time stays."""
    fill_lot(c)
    now = A.clock.now()
    insert_promise(now + 40 * 60)
    before = my(c, 2)
    r = c.post("/api/eta", json={"user_id": 2, "minutes": 10}).get_json()
    after = my(c, 2)
    if r["ok"]:
        assert after["eta_at"] == before["eta_at"] + 600
    else:
        assert r["error"].startswith("late_unsafe") and r["old_t"] == before["eta_at"] and r["p"] < promises.THRESHOLD
        assert (after["status"], after["eta_at"], after["locked_rate"]) == ("promise", before["eta_at"], before["locked_rate"])


def test_unsafe_delay_is_refused_by_text_too(c, monkeypatch):
    insert_promise(A.clock.now() + 40 * 60)
    t0 = my(c, 2)["eta_at"]
    monkeypatch.setattr(promises, "quote", lambda conn, now, models, uid, T: {
        "ok": False, "t": T, "p": .4, "nearest": {"t": T + 1800, "p": .95}})
    r = say(c, 2, "10 წუთით ვაგვიანებ")
    assert r["reply"] == "e_late_unsafe" and r["confirm"] == "promise_move" and r["params"]["alt_t"] > t0
    assert my(c, 2)["eta_at"] == t0


def test_known_drivers_are_not_counted_twice():
    from uncertainty import unknown_share
    rate, now = (lambda t: 10 / 60), 0
    assert unknown_share(rate, [], 3600, now) == 1.0
    assert unknown_share(rate, [(5400, 1.0)], 3600, now) == pytest.approx(.9)              # one of the usual ten
    assert unknown_share(rate, [(5400, 1.0)], 7200, now) == 1.0                            # another hour: no change
    assert unknown_share(rate, [(5400, 1.0)] * 30, 3600, now) == 0.0                       # never below zero
    assert unknown_share(rate, [(600, 1.0)], 0, now) == pytest.approx(1 - .1 / 3)          # mostly left out already


def test_a_handover_is_a_no_show_unless_the_driver_still_comes(c):
    late_luka(c)
    before = promises._reliability(A.conn, 6)["p_show"]
    insert_promise(A.clock.now() + 10 * 60)
    my(c, 2), jump(c, 6)
    assert my(c, 6)["status"] == "released"
    assert promises._reliability(A.conn, 6)["p_show"] < before
    guest_leaves(c)
    assert gate(c, "enter", "LL-006-LL")["open"] and gate(c, "exit", "LL-006-LL")["open"]
    assert promises._reliability(A.conn, 6)["p_show"] > before
