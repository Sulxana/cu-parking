"""Automated tests: run before the defense to make sure nothing broke.

    .venv/Scripts/python -m pytest -q tests

Each test starts from a fresh demo database (a temporary file).
"""
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "backend"))

import db  # noqa: E402

db.DB_PATH = os.path.join(tempfile.mkdtemp(), "test.db")   # never touch the real demo database
import app as A  # noqa: E402
import knowledge  # noqa: E402
import nlp  # noqa: E402
import optimize  # noqa: E402
import pricing  # noqa: E402
import search  # noqa: E402
import spots  # noqa: E402
import uncertainty  # noqa: E402


@pytest.fixture()
def c():
    client = A.app.test_client()
    client.post("/api/admin/reset", json={})
    client.post("/api/admin/clock", json={"speed": 1})
    return client


def free_regular(c):
    s = c.get("/api/state?role=admin").get_json()
    return [x["id"] for x in s["spots"] if x["status"] == "free" and x["type"] == "regular"]


# ---------------- map and prices ----------------

def test_map_has_40_spots_in_7_zones():
    sp = spots.build_spots()
    assert len(sp) == 40
    assert sorted({s["zone"] for s in sp}) == list("ABCDEFG")
    assert sum(s["type"] == "disabled" for s in sp) == 1


def test_hold_cost_escalates_and_caps():
    assert pricing.hold_mult(0) == 1 and pricing.hold_mult(20) == 1.5 and pricing.hold_mult(50) == 3
    assert pricing.hold_cost(1.4, 20) == pytest.approx(0.35 + 5 * 1.4 / 60 * 1.5)
    assert pricing.hold_cost(1.0, 200) == pricing.hold_cost(1.0, 60)


def test_night_tariff_wraps_midnight():
    from datetime import datetime
    table = [{"start_h": 22, "end_h": 8, "price": 0.5}, {"start_h": 8, "end_h": 22, "price": 1.5}]
    assert pricing.park_price(table, datetime(2026, 12, 24, 23, 30).timestamp()) == 0.5
    assert pricing.park_price(table, datetime(2026, 12, 24, 3, 0).timestamp()) == 0.5
    assert pricing.park_price(table, datetime(2026, 12, 24, 9, 0).timestamp()) == 1.5


# ---------------- booking flow ----------------

def test_full_booking_flow_charges_balance(c):
    spot = free_regular(c)[0]
    assert c.post("/api/book", json={"user_id": 1, "spot_id": spot, "eta": 20}).get_json()["ok"]
    gate = c.post("/api/gate/enter", json={"plate": "AA-001-AA"}).get_json()["result"]
    assert gate["open"] and gate["spot"] == spot
    c.post("/api/admin/clock", json={"jump": 60})
    out = c.post("/api/gate/exit", json={"plate": "AA-001-AA"}).get_json()["result"]
    assert out["open"] and out["total"] > 0
    me = [u for u in c.get("/api/state?role=admin").get_json()["users"] if u["id"] == 1][0]
    assert me["balance"] == pytest.approx(20 - out["total"], abs=0.01)


def test_one_active_booking_per_driver(c):
    a, b = free_regular(c)[:2]
    c.post("/api/book", json={"user_id": 1, "spot_id": a})
    r = c.post("/api/book", json={"user_id": 1, "spot_id": b}).get_json()
    assert not r["ok"] and r["error"] == "one_booking"


def test_low_balance_refused(c):
    r = c.post("/api/book", json={"user_id": 6, "spot_id": free_regular(c)[0]}).get_json()
    assert r["error"] == "low_balance"


def test_vip_spot_only_for_vip_and_free(c):
    assert c.post("/api/book", json={"user_id": 2, "spot_id": "E1"}).get_json()["error"] == "not_allowed"
    r = c.post("/api/book", json={"user_id": 5, "spot_id": "E1"}).get_json()
    assert r["ok"] and r["result"]["free"]


def test_cancel_within_two_minutes_is_free(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/cancel", json={"user_id": 1})
    my = c.get("/api/state?role=admin&user_id=1").get_json()["my"]
    assert my["status"] == "cancelled" and my["hold_cost"] == 0


def test_hold_expires_after_60_minutes(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/admin/clock", json={"jump": 61})
    assert c.get("/api/state?role=admin&user_id=1").get_json()["my"]["status"] == "expired"


# ---------------- gate and security ----------------

def test_gate_closed_without_booking(c):
    r = c.post("/api/gate/enter", json={"plate": "ZZ-000-ZZ"}).get_json()["result"]
    assert not r["open"] and r["reason"] == "no_booking"


def test_uncertain_camera_needs_confirmation(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    r = c.post("/api/gate/enter", json={"plate": "AA-001-AA", "confidence": 0.6}).get_json()["result"]
    assert r["reason"] == "confirm" and not r["open"]
    r = c.post("/api/gate/enter", json={"plate": "AA-001-AA", "confidence": 0.6, "confirmed": True}).get_json()["result"]
    assert r["open"]


def test_security_registers_guest_and_dead_phone(c):
    g = c.post("/api/guard/register", json={"plate": "GU-123-ST", "name": "სტუმარი"}).get_json()["result"]
    assert g["open"] and g["kind"] == "guest"
    d = c.post("/api/guard/register", json={"plate": "BB-002-BB"}).get_json()["result"]
    assert d["kind"] == "no_phone"


# ---------------- AI modules ----------------

def test_search_prefers_own_special_spot(c):
    best = c.get("/api/best?user_id=4").get_json()["best"]
    assert best[0]["spot"] == "C1"            # the disabled driver gets the disabled spot
    assert best[0]["path"][0] == list(search.GATE)


def test_knowledge_explains_gate():
    ok, kb = knowledge.decide_gate(True, False, False, confidence=0.95)
    assert ok and [r for _, r, _ in kb.why("open_gate")] == ["G1", "G3", "G6"]
    ok, kb = knowledge.decide_gate(False, False, False)
    assert not ok and kb.why_not("open_gate") == ["has_hold"]


def test_uncertainty_grows_while_late():
    early = uncertainty.no_show_probability(0.9, 5, 20)
    late = uncertainty.no_show_probability(0.9, 45, 20)
    assert early < 0.2 < late


def test_ml_forecast_error_is_small():
    assert A.forecaster.mae < 3


def test_optimised_prices_stay_in_range():
    prices, rep = optimize.optimise([10, 25, 39, 38, 20, 8], [1.5, 2, 2, 2, 1.5, 1])
    assert all(1.0 <= p <= 3.0 for p in prices)
    assert rep["cost_after"] <= rep["cost_before"]


def test_nlp_understands_georgian_and_english(c):
    p = nlp.Parser()
    assert p.intent("დამიჯავშნე ადგილი ღობესთან 20 წუთში")[0] == "book"
    assert p.intent("cancel my booking")[0] == "cancel"
    r = c.post("/api/nlp", json={"user_id": 1, "text": "დამიჯავშნე ადგილი ღობესთან 20 წუთში"}).get_json()
    assert r["reply"] == "nlp_booked" and r["params"]["spot"].startswith("D")


def test_assistant_asks_when_unsure_and_learns_from_a_tap(c):
    """In doubt nothing changes and the driver chooses; the choice is learned; "prepare demo" forgets it."""
    spot = free_regular(c)[0]
    assert c.post("/api/book", json={"user_id": 2, "spot_id": spot, "eta_min": 10}).get_json()["ok"]
    before = c.get("/api/state?user_id=2").get_json()["my"]
    say = lambda text, **kw: c.post("/api/nlp", json={"user_id": 2, "text": text, **kw}).get_json()
    r = say("ხიდზე საცობია")                                                  # "a traffic jam on the bridge"
    assert r["reply"] == "nlp_ask" and r["confirm"] == "intent" and "late" in [i for i, _ in r["top"]]
    my = c.get("/api/state?user_id=2").get_json()["my"]
    assert (my["status"], my["eta_at"]) == (before["status"], before["eta_at"])
    r = say("ხიდზე საცობია", intent="late")
    assert r["reply"] == "nlp_late" and r["learned"]
    assert say("საცობია ხიდზე, ვერ ვიძვრი")["reply"] == "nlp_late"             # a similar sentence is clear now
    assert say("ხიდზე", intent="drop table")["error"] == "bad_input"
    c.post("/api/admin/demo", json={})
    assert A.parser.lessons == [] and not A.parser.sure("ხიდზე საცობია")


def test_a_lesson_never_breaks_the_basic_phrases():
    p = nlp.Parser()
    for text in ("11-ზე", "მოვალ", "11-ზე მოვალ ალბათ"):
        for _ in range(3):
            p.teach(text, "cancel")
    assert all(p.intent(t)[0] == i and p.sure(t) for t, i in nlp.SCRIPT.items())


def test_on_my_way_is_never_read_as_a_cancellation(c):
    spot = free_regular(c)[0]
    c.post("/api/book", json={"user_id": 2, "spot_id": spot})
    for text in ("მოვდივარ", "კი, მოვდივარ", "I'm coming"):
        assert c.post("/api/nlp", json={"user_id": 2, "text": text}).get_json()["reply"] == "nlp_status_hold"
        assert c.post("/api/nlp", json={"user_id": 3, "text": text}).get_json()["reply"] == "nlp_ask"
    assert not nlp.coming("აღარ მოვდივარ") and not nlp.coming("I'm not coming")
    A.conn.execute("UPDATE bookings SET asked_at=? WHERE plate='BB-002-BB'", (A.clock.now(),))
    assert c.post("/api/nlp", json={"user_id": 2, "text": "კი, მოვდივარ"}).get_json()["reply"] == "nlp_late"
    assert "answer_by" not in c.get("/api/state?user_id=2").get_json()["my"]


def test_nlp_is_safe_with_chat_time_and_negation(c):
    """Greetings are off-topic, 'tomorrow' is too far, past times mean tomorrow, negation excludes a zone,
    and a typed cancellation is only a question until the driver confirms it."""
    p = nlp.Parser()
    assert p.intent("გამარჯობა")[0] == "other" and p.intent("hello")[0] == "other"
    assert p.intent("ორ საათში მოვალ")[0] == "book"           # "I'll come in two hours" is not "cancel"
    assert c.post("/api/nlp", json={"user_id": 1, "text": "გამარჯობა"}).get_json()["reply"] == "nlp_other"
    # "tomorrow" is now a promise (or an honest "too unlikely, but this time works")
    assert c.post("/api/nlp", json={"user_id": 1, "text": "დამიჯავშნე ხვალ 10-ზე"}).get_json()["reply"] in (
        "nlp_promised", "nlp_promise_low", "nlp_promise_none")
    c.post("/api/cancel", json={"user_id": 1})
    now = A.clock.now()
    from datetime import datetime
    past = datetime.fromtimestamp(now - 2 * 3600).strftime("%H:%M")
    assert p.slots(f"დამიჯავშნე {past}-ზე", now)["eta"] > 60          # a time already past today means tomorrow
    r = c.post("/api/nlp", json={"user_id": 1, "text": "არ მინდა ღობესთან, სხვაგან დამიჯავშნე"}).get_json()
    assert r["reply"] == "nlp_booked" and not r["params"]["spot"].startswith("D")
    r = c.post("/api/nlp", json={"user_id": 1, "text": "გააუქმე ჯავშანი"}).get_json()
    assert r["reply"] == "nlp_cancel_confirm" and r["confirm"] == "cancel"
    assert c.get("/api/state?role=admin&user_id=1").get_json()["my"]["status"] == "hold"   # nothing cancelled yet


def test_demo_state_matches_defense_script(c):
    """After 'prepare demo' (10:20, peak hour): the yard is full for students, Luka holds B10 and is
    late, Ana is in the accessible spot, Mariam (1 GEL) shows the balance rule, the live yard is on."""
    c.post("/api/admin/demo", json={})
    c.post("/api/admin/clock", json={"speed": 1})
    s = c.get("/api/state?role=admin&user_id=2").get_json()
    assert s["free_for_me"] == 0 and s["my"] is None and s["live"]
    assert any(h["plate"] == "LL-006-LL" and h["spot"] == "B10" for h in s["holds"])
    assert any(p["plate"] == "DD-004-DD" and p["spot_id"] == "C1" for p in s["parked_list"])
    r = c.post("/api/promise", json={"user_id": 7, "hhmm": "11:00"}).get_json()
    assert r["error"] == "low_balance"


def test_demo_story_promise_handover_and_departures(c):
    """The defense story: Nino's promise for 11:00 is safe although the yard is full; at 10:45 she gets
    Luka's spot (he will not come); from 10:47 visitors leave and Giorgi can book again."""
    c.post("/api/admin/demo", json={})
    c.post("/api/admin/clock", json={"speed": 1})
    c.post("/api/admin/clock", json={"jump": 12})                      # 10:32
    q = c.post("/api/promise/quote", json={"user_id": 2, "hhmm": "11:00"}).get_json()["result"]
    assert q["ok"] and q["why"]["noshow"]["p"] >= .9
    assert c.post("/api/promise", json={"user_id": 2, "hhmm": "11:00"}).get_json()["ok"]
    c.post("/api/admin/clock", json={"jump": 14})                      # 10:46
    s = c.get("/api/state?role=admin&user_id=2").get_json()
    assert s["my"]["status"] == "hold" and s["my"]["spot_id"] == "B10"
    assert [e["kind"] for e in s["events"][:2]] == ["promise_ready", "released"]
    c.post("/api/admin/clock", json={"jump": 1})
    g = c.post("/api/gate/enter", json={"plate": "BB-002-BB"}).get_json()["result"]
    assert g["open"] and g["spot"] == "B10" and g["diff"] < 0          # Nino came early
    # the yellow truck stands on B10 by mistake: its own spot must be empty, so Nino gets that one
    r = c.post("/api/spot/taken", json={"user_id": 2, "plate": "CC-003-CC"}).get_json()["result"]
    assert (r["from"], r["to"], r["own_spot"]) == ("B10", "D6", True) and r["metres"] <= 10
    c.post("/api/admin/clock", json={"jump": 6})                       # 10:53: the live yard let cars out
    assert c.get("/api/state?role=admin&user_id=1").get_json()["free_for_me"] >= 2
    l = c.post("/api/gate/enter", json={"plate": "LL-006-LL"}).get_json()["result"]
    assert l["open"] and l["after_release"] and "G7" in l["why"]       # Luka still came: a free spot (rule G7)


def test_gate_reports_early_or_late(c):
    """The gate compares the arrival with the promised time (assignment: early / late)."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0], "eta": 20})
    c.post("/api/admin/clock", json={"jump": 25})
    r = c.post("/api/gate/enter", json={"plate": "AA-001-AA"}).get_json()["result"]
    assert r["open"] and r["diff"] == 5


def test_clock_continues_after_restart(c):
    """A restart must not send the demo time back to 09:50 while the database keeps later bookings."""
    c.post("/api/admin/clock", json={"jump": 90})
    before = A.clock.now()
    A.clock.reset()                       # what a fresh server process would do
    A.restore_clock()
    assert A.clock.now() >= before - 1


def test_camera_endpoint_reports_missing_model(c):
    st = c.get("/api/camera/status").get_json()
    assert "ready" in st


def test_barrier_camera_watches_then_opens_once(c, monkeypatch):
    """The gate phone sends every frame with act=false (look only); act=true asks the gate."""
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": 0.99, "top": []}
    monkeypatch.setattr(A.recogniser, "model", object())
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    assert c.get("/gate").status_code == 200
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    look = c.post("/api/camera", json={"image": "x", "act": False}).get_json()
    assert look["gate"] is None and look["driver"] == "გიორგი"
    assert c.get("/api/state?role=admin").get_json()["parked_list"] == [] or all(
        p["plate"] != "AA-001-AA" for p in c.get("/api/state?role=admin").get_json()["parked_list"])
    act = c.post("/api/camera", json={"image": "x", "gate": "enter", "act": True}).get_json()
    assert act["gate"]["open"] is True
    out = c.post("/api/camera", json={"image": "x", "gate": "exit", "act": True}).get_json()
    assert out["gate"]["kind"] == "exit" and out["gate"]["open"] is True


# ---------------- promises (a spot at the arrival time) ----------------

import ml  # noqa: E402
import promises  # noqa: E402


def fill_lot(c):
    """Guests take every spot a student may use (the accessible spot stays for drivers with that status)."""
    for i in range(60):
        r = c.post("/api/guard/register", json={"plate": f"GX-{i:03d}-GX", "name": "g"}).get_json()
        if not r["ok"]:
            break
    s = c.get("/api/state?role=admin&user_id=1").get_json()
    assert s["free_for_me"] == 0


def insert_promise(t, user_id=2, plate="BB-002-BB"):
    """An accepted promise, written directly (to test what happens to it later)."""
    A.conn.execute("INSERT INTO bookings (user_id, plate, created_by, status, created_at, eta_at, base_rate, role, kind,"
                   " promised_at, p_accept, risk, locked_rate) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (user_id, plate, "app", "promise", A.clock.now(), t, 0, "student", "promise", A.clock.now(), .95, .95, 2.0))
    A.conn.commit()


def test_departure_model_learns_lecture_blocks_and_roles():
    m = A.models.stay
    assert m.mae < m.mae_base                       # better than always saying "the usual stay"
    from datetime import datetime
    day = datetime.now().replace(hour=8, minute=50, second=0, microsecond=0).timestamp()
    staff, student = np.median(m.pool(day, "staff")), np.median(m.pool(day, "student"))
    assert staff > student + 120                     # a working day vs. one to three lectures


def test_promise_quote_curve_and_alternative(c):
    q = c.post("/api/promise/quote", json={"user_id": 1, "in": 40}).get_json()["result"]
    assert 0 <= q["p"] <= 1 and len(q["curve"]) > 5 and q["theta"] == promises.THRESHOLD
    assert all(q["curve"][i]["t"] < q["curve"][i + 1]["t"] for i in range(len(q["curve"]) - 1))
    if q["nearest"]:
        assert q["nearest"]["p"] >= q["theta"]


def test_promise_is_given_then_gets_a_spot_15_min_before(c):
    r = c.post("/api/promise", json={"user_id": 1, "in": 40}).get_json()
    assert r["ok"], r
    my = c.get("/api/state?role=admin&user_id=1").get_json()["my"]
    assert my["status"] == "promise" and my["spot_id"] is None
    # one active booking or promise per driver
    assert c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]}).get_json()["error"] == "one_booking"
    c.post("/api/admin/clock", json={"jump": 26})          # 40 - 26 = 14 minutes before the arrival time
    my = c.get("/api/state?role=admin&user_id=1").get_json()["my"]
    assert my["status"] == "hold" and my["spot_id"] and my["converted_at"]
    gate = c.post("/api/gate/enter", json={"plate": "AA-001-AA"}).get_json()["result"]
    assert gate["open"] and gate["spot"] == my["spot_id"]


def test_promise_refused_when_lot_stays_full(c):
    fill_lot(c)
    q = c.post("/api/promise/quote", json={"user_id": 1, "in": 20}).get_json()["result"]
    r = c.post("/api/promise", json={"user_id": 1, "in": 20}).get_json()
    assert (r["ok"] and q["p"] >= q["theta"]) or (not r["ok"] and r["error"] in ("low_chance", "promises_full"))


def test_waiting_promise_takes_a_late_no_show_spot(c):
    fill_lot(c)
    # Luka (unreliable) booked a spot 40 minutes ago and said he would come in 10: almost surely a no-show
    now = A.clock.now()
    spot = A.conn.execute("SELECT b.spot_id FROM bookings b JOIN spots s ON s.id=b.spot_id WHERE b.status='parked'"
                          " AND b.created_by='guard' AND s.type='regular' LIMIT 1").fetchone()[0]
    A.conn.execute("DELETE FROM bookings WHERE spot_id=? AND status='parked'", (spot,))
    A.conn.execute("UPDATE users SET balance=15 WHERE id=6")
    A.conn.commit()
    import parking as P
    P.book(A.conn, now - 40 * 60, 6, spot, 10)
    insert_promise(now + 10 * 60)                           # Nino's promise is due (assigned 15 min before)
    s = c.get("/api/state?role=admin&user_id=2").get_json()
    assert s["my"]["status"] == "promise" and s["holds"][0]["asked"]       # first Luka is asked "are you still coming?"
    assert c.get("/api/state?user_id=6").get_json()["my"]["answer_by"] > now
    c.post("/api/admin/clock", json={"jump": 6})                             # ...and he does not answer
    s = c.get("/api/state?role=admin&user_id=2").get_json()
    assert s["my"]["status"] == "hold" and s["my"]["spot_id"] == spot
    luka = A.conn.execute("SELECT status, hold_cost FROM bookings WHERE user_id=6 ORDER BY id DESC LIMIT 1").fetchone()
    assert luka["status"] == "released" and luka["hold_cost"] > 0
    # Luka still comes: the lot is full, so the gate explains it stays closed (rule G7 needs a free spot)
    r = c.post("/api/gate/enter", json={"plate": "LL-006-LL"}).get_json()["result"]
    assert not r["open"] and r["reason"] == "released"


def test_a_drivers_phone_gets_no_data_about_others(c):
    """The driver view: an anonymous yard, own data, and nothing about other drivers but the demo switcher."""
    c.post("/api/admin/demo", json={})
    c.post("/api/admin/clock", json={"speed": 1})
    s = c.get("/api/state?user_id=2").get_json()
    assert not {"events", "holds", "promises", "arrivals", "parked_list", "revenue"} & set(s)
    assert all("plate" not in x for x in s["spots"])
    assert all(set(u) == {"id", "name", "plate"} for u in s["users"] if u["id"] != 2)
    assert next(u for u in s["users"] if u["id"] == 2)["reliability"]["score"] > 0
    q = c.post("/api/promise/quote", json={"user_id": 2, "hhmm": "11:00"}).get_json()["result"]
    assert set(q["why"]["noshow"]) == {"p"}
    assert "plate" in c.get("/api/state?role=guard").get_json()["spots"][0]


def test_silence_raises_the_no_show_chance():
    import uncertainty
    assert uncertainty.after_silence(.88) == pytest.approx(.947, abs=.001)
    assert uncertainty.after_silence(0) == 0 and uncertainty.after_silence(1) == 1


def test_failed_promise_is_compensated(c):
    fill_lot(c)
    before = [u for u in c.get("/api/state?role=admin").get_json()["users"] if u["id"] == 2][0]["balance"]
    insert_promise(A.clock.now() + 5 * 60)
    c.post("/api/admin/clock", json={"jump": 25})           # past T + 15 minutes with no spot
    s = c.get("/api/state?role=admin&user_id=2").get_json()
    assert s["my"]["status"] == "failed" and s["my"]["compensation"] == promises.COMPENSATION
    after = [u for u in s["users"] if u["id"] == 2][0]["balance"]
    assert after == pytest.approx(before + promises.COMPENSATION)


def test_promise_fixes_the_arrival_hour_price(c):
    import parking as P
    t = A.clock.now() + 3600
    b = {"kind": "promise", "locked_rate": 1.23, "eta_at": t}
    fn = P.booking_price(A.conn, b)
    assert fn(t) == 1.23 and fn(t + 2 * 3600) == P.price_at(A.conn)(t + 2 * 3600)


def test_late_and_leave_time_updates(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0], "eta": 10})
    eta0 = c.get("/api/state?role=admin&user_id=1").get_json()["my"]["eta_at"]
    assert c.post("/api/eta", json={"user_id": 1, "minutes": 15}).get_json()["ok"]
    assert c.get("/api/state?role=admin&user_id=1").get_json()["my"]["eta_at"] == pytest.approx(eta0 + 15 * 60, abs=2)
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    r = c.post("/api/leave", json={"user_id": 1, "in": 90}).get_json()
    assert r["ok"]
    my = c.get("/api/state?role=admin&user_id=1").get_json()["my"]
    assert my["leave_pred"]["declared"] and my["leave_at"]


def test_knowledge_explains_a_refused_promise():
    ok, kb = knowledge.decide_promise(False, True, True, True, True)
    assert not ok and kb.why_not("can_promise") == ["chance_high_enough"]
    assert not knowledge.decide_release(True, False, True, was_asked=False)[0]     # never without asking first
    ok, kb = knowledge.decide_release(True, False, True, was_asked=True)
    assert ok and [r for _, r, _ in kb.why("release_held_spot")] == ["P3"]


def test_nlp_promise_late_and_leave_by_text(c):
    """In the full demo yard Nino writes "11-ზე მოვალ": a promise; then "10 წუთით ვაგვიანებ" moves it."""
    c.post("/api/admin/demo", json={})
    c.post("/api/admin/clock", json={"speed": 1})
    c.post("/api/admin/clock", json={"jump": 12})
    r = c.post("/api/nlp", json={"user_id": 2, "text": "11-ზე მოვალ"}).get_json()
    assert r["reply"] == "nlp_promised" and r["params"]["p"] >= promises.THRESHOLD
    t0 = r["params"]["t"]
    r = c.post("/api/nlp", json={"user_id": 2, "text": "10 წუთით ვაგვიანებ"}).get_json()
    assert r["reply"] == "nlp_late" and r["params"]["t"] == pytest.approx(t0 + 600, abs=1)
    assert c.post("/api/nlp", json={"user_id": 2, "text": "სად არის ჩემი ადგილი"}).get_json()["reply"] == "nlp_status_promise"
    r = c.post("/api/nlp", json={"user_id": 4, "text": "14:00-მდე ვრჩები"}).get_json()     # Ana is parked
    assert r["reply"] == "nlp_leave"
    assert nlp.cross_validate()[0] > 0.6                                                  # honest accuracy on unseen phrases


# ---------------- camera + who is expected (Bayes at the gate) ----------------

def test_camera_fusion_asks_the_guard_instead_of_trusting_a_confident_mistake():
    fuse = uncertainty.fuse_camera
    # a warm lamp makes the expected red car (car2) look like the blue truck (car1), 95% sure
    p = fuse({"car1": .95, "car2": .04, "car3": .005, "none": .005}, {"car2": 1.0})
    assert max(p.values()) < .8
    # an unclear picture of the expected car becomes sure enough
    assert fuse({"car1": .28, "car2": .70, "car3": .01, "none": .01}, {"car2": 1.0})["car2"] >= .8
    # a clear picture of a car nobody expects is still that car (the gate then says "no booking")
    assert fuse({"car1": .99, "car2": .01, "car3": 0, "none": 0}, {"car2": 1.0})["car1"] >= .8
    # an empty lane stays an empty lane
    assert fuse({"car1": .02, "car2": .02, "car3": 0, "none": .96}, {"car1": 1.0})["none"] >= .8


def test_camera_endpoint_reports_picture_and_expectation(c, monkeypatch):
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": .95, "top": [],
            "probs": {"car1": .95, "car2": .04, "car3": .005, "none": .005}}
    monkeypatch.setattr(A.recogniser, "model", object())
    monkeypatch.setattr(A.recogniser, "predict", lambda image: dict(seen, probs=dict(seen["probs"])))
    c.post("/api/book", json={"user_id": 2, "spot_id": free_regular(c)[0]})        # Nino (car2) is expected
    r = c.post("/api/camera", json={"image": "x", "gate": "enter", "act": True}).get_json()
    v = r["vision"]
    assert v["raw_confidence"] == .95 and v["confidence"] < .8 and v["expected"] == ["BB-002-BB"]
    assert not r["gate"]["open"]                                                   # the barrier stays closed
