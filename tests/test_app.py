"""Automated tests: run before the defense to make sure nothing broke.

    .venv/Scripts/python -m pytest -q tests

Each test starts from a fresh demo database (a temporary file).
"""
import os
import sys
import tempfile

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
    s = c.get("/api/state").get_json()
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
    me = [u for u in c.get("/api/state").get_json()["users"] if u["id"] == 1][0]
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


def test_cancel_within_one_minute_is_free(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/cancel", json={"user_id": 1})
    my = c.get("/api/state?user_id=1").get_json()["my"]
    assert my["status"] == "cancelled" and my["hold_cost"] == 0


def test_cancel_after_one_minute_is_paid_and_not_counted(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/admin/clock", json={"jump": 1.5})
    c.post("/api/cancel", json={"user_id": 1})
    s = c.get("/api/state?user_id=1").get_json()
    assert s["my"]["hold_cost"] > 0 and s["cancels"] == {"left": 2, "until": None}


def test_two_free_cancels_then_half_hour_pause(c):
    spot = free_regular(c)[0]
    book = lambda uid=1: c.post("/api/book", json={"user_id": uid, "spot_id": spot}).get_json()
    for left in (1, 0):
        assert book()["ok"]
        c.post("/api/cancel", json={"user_id": 1})
        assert c.get("/api/state?user_id=1").get_json()["cancels"]["left"] == left
    r = book()
    assert r["error"] == "cancel_pause" and r["missing"] == ["no_cancel_pause"]
    assert book(2)["ok"]                          # other drivers are not affected
    c.post("/api/cancel", json={"user_id": 2})
    c.post("/api/admin/clock", json={"jump": 29})
    assert book()["error"] == "cancel_pause"
    c.post("/api/admin/clock", json={"jump": 1.1})
    assert c.get("/api/state?user_id=1").get_json()["cancels"] == {"left": 2, "until": None}
    assert book()["ok"]


def test_hold_expires_after_60_minutes(c):
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/admin/clock", json={"jump": 61})
    assert c.get("/api/state?user_id=1").get_json()["my"]["status"] == "expired"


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
    assert c.get("/api/state").get_json()["parked_list"] == [] or all(
        p["plate"] != "AA-001-AA" for p in c.get("/api/state").get_json()["parked_list"])
    act = c.post("/api/camera", json={"image": "x", "gate": "enter", "act": True}).get_json()
    assert act["gate"]["open"] is True
    out = c.post("/api/camera", json={"image": "x", "gate": "exit", "act": True}).get_json()
    assert out["gate"]["kind"] == "exit" and out["gate"]["open"] is True


def test_arduino_gets_open_command_only_when_gate_opens(c, monkeypatch):
    """USB Arduino: the server writes 'OPEN ENTER' / 'OPEN EXIT' when the rules open the gate."""
    sent = []

    class FakeSerial:
        def write(self, data): sent.append(data.decode())
        def flush(self): pass

    monkeypatch.setattr(A.barrier, "dev", FakeSerial())
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": 0.99, "top": []}
    monkeypatch.setattr(A.recogniser, "model", object())
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    no = c.post("/api/camera", json={"image": "x", "gate": "enter", "act": True}).get_json()
    assert no["gate"]["open"] is False and sent == []          # no booking: arm stays down
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/camera", json={"image": "x", "gate": "enter", "act": True})
    c.post("/api/gate/exit", json={"plate": "AA-001-AA"})
    assert sent == ["OPEN ENTER\n", "OPEN EXIT\n"]
    assert c.post("/api/barrier/test", json={"gate": "exit"}).get_json()["ok"] is True
    assert c.get("/api/barrier").get_json()["last"]["cmd"] == "EXIT"
