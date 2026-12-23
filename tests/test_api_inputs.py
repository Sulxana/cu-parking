"""Input-robustness tests: bad requests must never crash the server (no HTTP 500).

    .venv/Scripts/python -m pytest -q tests/test_api_inputs.py

The rule for every POST endpoint: a bad body (empty, missing field, wrong type, unknown id,
absurd number, NaN, broken time, huge or hostile text) is refused with a 4xx JSON answer
{"ok": false, "error": ...} and changes nothing important: no money appears, the clock does
not run backwards, no booking is created. Valid requests keep working.
"""
import json
import math
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_app import A, free_regular  # noqa: E402

LONG = "ა" * 5000
SQL = "'; DROP TABLE users; --"
EMOJI = "დამიჯავშნე 🚗🅿️ ადგილი 😀 \u0000 \u202e"


# ---------------- helpers ----------------

_baseline = {}


def _signature():
    """What a test may have changed: money, bookings, tariffs, spot types, switches, clock speed and position."""
    rows = [tuple(r) for r in A.conn.execute("SELECT k, v FROM settings ORDER BY k") if r[0] != "clock"]
    return snap(), rows, A.clock.speed, round(A.clock.now() - time.time(), -1)


@pytest.fixture()
def c():
    """A client on a fresh demo state. A full reset takes ~2 s, so it is done only when the previous
    test left a trace (refused requests leave none, which is exactly what the tests check)."""
    client = A.app.test_client()
    if not math.isfinite(A.clock.now()) or not math.isfinite(A.clock.speed):    # a test poisoned the clock (a real bug):
        from conftest import FixedDay                                           # heal it so later tests are not hit
        A.clock.restore(FixedDay.now().replace(hour=9, minute=50, second=0, microsecond=0).timestamp(), 1)
    if not _baseline or _signature() != _baseline["sig"]:
        client.post("/api/admin/reset", json={})
        client.post("/api/admin/clock", json={"speed": 1})
        _baseline["sig"] = _signature()
    yield client

def send(c, url, payload=None):
    """POST. payload: dict/list -> JSON, str -> raw body (sent as application/json), None -> empty body."""
    if payload is None:
        return c.post(url)
    if isinstance(payload, str):
        return c.post(url, data=payload, content_type="application/json")
    return c.post(url, json=payload)


def snap():
    """Everything that must not change when a request is refused."""
    q = lambda sql: [tuple(r) for r in A.conn.execute(sql)]
    return {
        "balances": q("SELECT id, balance FROM users ORDER BY id"),
        "bookings": q("SELECT id, user_id, plate, spot_id, status, eta_at, leave_at, hold_cost, park_cost "
                      "FROM bookings ORDER BY id"),
        "tariffs": q("SELECT * FROM tariffs ORDER BY id"),
        "spots": q("SELECT id, type FROM spots ORDER BY id"),
    }


def assert_refused(r):
    assert r.status_code != 500, r.get_data(as_text=True)[:300]
    assert 400 <= r.status_code < 500, (r.status_code, r.get_data(as_text=True)[:300])
    j = r.get_json()
    assert j and j["ok"] is False and j.get("error"), j


def balance(c, uid=1):
    return [u for u in c.get("/api/state?role=admin").get_json()["users"] if u["id"] == uid][0]["balance"]


def raw(**fields):
    """A JSON body that may contain the bare tokens NaN / Infinity (Python's json.dumps writes them)."""
    return json.dumps(fields)


@pytest.fixture()
def no_sim(monkeypatch):
    """Never start the real (CPU-heavy) background simulation from a test; remember the 'days' asked for."""
    calls = []
    monkeypatch.setattr(A, "start_simulation", lambda days=3: calls.append(days))
    return calls



def junk_params():
    """(url, payload) pairs."""
    return [pytest.param(url, payload, id=f"{pid}-{url}") for url in ENDPOINTS for payload, pid in zip(JUNK, JUNK_IDS)]


# ---------------- 1. no endpoint crashes on a junk body ----------------

ENDPOINTS = ["/api/nlp", "/api/book", "/api/cancel", "/api/promise/quote", "/api/promise", "/api/promise/move",
             "/api/eta", "/api/leave", "/api/gate/enter", "/api/gate/exit", "/api/camera", "/api/topup",
             "/api/guard/register", "/api/admin/clock", "/api/admin/spot", "/api/admin/tariffs",
             "/api/admin/dynamic", "/api/admin/live", "/api/admin/sim", "/api/problem", "/api/guard/solved",
             "/api/admin/driver", "/api/admin/driver/remove", "/api/admin/car", "/api/admin/car/remove",
             "/api/admin/guest", "/api/admin/guest/cancel"]
# endpoints for which an empty body is a legitimate request (every field is optional)
ALLOW_EMPTY = {"/api/admin/dynamic", "/api/admin/live", "/api/admin/sim", "/api/admin/clock",
               "/api/admin/tariffs", "/api/nlp"}
JUNK = [None, "", "not json at all", "[1, 2]", "[]", "null", "42", '"text"', "{", {}]
JUNK_IDS = ["nobody", "emptystr", "garbage", "list", "emptylist", "null", "number", "string", "broken", "emptyobj"]


@pytest.mark.parametrize("url, payload", junk_params())
def test_junk_body_is_never_a_500(c, no_sim, camera_ready, url, payload):
    """Whatever the body is (empty, garbage, a JSON list/number/string), the answer is never a 5xx,
    a refusal is JSON {"ok": false}, and nothing changes."""
    before = snap()
    r = send(c, url, payload)
    assert r.status_code < 500, (url, payload, r.get_data(as_text=True)[:200])
    if r.status_code >= 400:
        assert r.get_json()["ok"] is False
    if url not in ALLOW_EMPTY:
        assert_refused(r)
    assert snap() == before


# ---------------- 2. field by field: refused, 4xx JSON, nothing changes ----------------

REFUSED = [
    # (id, url, payload)
    ("book-no-user", "/api/book", {"spot_id": "A1"}),
    ("book-no-spot", "/api/book", {"user_id": 1}),
    ("book-user-text", "/api/book", {"user_id": "abc", "spot_id": "A1"}),
    ("book-user-null", "/api/book", {"user_id": None, "spot_id": "A1"}),
    ("book-unknown-user", "/api/book", {"user_id": 9999, "spot_id": "A1"}),
    ("book-negative-user", "/api/book", {"user_id": -1, "spot_id": "A1"}),
    ("book-unknown-spot", "/api/book", {"user_id": 1, "spot_id": "ZZ99"}),
    ("book-spot-number", "/api/book", {"user_id": 1, "spot_id": 7}),
    ("book-spot-list", "/api/book", {"user_id": 1, "spot_id": ["A1"]}),
    ("book-spot-sql", "/api/book", {"user_id": 1, "spot_id": SQL}),
    ("book-spot-long", "/api/book", {"user_id": 1, "spot_id": LONG}),
    ("book-spot-emoji", "/api/book", {"user_id": 1, "spot_id": EMOJI}),
    ("book-eta-text", "/api/book", {"user_id": 1, "spot_id": "A1", "eta": "soon"}),
    ("book-eta-negative", "/api/book", {"user_id": 1, "spot_id": "A1", "eta": -30}),
    ("book-eta-huge", "/api/book", {"user_id": 1, "spot_id": "A1", "eta": 10 ** 9}),
    ("book-eta-nan", "/api/book", raw(user_id=1, spot_id="A1", eta=float("nan"))),
    ("cancel-no-user", "/api/cancel", {}),
    ("cancel-user-text", "/api/cancel", {"user_id": "x"}),
    ("cancel-unknown-user", "/api/cancel", {"user_id": 9999}),
    ("cancel-nothing-to-cancel", "/api/cancel", {"user_id": 1}),
    ("eta-no-user", "/api/eta", {"minutes": 5}),
    ("eta-unknown-user", "/api/eta", {"user_id": 9999, "minutes": 5}),
    ("eta-minutes-text", "/api/eta", {"user_id": 1, "minutes": "later"}),
    ("eta-minutes-null", "/api/eta", {"user_id": 1, "minutes": None}),
    ("eta-minutes-nan", "/api/eta", raw(user_id=1, minutes=float("nan"))),
    ("eta-minutes-inf", "/api/eta", raw(user_id=1, minutes=float("inf"))),
    ("eta-no-booking", "/api/eta", {"user_id": 1, "minutes": 5}),
    ("leave-no-user", "/api/leave", {"in": 30}),
    ("leave-no-time", "/api/leave", {"user_id": 1}),
    ("leave-time-text", "/api/leave", {"user_id": 1, "in": "soon"}),
    ("leave-hhmm-garbage", "/api/leave", {"user_id": 1, "hhmm": "abc"}),
    ("leave-hhmm-nocolon", "/api/leave", {"user_id": 1, "hhmm": "1430"}),
    ("leave-hhmm-25-99", "/api/leave", {"user_id": 1, "hhmm": "25:99"}),
    ("leave-not-parked", "/api/leave", {"user_id": 1, "in": 30}),
    ("gate-enter-no-plate", "/api/gate/enter", {}),
    ("gate-enter-plate-null", "/api/gate/enter", {"plate": None}),
    ("gate-enter-plate-number", "/api/gate/enter", {"plate": 12345}),
    ("gate-enter-plate-list", "/api/gate/enter", {"plate": ["AA-001-AA"]}),
    ("gate-enter-conf-text", "/api/gate/enter", {"plate": "AA-001-AA", "confidence": "high"}),
    ("gate-exit-no-plate", "/api/gate/exit", {}),
    ("gate-exit-plate-null", "/api/gate/exit", {"plate": None}),
    ("gate-exit-plate-number", "/api/gate/exit", {"plate": 5}),
    ("topup-no-user", "/api/topup", {"amount": 10}),
    ("topup-unknown-user", "/api/topup", {"user_id": 9999, "amount": 10}),
    ("topup-user-text", "/api/topup", {"user_id": "x", "amount": 10}),
    ("topup-amount-text", "/api/topup", {"user_id": 1, "amount": "ten"}),
    ("topup-amount-null", "/api/topup", {"user_id": 1, "amount": None}),
    ("topup-negative", "/api/topup", {"user_id": 1, "amount": -100}),
    ("topup-huge", "/api/topup", {"user_id": 1, "amount": 1e9}),
    ("topup-nan", "/api/topup", raw(user_id=1, amount=float("nan"))),
    ("topup-inf", "/api/topup", raw(user_id=1, amount=float("inf"))),
    ("topup-minus-inf", "/api/topup", raw(user_id=1, amount=float("-inf"))),
    ("topup-list", "/api/topup", {"user_id": 1, "amount": [5]}),
    ("register-no-plate", "/api/guard/register", {"name": "x"}),
    ("register-plate-null", "/api/guard/register", {"plate": None, "name": "x"}),
    ("register-plate-number", "/api/guard/register", {"plate": 123, "name": "x"}),
    ("register-plate-empty", "/api/guard/register", {"plate": "", "name": "x"}),
    ("register-plate-long", "/api/guard/register", {"plate": LONG, "name": "x"}),
    ("register-plate-sql", "/api/guard/register", {"plate": SQL, "name": "x"}),
    ("register-name-long", "/api/guard/register", {"plate": "ZZ-001-ZZ", "name": LONG}),
    ("register-name-number", "/api/guard/register", {"plate": "ZZ-002-ZZ", "name": 5}),
    ("register-unknown-spot", "/api/guard/register", {"plate": "ZZ-003-ZZ", "name": "x", "spot_id": "ZZ99"}),
    ("register-spot-list", "/api/guard/register", {"plate": "ZZ-004-ZZ", "name": "x", "spot_id": ["A1"]}),
    ("quote-no-user", "/api/promise/quote", {"in": 30}),
    ("quote-no-time", "/api/promise/quote", {"user_id": 1}),
    ("quote-unknown-user", "/api/promise/quote", {"user_id": 9999, "in": 30}),
    ("quote-time-text", "/api/promise/quote", {"user_id": 1, "in": "soon"}),
    ("quote-t-text", "/api/promise/quote", {"user_id": 1, "t": "tomorrow"}),
    ("quote-hhmm-garbage", "/api/promise/quote", {"user_id": 1, "hhmm": "abc"}),
    ("quote-hhmm-25-99", "/api/promise/quote", {"user_id": 1, "hhmm": "25:99"}),
    ("quote-hhmm-minus", "/api/promise/quote", {"user_id": 1, "hhmm": "-3:10"}),
    ("quote-hhmm-sql", "/api/promise/quote", {"user_id": 1, "hhmm": SQL}),
    ("quote-hhmm-long", "/api/promise/quote", {"user_id": 1, "hhmm": LONG}),
    ("quote-day-text", "/api/promise/quote", {"user_id": 1, "hhmm": "12:00", "day": "next"}),
    ("quote-in-huge", "/api/promise/quote", {"user_id": 1, "in": 10 ** 9}),
    ("quote-in-nan", "/api/promise/quote", raw(user_id=1, **{"in": float("nan")})),
    ("quote-t-huge", "/api/promise/quote", {"user_id": 1, "t": 1e18}),
    ("promise-no-user", "/api/promise", {"in": 30}),
    ("promise-unknown-user", "/api/promise", {"user_id": 9999, "in": 30}),
    ("promise-time-text", "/api/promise", {"user_id": 1, "in": "soon"}),
    ("promise-no-time", "/api/promise", {"user_id": 1}),
    ("promise-hhmm-25-99", "/api/promise", {"user_id": 1, "hhmm": "25:99"}),
    ("promise-hhmm-emoji", "/api/promise", {"user_id": 1, "hhmm": "😀"}),
    ("promise-in-negative", "/api/promise", {"user_id": 1, "in": -60}),
    ("promise-t-past", "/api/promise", {"user_id": 1, "t": 1000}),
    ("promise-in-huge", "/api/promise", {"user_id": 1, "in": 10 ** 9}),
    ("promise-in-nan", "/api/promise", raw(user_id=1, **{"in": float("nan")})),
    ("move-no-user", "/api/promise/move", {"in": 30}),
    ("move-unknown-user", "/api/promise/move", {"user_id": 9999, "in": 30}),
    ("move-time-text", "/api/promise/move", {"user_id": 1, "in": "soon"}),
    ("move-hhmm-25-99", "/api/promise/move", {"user_id": 1, "hhmm": "25:99"}),
    ("move-no-promise", "/api/promise/move", {"user_id": 1, "in": 30}),
    ("admin-spot-no-type", "/api/admin/spot", {"spot_id": "A1"}),
    ("admin-spot-bad-type", "/api/admin/spot", {"spot_id": "A1", "type": "royal"}),
    ("admin-spot-type-sql", "/api/admin/spot", {"spot_id": "A1", "type": SQL}),
    ("admin-spot-type-list", "/api/admin/spot", {"spot_id": "A1", "type": ["vip"]}),
    ("admin-spot-no-spot", "/api/admin/spot", {"type": "vip"}),
    ("admin-spot-unknown", "/api/admin/spot", {"spot_id": "ZZ99", "type": "vip"}),
    ("admin-spot-sql", "/api/admin/spot", {"spot_id": SQL, "type": "vip"}),
    ("admin-spot-list", "/api/admin/spot", {"spot_id": ["A1"], "type": "vip"}),
    ("admin-spot-long", "/api/admin/spot", {"spot_id": LONG, "type": "vip"}),
    ("tariffs-negative", "/api/admin/tariffs", {"tariffs": [{"id": 1, "price": -1}]}),
    ("tariffs-huge", "/api/admin/tariffs", {"tariffs": [{"id": 1, "price": 1e9}]}),
    ("tariffs-nan", "/api/admin/tariffs", raw(tariffs=[{"id": 1, "price": float("nan")}])),
    ("tariffs-inf", "/api/admin/tariffs", raw(tariffs=[{"id": 1, "price": float("inf")}])),
    ("tariffs-price-text", "/api/admin/tariffs", {"tariffs": [{"id": 1, "price": "cheap"}]}),
    ("tariffs-price-missing", "/api/admin/tariffs", {"tariffs": [{"id": 1}]}),
    ("tariffs-id-missing", "/api/admin/tariffs", {"tariffs": [{"price": 1.0}]}),
    ("tariffs-id-text", "/api/admin/tariffs", {"tariffs": [{"id": "x", "price": 1.0}]}),
    ("tariffs-unknown-id", "/api/admin/tariffs", {"tariffs": [{"id": 9999, "price": 1.0}]}),
    ("tariffs-not-a-list", "/api/admin/tariffs", {"tariffs": "all free"}),
    ("tariffs-item-not-object", "/api/admin/tariffs", {"tariffs": [5, "x"]}),
    ("tariffs-one-bad-among-good", "/api/admin/tariffs", {"tariffs": [{"id": 1, "price": 2.0}, {"id": 2, "price": -5}]}),
    ("clock-speed-zero", "/api/admin/clock", {"speed": 0}),
    ("clock-speed-negative", "/api/admin/clock", {"speed": -5}),
    ("clock-speed-huge", "/api/admin/clock", {"speed": 1e6}),
    ("clock-speed-text", "/api/admin/clock", {"speed": "fast"}),
    ("clock-speed-null", "/api/admin/clock", {"speed": None}),
    ("clock-speed-nan", "/api/admin/clock", raw(speed=float("nan"))),
    ("clock-speed-inf", "/api/admin/clock", raw(speed=float("inf"))),
    ("clock-jump-negative", "/api/admin/clock", {"jump": -1000}),
    ("clock-jump-huge", "/api/admin/clock", {"jump": 100000}),
    ("clock-jump-text", "/api/admin/clock", {"jump": "tomorrow"}),
    ("clock-jump-null", "/api/admin/clock", {"jump": None}),
    ("clock-jump-nan", "/api/admin/clock", raw(jump=float("nan"))),
    ("clock-jump-inf", "/api/admin/clock", raw(jump=float("inf"))),
    ("clock-bad-jump-with-good-speed", "/api/admin/clock", {"speed": 5, "jump": -1000}),
]


@pytest.mark.parametrize("case", [pytest.param(x, id=x[0])
                                  for x in REFUSED])
def test_bad_field_is_refused_and_changes_nothing(c, case):
    """A bad value gives 4xx {"ok": false, "error": ...}; balances, bookings, tariffs and spot types stay
    as they were, and the demo clock neither runs backwards, nor jumps forward, nor changes speed."""
    _, url, payload = case
    before, t0, speed0 = snap(), A.clock.now(), A.clock.speed
    r = send(c, url, payload)
    assert_refused(r)
    assert snap() == before
    assert t0 - 1 <= A.clock.now() < t0 + 120
    assert A.clock.speed == speed0


# ---------------- 3. NLP: free text of any shape ----------------

NLP_TEXTS = [("empty", ""), ("spaces", "   "), ("long", LONG), ("sql", SQL), ("emoji", EMOJI),
             ("georgian", "დამიჯავშნე ადგილი"), ("null-char", "book\u0000a spot"),
             ("html", "<script>alert(1)</script>"),
             ("english", "book me a spot in 10 minutes"), ("rtl", "\u202e\u202e\u202e")]


@pytest.mark.parametrize("text", [t for _, t in NLP_TEXTS], ids=[n for n, _ in NLP_TEXTS])
def test_nlp_any_text_is_answered(c, text):
    """/api/nlp: any text (empty, 5000 chars, SQL, emoji, Georgian, HTML) is answered with 200 and a JSON
    intent and reply; text that is not a request changes nothing."""
    before = snap()
    r = c.post("/api/nlp", json={"text": text, "user_id": 1})
    assert r.status_code == 200, r.get_data(as_text=True)[:200]
    j = r.get_json()
    assert "intent" in j and "reply" in j
    if text in ("", "   ", LONG, SQL, "<script>alert(1)</script>", "\u202e\u202e\u202e"):
        assert snap() == before


NLP_BAD = [
    ("no-user", {"text": "დამიჯავშნე ადგილი"}), ("no-text", {"user_id": 1}),
    ("user-text", {"text": "book", "user_id": "abc"}), ("user-null", {"text": "book", "user_id": None}),
    ("unknown-user", {"text": "book", "user_id": 9999}), ("negative-user", {"text": "book", "user_id": -4}),
    ("text-number", {"text": 12345, "user_id": 1}), ("text-list", {"text": ["book"], "user_id": 1}),
    ("text-object", {"text": {"a": 1}, "user_id": 1}), ("text-null", {"text": None, "user_id": 1}),
    ("user-list", {"text": "book", "user_id": [1]}), ("user-float-text", {"text": "book", "user_id": "1.5"}),
]


@pytest.mark.parametrize("payload", [pytest.param(p, id=n) for n, p in NLP_BAD])
def test_nlp_bad_payload_never_500(c, payload):
    """/api/nlp: a missing or wrongly typed field never crashes; the answer is JSON and nothing changes."""
    before = snap()
    r = c.post("/api/nlp", json=payload)
    assert r.status_code < 500, r.get_data(as_text=True)[:200]
    assert r.get_json() is not None
    assert snap() == before


def test_nlp_digits_only_is_not_a_booking(c):
    """/api/nlp: a text without any words (only digits) is not understood and books nothing."""
    before = snap()
    j = c.post("/api/nlp", json={"text": "1234567890", "user_id": 1}).get_json()
    assert j["reply"] in ("nlp_unknown", "nlp_other") and snap() == before


UNKNOWN_PLATES = [("empty", ""), ("blank", "   "), ("long", LONG), ("sql", SQL), ("emoji", EMOJI)]


@pytest.mark.parametrize("url", ["/api/gate/enter", "/api/gate/exit"])
@pytest.mark.parametrize("plate", [p for _, p in UNKNOWN_PLATES], ids=[n for n, _ in UNKNOWN_PLATES])
def test_gate_strange_plates_keep_the_barrier_closed(c, url, plate):
    """/api/gate/enter|exit: a plate that is empty, 5000 chars, SQL or emoji matches nothing: JSON answer
    with open=false (the normal 'no booking' refusal), the barrier stays closed and nothing changes."""
    before = snap()
    r = c.post(url, json={"plate": plate})
    assert r.status_code < 500, r.get_data(as_text=True)[:200]
    j = r.get_json()
    assert j["ok"] is False or j["result"]["open"] is False
    assert snap() == before


@pytest.mark.parametrize("payload", [{"user_id": 1, "in": -60}, {"user_id": 1, "t": 1000}],
                         ids=["minutes-negative", "timestamp-1970"])
def test_quote_for_a_past_time_is_sane(c, payload):
    """/api/promise/quote: a time in the past is answered with a probability in 0..1 for a future time
    (or refused); it never crashes and never changes anything."""
    before = snap()
    r = c.post("/api/promise/quote", json=payload)
    assert r.status_code < 500
    j = r.get_json()
    assert j["ok"] is False or (0 <= j["result"]["p"] <= 1 and j["result"]["best"]["t"] > A.clock.now())
    assert snap() == before


def test_nlp_unknown_user_cannot_book(c):
    """/api/nlp: a request for a user that does not exist answers ok=false and books nothing."""
    before = snap()
    j = c.post("/api/nlp", json={"text": "დამიჯავშნე ადგილი ახლა", "user_id": 9999}).get_json()
    assert j["ok"] is False
    assert snap() == before


def test_nlp_long_text_is_cut_and_answer_is_small(c):
    """/api/nlp: a 5000-character text is truncated; the answer stays small."""
    j = c.post("/api/nlp", json={"text": "book me a spot now " + "x" * 5000, "user_id": 1}).get_json()
    assert len(json.dumps(j)) < 5000


@pytest.mark.parametrize("text", [
    pytest.param("დამიჯავშნე 25:99-ზე"), pytest.param("book at 99:99"),
    pytest.param("stay until 31:61"),
    "book in 99999999999 minutes", "book in -5 minutes", "late 99999999 minutes"])
def test_nlp_time_garbage_in_text(c, text):
    """/api/nlp: an impossible time inside the text never crashes, never charges money."""
    before = snap()["balances"]
    r = c.post("/api/nlp", json={"text": text, "user_id": 1})
    assert r.status_code == 200, (text, r.get_data(as_text=True)[:200])
    assert snap()["balances"] == before


# ---------------- 4. money ----------------

def test_topup_valid_still_works(c):
    """/api/topup: a normal top-up adds exactly that amount."""
    b0 = balance(c)
    assert c.post("/api/topup", json={"user_id": 1, "amount": 12.5}).get_json()["ok"]
    assert balance(c) == pytest.approx(b0 + 12.5)


def test_topup_default_amount_is_ten(c):
    """/api/topup: the demo button without an amount adds 10."""
    b0 = balance(c)
    assert c.post("/api/topup", json={"user_id": 1}).get_json()["ok"]
    assert balance(c) == pytest.approx(b0 + 10)


@pytest.mark.parametrize("amount", [a for a in (-100, 1e9, 0, -0.01, 1e308, -1e308)])
def test_topup_never_moves_money_for_bad_amounts(c, amount):
    """/api/topup: a negative, zero or absurd amount moves no money."""
    before = snap()["balances"]
    r = c.post("/api/topup", json={"user_id": 1, "amount": amount})
    assert r.status_code < 500
    assert snap()["balances"] == before


def test_balance_stays_finite_after_nan_and_inf_topups(c):
    """No top-up can make a balance NaN or infinite (it would break the whole state API)."""
    for body in ('{"user_id": 1, "amount": NaN}', '{"user_id": 1, "amount": Infinity}',
                 '{"user_id": 1, "amount": -Infinity}'):
        c.post("/api/topup", data=body, content_type="application/json")
    assert math.isfinite(balance(c))
    assert c.get("/api/state?role=admin").status_code == 200


def test_state_survives_every_bad_request(c, no_sim):
    """After a zoo of bad bodies on every endpoint, /api/state still answers and the demo is usable."""
    for url in ENDPOINTS:
        for p in (None, "{", [1], {"user_id": "x", "plate": 5, "amount": "a"}):
            send(c, url, p)
    r = c.get("/api/state?role=admin&user_id=1")
    assert r.status_code == 200 and r.get_json()["users"]


# ---------------- 5. booking, promises, gate: state rules ----------------

def test_refused_booking_creates_no_row(c):
    """/api/book: unknown spot / unknown user create no booking row."""
    n0 = A.conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    for p in ({"user_id": 1, "spot_id": "ZZ99"}, {"user_id": 9999, "spot_id": free_regular(c)[0]}):
        assert c.post("/api/book", json=p).status_code < 500
    assert A.conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == n0


def test_valid_booking_still_works_after_bad_ones(c):
    """The same server keeps serving valid bookings after refused ones."""
    for p in ({"user_id": "x"}, {}, {"user_id": 1, "spot_id": "ZZ99"}):
        c.post("/api/book", json=p)
    assert c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0], "eta": 15}).get_json()["ok"]


def test_booking_eta_as_numeric_string_is_not_a_crash(c):
    """/api/book: eta "20" (a string from a form) is a clean answer, never a 500."""
    r = c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0], "eta": "20"})
    assert r.status_code < 500


def test_gate_enter_unknown_plate_is_a_clean_refusal(c):
    """/api/gate/enter: a plate nobody owns gets a JSON answer with the barrier closed."""
    r = c.post("/api/gate/enter", json={"plate": "ZZ-999-ZZ"})
    assert r.status_code < 500
    j = r.get_json()
    assert (j.get("result") or {}).get("open") is False or j["ok"] is False


def test_gate_plate_is_normalised(c):
    """/api/gate/enter: a lower-case plate with spaces still finds the booking."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    r = c.post("/api/gate/enter", json={"plate": "  aa-001-aa "}).get_json()
    assert r["result"]["open"] is True


def test_double_exit_charges_once(c):
    """/api/gate/exit: leaving twice never charges twice."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    c.post("/api/admin/clock", json={"jump": 30})
    c.post("/api/gate/exit", json={"plate": "AA-001-AA"})
    b1 = balance(c)
    second = c.post("/api/gate/exit", json={"plate": "AA-001-AA"})
    assert second.status_code < 500
    assert (second.get_json().get("result") or {}).get("open") is not True
    assert balance(c) == b1


def test_guard_register_valid_then_duplicate_refused(c):
    """/api/guard/register: a guest is registered once; the same plate again is refused."""
    assert c.post("/api/guard/register", json={"plate": "zz-123-zz", "name": "Guest 😀"}).get_json()["ok"]
    assert_refused(c.post("/api/guard/register", json={"plate": "ZZ-123-ZZ", "name": "x"}))


def test_promise_in_the_past_creates_nothing(c):
    """/api/promise: an arrival time in the past never creates a promise."""
    for p in ({"user_id": 1, "in": -30}, {"user_id": 1, "t": A.clock.now() - 3600}):
        r = c.post("/api/promise", json=p)
        assert r.status_code < 500
        assert r.get_json()["ok"] is False
    assert c.get("/api/state?role=admin&user_id=1").get_json()["my"] is None


def test_promise_valid_still_works_after_bad_ones(c):
    """/api/promise: a normal promise is still given after bad requests."""
    c.post("/api/promise", json={"user_id": 1, "hhmm": "25:99"})
    c.post("/api/promise", json={"user_id": 1, "in": "soon"})
    assert c.post("/api/promise", json={"user_id": 1, "in": 40}).get_json()["ok"]


def test_eta_minutes_are_clamped(c):
    """/api/eta: 'I am N minutes late' is clamped to 1..120: the arrival never moves into the past."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0], "eta": 20})
    r = c.post("/api/eta", json={"user_id": 1, "minutes": -500}).get_json()
    assert r["ok"] is False or r["result"]["eta"] >= A.clock.now()


def test_leave_time_bounds(c):
    """/api/leave: a parked driver may declare a leave time in (now, now+16h]; past or far future is refused."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    for p in ({"user_id": 1, "in": -10}, {"user_id": 1, "in": 5000}, {"user_id": 1, "t": 1000}):
        assert_refused(c.post("/api/leave", json=p))
    assert c.post("/api/leave", json={"user_id": 1, "in": 90}).get_json()["ok"]


def test_junk_cancel_does_not_cancel_a_real_hold(c):
    """/api/cancel: junk requests in between leave the real hold alone; the real cancel still works."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/cancel", json={"user_id": "x"})
    c.post("/api/cancel", json={"user_id": 9999})
    assert c.get("/api/state?role=admin&user_id=1").get_json()["my"]["status"] == "hold"
    assert c.post("/api/cancel", json={"user_id": 1}).get_json()["ok"]


# ---------------- 6. camera ----------------

@pytest.fixture()
def camera_ready(monkeypatch):
    """The recogniser pretends its model is loaded (predict is the real one unless a test replaces it)."""
    monkeypatch.setattr(A.recogniser, "model", object())


BAD_IMAGES = [("null", None), ("empty", ""), ("x", "x"), ("notb64", "not base64 !!"),
              ("tiny-png", "data:image/png;base64,AAAA"), ("data-empty", "data:,"), ("long", LONG), ("sql", SQL),
              ("emoji", EMOJI), ("number", 12345), ("list", ["a"]), ("object", {"a": 1}),
              ("truncated-jpeg", "data:image/jpeg;base64," + "A" * 40)]


@pytest.mark.parametrize("image", [i for _, i in BAD_IMAGES], ids=[n for n, _ in BAD_IMAGES])
def test_camera_broken_image_is_refused(c, camera_ready, image):
    """/api/camera: a broken or foreign image is refused with 400 {"ok": false, "error": "bad_image"};
    no gate opens, nothing changes."""
    before = snap()
    r = c.post("/api/camera", json={"image": image, "act": True})
    assert_refused(r)
    assert snap() == before


def test_camera_missing_image_field(c, camera_ready):
    """/api/camera: a body without 'image' is a 4xx JSON error."""
    assert_refused(c.post("/api/camera", json={"act": True}))
    assert_refused(c.post("/api/camera", json={}))


def test_camera_model_not_ready_is_503(c, monkeypatch):
    """/api/camera: while the model is not loaded the answer is a JSON 503, not a crash."""
    monkeypatch.setattr(A.recogniser, "model", None)
    r = c.post("/api/camera", json={"image": "x"})
    assert r.status_code == 503 and r.get_json()["ok"] is False


@pytest.mark.parametrize("gate", [None, "sideways", 5, SQL, LONG, ["exit"]])
def test_camera_unknown_gate_value(c, camera_ready, monkeypatch, gate):
    """/api/camera: an unknown 'gate' value never crashes."""
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": 0.99, "top": []}
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    r = c.post("/api/camera", json={"image": "x", "gate": gate, "act": True})
    assert r.status_code < 500, r.get_data(as_text=True)[:200]


def test_camera_low_confidence_exit_does_not_charge(c, camera_ready, monkeypatch):
    """/api/camera: an uncertain exit reading asks for confirmation and charges nothing."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    before = snap()
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": 0.2, "top": []}
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    j = c.post("/api/camera", json={"image": "x", "gate": "exit", "act": True}).get_json()
    assert j["gate"]["open"] is False
    assert snap() == before


def test_camera_nan_confidence_does_not_open_the_gate(c, camera_ready, monkeypatch):
    """/api/camera: a NaN confidence is not 'sure': the gate stays closed."""
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    seen = {"label": "car1", "plate": "AA-001-AA", "confidence": float("nan"), "top": []}
    monkeypatch.setattr(A.recogniser, "predict", lambda image: seen)
    r = c.post("/api/camera", json={"image": "x", "gate": "enter", "act": True})
    assert r.status_code < 500
    assert r.get_json()["gate"]["open"] is False


def test_camera_predict_exception_is_bad_image(c, camera_ready, monkeypatch):
    """/api/camera: any exception inside the recogniser becomes 400 bad_image."""
    def boom(image):
        raise ValueError("cannot identify image file")
    monkeypatch.setattr(A.recogniser, "predict", boom)
    r = c.post("/api/camera", json={"image": "x"})
    assert r.status_code == 400 and r.get_json()["error"] == "bad_image"


# ---------------- 7. admin: clock, spots, tariffs, switches, simulation ----------------

def test_clock_valid_speed_and_jump_work(c):
    """/api/admin/clock: speed 60 and a jump of +30 minutes are applied."""
    t0 = A.clock.now()
    assert c.post("/api/admin/clock", json={"speed": 60, "jump": 30}).get_json()["ok"]
    assert A.clock.speed == 60 and A.clock.now() >= t0 + 30 * 60
    c.post("/api/admin/clock", json={"speed": 1})


def test_clock_string_number_is_clean(c):
    """/api/admin/clock: "5" from a form field is applied or refused, never a 500."""
    assert c.post("/api/admin/clock", json={"speed": "5"}).status_code < 500
    c.post("/api/admin/clock", json={"speed": 1})


def test_clock_refusal_is_all_or_nothing(c):
    """/api/admin/clock: a bad speed together with a valid jump is refused as a whole (no half change)."""
    t0 = A.clock.now()
    assert_refused(c.post("/api/admin/clock", json={"speed": -5, "jump": 10}))
    assert A.clock.now() < t0 + 60 and A.clock.speed == 1


def test_clock_speed_zero_never_freezes_time(c):
    """/api/admin/clock: speed 0 would freeze every hold timer forever; it is refused and time still runs."""
    assert_refused(c.post("/api/admin/clock", json={"speed": 0}))
    t0 = A.clock.now()
    time.sleep(0.05)
    assert A.clock.now() > t0


def test_admin_spot_valid_change(c):
    """/api/admin/spot: a valid change is applied."""
    spot = free_regular(c)[0]
    assert c.post("/api/admin/spot", json={"spot_id": spot, "type": "vip"}).get_json()["ok"]
    assert dict(snap()["spots"])[spot] == "vip"


def test_admin_spot_under_a_booking_does_not_break_state(c):
    """/api/admin/spot: re-typing an occupied spot never crashes the state API."""
    spot = free_regular(c)[0]
    c.post("/api/book", json={"user_id": 1, "spot_id": spot})
    assert c.post("/api/admin/spot", json={"spot_id": spot, "type": "disabled"}).status_code < 500
    assert c.get("/api/state?role=admin&user_id=1").status_code == 200


def test_tariffs_valid_update(c):
    """/api/admin/tariffs: a valid table is applied and the state is rebuilt."""
    t = c.get("/api/state?role=admin").get_json()["tariffs"]
    new = [{"id": x["id"], "price": 1.25} for x in t]
    assert c.post("/api/admin/tariffs", json={"tariffs": new}).get_json()["ok"]
    assert {r[3] for r in snap()["tariffs"]} == {1.25}
    assert c.get("/api/state?role=admin").status_code == 200


def test_tariffs_refusal_is_atomic(c):
    """/api/admin/tariffs: one bad price among good ones changes none of them."""
    t = c.get("/api/state?role=admin").get_json()["tariffs"]
    before = snap()["tariffs"]
    bad = [{"id": x["id"], "price": 2.0} for x in t[:-1]] + [{"id": t[-1]["id"], "price": 999}]
    assert_refused(c.post("/api/admin/tariffs", json={"tariffs": bad}))
    assert snap()["tariffs"] == before


@pytest.mark.parametrize("url", ["/api/admin/live", "/api/admin/dynamic"])
@pytest.mark.parametrize("on", [True, False, 1, 0, "yes", None, [], {"a": 1}, "😀", LONG])
def test_switches_accept_any_value_without_crashing(c, url, on):
    """/api/admin/live and /dynamic: any 'on' value gives a JSON answer and the state still loads."""
    assert c.post(url, json={"on": on}).status_code < 500
    assert c.get("/api/state?role=admin").status_code == 200
    c.post(url, json={"on": False})


SIM_DAYS = [("text", "abc"), ("null", None), ("negative", -1), ("zero", 0), ("million", 10 ** 6), ("1e9", 1e9),
            ("list", [3]), ("nan", float("nan"))]


@pytest.mark.parametrize("days", [pytest.param(d, id=n) for n, d in SIM_DAYS])
def test_sim_days_are_validated(c, no_sim, days):
    """/api/admin/sim: 'days' must be a small positive whole number; anything else is refused and a
    million-day simulation is never started in the background."""
    r = c.post("/api/admin/sim", data=json.dumps({"days": days}), content_type="application/json")
    assert_refused(r)
    assert no_sim == []


def test_sim_valid_request_starts_one_run(c, no_sim):
    """/api/admin/sim: a normal request is accepted and starts the simulation with that many days."""
    assert c.post("/api/admin/sim", json={"days": 2}).get_json()["ok"]
    assert no_sim == [2]


def test_sim_default_is_eight_days(c, no_sim):
    """/api/admin/sim: no body -> the default of 8 days."""
    assert c.post("/api/admin/sim").get_json()["ok"]
    assert no_sim == [8]
