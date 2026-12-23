"""The assistant on sentences it never saw, on the details of a sentence, and on what it does with them.

    .venv/Scripts/python -m pytest -q tests/test_nlp.py
"""
from datetime import datetime

import pytest

from test_app import A, c, insert_promise, nlp  # noqa: F401  (first: it sets up the test database)
from test_promises_edge import active, my, quiet_yard, say

import evaluate_nlp
from nlp_test_set import SENTENCES, SLOTS, SLOTS_LATER, split

P = nlp.Parser()
plain = nlp._plain
TEN_TWENTY = datetime(2026, 12, 24, 10, 20).timestamp()                                     # a Thursday


def read(text):
    r = P.read(text)
    return r["intent"], r["act"]


# ---- how well it understands ----
def test_no_test_sentence_is_among_the_examples():
    taught = {plain(t) for e in nlp.EXAMPLES.values() for t in e}
    dev, test = split()
    assert len(dev) + len(test) == sum(len([s for line in e.split("\n") for s in line.split("|") if s.strip()]) for e in SENTENCES.values()) and not {t for t, _ in dev} & {t for t, _ in test}
    assert [t for t, _ in dev + test if plain(t) in taught] == []


def test_no_example_has_two_meanings():
    seen = {}
    for intent, examples in nlp.EXAMPLES.items():
        for t in examples:
            assert seen.setdefault(plain(t), intent) == intent, t


def test_unseen_sentences_are_understood_and_mistakes_are_rare():
    m = evaluate_nlp.measure(P, split()[1])
    assert m["best guess right"] > .88 and m["right"] > .75 and m["wrong"] < .06


@pytest.mark.parametrize("text,want", SLOTS + SLOTS_LATER, ids=lambda x: x if isinstance(x, str) else "")
def test_the_details_of_a_sentence(text, want):
    assert evaluate_nlp.slot_errors([(P.georgian(text), want)]) == []


@pytest.mark.parametrize("text,want", [
    ("30.12-ზე 10 საათზე", {"clock": "10:00", "day": 6}), ("25.12 at 11", {"clock": "11:00", "day": 1}), ("10.30-ზე", {"clock": "10:30", "day": None}),
    ("10.12-ზე მოვალ", {"clock": "10:12"}), ("მოვალ 1030ზე", {"clock": "10:30"}), ("100 საათში მოვალ", {"eta": 6000}), ("ბ5 დამიჯავშნე", {"spot": "B5"}),
    ("book me a place in zone d", {"zone": "D"}), ("not in zone B please", {"avoid_zone": "B"}), ("24:00-ზე", {"bad_time": True}),
    ("31 თებერვალს 10-ზე", {"bad_time": True, "at": None}), ("", {}), ("🚗🚗", {"at": None, "eta": None})])
def test_unusual_details(text, want):
    assert evaluate_nlp.slot_errors([(text, want)]) == []


# ---- "not" ----
@pytest.mark.parametrize("text", ["არ მინდა ადგილი", "ადგილი აღარ მჭირდება", "11-ზე ვერ მოვალ", "არ დამიჯავშნო", "I don't need a spot today", "won't come at 11"])
def test_not_wanting_a_spot_never_books_one(c, text):  # noqa: F811
    assert read(text)[0] == "cancel"
    r = say(c, 1, text)
    assert not my(c, 1) or my(c, 1)["status"] not in ("hold", "promise")
    assert r["reply"] == "e_no_hold"


@pytest.mark.parametrize("text", ["არ გააუქმო ჩემი ჯავშანი", "ნუ გააუქმებ", "არ გამიუქმო", "don't cancel my booking"])
def test_do_not_cancel_is_not_cancel(text):
    assert read(text) == ("status", True)


@pytest.mark.parametrize("text", ["არ მინდა ღობესთან, სხვაგან დამიჯავშნე", "არ მინდა დაგვიანება, დამიჯავშნე", "ხომ არ დამიჯავშნი ადგილს?", "არ მინდა ღობესთან"])
def test_another_not_is_still_a_request(text):
    assert read(text)[0] == "book"


def test_a_corrected_time_replaces_the_first_one():
    assert nlp.corrected("11-ზე ვერ მოვალ, 12-ზე მოვალ") == "12-ზე მოვალ"
    assert nlp.corrected("11-ზე ვერ მოვალ") == "11-ზე ვერ მოვალ"
    r = P.read("I can't come at 11, book me at 12")
    assert r["intent"] == "book" and datetime.fromtimestamp(nlp.slots(r["text"], TEN_TWENTY)["at"]).hour == 12


@pytest.mark.parametrize("text", ["somebody took my spot", "someone stole my parking spot", "სხვისი მანქანა დგას ჩემს ადგილზე", "ჩემს ადგილზე სხვა დგას"])
def test_a_taken_spot(text):
    assert read(text) == ("taken", True)


@pytest.mark.parametrize("text", ["", " ", "12345", "🚗🚗", "...", "<script>alert(1)</script>", "DROP TABLE users;", "ა" * 5000, "ДАЙ", None, 5, ["a"], {"a": 1}])
def test_nonsense_changes_nothing_and_breaks_nothing(c, text):  # noqa: F811
    before = [tuple(r) for r in A.conn.execute("SELECT id, status FROM bookings ORDER BY id")]
    r = c.post("/api/nlp", json={"user_id": 1, "text": text})
    assert r.status_code < 500
    assert [tuple(r) for r in A.conn.execute("SELECT id, status FROM bookings ORDER BY id")] == before


# ---- what it does ----
def at(minutes):
    return datetime.fromtimestamp(A.clock.now() + minutes * 60)


def test_a_full_zone_offers_another_spot_and_books_it_only_after_a_yes(c):  # noqa: F811
    quiet_yard(free=3)
    free = {s["id"] for s in c.get("/api/state?role=admin&user_id=1").get_json()["spots"] if s["status"] == "free"}
    full = next(z for z in "ABDEFG" if z not in {s[0] for s in free})
    r = say(c, 1, f"book a spot in zone {full}")
    assert not r["ok"] and r["reply"] == "nlp_other_spot" and r["confirm"] == "spot"
    assert r["params"]["want"] == full and r["params"]["spot"] in free and active("AA-001-AA") == []
    assert c.post("/api/book", json={"user_id": 1, "spot_id": r["params"]["spot"], "eta": r["params"]["eta"]}).get_json()["ok"]


def test_a_taken_spot_that_was_asked_for_by_name(c):  # noqa: F811
    quiet_yard(free=3)
    busy = next(s["id"] for s in c.get("/api/state?role=admin").get_json()["spots"] if s["status"] == "parked")
    r = say(c, 1, f"დამიჯავშნე {busy}")
    assert r["reply"] == "nlp_other_spot" and r["params"]["want"] == busy and active("AA-001-AA") == []


def test_prices_for_the_time_that_was_asked_about(c):  # noqa: F811
    price = A.parking.price_at(A.conn)
    r = say(c, 1, "რა ღირს ხვალ 12-ზე?")
    assert r["reply"] == "nlp_price_at" and r["params"]["m"] == round(price(r["params"]["t"]), 2)
    assert datetime.fromtimestamp(r["params"]["t"]).hour == 12 and datetime.fromtimestamp(r["params"]["t"]).date() > at(0).date()
    r = say(c, 1, "რა დაჯდება 2 საათით დგომა?")
    assert r["reply"] == "nlp_price_for" and r["params"]["d"] == 120
    assert r["params"]["m"] == round(A.pricing.park_cost(price, r["params"]["t"], r["params"]["t"] + 7200), 2)
    r = say(c, 1, "როდის არის ყველაზე იაფი ხვალ?")
    assert r["reply"] == "nlp_price_day" and r["params"]["a"] <= r["params"]["b"]
    assert say(c, 1, "რა ღირს საათი")["reply"] == "nlp_price"


def test_free_spots_of_one_zone_and_of_a_later_time(c):  # noqa: F811
    quiet_yard(free=3)
    spots = [s for s in c.get("/api/state?role=admin").get_json()["spots"] if s["status"] == "free"]
    zone = spots[0]["zone"]
    r = say(c, 1, f"how many free spots in zone {zone}?")
    assert r["reply"] == "nlp_free_zone" and r["params"] == {"n": sum(s["zone"] == zone for s in spots), "zone": zone, "all": 3}
    when = at(150)
    r = say(c, 1, f"იქნება თავისუფალი ადგილი {when:%H:%M}-ზე?")
    assert r["reply"] == "nlp_chance" and r["confirm"] == "promise_alt" and active("AA-001-AA") == []


def test_another_time_moves_the_promise_after_a_yes(c):  # noqa: F811
    quiet_yard(free=2)
    insert_promise(A.clock.now() + 90 * 60)
    old = active("BB-002-BB")[0]["eta_at"]
    r = say(c, 2, f"{at(150):%H:%M}-ზე მოვალ")
    assert r["reply"] == "nlp_move" and r["confirm"] == "promise_move" and active("BB-002-BB")[0]["eta_at"] == old
    assert c.post("/api/promise/move", json={"user_id": 2, "t": r["params"]["alt_t"]}).get_json()["ok"]
    row, = active("BB-002-BB")
    assert row["eta_at"] == r["params"]["alt_t"]


def test_another_time_moves_the_booking(c):  # noqa: F811
    quiet_yard(free=2)
    spot = next(s["id"] for s in c.get("/api/state?role=admin").get_json()["spots"] if s["status"] == "free")
    assert c.post("/api/book", json={"user_id": 1, "spot_id": spot, "eta": 10}).get_json()["ok"]
    r = say(c, 1, "30 წუთში მოვალ")
    assert r["reply"] == "nlp_late" and abs(r["params"]["t"] - A.clock.now() - 1800) < 90
    assert say(c, 1, "5 წუთში მოვალ")["reply"] == "nlp_status_hold"                          # earlier: the spot is kept anyway
    assert say(c, 1, "დამიჯავშნე კიდევ ერთი ადგილი")["reply"] == "e_one_booking"
    row, = active("AA-001-AA")
    assert row["spot_id"] == spot


def test_how_long_late_or_when_there(c):  # noqa: F811
    quiet_yard(free=2)
    spot = next(s["id"] for s in c.get("/api/state?role=admin").get_json()["spots"] if s["status"] == "free")
    c.post("/api/book", json={"user_id": 1, "spot_id": spot, "eta": 10})
    eta = active("AA-001-AA")[0]["eta_at"]
    r = say(c, 1, "15 წუთით ვაგვიანებ")                                                       # added to the booked time
    assert r["reply"] == "nlp_late" and r["params"]["t"] == eta + 900
    r = say(c, 1, "ვაგვიანებ, 40 წუთში მანდ ვარ")                                              # a moment, counted from now
    assert r["reply"] == "nlp_late" and abs(r["params"]["t"] - A.clock.now() - 2400) < 90


@pytest.mark.parametrize("text", ["ორშაბათს 10-ზე ადგილი მინდა", "28 დეკემბერს 10-ზე დამიჯავშნე", "ორშაბათს ადგილი მინდა", "100 საათში მოვალ"])
def test_further_than_promises_can_see(c, text):  # noqa: F811
    assert say(c, 1, text)["reply"] == "e_too_far" and active("AA-001-AA") == []


def test_a_time_that_has_passed_today_is_said(c):  # noqa: F811
    if at(0).hour < 2:
        pytest.skip("just after midnight no earlier hour of the day exists")
    r = say(c, 1, f"დამიჯავშნე დღეს {at(-65):%H:%M}-ზე")
    assert r["reply"] == "nlp_passed" and active("AA-001-AA") == []


def test_status_of_a_parked_car_says_what_is_to_pay(c):  # noqa: F811
    A.conn.execute("DELETE FROM bookings WHERE status IN ('hold','parked')")
    since = A.clock.now() - 3600
    A.conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, arrived_at, base_rate, role)"
                   " VALUES (1,'AA-001-AA','B1','app','parked',?,?,0,'student')", (since, since))
    A.conn.commit()
    r = say(c, 1, "სად დგას ჩემი მანქანა")
    assert r["reply"] == "nlp_status_parked" and r["params"]["spot"] == "B1" and r["params"]["m"] > 0
