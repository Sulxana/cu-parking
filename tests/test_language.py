"""What drivers really type: Georgian in Latin letters, "the barrier does not open", "I have a lecture at 12:10",
"I will come in an hour"."""
from datetime import datetime

import pytest

from test_app import A, c, nlp  # noqa: F401  (test_app sets up a temporary database first)
from test_promises_edge import my, quiet_yard, say

P = A.parser


@pytest.mark.parametrize("latin,intent,georgian", [
    ("dajavshna minda", "book", "დაჯავშნა მინდა"), ("adgili minda xval 10-ze", "book", "ადგილი მინდა ხვალ 10-ზე"),
    ("damijavshne ghobestan 20 wutshi", "book", "დამიჯავშნე ღობესთან 20 წუთში"), ("naxevar saatshi moval", "book", "ნახევარ საათში მოვალ"),
    ("gaauqme javshani", "cancel", "გააუქმე ჯავშანი"), ("vagvianeb 10 tsutit", "late", "ვაგვიანებ 10 წუთით"),
    ("ra girs saati", "price", "რა ღირს საათი"), ("sad dgas chemi manqana", "status", "სად დგას ჩემი მანქანა"),
    ("aris tavisupali adgili?", "free", "არის თავისუფალი ადგილი?"), ("14:00-mde vrchebi", "leave", "14:00-მდე ვრჩები"),
    ("gamarjoba", "other", "გამარჯობა")])
def test_georgian_in_latin_letters(latin, intent, georgian):
    text = P.georgian(latin)
    assert text == georgian and P.intent(text)[0] == intent and P.sure(text)


def test_english_and_georgian_stay_as_they_are():
    phrases = [t for examples in nlp.EXAMPLES.values() for t in examples]
    more = ["Where can I leave my car?", "reserve D4 for 30 minutes", "I am at the gate", "B3", "AA-001-AA", "no", "near the door please",
            "დამიჯავშნე B3", "20", ""]
    assert [t for t in phrases + more if P.georgian(t) != t] == []


@pytest.mark.parametrize("text", ["შლაგბაუმი არ იღება", "shlagbaumi ar igeba", "ჭიშკარი არ გაიღო", "ფული ზედმეტი ჩამომეჭრა",
                                  "puli zedmeti chamomechra", "პრობლემა მაქვს", "დაცვა დამიძახე", "the barrier won't open", "I was charged twice"])
def test_a_problem_calls_the_guard(c, text):  # noqa: F811
    """No answer of the app helps here: the guard sees who, where and what, and nothing is cancelled or booked."""
    spot = guest_free(c)
    c.post("/api/book", json={"user_id": 1, "spot_id": spot})
    r = say(c, 1, text)
    assert r["ok"] and r["reply"] == "nlp_problem" and my(c, 1)["status"] == "hold"
    call, = c.get("/api/state?role=guard").get_json()["calls"]
    assert (call["name"], call["plate"], call["spot"], call["text"]) == ("ჟიური N1", "AA-001-AA", spot, text)
    assert "calls" not in c.get("/api/state?user_id=2").get_json()                      # not the other drivers' business
    assert c.get("/api/state?user_id=1").get_json()["my_call"] and not c.get("/api/state?user_id=2").get_json()["my_call"]
    assert c.post("/api/guard/solved", json={"id": call["id"]}).get_json()["ok"]
    assert c.get("/api/state?role=guard").get_json()["calls"] == [] and not c.get("/api/state?user_id=1").get_json()["my_call"]


def guest_free(c):  # noqa: F811
    return next(x["id"] for x in c.get("/api/state?role=admin").get_json()["spots"] if x["status"] == "free" and x["type"] == "regular")


@pytest.mark.parametrize("text", ["ჭიშკართან ახლოს ადგილი არ მინდა", "help me find a spot", "დამეხმარე ადგილის პოვნაში", "სად არის ჩემი ადგილი",
                                  "გააუქმე ჯავშანი", "book me a spot near the gate", "არ მინდა ღობესთან"])
def test_an_ordinary_request_calls_nobody(text):
    assert not nlp.problem(text)


def test_one_open_call_per_driver_and_the_driver_can_take_it_back(c):  # noqa: F811
    c.post("/api/problem", json={"user_id": 3})
    c.post("/api/problem", json={"user_id": 3, "text": "<b>გადამიკეტეს</b>"})
    calls = c.get("/api/state?role=guard").get_json()["calls"]
    assert [x["text"] for x in calls] == ["<b>გადამიკეტეს</b>"] and calls[0]["spot"] is None
    assert c.post("/api/problem", json={"user_id": 3, "done": True}).get_json()["ok"]
    assert c.get("/api/state?role=guard").get_json()["calls"] == []
    assert c.post("/api/problem", json={"user_id": 99}).get_json()["error"] == "not_found"
    assert c.post("/api/problem", json={"user_id": 3, "text": 5}).get_json()["error"] == "bad_input"
    assert not c.post("/api/guard/solved", json={"id": calls[0]["id"]}).get_json()["ok"]        # already closed


def test_an_hour_ahead_is_a_promise_not_a_hold_that_ends_on_arrival(c):  # noqa: F811
    """A held spot is lost after 60 minutes, so "in an hour" must not hold one now: it would end at the arrival."""
    quiet_yard(free=3)
    r = say(c, 1, "ერთ საათში მოვალ")
    assert r["reply"] == "nlp_promised" and my(c, 1)["status"] == "promise"
    r = say(c, 2, "45 წუთში მოვალ, ადგილი დამიჯავშნე")
    assert r["reply"] == "nlp_booked" and my(c, 2)["status"] == "hold"          # 15 minutes to spare
    assert c.post("/api/book", json={"user_id": 4, "spot_id": "A1", "eta": 60}).get_json()["error"] == "bad_input"


def test_a_lecture_starts_later_than_the_car_arrives(c):  # noqa: F811
    """"I have a lecture at 12:10": the spot is promised for 11:55, and the answer says why."""
    quiet_yard(free=3)
    hm = lambda ts: datetime.fromtimestamp(ts).strftime("%H:%M")
    r = say(c, 1, "ლექცია 12:10-ზე მაქვს, ადგილი მინდა")
    assert r["reply"] == "nlp_promised" and hm(r["params"]["t"]) == "11:55" and hm(r["lecture"]) == "12:10" and r["before"] == 15
    r = say(c, 2, "lekcia maqvs 10:20-ze adgili minda")                         # soon: a spot now, there by 10:05
    assert r["reply"] == "nlp_booked" and r["params"]["eta"] == 15
    r = say(c, 4, "ლექცია 5 წუთში მეწყება, ადგილი მინდა")                         # too late for that: a spot now, no invented time
    assert r["reply"] == "nlp_booked" and r["params"]["eta"] is None


def test_after_the_lecture_is_no_arrival_time():
    assert nlp.lecture("გამოცდა მაქვს 10-ზე") and nlp.lecture("my class starts at 10:35")
    assert not nlp.lecture("ლექციის მერე წავალ") and not nlp.lecture("ლექცია 12:00-ზე მთავრდება") and not nlp.lecture("11-ზე მოვალ")
