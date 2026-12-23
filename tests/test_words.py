"""Times said in words, the walking routes around parked cars, and the "7 directions" card."""
import random
from datetime import datetime

import pytest

from test_app import c, free_regular, nlp, search, spots  # noqa: F401  (test_app sets up a temporary database first)

NOW = datetime(2026, 12, 23, 10, 20).timestamp()


@pytest.mark.parametrize("text,at", [
    ("სამ საათზე წავალ", "23 15:00"), ("ხვალ ათზე მოვალ", "24 10:00"), ("თერთმეტზე მინდა ადგილი", "23 11:00"),
    ("ოთხის ნახევარზე მოვალ", "23 15:30"), ("პირველის ნახევარზე მოვალ", "23 12:30"), ("5 საათამდე ვრჩები", "23 17:00"),
    ("ოთხამდე ვრჩები", "23 16:00"), ("ხვალ დილით რვის ნახევარზე", "24 07:30"), ("3:30-ზე მოვალ", "23 15:30"),
    ("ხვალ 03:30-ზე", "24 03:30"), ("I'll leave at three", "23 15:00"), ("11-ზე მოვალ", "23 11:00")])
def test_a_time_in_words(text, at):
    assert datetime.fromtimestamp(nlp.Parser.slots(text, NOW)["at"]).strftime("%d %H:%M") == at


@pytest.mark.parametrize("text,eta", [("ათ წუთში მოვალ", 10), ("ოცი წუთით ვაგვიანებ", 20), ("ორმოცდახუთ წუთში", 45),
                                      ("ორ საათში წავალ", 120), ("ორ საათს დავრჩები", 120)])
def test_minutes_in_words(text, eta):
    assert nlp.Parser.slots(text, NOW)["eta"] == eta


@pytest.mark.parametrize("text", ["ერთი ადგილი მინდა", "შესასვლელთან ახლოს", "სამხრეთით მინდა", "გამარჯობა"])
def test_no_time_is_invented(text):
    assert not {"at", "eta"} & set(nlp.Parser.slots(text, NOW))


S = spots.build_spots()
IDS = [s["id"] for s in S]


def test_walking_routes_are_shortest_and_go_around_the_cars():
    graph = search._graph(S)
    for seed in range(4):
        taken = set(random.Random(seed).sample(IDS, 25))
        for spot in IDS[::3]:
            metres, path, cells = search.walk_from(S, spot, taken)
            grid, _ = search._grid(S, taken - {spot})
            blind = grid.walk(graph.nodes[graph.access[spot]], search.DOOR, guided=False)
            assert metres == pytest.approx(blind[0]) and cells <= blind[2]          # the same length, with less work
            cars = [s["pts"] for s in S if s["id"] in taken - {spot}]
            assert not any(search._inside(p, pts) for p in path[1:-1] for pts in cars)


def test_a_parked_car_changes_the_way():
    free, _, _ = search.walk_from(S, "D3", set())
    blocked, _, _ = search.walk_from(S, "D3", set(IDS))
    assert blocked >= free > 0


def test_the_seven_directions_card_shows_what_really_happened(c):  # noqa: F811
    ai = lambda role="admin": c.get(f"/api/state?user_id=1&role={role}").get_json().get("ai")
    assert set(ai()) == {"rules"}                                       # nothing has happened yet
    best = c.get("/api/best?user_id=1").get_json()["best"][0]
    assert ai()["search"]["spot"] == best["spot"] and ai()["search"]["cells"] < ai()["search"]["blind"]
    c.post("/api/promise/quote", json={"user_id": 1, "in": 180})
    assert 0 <= ai()["uncertainty"]["p"] <= 1
    c.post("/api/nlp", json={"user_id": 1, "text": "რა ღირს ერთი საათი"})
    assert ai()["nlp"]["intent"] == "price"
    c.post("/api/book", json={"user_id": 1, "spot_id": free_regular(c)[0]})
    c.post("/api/gate/enter", json={"plate": "AA-001-AA"})
    assert ai()["knowledge"]["open"] and "G6" in ai()["knowledge"]["why"]
    assert ai("driver") is None                                         # it names other drivers' cars
    c.post("/api/admin/reset", json={})
    assert set(ai()) == {"rules"}


def test_need_parking_at_twelve_is_a_request(c):  # noqa: F811
    r = c.post("/api/nlp", json={"user_id": 2, "text": "I'm coming at 12, need parking"}).get_json()
    assert r["intent"] == "book" and r["reply"] != "nlp_ask"
