"""The scene for the defense: two free spots, two jury cars park, the third gets a promise, one leaves."""
from datetime import datetime

import pytest

import app as A

CARS = {1: "AA-001-AA", 2: "BB-002-BB", 3: "CC-003-CC"}


@pytest.fixture()
def c():
    client = A.app.test_client()
    client.post("/api/admin/reset", json={})
    client.post("/api/admin/clock", json={"speed": 1})
    return client


def state(c, user, role="driver"):
    return c.get(f"/api/state?role={role}&user_id={user}").get_json()


@pytest.mark.parametrize("third,leaves", [(3, 1), (3, 2), (1, 2), (2, 3)])
@pytest.mark.parametrize("wait,pause", [(0, 0), (0, 30), (0, 75), (580, 0), (1860, 0)])
def test_the_spot_of_the_jury_car_that_leaves_goes_to_the_third(c, third, leaves, wait, pause):
    """pause: demo minutes that pass (at x10: up to 9 real minutes) before the third driver asks.
    wait: the scene stood untouched before anybody came: until 20:00, until the next day."""
    assert c.post("/api/admin/demo", json={"jury": True}).get_json()["ok"]
    c.post("/api/admin/clock", json={"speed": 1})
    if wait:
        c.post("/api/admin/clock", json={"jump": wait})
    s = state(c, third)
    assert s["free_for_me"] == 2 and {x["id"] for x in s["spots"] if x["status"] == "free"} >= {"B10", "D6"}
    for u in [u for u in CARS if u != third]:
        spot = c.get(f"/api/best?user_id={u}").get_json()["best"][0]["spot"]
        assert c.post("/api/book", json={"user_id": u, "spot_id": spot}).get_json()["ok"]
        assert c.post("/api/gate/enter", json={"plate": CARS[u]}).get_json()["result"]["open"]
    if pause:
        c.post("/api/admin/clock", json={"jump": pause})
    s = state(c, third)
    assert s["free_for_me"] == 0 and s["counts"]["parked"] == 38                  # only the two VIP spots are left
    asked = datetime.fromtimestamp(s["now"] + 20 * 60).strftime("%H:%M")
    r = c.post("/api/promise", json={"user_id": third, "hhmm": asked}).get_json()
    assert r["ok"], r
    c.post("/api/admin/clock", json={"jump": 8})
    assert state(c, third)["my"]["status"] == "promise"                           # nobody left, so there is no spot yet
    gone = state(c, leaves)["my"]["spot_id"]
    assert c.post("/api/gate/exit", json={"plate": CARS[leaves]}).get_json()["result"]["open"]
    my = state(c, third)["my"]
    assert (my["status"], my["spot_id"]) == ("hold", gone)
    assert c.post("/api/gate/enter", json={"plate": CARS[third]}).get_json()["result"]["open"]
