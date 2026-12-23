"""The system learns from what really happened: every visit teaches the stay model, and the stated chances are true."""
import numpy as np
import pytest

from test_app import A, c, free_regular  # noqa: F401  (test_app sets up a temporary database first)
from test_promises_edge import ask_at, gate, jump

import uncertainty

admin = lambda c: c.get("/api/state?role=admin").get_json()
visits = lambda: [dict(r) for r in A.conn.execute("SELECT * FROM visits WHERE real=1")]


def stay(c, user, plate, minutes):  # noqa: F811
    assert c.post("/api/book", json={"user_id": user, "spot_id": free_regular(c)[0]}).get_json()["ok"]
    assert gate(c, "enter", plate)["open"]
    jump(c, minutes)
    r = gate(c, "exit", plate)
    return r if r["open"] else gate(c, "exit", plate, pay="cash", amount=r["due"])


def test_every_real_visit_becomes_an_example(c):  # noqa: F811
    """Giorgi stays 60 minutes: the visit is in the history at once, and his own usual stay takes it into account."""
    n, own = A.models.stay.n, list(A.models.stay.own[1])
    assert visits() == [] and admin(c)["opt"]["stay_real"] == 0
    assert stay(c, 1, "AA-001-AA", 60)["open"]
    v, = visits()
    assert v["user_id"] == 1 and v["role"] == "student" and (v["leave_ts"] - v["arrive_ts"]) / 60 == pytest.approx(60, abs=.5)
    assert A.models.stay.n == n + 1 and sorted(A.models.stay.own[1]) == pytest.approx(sorted(own + [60]), abs=.5)
    s = admin(c)
    assert s["opt"]["stay_real"] == 1 and s["ai"]["ml"]["plate"] == "AA-001-AA" and s["ai"]["ml"]["stay"] == 60
    A.recompute()                                                              # a new forecast keeps what was learned
    assert A.models.real == 1 and A.models.stay.n == n + 1


def test_a_guest_teaches_too_but_not_a_short_stop_or_a_simulated_car(c):  # noqa: F811
    c.post("/api/guard/register", json={"plate": "GU-101-ST", "name": ""})
    jump(c, 40)
    assert gate(c, "exit", "GU-101-ST", pay="cash", amount=gate(c, "exit", "GU-101-ST", quote=True)["due"])["open"]
    assert [v["user_id"] for v in visits()] == [None]
    stay(c, 1, "AA-001-AA", 3)                                                 # three minutes: a wrong turn
    c.post("/api/admin/live", json={"on": True})
    before = admin(c)["counts"]["parked"]
    jump(c, 180)
    assert admin(c)["counts"]["parked"] != before and len(visits()) == 1       # the living yard moved, nothing was learned from it


def test_the_correction_keeps_the_order_and_never_says_certain():
    p = np.linspace(0, 1, 41)
    for minutes in (0, 30, 120, 600, 960, 3000):
        q = [uncertainty.corrected(x, minutes) for x in p]
        assert all(a <= b for a, b in zip(q, q[1:])) and 0 < q[0] < .15 and .9 < q[-1] < .99
    assert uncertainty.corrected(.92, 30) > uncertainty.corrected(.92, 960)     # the further away, the less certain
    assert uncertainty.corrected(.92, 960) == uncertainty.corrected(.92, 5000)  # not measured further: no invented numbers
    assert uncertainty.corrected(.92, 960) == pytest.approx(.68, abs=.03)       # said 92% for tomorrow, true 66%


def test_an_empty_yard_is_nearly_certain_and_the_plain_share_is_kept_for_learning():
    world = {"spots": {f"A{i}": "regular" for i in range(5)}, "parked": [], "holds": [], "promises": [],
             "rate": lambda ts: 0, "walkin_stay": lambda rng, ts, n: np.full(n, 60.0)}
    r = uncertainty.availability(world, 1e9, ["regular"], [1e9 + 1800], n=50)
    raw = uncertainty.availability(world, 1e9, ["regular"], [1e9 + 1800], n=50, raw=True)
    assert raw["p"] == [1.0] and .96 < r["p"][0] < .99


def test_a_busy_time_still_gets_an_offer(c):  # noqa: F811
    """Tomorrow at 10:00 nothing near is safe: the search goes further, up to 4 hours, and finds the nearest safe time."""
    q = ask_at(c, 1, "10:00", 1, "/api/promise/quote")["result"]
    assert not q["ok"] and q["nearest"] and q["nearest"]["p"] >= q["theta"] and abs(q["nearest"]["t"] - q["t"]) <= 4 * 3600
    assert c.post("/api/promise", json={"user_id": 1, "t": q["nearest"]["t"]}).get_json()["ok"]        # the offer is kept
