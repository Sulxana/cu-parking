"""A booking never leaves a debt, and its cost is known before the driver agrees to it.

    .venv/Scripts/python -m pytest -q tests/test_no_debt.py
"""
import math

from test_app import A, c, free_regular  # noqa: F401  (first: it sets up the test database)
from test_promises_edge import ask, balance, jump, my
import parking as P
import pricing

NINO = 2


def set_balance(user_id, amount):
    A.conn.execute("UPDATE users SET balance=? WHERE id=?", (amount, user_id))
    A.conn.commit()


def book(c, user_id, spot):
    return c.post("/api/book", json={"user_id": user_id, "spot_id": spot}).get_json()


def test_needed_balance_covers_the_longest_hold():
    for price in (0.5, 1.0, 2.3, 3.0, 5.0):
        for load in (0.0, 0.5, 0.8, 1.0):
            full = pricing.hold_cost(price * pricing.hold_pct(load), pricing.MAX_HOLD_MIN)
            need = P.balance_needed(price, load)
            assert need >= full - 1e-9 and need >= P.MIN_BALANCE
            assert need in (P.MIN_BALANCE,) or need - full < 0.01 + 1e-9, "never asks for more than a rounded-up cent"


def test_refusal_says_how_much_is_needed(c):
    set_balance(NINO, 0.5)
    r = book(c, NINO, free_regular(c)[0])
    assert not r["ok"] and r["error"] == "low_balance" and r["need"] >= P.MIN_BALANCE
    set_balance(NINO, r["need"])                                  # exactly the named amount is enough
    spot = free_regular(c)[0]
    assert book(c, NINO, spot)["ok"]


def test_expired_hold_with_the_smallest_balance_ends_at_zero_or_more(c):
    set_balance(NINO, 0)
    spot = free_regular(c)[0]
    set_balance(NINO, book(c, NINO, spot)["need"])
    assert book(c, NINO, spot)["ok"]
    jump(c, 61)
    b = my(c, NINO)
    assert b["status"] == "expired" and balance(NINO) >= -1e-9


def test_books_match_what_was_taken(c):
    """If the balance shrank in the meantime, the booking records what was really taken."""
    spot = free_regular(c)[0]
    assert book(c, NINO, spot)["ok"]
    set_balance(NINO, 0.10)
    jump(c, 40)
    c.post("/api/cancel", json={"user_id": NINO})
    row = A.conn.execute("SELECT * FROM bookings WHERE user_id=? ORDER BY id DESC", (NINO,)).fetchone()
    assert row["status"] == "cancelled" and math.isclose(row["hold_cost"], 0.10) and math.isclose(balance(NINO), 0, abs_tol=1e-9)


def test_cancel_cost_is_shown_and_is_the_one_charged(c):
    spot = free_regular(c)[0]
    assert book(c, NINO, spot)["ok"]
    assert my(c, NINO)["cancel_cost"] == 0                        # the first two minutes are free
    jump(c, 20)
    shown, before = my(c, NINO)["cancel_cost"], balance(NINO)
    assert shown > 0
    c.post("/api/cancel", json={"user_id": NINO})
    assert math.isclose(before - balance(NINO), shown, abs_tol=0.02)


def test_promise_refusal_says_how_much_is_needed(c):
    set_balance(NINO, 1)
    r = ask(c, NINO, 60)
    assert not r["ok"] and r["error"] == "low_balance" and r["need"] >= P.MIN_BALANCE
