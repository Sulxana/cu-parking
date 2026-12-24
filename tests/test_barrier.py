"""The printed barrier: what moves it, what never does, and what happens when the cable falls out.
A board made of Python answers instead of the Arduino, over the same two words."""
import time
from types import SimpleNamespace

import pytest

from barrier import Barrier
from test_app import A, c, free_regular  # noqa: F401
from test_payment import GUEST, driver_in, guest_in, post

PLATE = "AA-001-AA"


class Board:
    """The sketch arduino/CU_Barrier in Python: ? -> CU_GATE_V1, 1 -> ACK and one lift."""
    def __init__(self):
        self.plugged, self.deaf, self.lifts, self.opened, self.out = True, False, 0, 0, []

    def __call__(self, port, baud, **_):
        if not self.plugged:
            raise OSError("no such port")
        assert baud == 9600
        self.opened += 1
        self.out = []
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def reset_input_buffer(self):
        self.out = []

    def write(self, word):
        if not self.plugged:
            raise OSError("unplugged")
        if word == b"?":
            self.out.append(b"CU_GATE_V1\r\n")
        elif word == b"1" and not self.deaf:
            self.lifts += 1
            self.out.append(b"ACK\r\n")

    def readline(self):
        if self.out:
            return self.out.pop(0)
        time.sleep(.01)
        return b""


def wait(what, seconds=6):
    until = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < until, "waited too long"
        time.sleep(.01)


@pytest.fixture
def lifts(monkeypatch):
    """A connected board without a thread: every order is written down."""
    b = Barrier("auto")
    b.seen = True
    b.ready.set()
    monkeypatch.setattr(A, "barrier", b)
    A.passed.clear()
    return lambda: b.orders.qsize()


@pytest.fixture
def board(monkeypatch):
    """The whole way: request -> server -> thread -> serial words -> board."""
    import threading
    usb, b = Board(), Barrier("auto")
    comports = lambda: [SimpleNamespace(vid=None, device="COM1"), SimpleNamespace(vid=0x1A86, device="COM7")]
    b.thread = threading.Thread(target=b._run, args=(usb, comports), daemon=True)
    b.thread.start()
    monkeypatch.setattr(A, "barrier", b)
    A.passed.clear()
    wait(b.ready.is_set)
    yield usb, b
    b.close()


def camera(c, monkeypatch, mode, confidence=.99, **more):
    monkeypatch.setattr(A, "recogniser", SimpleNamespace(ready=True, predict=lambda img: dict(plate=PLATE, confidence=confidence, label="car1")))
    return post(c, "/api/camera", image="x", gate=mode, act=True, **more)


def test_never_before_the_money(c, lifts):
    guest_in(c)
    assert lifts() == 1                                    # the guard let the guest in
    due = post(c, "/api/gate/exit", plate=GUEST)["result"]["due"]
    assert due > 0 and lifts() == 1                        # the bill is on the screen, the barrier is down
    post(c, "/api/gate/check", plate=GUEST)
    assert post(c, "/api/gate/again", kind="exit")["error"] == "not_let_through"
    assert lifts() == 1
    post(c, "/api/gate/exit", plate=GUEST, pay="cash", amount=due)
    assert lifts() == 2
    post(c, "/api/gate/exit", plate=GUEST, pay="cash", amount=due)      # pressed twice
    assert lifts() == 2


def test_low_balance_then_topup(c, lifts):
    driver_in(c)
    A.conn.execute("UPDATE users SET balance=0 WHERE id=1")
    n = lifts()
    post(c, "/api/gate/exit", plate=PLATE)
    post(c, "/api/cash", user_id=1)
    assert lifts() == n                                    # "I will pay in cash" is not money yet
    post(c, "/api/topup", user_id=1, amount=50)
    assert lifts() == n + 1


def test_camera_and_doubt(c, lifts, monkeypatch):
    post(c, "/api/book", user_id=1, spot_id=free_regular(c)[0])
    camera(c, monkeypatch, "enter", confidence=.4)
    assert lifts() == 0
    assert camera(c, monkeypatch, "enter")["gate"]["open"] and lifts() == 1


def test_unknown_car_and_screens(c, lifts):
    post(c, "/api/gate/check", plate="GG-777-GG")
    c.get("/api/state?role=guard")
    assert lifts() == 0


def test_two_phones(c, lifts, monkeypatch):
    post(c, "/api/book", user_id=1, spot_id=free_regular(c)[0])
    assert camera(c, monkeypatch, "enter", paired=True)["gate"]["open"]
    r = camera(c, monkeypatch, "exit", paired=True)
    assert r["passing"] and r["gate"] is None and lifts() == 1       # still driving in: not charged
    A.passed[PLATE] = ("enter", 0)
    assert camera(c, monkeypatch, "exit", paired=True)["gate"]["open"] and lifts() == 2


def test_one_phone_is_not_slowed(c, lifts, monkeypatch):
    post(c, "/api/book", user_id=1, spot_id=free_regular(c)[0])
    camera(c, monkeypatch, "enter")
    assert camera(c, monkeypatch, "exit")["gate"]["open"] and lifts() == 2


def test_again(c, lifts):
    assert post(c, "/api/gate/again", kind="enter")["error"] == "not_let_through"
    guest_in(c)
    assert post(c, "/api/gate/again", kind="enter")["ok"] and lifts() == 2
    A.lanes["enter"]["real"] -= A.AGAIN_S + 1
    assert post(c, "/api/gate/again", kind="enter")["error"] == "not_let_through"       # that car is long gone
    A.barrier._mark(A.lanes["enter"]["order"], "failed")
    assert post(c, "/api/gate/again", kind="enter")["ok"] and lifts() == 3              # it never moved: more time
    post(c, "/api/gate/clear", kind="enter")
    assert post(c, "/api/gate/again", kind="enter")["error"] == "not_let_through"
    assert post(c, "/api/gate/again", kind="roof")["error"] == "bad_input"


def test_lost_takes_no_money(c, lifts):
    driver_in(c)
    before = A.conn.execute("SELECT balance FROM users WHERE id=1").fetchone()[0]
    A.barrier.ready.clear()
    assert post(c, "/api/gate/exit", plate=PLATE)["error"] == "gate_offline"
    assert post(c, "/api/guard/register", plate="GG-777-GG")["error"] == "gate_offline"
    assert post(c, "/api/gate/check", plate=PLATE)["ok"]                                 # looking at the bill is allowed
    row = A.conn.execute("SELECT u.balance, b.status FROM users u JOIN bookings b ON b.user_id=u.id WHERE u.id=1 ORDER BY b.id DESC").fetchone()
    assert (row[0], row[1]) == (before, "parked")
    post(c, "/api/gate/virtual", on=True)                                               # the guard goes on without it
    n = lifts()
    assert post(c, "/api/gate/exit", plate=PLATE)["result"]["open"] and lifts() == n


def test_topup_while_lost(c, lifts):
    driver_in(c)
    A.conn.execute("UPDATE users SET balance=0 WHERE id=1")
    post(c, "/api/gate/exit", plate=PLATE)
    A.barrier.ready.clear()
    r = post(c, "/api/topup", user_id=1, amount=50)
    assert r["ok"] and not r["result"]["gate"]["open"]
    assert A.conn.execute("SELECT balance FROM users WHERE id=1").fetchone()[0] == 50    # the money is safe
    A.barrier.ready.set()
    assert post(c, "/api/gate/exit", plate=PLATE, pay="balance")["result"]["open"]


def test_without_a_board(c, monkeypatch):
    """No Arduino on the laptop: everything works on the screen, nothing waits for it."""
    for port in ("off", "auto", ""):
        b = Barrier(port)
        monkeypatch.setattr(A, "barrier", b)
        assert not b.lost() and b.raise_it() is None and not b.status()["on"]
    guest_in(c)
    s = c.get("/api/state?role=guard").get_json()
    assert s["lanes"]["enter"]["open"] and s["barrier"]["on"] is False
    assert "barrier" not in c.get("/api/state?user_id=1&role=driver").get_json()


def test_real_words(c, board):
    usb, b = board
    assert b.device == "COM7"                              # a port without a USB maker is left alone
    guest_in(c)
    wait(lambda: b.last["state"] == "ack")
    assert usb.lifts == 1
    usb.deaf = True                                        # the order does not arrive
    post(c, "/api/gate/again", kind="enter")
    wait(lambda: b.last["state"] == "failed")
    usb.deaf = False
    wait(b.ready.is_set)                                   # it finds the board by itself
    post(c, "/api/gate/again", kind="enter")
    wait(lambda: usb.lifts == 2)


def test_cable_out_and_in(c, board):
    usb, b = board
    usb.plugged = False
    wait(b.lost)
    assert post(c, "/api/guard/register", plate="GG-777-GG")["error"] == "gate_offline"
    usb.plugged = True
    wait(b.ready.is_set, 8)
    assert usb.lifts == 0                                  # nothing old is repeated


def test_late_order_is_dropped(board):
    usb, b = board
    b.count, b.last = 1, {"id": 1, "state": "sending"}
    b.orders.put((time.monotonic() - 5, 1))
    wait(lambda: b.last["state"] == "failed")
    assert usb.lifts == 0
