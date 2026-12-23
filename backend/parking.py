"""Core parking logic: booking, gate, security registration, expiry, payment.

Agreed rules (decisions are inferred by the Knowledge module, knowledge.py):
- The gate opens only for a car with a booking made in the app, or a car
  whose data security entered (a guest, or a driver whose phone is dead).
- One driver has at most one active booking or promise (promises.py).
- VIP spots are for leadership and guests and are free of charge;
  disabled spots for drivers with that status; staff spots for staff.
- Booking needs enough virtual balance (except free VIP spots): at least 2 GEL, and at least the price of
  holding the spot for the whole hour. So a booking can never leave a debt.
- The exit barrier opens only when nothing is left to pay (rules X1-X5): the stay
  is free, or paid in the app, or the app balance is charged at the exit, or the
  guard confirms cash. After paying in the app there are 15 minutes to drive out.
- If the camera is less than 80% sure of a plate, security confirms it.
- Stating an arrival time is optional; if given, early/late is recorded.
  A driver can say "I'm N minutes late" (the arrival time moves) or, once
  parked, "I'll leave at HH:MM" (optional; it sharpens the forecast).
- A late driver whose spot was handed to a waiting promise and who still
  comes gets in once if a spot is free (knowledge rule G7).
- Payment is simulated: the app balance is virtual, and cash is a button of the guard.
"""
import math
import re
import json

from datetime import datetime

from db import log
import knowledge
import pricing
import search

MIN_BALANCE = 2.0          # GEL needed to book a paid spot, even when holding it is cheaper
LEAD_MIN = 15              # a promise gets its spot this many minutes before the arrival time
EARLY_MIN = 120            # a driver may come this much before the promised time and still use the promise
CAMERA_THRESHOLD = 0.8
LEARN_MIN = 5              # a shorter visit (a wrong turn, a drop-off) teaches nothing about how long people stay


class ParkingError(Exception):
    def __init__(self, code, **data):
        super().__init__(code)
        self.code, self.data = code, data


def tariffs(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM tariffs ORDER BY id")]


def dynamic_on(conn):
    r = conn.execute("SELECT v FROM settings WHERE k='dynamic'").fetchone()
    return bool(r and r[0] == "1")


def price_at(conn):
    """Hourly parking price at a moment: the optimised price if dynamic pricing is on, else the table.
    A price that the administrator typed in wins over the optimised one (recompute() never changes those hours)."""
    table = tariffs(conn)
    dyn = {}
    if dynamic_on(conn):
        dyn = {(r["day"], r["hour"]): r["price"] for r in conn.execute("SELECT day, hour, price FROM prices")}

    def at(ts):
        d = datetime.fromtimestamp(ts)
        return dyn.get((d.strftime("%Y-%m-%d"), d.hour), pricing.park_price(table, ts))
    return at


def booking_price(conn, b, at=None):
    """Hourly price for one booking: a promise fixes the price of its arrival hour."""
    at = at or price_at(conn)
    if b["kind"] != "promise" or b["locked_rate"] is None or not b["eta_at"]:
        return at
    start = b["eta_at"] - b["eta_at"] % 3600
    locked = b["locked_rate"]
    return lambda ts: locked if start <= ts < start + 3600 else at(ts)


def load(conn):
    total = conn.execute("SELECT COUNT(*) FROM spots").fetchone()[0]
    busy = conn.execute("SELECT COUNT(DISTINCT spot_id) FROM bookings WHERE status IN ('hold','parked')").fetchone()[0]
    return busy / total if total else 0


def can_use(user, spot):
    """May this driver use this type of spot? (rules R1-R5 of the knowledge base)"""
    kb = knowledge.KnowledgeBase(knowledge.booking_facts(user, spot, True, False, True)).infer()
    return kb.holds("type_allowed")


def allowed_types(user):
    """Spot types this driver may use."""
    return [t for t in ("regular", "vip", "staff", "disabled") if can_use(user, {"type": t})]


GUEST = {"role": "guest", "disabled": 0}      # rules R1, R3: a guest may use VIP and regular spots


def types_of(conn, b):
    """Spot types for this booking or promise: the driver's own, or a guest's if the administrator invited them."""
    user = conn.execute("SELECT * FROM users WHERE id=?", (b["user_id"],)).fetchone()
    return allowed_types(user or (GUEST if b["created_by"] == "admin" else {"role": "student", "disabled": 0}))


def owner(conn, plate):
    """The registered driver of this car (the one they usually drive, or another car of theirs)."""
    return conn.execute("SELECT * FROM users WHERE plate=? OR id=(SELECT user_id FROM cars WHERE plate=?)", (plate, plate)).fetchone()


def use_car(conn, now, plate):
    """A driver came with their other car: from now on it is the car in use, and their booking is for it."""
    r = conn.execute("SELECT u.* FROM cars c JOIN users u ON u.id=c.user_id WHERE c.plate=?", (plate,)).fetchone()
    if not r:
        return
    conn.execute("UPDATE cars SET plate=? WHERE plate=?", (r["plate"], plate))
    conn.execute("UPDATE users SET plate=? WHERE id=?", (plate, r["id"]))
    conn.execute("UPDATE bookings SET plate=? WHERE user_id=? AND status IN ('hold','promise')", (plate, r["id"]))
    log(conn, now, "other_car", plate=plate, name=r["name"])


def balance_needed(price, lot_load, before=0):
    """What a driver must have to book a paid spot: the price of the longest possible hold (60 minutes)."""
    return max(MIN_BALANCE, math.ceil(pricing.hold_cost(price * pricing.hold_pct(lot_load), pricing.MAX_HOLD_MIN, before) * 100 - 1e-6) / 100)


def held_before(conn, now, user_id):
    """Minutes this driver has just held a spot without coming: their last booking, if it ended in the last hour."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND created_by != 'history' AND spot_id IS NOT NULL ORDER BY id DESC LIMIT 1", (user_id,)).fetchone()
    if not b or b["status"] not in ("cancelled", "expired", "released") or b["free"] or now - b["left_at"] > 3600:
        return 0.0
    return min(pricing.MAX_HOLD_MIN, (b["held_before"] or 0) + max(0.0, b["left_at"] - b["created_at"]) / 60)


def hold_so_far(b, minutes):
    """What this booking costs after `minutes` of holding."""
    return 0.0 if b["free"] else pricing.hold_cost(b["base_rate"], minutes, b["held_before"] or 0)


def _charge(conn, b, total):
    """Take a finished hold from the driver's virtual balance (simulated payment) and return what was taken:
    never more than there is, so nobody ends up with a debt."""
    if not b["user_id"] or total <= 0 or b["free"]:
        return 0.0 if b["free"] else total
    have = conn.execute("SELECT balance FROM users WHERE id=?", (b["user_id"],)).fetchone()["balance"]
    total = min(total, max(0.0, have))
    conn.execute("UPDATE users SET balance = balance - ? WHERE id=?", (total, b["user_id"]))
    return total


def cancel_cost(b, now):
    """What cancelling this hold costs at the moment `now` (free in the first 2 minutes)."""
    minutes = (now - b["created_at"]) / 60
    return 0.0 if (b["held_before"] or 0) + minutes <= pricing.FREE_CANCEL_MIN else hold_so_far(b, minutes)


def expire_holds(conn, now):
    """Cancel holds older than 60 minutes and charge the full hour of holding (an invited guest's spot is free and
    waits until an hour after the time of the invitation)."""
    limit = now - pricing.MAX_HOLD_MIN * 60
    for b in conn.execute("SELECT *, CASE WHEN created_by='admin' THEN MAX(created_at, eta_at) ELSE created_at END AS since "
                          "FROM bookings WHERE status='hold' AND since<=?", (limit,)).fetchall():
        cost = _charge(conn, b, hold_so_far(b, pricing.MAX_HOLD_MIN))
        conn.execute("UPDATE bookings SET status='expired', hold_cost=?, left_at=? WHERE id=?",
                     (cost, b["since"] + pricing.MAX_HOLD_MIN * 60, b["id"]))
        log(conn, b["since"] + pricing.MAX_HOLD_MIN * 60, "expired", spot=b["spot_id"], plate=b["plate"], cost=round(cost, 2))
    conn.commit()


WHY_CODES = {"type_allowed": "not_allowed", "spot_free": "spot_busy",
             "no_active_booking": "one_booking", "balance_ok": "low_balance"}


def book(conn, now, user_id, spot_id, eta_min=None):
    user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    if not user or not spot:
        raise ParkingError("not_found")
    # one active booking or promise per driver
    has_active = bool(conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status IN ('hold','parked','promise')",
                                   (user_id,)).fetchone())
    spot_free = not conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone()
    price, lot_load, before = price_at(conn)(now), load(conn), held_before(conn, now, user_id)
    need = balance_needed(price, lot_load, before)
    ok, kb = knowledge.decide_booking(user, spot, spot_free, has_active, user["balance"] >= need)
    if not ok:
        # which premise of rule R9 (can_book) failed, in the order a driver would fix them
        missing = [p for p in ("type_allowed", "spot_free", "no_active_booking", "balance_ok") if not kb.holds(p)]
        raise ParkingError(WHY_CODES.get(missing[0], "not_allowed"), missing=missing, type=spot["type"], need=need)
    free = kb.holds("free_of_charge")
    base = 0.0 if free else price * pricing.hold_pct(lot_load)
    eta_at = now + eta_min * 60 if eta_min else None
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at,"
                 " eta_at, base_rate, free, role, kind, held_before) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                 (user_id, user["plate"], spot_id, "app", "hold", now, eta_at, base, int(free), user["role"], "now", before))
    log(conn, now, "booked", spot=spot_id, plate=user["plate"], eta=eta_min, rate=round(base, 2))
    conn.commit()
    return {"free": free, "proof": [r for _, r, _ in kb.why("can_book")]}


def cancel(conn, now, user_id):
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='hold'", (user_id,)).fetchone()
    if not b:
        raise ParkingError("no_hold")
    cost = _charge(conn, b, cancel_cost(b, now))
    conn.execute("UPDATE bookings SET status='cancelled', hold_cost=?, left_at=? WHERE id=?", (cost, now, b["id"]))
    log(conn, now, "cancelled", spot=b["spot_id"], plate=b["plate"], cost=round(cost, 2))
    conn.commit()


def gate_enter(conn, now, plate, confidence=None, confirmed=False):
    """A plate arrived at the entrance.

    confidence: camera certainty 0..1, or None when security typed the plate.
    confirmed: security confirmed an uncertain camera reading.
    """
    plate = plate.strip().upper()
    if confidence is not None and not 0 <= confidence <= 1:      # a broken reading (NaN) is no reading
        confidence = 0.0
    inside = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    # a driver's other car is as good as the one they booked with
    other = conn.execute("SELECT user_id FROM cars WHERE plate=?", (plate,)).fetchone()
    other = other["user_id"] if other else None
    b = conn.execute("SELECT * FROM bookings WHERE (plate=? OR user_id=?) AND status='hold'", (plate, other)).fetchone()
    promise = conn.execute("SELECT * FROM bookings WHERE (plate=? OR user_id=?) AND status='promise'", (plate, other)).fetchone()
    # a late driver whose held spot was handed to a waiting promise in the last 3 hours; only while that is
    # the car's latest booking, so the right to enter without a new booking is used once
    last = None if (inside or b or promise) else conn.execute(
        "SELECT * FROM bookings WHERE (plate=? OR user_id=?) AND created_by != 'history' ORDER BY id DESC LIMIT 1", (plate, other)).fetchone()
    released = last if last and last["status"] == "released" and last["released_at"] >= now - 3 * 3600 else None
    re_spot = None
    if released:
        user = conn.execute("SELECT * FROM users WHERE id=?", (released["user_id"],)).fetchone()
        re_spot = suggest_spot(conn, allowed_types(user) if user else ("regular",), special_first=True)
    early = early_spot(conn, now, promise) if promise and not b and not inside else None
    ok, kb = knowledge.decide_gate(bool(b), False, bool(inside), confidence, confirmed,
                                   was_released=bool(released), spot_available=bool(re_spot), promise_spot=bool(early))
    proof = [r for _, r, _ in kb.why("open_gate")] if ok else kb.why_not("open_gate")
    if inside:
        return {"open": False, "reason": "already_inside", "spot": inside["spot_id"], "why": proof}
    if ok and other:
        use_car(conn, now, plate)
    if early and ok:                      # rule G8: came early and a spot is to spare -> it is theirs from now on
        give_spot(conn, now, promise, early)
        b = conn.execute("SELECT * FROM bookings WHERE id=?", (promise["id"],)).fetchone()
    elif promise and not b and not early:
        # nothing to spare: the promise gets its spot 15 minutes before the arrival time; until then the gate waits
        log(conn, now, "gate_promise_wait", plate=plate)
        conn.commit()
        return {"open": False, "reason": "promise_wait", "plate": plate, "t": promise["eta_at"],
                "assign_at": promise["eta_at"] - LEAD_MIN * 60, "risk": promise["risk"], "why": ["promise_wait"]}
    if not b and not released and not early:
        log(conn, now, "gate_denied", plate=plate)
        conn.commit()
        return {"open": False, "reason": "no_booking", "plate": plate, "why": proof}
    if not ok and (b or re_spot or early):  # a booking exists but the camera is not sure enough: ask security
        log(conn, now, "camera_unsure", plate=plate, conf=round((confidence or 0) * 100))
        conn.commit()
        return {"open": False, "reason": "confirm", "plate": plate, "spot": b["spot_id"] if b else re_spot or early,
                "confidence": confidence, "why": proof}
    if not b:
        if not re_spot:
            log(conn, now, "gate_denied", plate=plate, released=True)
            conn.commit()
            return {"open": False, "reason": "released", "plate": plate, "why": proof}
        # rule G7: the handed-over driver still came and a spot is free -> in, to the best free spot
        free = conn.execute("SELECT type FROM spots WHERE id=?", (re_spot,)).fetchone()["type"] == "vip"    # VIP spots are free
        conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at, base_rate,"
                     " arrived_at, free, role, kind) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (released["user_id"], plate, re_spot, "app", "parked", now, released["eta_at"], 0, now,
                      int(free), released["role"], "now"))
        diff = round((now - released["eta_at"]) / 60) if released["eta_at"] else None
        log(conn, now, "entered", spot=re_spot, plate=plate, diff=diff, after_release=True)
        conn.commit()
        return {"open": True, "spot": re_spot, "diff": diff, "why": proof, "after_release": True}
    cost = hold_so_far(b, (now - b["created_at"]) / 60)
    diff = round((now - b["eta_at"]) / 60) if b["eta_at"] else None
    conn.execute("UPDATE bookings SET status='parked', arrived_at=?, hold_cost=? WHERE id=?", (now, cost, b["id"]))
    log(conn, now, "entered", spot=b["spot_id"], plate=plate, diff=diff)
    conn.commit()
    return {"open": True, "spot": b["spot_id"], "diff": diff, "why": proof}


QUOTE_MIN = 15       # an amount told to the driver at the exit holds this long (looking for coins)


def bill(conn, b, now, price=None):
    """What this parked car owes at the moment `now`.
    price: price_at(conn), if the caller has it already."""
    hold = b["hold_cost"] or 0.0
    park = 0.0 if b["free"] else pricing.park_cost(booking_price(conn, b, price), b["arrived_at"], now)
    total, paid = round(hold + park, 2), round(b["paid"] or 0.0, 2)
    due = 0.0 if b["free"] else max(0.0, round(total - paid, 2))
    return {"hold_cost": hold, "park_cost": park, "total": total, "paid": paid, "due": due,
            "free": bool(b["free"]), "minutes": max(0, int((now - b["arrived_at"]) / 60))}


def _pay(conn, b, now, amount, method):
    """Record one confirmed payment; money from the app balance is taken here and nowhere else."""
    if method == "balance":
        conn.execute("UPDATE users SET balance = balance - ? WHERE id=?", (amount, b["user_id"]))
    conn.execute("UPDATE bookings SET paid = COALESCE(paid, 0) + ?, paid_at=? WHERE id=?", (amount, now, b["id"]))
    conn.execute("INSERT INTO payments (booking_id, plate, ts, amount, method) VALUES (?,?,?,?,?)",
                 (b["id"], b["plate"], now, amount, method))
    log(conn, now, "paid_cash" if method == "cash" else "paid_app", plate=b["plate"], total=amount)


def _right_amount(conn, b, now, amount, due):
    """Is this the amount to pay? The meter runs while a screen refreshes (3 minutes of tolerance) and while the
    driver looks for coins: an amount told at the exit holds for 15 minutes. Anything else is refused."""
    if amount is None or abs(amount - due) < .005:
        return True
    if b["quote_at"] is not None and now - b["quote_at"] <= QUOTE_MIN * 60 and abs(amount - b["quote"]) < .005:
        return True
    at = max(b["arrived_at"], now - 3 * 60)
    before = round((b["hold_cost"] or 0) + pricing.park_cost(booking_price(conn, b), b["arrived_at"], at) - (b["paid"] or 0), 2)
    return max(.01, before) <= amount < due


def paid_by(conn, booking_id):
    r = conn.execute("SELECT method FROM payments WHERE booking_id=? ORDER BY id DESC LIMIT 1", (booking_id,)).fetchone()
    return r["method"] if r else None


def choose_cash(conn, now, user_id, on):
    """The balance is too small and the driver says "I will pay in cash". It is only an announcement for the guard:
    nothing is paid and nothing opens until the guard confirms the money at the barrier. on=False: changed their mind."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='parked'", (user_id,)).fetchone()
    if not b:
        raise ParkingError("not_parked")
    if on and bill(conn, b, now)["due"] <= conn.execute("SELECT balance FROM users WHERE id=?", (user_id,)).fetchone()["balance"]:
        raise ParkingError("balance_enough")
    conn.execute("UPDATE bookings SET cash_chosen=? WHERE id=?", (int(on), b["id"]))
    conn.commit()
    return {"plate": b["plate"], "cash_chosen": bool(on)}


def _quote(conn, b, now, due):
    """Remember the amount the driver was told."""
    conn.execute("UPDATE bookings SET quote=?, quote_at=? WHERE id=?", (due, now, b["id"]))
    conn.commit()


def _receipt(b, bl, **more):
    return {"plate": b["plate"], "spot": b["spot_id"], "arrived_at": b["arrived_at"], "guest": b["guest_name"] or None,
            "by_guard": b["created_by"] == "guard", "app_user": b["user_id"] is not None,
            "cash_chosen": bool(b["cash_chosen"]), **bl, **more}


def close_gone(conn, now, plate):
    """The guard sees that this car is not in the yard any more (it left behind another one, or the record was wrong).
    The spot is free again and no barrier opens. What was still to pay is not invented as paid: it stays in the
    journal as unpaid."""
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    if not b:
        raise ParkingError("not_parked")
    bl = bill(conn, b, now)
    conn.execute("UPDATE bookings SET status='done', left_at=?, hold_cost=?, park_cost=? WHERE id=?",
                 (now, min(bl["hold_cost"], bl["paid"]), max(0.0, bl["paid"] - bl["hold_cost"]), b["id"]))
    conn.execute("DELETE FROM cases WHERE booking_id=?", (b["id"],))
    log(conn, now, "gone", plate=plate, spot=b["spot_id"], unpaid=bl["due"])
    conn.commit()
    return {"spot": b["spot_id"], "unpaid": bl["due"]}


def similar_inside(conn, plate, limit=3):
    """Cars inside whose plate differs in one or two characters: probably a typing mistake."""
    def distance(a, b):
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, y in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        return row[-1]
    bare = lambda s: s.replace("-", "").replace(" ", "")
    me, out = bare(plate), []
    for r in conn.execute("SELECT plate, spot_id FROM bookings WHERE status='parked'"):
        d = 0 if len(me) >= 3 and me in bare(r["plate"]) else distance(me, bare(r["plate"]))
        if d <= 2 and len(me) >= 3:
            out.append((d, r["plate"], r["spot_id"]))
    return [{"plate": x[1], "spot": x[2]} for x in sorted(out)[:limit]]


def gate_exit(conn, now, plate, pay=None, amount=None, quote=False):
    """A car stands at the exit. The barrier opens only when nothing is left to pay (rules X1-X5).
    This is the only place where parking is paid: the driver has no "pay" button, so nobody pays early and then stays.

    pay: None       nobody confirmed anything yet: open if there is nothing to pay, otherwise charge the app
                    balance if there is enough money on it, otherwise stay closed and say how much is owed
         "balance"  the guard charges the driver's app balance
         "cash"     the guard confirms that the cash is in their hand
         "sim"      an anonymous car of the "live yard" simulation
    amount: the amount the guard saw on the screen (it must still be right).
    quote: only tell the bill, charge nothing and open nothing.
    """
    plate = plate.strip().upper()
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    if not b:
        last = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='done' AND created_by != 'history' "
                            "ORDER BY left_at DESC LIMIT 1", (plate,)).fetchone()
        if last and now - last["left_at"] <= 10 * 60:       # the button was pressed twice: nothing is charged again
            return {"open": False, "reason": "already_left", "plate": plate, "t": last["left_at"],
                    "paid": round(last["paid"] or 0, 2), "method": paid_by(conn, last["id"]), "why": ["is_inside"]}
        return {"open": False, "reason": "not_inside", "plate": plate, "similar": similar_inside(conn, plate),
                "why": ["is_inside"]}
    bl = bill(conn, b, now)
    user = conn.execute("SELECT * FROM users WHERE id=?", (b["user_id"],)).fetchone() if b["user_id"] else None
    enough = bool(user and user["balance"] >= bl["due"])
    wait = _receipt(b, bl, open=False, reason="pay", can_balance=enough, balance=user["balance"] if user else None,
                    why=["nothing_to_pay"])
    if quote:
        _quote(conn, b, now, bl["due"])
        return {**wait, "reason": "ready" if bl["due"] <= 0 else "pay", "quote": True, "method": paid_by(conn, b["id"])}
    charged = cash = False
    if bl["due"] > 0:
        method = pay or ("balance" if enough else None)
        if not method:
            _quote(conn, b, now, bl["due"])
            return wait
        if method != "sim" and not _right_amount(conn, b, now, amount, bl["due"]):
            _quote(conn, b, now, bl["due"])
            return {**wait, "changed": True}
        amount = bl["due"] if amount is None else round(amount, 2)
        if method == "balance" and not (user and user["balance"] >= amount):
            return {**wait, "low_balance": True}
        if method != "sim":
            _pay(conn, b, now, amount, method)
        charged, cash = method in ("balance", "sim"), method == "cash"
        bl.update(total=round(bl["paid"] + amount, 2), paid=round(bl["paid"] + amount, 2), due=0.0)
    ok, kb = knowledge.decide_exit(True, free=bl["free"], paid=bl["due"] <= 0 and not (charged or cash),
                                   charged=charged, cash=cash)
    if not ok:                                               # cannot happen: the last lock before the barrier
        conn.rollback()
        return wait
    # the books: hold part + parking part = what was really paid
    bl["park_cost"] = 0.0 if bl["free"] else max(0.0, bl["total"] - bl["hold_cost"])
    conn.execute("UPDATE bookings SET status='done', left_at=?, park_cost=? WHERE id=?", (now, bl["park_cost"], b["id"]))
    method = "free" if bl["free"] else paid_by(conn, b["id"]) or ("sim" if pay == "sim" else "free")
    if pay != "sim" and now - b["arrived_at"] >= LEARN_MIN * 60:      # one more example for the stay model (ml.StayModel)
        conn.execute("INSERT INTO visits (arrive_ts, leave_ts, weekday, role, user_id, exam, rain, real) VALUES (?,?,?,?,?,1,0,1)",
                     (b["arrived_at"], now, datetime.fromtimestamp(b["arrived_at"]).weekday(), b["role"] or "student", b["user_id"]))
    log(conn, now, "exited", spot=b["spot_id"], plate=plate, total=bl["total"])
    conn.commit()
    return _receipt(b, bl, open=True, method=method, left_at=now, booth=method == "cash",
                    why=[r for _, r, _ in kb.why("open_exit")])


def rank_spots(conn, types, limit=3, special_first=True, fits=lambda s: True):
    """Free spots of these types, best first, found by the Search module (A*).
    special_first: a driver's own kind of spot (accessible, VIP, staff) comes before the regular ones."""
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
    spots = [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"],
              "pts": json.loads(r["pts"])} for r in conn.execute("SELECT * FROM spots")]
    ranked = search.best_spots(spots, {s["id"] for s in spots} - busy, lambda s: s["type"] in types and fits(s), limit=limit,
                               preferred=lambda s: special_first and s["type"] != "regular")
    if ranked:
        search.last = (ranked[0], busy)              # shown on the admin's "7 directions" card
    return ranked


def suggest_spot(conn, types=("regular",), special_first=True):
    ranked = rank_spots(conn, types, limit=1, special_first=special_first)
    return ranked[0]["spot"] if ranked else None


def give_spot(conn, now, b, spot_id):
    """The promise gets its spot: from now on it is a normal booking (hold) with the normal rules."""
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    user = conn.execute("SELECT * FROM users WHERE id=?", (b["user_id"],)).fetchone()
    free = b["created_by"] == "admin" or bool(user and spot["type"] == "vip" and can_use(user, spot))      # invited: free anywhere
    base = 0.0 if free else price_at(conn)(now) * pricing.hold_pct(load(conn))
    conn.execute("UPDATE bookings SET status='hold', spot_id=?, created_at=?, converted_at=?, base_rate=?, free=? WHERE id=?",
                 (spot_id, now, now, base, int(free), b["id"]))
    log(conn, now, "promise_ready", plate=b["plate"], spot=spot_id, t=b["eta_at"])


def early_spot(conn, now, promise):
    """A driver with a promise is at the gate before the spot is assigned: the best free spot for them now, or None.
    Every other promise for the same time or earlier first gets a free spot of its own set aside, so
    coming early never takes the spot of somebody who was promised one before. More than EARLY_MIN before the
    time it is another visit (today, with a promise for tomorrow): the promise is not used up."""
    if promise["eta_at"] - now > EARLY_MIN * 60:
        return None
    kept = set()
    for other in conn.execute("SELECT * FROM bookings WHERE status='promise' AND id!=? AND eta_at<=? ORDER BY eta_at, id",
                              (promise["id"], promise["eta_at"])).fetchall():
        kept |= {r["spot"] for r in rank_spots(conn, types_of(conn, other), limit=1, fits=lambda s: s["id"] not in kept)}
    mine = rank_spots(conn, types_of(conn, promise), limit=1, fits=lambda s: s["id"] not in kept)
    return mine[0]["spot"] if mine else None


def guard_register(conn, now, plate, guest_name, spot_id=None):
    """Security enters a car's data at the gate; this counts as a booking, and the meter starts now.

    If the plate belongs to a registered driver (their phone is dead), the
    booking is theirs and is paid from their balance; otherwise it is a
    guest who pays the guard in cash when leaving (VIP spots are free for guests, and an invited guest never pays).
    """
    plate = plate.strip().upper()
    user = owner(conn, plate)
    active = conn.execute("SELECT * FROM bookings WHERE plate=? AND status IN ('hold','parked') OR user_id=? AND status='hold'",
                          (plate, user["id"] if user else None)).fetchone()
    if active:
        raise ParkingError("plate_active", spot=active["spot_id"], status=active["status"])
    if user and conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status='parked'", (user["id"],)).fetchone():
        user = None                              # their first car is inside: the second one pays like any other car
    invited = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='promise' AND created_by='admin'", (plate,)).fetchone()
    if invited:
        guest_name = guest_name or invited["guest_name"]
    if user:
        use_car(conn, now, plate)
    # a driver's own kind of spot comes first; a guest gets the best regular one and pays. A free VIP spot
    # is only given when the guard chooses it (an official visitor)
    spot_id = spot_id or suggest_spot(conn, allowed_types(user) if user else types_of(conn, invited) if invited else ("regular",))
    if not spot_id:
        raise ParkingError("lot_full", refused=plate)
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    if not spot:
        raise ParkingError("not_found")
    if conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone():
        raise ParkingError("spot_busy")
    free = spot["type"] == "vip" or bool(invited)
    kind = "no_phone" if user else "guest"
    # a driver with a promise whose phone died: the guard's entry replaces the promise (no charge)
    conn.execute("UPDATE bookings SET status='cancelled', left_at=? WHERE (plate=? OR user_id=?) AND status='promise'",
                 (now, plate, user["id"] if user else None))
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, base_rate,"
                 " arrived_at, guest_name, free, role, kind) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                 (user["id"] if user else None, plate, spot_id, "guard", "parked", now, 0, now,
                  guest_name or (user["name"] if user else ""), int(free), user["role"] if user else "guest", "now"))
    log(conn, now, kind, spot=spot_id, plate=plate, name=guest_name or (user["name"] if user else ""))
    conn.commit()
    return {"open": True, "spot": spot_id, "kind": kind, "plate": plate, "guest": guest_name or None, "arrived_at": now,
            "why": [r for _, r, _ in knowledge.decide_gate(False, True, False)[1].why("open_gate")]}


def suggest_for(conn, plate):
    """The spot a car without a booking would get if the guard lets it in now (None: nothing is free)."""
    user = owner(conn, plate)
    invited = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='promise' AND created_by='admin'", (plate,)).fetchone()
    return suggest_spot(conn, allowed_types(user) if user else types_of(conn, invited) if invited else ("regular",))


# letters of the Georgian keyboard and Cyrillic look-alikes: the guard may forget to switch the layout
_LATIN = str.maketrans("აბცდეფგჰიჯკლმნოპქრსტუვწხყზАВЕКМНОРСТХУ", "ABCDEFGHIJKLMNOPQRSTUVWXYZABEKMHOPCTXY")


def clean_plate(text):
    """'aa001aa', 'აა 001 აა' -> 'AA-001-AA'; None if it cannot be a plate."""
    s = re.sub(r"[\s_.–—-]+", "-", text.strip().translate(_LATIN).upper().translate(_LATIN)).strip("-")
    m = re.fullmatch(r"([A-Z]{2})-?(\d{3})-?([A-Z]{2})", s) or re.fullmatch(r"([A-Z]{3})-?(\d{3})", s)
    if m:
        return "-".join(m.groups())
    return s if re.fullmatch(r"[A-Z0-9][A-Z0-9-]{1,11}|\?[A-G]\d{1,2}", s) else None      # ?B10: an unknown car on B10


def georgian_plate(plate):
    return bool(re.fullmatch(r"[A-Z]{2}-\d{3}-[A-Z]{2}|[A-Z]{3}-\d{3}", plate))


def update_eta(conn, now, user_id, minutes):
    """'I'm running N minutes late': move the promised arrival time. A driver who tells us is
    not a no-show, so the Bayes no-show probability is computed again around the new time."""
    minutes = max(1, min(int(minutes), 120))
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status IN ('hold','promise')", (user_id,)).fetchone()
    if not b:
        raise ParkingError("no_hold")
    base = max(b["eta_at"] or now, now)
    new_eta = base + minutes * 60
    if b["status"] == "hold" and new_eta > b["created_at"] + pricing.MAX_HOLD_MIN * 60:
        raise ParkingError("too_late", max=pricing.MAX_HOLD_MIN)      # the hold ends at 60 minutes anyway
    locked = b["locked_rate"]
    if locked is not None and new_eta // 3600 != (b["eta_at"] or new_eta) // 3600:
        locked = price_at(conn)(new_eta)                              # a promise fixes the price of its arrival hour: now another one
    # telling us is also the answer to "are you still coming?"
    conn.execute("UPDATE bookings SET eta_at=?, locked_rate=?, asked_at=NULL WHERE id=?", (new_eta, locked, b["id"]))
    log(conn, now, "late", plate=b["plate"], m=minutes)
    conn.commit()
    return {"eta": new_eta, "status": b["status"]}


def declare_leave(conn, now, user_id, leave_ts):
    """'I'll stay until 14:00' (optional): sharpens the departure forecast that promises rely on."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='parked'", (user_id,)).fetchone()
    if not b:
        raise ParkingError("not_parked")
    if not now < leave_ts <= now + 16 * 3600:
        raise ParkingError("bad_time")
    conn.execute("UPDATE bookings SET leave_at=? WHERE id=?", (leave_ts, b["id"]))
    log(conn, now, "leave_at", plate=b["plate"], t=leave_ts)
    conn.commit()
    return {"leave_at": leave_ts}
