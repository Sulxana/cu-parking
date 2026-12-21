"""Core parking logic: booking, gate, security registration, expiry, payment.

Agreed rules (decisions are inferred by the Knowledge module, knowledge.py):
- The gate opens only for a car with a booking made in the app, or a car
  whose data security entered (a guest, or a driver whose phone is dead).
- One driver has at most one active booking.
- VIP spots are for leadership and guests and are free of charge;
  disabled spots for drivers with that status; staff spots for staff.
- Booking needs enough virtual balance (except free VIP spots).
- If the camera is less than 80% sure of a plate, security confirms it.
- Cancelling is free in the first minute; after two free cancellations the driver
  waits 30 minutes before booking again.
- Stating an arrival time is optional; if given, early/late is recorded.
- Payment is simulated: drivers pay from a virtual balance, guests at the booth.
"""
import json

from db import log
import knowledge
import pricing

MIN_BALANCE = 2.0          # GEL needed to book a paid spot
CAMERA_THRESHOLD = 0.8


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
    """Hourly parking price at a moment: the optimised price if dynamic pricing is on, else the table."""
    from datetime import datetime
    table = tariffs(conn)
    dyn = {}
    if dynamic_on(conn):
        dyn = {(r["day"], r["hour"]): r["price"] for r in conn.execute("SELECT day, hour, price FROM prices")}

    def at(ts):
        d = datetime.fromtimestamp(ts)
        return dyn.get((d.strftime("%Y-%m-%d"), d.hour), pricing.park_price(table, ts))
    return at


def load(conn):
    total = conn.execute("SELECT COUNT(*) FROM spots").fetchone()[0]
    busy = conn.execute("SELECT COUNT(DISTINCT spot_id) FROM bookings WHERE status IN ('hold','parked')").fetchone()[0]
    return busy / total if total else 0


def can_use(user, spot):
    """May this driver use this type of spot? (rules R1-R5 of the knowledge base)"""
    kb = knowledge.KnowledgeBase(knowledge.booking_facts(user, spot, True, False, True)).infer()
    return kb.holds("type_allowed")


def _charge(conn, b, total):
    """Take the amount from the driver's virtual balance (simulated payment)."""
    if b["user_id"] and total > 0 and not b["free"]:
        conn.execute("UPDATE users SET balance = balance - ? WHERE id=?", (total, b["user_id"]))


def expire_holds(conn, now):
    """Cancel holds older than 60 minutes and charge the full hour of holding."""
    limit = now - pricing.MAX_HOLD_MIN * 60
    for b in conn.execute("SELECT * FROM bookings WHERE status='hold' AND created_at<=?", (limit,)).fetchall():
        cost = 0.0 if b["free"] else pricing.hold_cost(b["base_rate"], pricing.MAX_HOLD_MIN)
        conn.execute("UPDATE bookings SET status='expired', hold_cost=?, left_at=? WHERE id=?",
                     (cost, b["created_at"] + pricing.MAX_HOLD_MIN * 60, b["id"]))
        _charge(conn, b, cost)
        log(conn, now, "expired", spot=b["spot_id"], plate=b["plate"], cost=round(cost, 2))
    conn.commit()


WHY_CODES = {"type_allowed": "not_allowed", "spot_free": "spot_busy",
             "no_active_booking": "one_booking", "balance_ok": "low_balance",
             "no_cancel_pause": "cancel_pause"}


def free_cancels(conn, user_id, now):
    """Free cancellations left today, and the time until which booking is paused (or None)."""
    from datetime import datetime
    used, day, until = 0, None, 0
    for (left_at,) in conn.execute(
            "SELECT left_at FROM bookings WHERE user_id=? AND created_by='app' AND status='cancelled' AND free=0"
            " AND left_at - created_at <= ? AND left_at <= ? ORDER BY left_at",
            (user_id, pricing.FREE_CANCEL_MIN * 60, now)):
        d = datetime.fromtimestamp(left_at).date()
        used = used + 1 if d == day else 1
        day = d
        if used == pricing.FREE_CANCEL_LIMIT:
            until, used = left_at + pricing.CANCEL_PAUSE_MIN * 60, 0
    if now < until:
        return {"left": 0, "until": until}
    if day != datetime.fromtimestamp(now).date():
        used = 0
    return {"left": pricing.FREE_CANCEL_LIMIT - used, "until": None}


def book(conn, now, user_id, spot_id, eta_min=None):
    user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    if not user or not spot:
        raise ParkingError("not_found")
    has_active = bool(conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status IN ('hold','parked')", (user_id,)).fetchone())
    spot_free = not conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone()
    # VIP spots are free anyway, so the pause does not apply to them
    until = None if spot["type"] == "vip" else free_cancels(conn, user_id, now)["until"]
    ok, kb = knowledge.decide_booking(user, spot, spot_free, has_active, user["balance"] >= MIN_BALANCE, bool(until))
    if not ok:
        # which premise of rule R9 (can_book) failed, in the order a driver would fix them
        missing = [p for p in ("type_allowed", "spot_free", "no_active_booking", "no_cancel_pause", "balance_ok") if not kb.holds(p)]
        raise ParkingError(WHY_CODES.get(missing[0], "not_allowed"), missing=missing, type=spot["type"], until=until)
    free = kb.holds("free_of_charge")
    base = 0.0 if free else price_at(conn)(now) * pricing.hold_pct(load(conn))
    eta_at = now + eta_min * 60 if eta_min else None
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at,"
                 " eta_at, base_rate, free) VALUES (?,?,?,?,?,?,?,?,?)",
                 (user_id, user["plate"], spot_id, "app", "hold", now, eta_at, base, int(free)))
    log(conn, now, "booked", spot=spot_id, plate=user["plate"], eta=eta_min, rate=round(base, 2))
    conn.commit()
    return {"free": free, "proof": [r for _, r, _ in kb.why("can_book")]}


def cancel(conn, now, user_id):
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='hold'", (user_id,)).fetchone()
    if not b:
        raise ParkingError("no_hold")
    minutes = (now - b["created_at"]) / 60
    cost = 0.0 if minutes <= pricing.FREE_CANCEL_MIN or b["free"] else pricing.hold_cost(b["base_rate"], minutes)
    conn.execute("UPDATE bookings SET status='cancelled', hold_cost=?, left_at=? WHERE id=?", (cost, now, b["id"]))
    _charge(conn, b, cost)
    log(conn, now, "cancelled", spot=b["spot_id"], plate=b["plate"], cost=round(cost, 2))
    conn.commit()


def gate_enter(conn, now, plate, confidence=None, confirmed=False):
    """A plate arrived at the entrance.

    confidence: camera certainty 0..1, or None when security typed the plate.
    confirmed: security confirmed an uncertain camera reading.
    """
    plate = plate.strip().upper()
    inside = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='hold'", (plate,)).fetchone()
    ok, kb = knowledge.decide_gate(bool(b), False, bool(inside), confidence, confirmed)
    proof = [r for _, r, _ in kb.why("open_gate")] if ok else kb.why_not("open_gate")
    if inside:
        return {"open": False, "reason": "already_inside", "spot": inside["spot_id"], "why": proof}
    if not b:
        log(conn, now, "gate_denied", plate=plate)
        conn.commit()
        return {"open": False, "reason": "no_booking", "plate": plate, "why": proof}
    if not ok:  # booking exists but the camera is not sure enough: ask security
        log(conn, now, "camera_unsure", plate=plate, conf=round(confidence * 100))
        conn.commit()
        return {"open": False, "reason": "confirm", "plate": plate, "spot": b["spot_id"],
                "confidence": confidence, "why": proof}
    minutes = (now - b["created_at"]) / 60
    cost = 0.0 if b["free"] else pricing.hold_cost(b["base_rate"], minutes)
    diff = round((now - b["eta_at"]) / 60) if b["eta_at"] else None
    conn.execute("UPDATE bookings SET status='parked', arrived_at=?, hold_cost=? WHERE id=?", (now, cost, b["id"]))
    log(conn, now, "entered", spot=b["spot_id"], plate=plate, diff=diff)
    conn.commit()
    return {"open": True, "spot": b["spot_id"], "diff": diff, "why": proof}


def gate_exit(conn, now, plate):
    plate = plate.strip().upper()
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    if not b:
        return {"open": False, "reason": "not_inside", "plate": plate}
    park = 0.0 if b["free"] else pricing.park_cost(price_at(conn), b["arrived_at"], now)
    conn.execute("UPDATE bookings SET status='done', left_at=?, park_cost=? WHERE id=?", (now, park, b["id"]))
    total = (b["hold_cost"] or 0) + park
    pays_at_booth = b["user_id"] is None
    if not pays_at_booth:
        # hold cost is charged now together with parking
        _charge(conn, b, total)
    log(conn, now, "exited", spot=b["spot_id"], plate=plate, total=round(total, 2))
    conn.commit()
    return {"open": True, "spot": b["spot_id"], "hold_cost": b["hold_cost"] or 0,
            "park_cost": park, "total": total, "booth": pays_at_booth, "free": bool(b["free"]),
            "minutes": round((now - b["arrived_at"]) / 60), "by_guard": b["created_by"] == "guard"}


def suggest_spot(conn, allowed_types=("regular",)):
    """Best free spot of the allowed types, found by the Search module (A*)."""
    import search
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
    spots = [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"],
              "pts": json.loads(r["pts"])} for r in conn.execute("SELECT * FROM spots")]
    ranked = search.best_spots(spots, {s["id"] for s in spots} - busy,
                               lambda s: s["type"] in allowed_types, limit=1)
    return ranked[0]["spot"] if ranked else None


def guard_register(conn, now, plate, guest_name, spot_id=None):
    """Security enters a car's data at the gate; this counts as a booking.

    If the plate belongs to a registered driver (their phone is dead), the
    booking is theirs and is paid from their balance; otherwise it is a
    guest who pays at the booth (VIP spots are free for guests).
    """
    plate = plate.strip().upper()
    if conn.execute("SELECT 1 FROM bookings WHERE plate=? AND status IN ('hold','parked')", (plate,)).fetchone():
        raise ParkingError("plate_active")
    user = conn.execute("SELECT * FROM users WHERE plate=?", (plate,)).fetchone()
    allowed = ("regular", "vip") if not user else tuple(t for t in ("regular", "vip", "staff", "disabled")
                                                         if can_use(user, {"type": t}))
    spot_id = spot_id or suggest_spot(conn, allowed)
    if not spot_id:
        raise ParkingError("lot_full")
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    if conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone():
        raise ParkingError("spot_busy")
    free = spot["type"] == "vip"
    kind = "no_phone" if user else "guest"
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, base_rate,"
                 " arrived_at, guest_name, free) VALUES (?,?,?,?,?,?,?,?,?,?)",
                 (user["id"] if user else None, plate, spot_id, "guard", "parked", now, 0, now,
                  guest_name or (user["name"] if user else ""), int(free)))
    log(conn, now, kind, spot=spot_id, plate=plate, name=guest_name or (user["name"] if user else ""))
    conn.commit()
    return {"open": True, "spot": spot_id, "kind": kind}
