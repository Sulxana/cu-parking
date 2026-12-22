"""Core parking logic: booking, gate, security registration, expiry, payment.

Agreed rules (decisions are inferred by the Knowledge module, knowledge.py):
- The gate opens only for a car with a booking made in the app, or a car
  whose data security entered (a guest, or a driver whose phone is dead).
- One driver has at most one active booking or promise (promises.py).
- VIP spots are for leadership and guests and are free of charge;
  disabled spots for drivers with that status; staff spots for staff.
- Booking needs enough virtual balance (except free VIP spots). A stay that
  costs more than the balance leaves a debt (negative balance), and a driver
  with less than 2 GEL cannot book until topping up.
- If the camera is less than 80% sure of a plate, security confirms it.
- Stating an arrival time is optional; if given, early/late is recorded.
  A driver can say "I'm N minutes late" (the arrival time moves) or, once
  parked, "I'll leave at HH:MM" (optional; it sharpens the forecast).
- A late driver whose spot was handed to a waiting promise and who still
  comes gets in once if a spot is free (knowledge rule G7).
- Payment is simulated: drivers pay from a virtual balance, guests at the booth.
"""
import json

from datetime import datetime

from db import log
import knowledge
import pricing
import search

MIN_BALANCE = 2.0          # GEL needed to book a paid spot
LEAD_MIN = 15              # a promise gets its spot this many minutes before the arrival time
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
    table = tariffs(conn)
    dyn = {}
    if dynamic_on(conn):
        dyn = {(r["day"], r["hour"]): r["price"] for r in conn.execute("SELECT day, hour, price FROM prices")}

    def at(ts):
        d = datetime.fromtimestamp(ts)
        return dyn.get((d.strftime("%Y-%m-%d"), d.hour), pricing.park_price(table, ts))
    return at


def booking_price(conn, b):
    """Hourly price for one booking: a promise fixes the price of its arrival hour."""
    at = price_at(conn)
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
    ok, kb = knowledge.decide_booking(user, spot, spot_free, has_active, user["balance"] >= MIN_BALANCE)
    if not ok:
        # which premise of rule R9 (can_book) failed, in the order a driver would fix them
        missing = [p for p in ("type_allowed", "spot_free", "no_active_booking", "balance_ok") if not kb.holds(p)]
        raise ParkingError(WHY_CODES.get(missing[0], "not_allowed"), missing=missing, type=spot["type"])
    free = kb.holds("free_of_charge")
    base = 0.0 if free else price_at(conn)(now) * pricing.hold_pct(load(conn))
    eta_at = now + eta_min * 60 if eta_min else None
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at,"
                 " eta_at, base_rate, free, role, kind) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                 (user_id, user["plate"], spot_id, "app", "hold", now, eta_at, base, int(free), user["role"], "now"))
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
    if confidence is not None and not 0 <= confidence <= 1:      # a broken reading (NaN) is no reading
        confidence = 0.0
    inside = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='hold'", (plate,)).fetchone()
    promise = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='promise'", (plate,)).fetchone()
    # a late driver whose held spot was handed to a waiting promise in the last 3 hours; only while that is
    # the car's latest booking, so the right to enter without a new booking is used once
    last = None if (inside or b or promise) else conn.execute(
        "SELECT * FROM bookings WHERE plate=? AND created_by != 'history' ORDER BY id DESC LIMIT 1", (plate,)).fetchone()
    released = last if last and last["status"] == "released" and last["released_at"] >= now - 3 * 3600 else None
    re_spot = None
    if released:
        user = conn.execute("SELECT * FROM users WHERE id=?", (released["user_id"],)).fetchone()
        re_spot = suggest_spot(conn, allowed_types(user) if user else ("regular",), special_first=True)
    ok, kb = knowledge.decide_gate(bool(b), False, bool(inside), confidence, confirmed,
                                   was_released=bool(released), spot_available=bool(re_spot))
    proof = [r for _, r, _ in kb.why("open_gate")] if ok else kb.why_not("open_gate")
    if inside:
        return {"open": False, "reason": "already_inside", "spot": inside["spot_id"], "why": proof}
    if promise and not b:
        # the promise gets its spot 15 minutes before the arrival time; until then the gate waits
        log(conn, now, "gate_promise_wait", plate=plate)
        conn.commit()
        return {"open": False, "reason": "promise_wait", "plate": plate, "t": promise["eta_at"],
                "assign_at": promise["eta_at"] - LEAD_MIN * 60, "risk": promise["risk"], "why": ["promise_wait"]}
    if not b and not released:
        log(conn, now, "gate_denied", plate=plate)
        conn.commit()
        return {"open": False, "reason": "no_booking", "plate": plate, "why": proof}
    if not ok and (b or re_spot):  # a booking exists but the camera is not sure enough: ask security
        log(conn, now, "camera_unsure", plate=plate, conf=round((confidence or 0) * 100))
        conn.commit()
        return {"open": False, "reason": "confirm", "plate": plate, "spot": b["spot_id"] if b else re_spot,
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
    park = 0.0 if b["free"] else pricing.park_cost(booking_price(conn, b), b["arrived_at"], now)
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


def rank_spots(conn, types, limit=3, special_first=True, fits=lambda s: True):
    """Free spots of these types, best first, found by the Search module (A*).
    special_first: a driver's own kind of spot (accessible, VIP, staff) comes before the regular ones."""
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
    spots = [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"],
              "pts": json.loads(r["pts"])} for r in conn.execute("SELECT * FROM spots")]
    return search.best_spots(spots, {s["id"] for s in spots} - busy, lambda s: s["type"] in types and fits(s), limit=limit,
                             preferred=lambda s: special_first and s["type"] != "regular")


def suggest_spot(conn, types=("regular",), special_first=True):
    ranked = rank_spots(conn, types, limit=1, special_first=special_first)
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
    # a driver's own kind of spot comes first; a guest gets the best one, regular or VIP
    spot_id = spot_id or (suggest_spot(conn, allowed_types(user)) if user
                          else suggest_spot(conn, ("regular", "vip"), special_first=False))
    if not spot_id:
        raise ParkingError("lot_full")
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    if not spot:
        raise ParkingError("not_found")
    if conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone():
        raise ParkingError("spot_busy")
    free = spot["type"] == "vip"
    kind = "no_phone" if user else "guest"
    # a driver with a promise whose phone died: the guard's entry replaces the promise (no charge)
    conn.execute("UPDATE bookings SET status='cancelled', left_at=? WHERE plate=? AND status='promise'", (now, plate))
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, base_rate,"
                 " arrived_at, guest_name, free, role, kind) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                 (user["id"] if user else None, plate, spot_id, "guard", "parked", now, 0, now,
                  guest_name or (user["name"] if user else ""), int(free), user["role"] if user else "guest", "now"))
    log(conn, now, kind, spot=spot_id, plate=plate, name=guest_name or (user["name"] if user else ""))
    conn.commit()
    return {"open": True, "spot": spot_id, "kind": kind}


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
