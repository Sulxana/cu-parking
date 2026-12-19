"""Core parking logic: booking, gate, guard registration, expiry.

Agreed rules:
- The gate opens only for a car with a booking made in the app, or for a
  car whose data the guard has entered (guests without the app).
- One driver has at most one active booking.
- VIP spots are for leadership and guests; disabled spots for drivers
  with that status; staff spots for staff.
- Stating an arrival time is optional; if given, early/late is recorded.
"""
from db import log
import pricing

ACTIVE = ("hold", "parked")


class ParkingError(Exception):
    def __init__(self, code, **data):
        super().__init__(code)
        self.code, self.data = code, data


def tariffs(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM tariffs ORDER BY start_h")]


def load(conn):
    total = conn.execute("SELECT COUNT(*) FROM spots").fetchone()[0]
    busy = conn.execute("SELECT COUNT(DISTINCT spot_id) FROM bookings WHERE status IN ('hold','parked')").fetchone()[0]
    return busy / total if total else 0


def can_use(user, spot):
    """Which drivers may book which spot types."""
    if spot["type"] == "regular":
        return True
    if spot["type"] == "vip":
        return user["role"] in ("vip", "guest")
    if spot["type"] == "staff":
        return user["role"] == "staff"
    if spot["type"] == "disabled":
        return bool(user["disabled"])
    return False


def expire_holds(conn, now):
    """Cancel holds older than 60 minutes and charge the full hour of holding."""
    limit = now - pricing.MAX_HOLD_MIN * 60
    for b in conn.execute("SELECT * FROM bookings WHERE status='hold' AND created_at<=?", (limit,)).fetchall():
        cost = pricing.hold_cost(b["base_rate"], pricing.MAX_HOLD_MIN)
        conn.execute("UPDATE bookings SET status='expired', hold_cost=?, left_at=? WHERE id=?",
                     (cost, b["created_at"] + pricing.MAX_HOLD_MIN * 60, b["id"]))
        log(conn, now, "expired", spot=b["spot_id"], plate=b["plate"], cost=round(cost, 2))
    conn.commit()


def book(conn, now, user_id, spot_id, eta_min=None):
    user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    if not user or not spot:
        raise ParkingError("not_found")
    if conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status IN ('hold','parked')", (user_id,)).fetchone():
        raise ParkingError("one_booking")
    if conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone():
        raise ParkingError("spot_busy")
    if not can_use(user, spot):
        raise ParkingError("not_allowed", type=spot["type"])
    base = pricing.park_price(tariffs(conn), now) * pricing.hold_pct(load(conn))
    eta_at = now + eta_min * 60 if eta_min else None
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at,"
                 " eta_at, base_rate) VALUES (?,?,?,?,?,?,?,?)",
                 (user_id, user["plate"], spot_id, "app", "hold", now, eta_at, base))
    log(conn, now, "booked", spot=spot_id, plate=user["plate"], eta=eta_min, rate=round(base, 2))
    conn.commit()


def cancel(conn, now, user_id):
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='hold'", (user_id,)).fetchone()
    if not b:
        raise ParkingError("no_hold")
    minutes = (now - b["created_at"]) / 60
    cost = 0.0 if minutes <= pricing.FREE_CANCEL_MIN else pricing.hold_cost(b["base_rate"], minutes)
    conn.execute("UPDATE bookings SET status='cancelled', hold_cost=?, left_at=? WHERE id=?", (cost, now, b["id"]))
    log(conn, now, "cancelled", spot=b["spot_id"], plate=b["plate"], cost=round(cost, 2))
    conn.commit()


def gate_enter(conn, now, plate):
    """The camera read `plate` at the entrance. Open only for a booked car."""
    plate = plate.strip().upper()
    inside = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    if inside:
        return {"open": False, "reason": "already_inside", "spot": inside["spot_id"]}
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='hold'", (plate,)).fetchone()
    if not b:
        log(conn, now, "gate_denied", plate=plate)
        conn.commit()
        return {"open": False, "reason": "no_booking", "plate": plate}
    minutes = (now - b["created_at"]) / 60
    cost = pricing.hold_cost(b["base_rate"], minutes)
    diff = round((now - b["eta_at"]) / 60) if b["eta_at"] else None
    conn.execute("UPDATE bookings SET status='parked', arrived_at=?, hold_cost=? WHERE id=?", (now, cost, b["id"]))
    log(conn, now, "entered", spot=b["spot_id"], plate=plate, diff=diff)
    conn.commit()
    return {"open": True, "spot": b["spot_id"], "diff": diff}


def gate_exit(conn, now, plate):
    plate = plate.strip().upper()
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
    if not b:
        return {"open": False, "reason": "not_inside", "plate": plate}
    park = pricing.park_cost(tariffs(conn), b["arrived_at"], now)
    conn.execute("UPDATE bookings SET status='done', left_at=?, park_cost=? WHERE id=?", (now, park, b["id"]))
    total = (b["hold_cost"] or 0) + park
    log(conn, now, "exited", spot=b["spot_id"], plate=plate, total=round(total, 2))
    conn.commit()
    return {"open": True, "spot": b["spot_id"], "hold_cost": b["hold_cost"] or 0,
            "park_cost": park, "total": total,
            "minutes": round((now - b["arrived_at"]) / 60), "guest": b["created_by"] == "guard"}


def suggest_spot(conn, allowed_types=("regular",)):
    """Best free spot of the allowed types, found by the Search module (A*)."""
    import json
    import search
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
    spots = [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"],
              "pts": json.loads(r["pts"])} for r in conn.execute("SELECT * FROM spots")]
    ranked = search.best_spots(spots, {s["id"] for s in spots} - busy,
                               lambda s: s["type"] in allowed_types, limit=1)
    return ranked[0]["spot"] if ranked else None


def guard_register(conn, now, plate, guest_name, spot_id=None):
    """The guard enters a guest's data at the gate; this counts as a booking."""
    plate = plate.strip().upper()
    if conn.execute("SELECT 1 FROM bookings WHERE plate=? AND status IN ('hold','parked')", (plate,)).fetchone():
        raise ParkingError("plate_active")
    spot_id = spot_id or suggest_spot(conn, ("regular", "vip"))
    if not spot_id:
        raise ParkingError("lot_full")
    if conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot_id,)).fetchone():
        raise ParkingError("spot_busy")
    conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at, base_rate,"
                 " arrived_at, guest_name) VALUES (?,?,?,?,?,?,?,?)",
                 (plate, spot_id, "guard", "parked", now, 0, now, guest_name))
    log(conn, now, "guest", spot=spot_id, plate=plate, name=guest_name)
    conn.commit()
    return {"open": True, "spot": spot_id}
