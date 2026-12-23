"""Who may come: the administrator adds drivers, their cars, and VIP guests.

  driver   gets the app and a virtual balance like the demo drivers; the role decides the spots (rules R1-R5)
  car      a driver may have several; the barrier opens for any of them, and the booking moves to the one that came
  guest    an invitation is a promise without a chance to weigh: the spot (VIP first) is kept from 15 minutes before
           the time until an hour after it, costs nothing, and nobody else can get it
"""
import parking
import promises
from db import log

ROLES = ("student", "staff", "vip")
START_BALANCE = 20.0           # GEL, virtual, as the demo drivers have
INVITE_DAYS = 8


def _name(name):
    if not name.strip():
        raise parking.ParkingError("bad_name")
    return name.strip()


def _new_plate(conn, plate):
    """A plate belongs to one driver only, and to nobody who is here or invited."""
    if parking.owner(conn, plate):
        raise parking.ParkingError("plate_taken")
    b = conn.execute("SELECT * FROM bookings WHERE plate=? AND status IN ('hold','parked','promise')", (plate,)).fetchone()
    if b:
        raise parking.ParkingError("plate_active", spot=b["spot_id"], status=b["status"])


def _driver(conn, user_id):
    user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    if not user:
        raise parking.ParkingError("not_found")
    return user


def add_driver(conn, now, name, plate, role, accessible):
    name = _name(name)
    if role not in ROLES:
        raise parking.ParkingError("bad_input", field="role")
    _new_plate(conn, plate)
    # never the number of a removed driver: their old visits are not this person's
    new = 1 + max(conn.execute(f"SELECT COALESCE(MAX({c}), 0) FROM {t}").fetchone()[0]
                  for t, c in (("users", "id"), ("bookings", "user_id"), ("visits", "user_id"), ("calls", "user_id")))
    conn.execute("INSERT INTO users (id, name, role, plate, disabled, balance) VALUES (?,?,?,?,?,?)",
                 (new, name, role, plate, int(accessible), START_BALANCE))
    log(conn, now, "driver_added", plate=plate, name=name)
    conn.commit()
    return {"id": new}


def remove_driver(conn, now, user_id):
    user = _driver(conn, user_id)
    if conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status IN ('hold','parked','promise')", (user_id,)).fetchone():
        raise parking.ParkingError("driver_active")
    conn.execute("DELETE FROM cars WHERE user_id=?", (user_id,))
    conn.execute("UPDATE calls SET closed_at=? WHERE user_id=? AND closed_at IS NULL", (now, user_id))
    conn.execute("DELETE FROM users WHERE id=?", (user_id,))
    log(conn, now, "driver_removed", plate=user["plate"], name=user["name"])
    conn.commit()
    return {}


def add_car(conn, now, user_id, plate):
    user = _driver(conn, user_id)
    _new_plate(conn, plate)
    conn.execute("INSERT INTO cars (plate, user_id) VALUES (?,?)", (plate, user_id))
    log(conn, now, "car_added", plate=plate, name=user["name"])
    conn.commit()
    return {}


def remove_car(conn, now, plate):
    """Only a car that is not in use now: every driver keeps at least one."""
    if not conn.execute("DELETE FROM cars WHERE plate=?", (plate,)).rowcount:
        raise parking.ParkingError("not_found")
    conn.commit()
    return {}


def invite(conn, now, name, plate, T):
    name = _name(name)
    _new_plate(conn, plate)
    if T < now - 60:
        raise parking.ParkingError("bad_time")
    if T > now + INVITE_DAYS * 86400:
        raise parking.ParkingError("too_far")
    cur = conn.execute("INSERT INTO bookings (plate, guest_name, created_by, status, created_at, eta_at, base_rate, free, role, kind, promised_at)"
                       " VALUES (?,?,'admin','promise',?,?,0,1,'guest','promise',?)", (plate, name, now, T, now))
    log(conn, now, "invited", plate=plate, name=name, t=T)
    promises.ask_late(conn, now)
    conn.commit()
    return {"id": cur.lastrowid, "t": T}


def uninvite(conn, now, booking_id):
    b = conn.execute("SELECT * FROM bookings WHERE id=? AND created_by='admin' AND status IN ('promise','hold')", (booking_id,)).fetchone()
    if not b:
        raise parking.ParkingError("not_found")
    conn.execute("UPDATE bookings SET status='cancelled', left_at=? WHERE id=?", (now, booking_id))
    log(conn, now, "invite_cancelled", plate=b["plate"], name=b["guest_name"])
    conn.commit()
    return {}
