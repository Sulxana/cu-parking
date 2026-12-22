"""'Somebody stands on my spot': find the driver another place and repair the record of the yard.

The yard has no sensors: the system knows only who was sent where. One car on a wrong spot makes the
record wrong in two places, and the next drivers are sent to spots that are taken. So the report is
used twice: the driver gets a new spot, and the record is corrected.

  Knowledge    rules T1-T4: this car stands here -> its own spot must be empty -> it may be given away
  Uncertainty  no plate given: Bayes ranks the cars that could be standing there
  Search       A* from the taken spot (where the driver is now), not from the gate

The driver never learns whose car it is; the guard sees the plates and checks the likely spots.
"""
import json
import math

import knowledge
import parking
import search
from db import log

REPORT_MIN = 15          # minutes after the entry in which a driver may report
MAX_REPORTS = 2          # per visit
NEAR_M = 12.0            # assumption: people take a wrong spot near their own (the chance falls with distance)
SUSPECTS = 3


def _spots(conn):
    return [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"], "pts": json.loads(r["pts"])}
            for r in conn.execute("SELECT * FROM spots")]


def can_report(b, now):
    return b["status"] == "parked" and b["user_id"] is not None and now - b["arrived_at"] <= REPORT_MIN * 60 \
        and (b["reports"] or 0) < MAX_REPORTS


def report(conn, now, user_id, plate=None):
    """The driver's own spot is taken; `plate`: the car that stands there, if they typed it."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='parked'", (user_id,)).fetchone()
    if not b:
        raise parking.ParkingError("not_parked")
    if not can_report(b, now):
        raise parking.ParkingError("report_late")
    plate = (plate or "").strip().upper()
    if plate == b["plate"]:
        raise parking.ParkingError("bad_plate")
    other = conn.execute("SELECT * FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone() if plate else None
    spots, taken = _spots(conn), b["spot_id"]
    kind = {s["id"]: s["type"] for s in spots}
    user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    types = parking.allowed_types(user)
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
    free = {s for s, t in kind.items() if s not in busy and t in types}
    kb = knowledge.decide_taken(other is not None, other is not None and kind[other["spot_id"]] in types, bool(free))
    if kb.holds("swap_allowed"):                          # its own spot is empty, whatever the record says
        free.add(other["spot_id"])
    if not free:
        raise parking.ParkingError("no_other_spot")
    metres, new = min((search.between(spots, taken, s)[0], s) for s in free)      # the nearest from here
    # both records are corrected together
    if other:
        conn.execute("UPDATE bookings SET spot_id=? WHERE id=?", (taken, other["id"]))
    else:                                                 # an unknown car: nobody else may be sent to this spot
        cur = conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at, arrived_at, base_rate, role)"
                           " VALUES (?,?,'report','parked',?,?,0,'student')", (plate or "?" + taken, taken, now, now))
        if not plate:
            conn.execute("INSERT INTO cases (booking_id, spot_id, since) VALUES (?,?,?)",
                         (cur.lastrowid, taken, _last_empty(conn, taken, b)))
    conn.execute("UPDATE bookings SET spot_id=?, reports=reports+1, moved_from=?, moved_at=? WHERE id=?", (new, taken, now, b["id"]))
    log(conn, now, "spot_taken", plate=b["plate"], spot=taken, to=new, other=plate or "?")
    conn.commit()
    return {"from": taken, "to": new, "metres": round(metres), "own_spot": bool(other and new == other["spot_id"]),
            "why": [r for _, r, _ in kb.why("move_driver")]}


def _last_empty(conn, spot, b):
    """The wrong car came after the previous car left this spot."""
    r = conn.execute("SELECT MAX(left_at) FROM bookings WHERE spot_id=? AND status='done' AND id != ? AND left_at <= ?",
                     (spot, b["id"], b["arrived_at"])).fetchone()[0]
    return r or 0


def cases(conn):
    """Open cases for the guard: the taken spot and the most likely cars, each with its chance."""
    out = []
    for c in conn.execute("SELECT c.* FROM cases c JOIN bookings b ON b.id=c.booking_id WHERE b.status='parked'").fetchall():
        out.append({"id": c["booking_id"], "spot": c["spot_id"], "suspects": suspects(conn, c)})
    return out


def suspects(conn, case):
    """Bayes with two clues: P(this car | evidence) is proportional to
         exp(-distance between its own spot and the taken one / 12 m)   people miss their spot by a little
       x 1 if it came after the taken spot was last empty, else 0.05   (an earlier car could not take it).
    The cars whose own spot the guard has seen occupied are ruled out."""
    seen = set(filter(None, case["seen"].split(",")))
    spots = _spots(conn)
    score = {}
    for b in conn.execute("SELECT * FROM bookings WHERE status='parked' AND created_by != 'report'").fetchall():
        if b["spot_id"] in seen or b["moved_at"]:
            continue
        d = search.between(spots, case["spot_id"], b["spot_id"])[0]
        score[(b["spot_id"], b["plate"])] = math.exp(-d / NEAR_M) * (1.0 if b["arrived_at"] >= case["since"] else 0.05)
    total = sum(score.values()) or 1.0
    top = sorted(score.items(), key=lambda x: -x[1])[:SUSPECTS]
    return [{"spot": s, "plate": p, "p": round(v / total, 2)} for (s, p), v in top]


def guard_saw(conn, now, case_id, spot, empty):
    """The guard looked at a suspect's spot. Empty: that car is the one, its record moves to the taken
    spot and its own spot is free again. Occupied: ruled out, the next car comes up."""
    c = conn.execute("SELECT * FROM cases WHERE booking_id=?", (case_id,)).fetchone()
    b = conn.execute("SELECT * FROM bookings WHERE spot_id=? AND status='parked'", (spot,)).fetchone()
    if not c or not b or b["id"] == case_id:
        raise parking.ParkingError("not_found")
    if empty:
        conn.execute("DELETE FROM bookings WHERE id=?", (case_id,))
        conn.execute("UPDATE bookings SET spot_id=? WHERE id=?", (c["spot_id"], b["id"]))
        conn.execute("DELETE FROM cases WHERE booking_id=?", (case_id,))
        log(conn, now, "case_solved", plate=b["plate"], spot=c["spot_id"], free=spot)
    else:
        conn.execute("UPDATE cases SET seen=? WHERE booking_id=?", (",".join(filter(None, [c["seen"], spot])), case_id))
    conn.commit()
    return {"solved": bool(empty)}
