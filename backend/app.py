"""CU Parking: Flask server. Run: python backend/app.py, then open http://localhost:5000"""
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
from datetime import datetime, timedelta

from flask import Flask, jsonify, request, send_from_directory

import db
import disputes
import forecast
import make_cert
import parking
import people
import pricing
import ml
import knowledge
import nlp
import optimize
import promises
import search
import simulate
import uncertainty
import vision
from barrier import Barrier
from clock import SimClock

STATIC = os.path.join(os.path.dirname(__file__), "..", "static")
app = Flask(__name__, static_folder=STATIC, static_url_path="")
clock = SimClock()
conn = db.connect()
lock = threading.Lock()
db.init(conn, clock.now())
forecaster = forecast.Forecaster()
models = promises.Models()       # departure model + arrival rates for promises
parser = nlp.Parser()             # it also cross-validates itself: parser.accuracy, parser.cut
opt_report = {}
CLOCK_SAVE_EVERY = 5      # real seconds between saves of the demo clock
_clock_saved_at = 0.0


def save_clock(force=False):
    """Remember the demo time in the database, so a restart continues from it."""
    global _clock_saved_at
    if force or time.time() - _clock_saved_at >= CLOCK_SAVE_EVERY:
        conn.execute("INSERT OR REPLACE INTO settings VALUES ('clock', ?)",
                     (json.dumps({"sim": clock.now(), "speed": clock.speed}),))
        conn.commit()
        _clock_saved_at = time.time()


def restore_clock():
    """After a restart the clock would jump back to 09:50 while the database keeps later
    bookings (negative minutes, odd costs). Continue from the saved time instead,
    and never from a moment earlier than the last logged event."""
    row = conn.execute("SELECT v FROM settings WHERE k='clock'").fetchone()
    latest = conn.execute("SELECT MAX(ts) FROM events").fetchone()[0] or 0
    if row:
        saved = json.loads(row[0])
        clock.restore(max(saved["sim"], latest), saved["speed"])
    elif latest > clock.now():
        clock.restore(latest, clock.speed)


restore_clock()


def recompute(now=None, announced=False):
    """ML + Optimization: learn from the days that have ended, forecast today and tomorrow, then choose hourly
    prices. announced=True (the nightly run): the prices of today were shown to the drivers yesterday, they stay."""
    global opt_report, planned_for
    now = now or clock.now()
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    planned_for = today.date()
    forecast.record_days(conn, now)
    forecaster.fit(*([dict(r) for r in conn.execute(f"SELECT * FROM {t}")] for t in ("occupancy", "attempts", "visits")))
    models.fit(conn)
    if not announced:
        parser.load([(r["text"], r["intent"]) for r in conn.execute("SELECT * FROM phrases ORDER BY ts")])
    table = parking.tariffs(conn)
    # the hours that are over keep the price they had: cars that are inside have already used them
    key = today.strftime("%Y-%m-%d")
    conn.execute("DELETE FROM prices WHERE day>? OR (day=? AND hour>=?) OR day<?",
                 (key, key, 24 if announced else datetime.fromtimestamp(now).hour, (today - timedelta(days=7)).strftime("%Y-%m-%d")))
    for day in (today, today + timedelta(days=1)):
        fc = forecaster.day(day)
        if not fc:                                             # nothing to learn from: the table prices apply
            continue
        typed = [bool((pricing.tariff_row(table, f["hour"]) or {}).get("manual")) for f in fc]      # typed in by the administrator: untouched
        base = [pricing.park_price(table, day.replace(hour=f["hour"]).timestamp()) for f in fc]
        prices, report = optimize.optimise([f["demand"] for f in fc], base, fixed=typed)
        for f, b, p in zip(fc, base, prices):
            conn.execute("INSERT OR IGNORE INTO prices (day, hour, base, price, forecast, low, high, demand) VALUES (?,?,?,?,?,?,?,?)",
                         (day.strftime("%Y-%m-%d"), f["hour"], b, p, f["busy"], f["low"], f["high"], f["demand"]))
        if day != today:
            opt_report = {**report, "day": day.strftime("%Y-%m-%d"), **forecaster.report(),
                          "stay_mae": round(models.stay.mae), "stay_base": round(models.stay.mae_base),
                          "stay_n": models.stay.n, "stay_k": ml.StayModel.K,
                          "nlp_acc": round(parser.accuracy, 3), "nlp_n": parser.n, "nlp_acts": round(parser.acts, 2),
                          "nlp_lessons": len(parser.lessons)}
    conn.commit()


recompute()
SIM = {"status": "idle", "result": None, "error": None}     # day simulation: today's rules vs promises
_row = conn.execute("SELECT v FROM settings WHERE k='sim'").fetchone()
if _row:
    SIM.update(status="done", result=json.loads(_row[0]))


def start_simulation(days=8):
    """Play simulated weekdays with both policies in the background (1-3 minutes of work);
    the admin card shows the averages. Call with the lock held (reads the tariffs)."""
    if SIM["status"] == "running":
        return
    SIM.update(status="running", error=None)
    table, now = parking.tariffs(conn), clock.now()

    def work():
        try:
            res = simulate.compare(models, table, now, days=days)
            with lock:
                conn.execute("INSERT OR REPLACE INTO settings VALUES ('sim', ?)", (json.dumps(res),))
                conn.commit()
            SIM.update(status="done", result=res)
        except Exception as e:                       # the dashboard must keep working
            SIM.update(status="error", error=str(e)[:200])
    threading.Thread(target=work, daemon=True).start()


def keep_simulation():
    """A reset rebuilds the database; the finished comparison is still true, so save it again."""
    if SIM["result"]:
        conn.execute("INSERT OR REPLACE INTO settings VALUES ('sim', ?)", (json.dumps(SIM["result"]),))
        conn.commit()


if "corrected" not in (SIM["result"] or {}) and __name__ == "__main__":
    # wait until TensorFlow has loaded before spending the CPU on the simulation
    threading.Timer(25, lambda: start_with_lock()).start()


def start_with_lock():
    with lock:
        start_simulation()


recogniser = vision.Recogniser()
threading.Thread(target=recogniser.load, daemon=True).start()   # TensorFlow loads in the background


# ---------------- checking what the clients send ----------------

def body():
    b = request.get_json(silent=True)
    return b if isinstance(b, dict) else {}


def number(b, name, low, high, default=None, error="bad_input"):
    """A finite number between low and high; anything else is refused, before anything has changed."""
    v = b.get(name, default)
    try:
        v = None if isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        v = None
    if v is None or not low <= v <= high:                 # NaN fails every comparison, so it is refused too
        raise parking.ParkingError(error, field=name)
    return v


def user_of(b, low=1, default=None):
    v = number(b, "user_id", low, 10 ** 9, default=default)
    if v != int(v):                                       # 1.5 is nobody
        raise parking.ParkingError("bad_input", field="user_id")
    return int(v)


def text_of(b, name, longest=60, default=None):
    v = b.get(name, default)
    if not isinstance(v, str) or len(v) > longest:
        raise parking.ParkingError("bad_input", field=name)
    return v.strip()


@app.before_request
def only_our_pages():
    """A page of another website, open in the same browser, must not press our buttons ("start over", "top up")."""
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and origin.split("://")[-1] != request.host:
        return jsonify({"ok": False, "error": "other_site"}), 403


@app.after_request
def safe_headers(r):
    r.headers["X-Content-Type-Options"] = "nosniff"                  # a file is never run as something else
    r.headers["Content-Security-Policy"] = "frame-ancestors 'self'"  # nobody shows our buttons inside their page
    return r


@app.errorhandler(parking.ParkingError)
def refused(e):
    return jsonify({"ok": False, "error": e.code, **e.data}), 400


def day_start(ts):
    return datetime.fromtimestamp(ts).replace(hour=0, minute=0, second=0).timestamp()


def spot_dicts():
    return [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"], "pts": json.loads(r["pts"])}
            for r in conn.execute("SELECT * FROM spots")]


# What happened last at each barrier. The guard's panel, the barrier phone and the driver's app all look here:
# the camera sees a car on one device, the guard takes the cash on another one, and the barrier opens on both.
lanes = {"enter": {}, "exit": {}}
_lane_n = 0


# The last thing each AI part really did, for the "7 directions" card of the admin: the audience sees every
# method at work while the phone is used. Not stored: it starts empty after a reset or a restart.
ai_last = {}


# The printed barrier on the USB (backend/barrier.py). Off here: only the started server opens a port, never a test.
barrier = Barrier("off")
# Two camera phones stand close to each other: the exit camera must not charge a car that is just driving in.
PASSAGE_S = 10             # real seconds
passed = {}                # plate -> (enter | exit, until when the camera of the other direction ignores it)
AGAIN_S, AGAIN_FAILED_S = 120, 600       # how long the guard may raise the barrier again (longer if the order failed)


def ai_did(part, **what):
    ai_last[part] = {**what, "t": clock.now()}


def ai_card():
    """The last deeds of every AI part. A search may come from anywhere (the button, a sentence, a promise that
    gets its spot, the guard), so the search module remembers it and its cost is worked out here, once."""
    if search.last:
        (won, busy), search.last = search.last, None
        cells, blind = search.effort(spot_dicts(), won["spot"], busy)
        ai_did("search", spot=won["spot"], walk=won["walk_m"], drive=won["drive_m"], cells=cells, blind=blind)
    return {**ai_last, "rules": len(knowledge.RULES)}


def at_gate(kind, result, by):
    """Show a decision at a barrier. by: camera | guard | app"""
    global _lane_n
    if result.get("why"):
        ai_did("knowledge", why=result["why"], open=bool(result.get("open")), kind=kind, plate=result.get("plate"))
    _lane_n += 1
    u = parking.owner(conn, result.get("plate"))
    if not u and not result.get("guest"):                   # a guest the administrator invited
        u = conn.execute("SELECT guest_name AS name FROM bookings WHERE plate=? AND created_by='admin' ORDER BY id DESC LIMIT 1", (result.get("plate"),)).fetchone()
    lanes[kind] = {**result, "kind": kind, "n": _lane_n, "at": clock.now(), "real": time.time(), "by": by,
                   "name": u["name"] if u else result.get("guest")}
    if result.get("open") is True:                          # the only place that moves the real barrier; the payment is stored by now
        passed[result.get("plate")] = (kind, time.monotonic() + PASSAGE_S)
        lanes[kind]["order"] = barrier.raise_it()
    return result


def require_barrier():
    """The real barrier got lost: nobody drives in and nobody pays until it is back, or the guard goes on without it."""
    if barrier.lost():
        raise parking.ParkingError("gate_offline")


def lane_waits(plate=None):
    """Is a car (this car) standing at the exit now, with something left to pay?"""
    x = lanes["exit"]
    return bool(x) and x.get("reason") in ("pay", "ready") and time.time() - x["real"] < 600 and plate in (None, x["plate"])


def clear_lanes():
    global _seen_until
    _seen_until = clock.now()                  # another day begins: nothing to catch up with
    lanes.update(enter={}, exit={})
    passed.clear()
    ai_last.clear()
    search.last = None


_seen_until = clock.now()  # the moment up to which the yard is up to date
MAX_STEPS = 240            # a jump of a whole day is made in steps of 6 minutes, a short one minute by minute


def catch_up():
    """Bring the yard up to date before anybody looks at it or acts on it; returns the time. Everything that
    happens by itself happens here. After a gap (the presenter jumped an hour ahead, the laptop slept) the time
    in between is lived through step by step, so a promise for 11:00 gets its spot at 10:45 and not at 15:00."""
    global _seen_until
    now = clock.now()
    step = max(60.0, (now - _seen_until) / MAX_STEPS)
    while _seen_until + step < now:
        _seen_until += step
        live_until(_seen_until)
    _seen_until = now
    live_until(now)
    return now


def live_until(ts):
    if datetime.fromtimestamp(ts).date() != planned_for:       # midnight: yesterday becomes an example, tomorrow gets its prices
        recompute(ts, announced=True)
    parking.expire_holds(conn, ts)           # holds older than an hour end
    promises.live_yard(conn, ts, models, {lanes["exit"].get("plate")} if lane_waits() else ())     # demo: anonymous cars leave at their simulated time
    promises.tick(conn, ts, models)          # promises get their spots / are watched / fail


HEARTBEAT_S = 1.0          # real seconds


def heartbeat():
    """The server's own clock: promises get their spots and bookings end on time even if no phone, guard
    screen or camera is open. Started with the server, not by the tests."""
    while True:
        time.sleep(HEARTBEAT_S)
        try:
            with lock:
                catch_up()
                save_clock()
        except Exception as e:                       # one bad second must not stop the clock
            print("Clock:", repr(e))


def state(user_id, role="admin"):
    """What one screen shows. The guard and the admin see the whole yard; a driver gets their own data
    and an anonymous yard (see driver_view)."""
    now = catch_up()
    save_clock()
    tariffs = parking.tariffs(conn)
    load = parking.load(conn)
    price_at = parking.price_at(conn)
    price = price_at(now)
    active = {r["spot_id"]: dict(r) for r in conn.execute(
        "SELECT * FROM bookings WHERE status IN ('hold','parked')")}
    spots = []
    for r in conn.execute("SELECT * FROM spots"):
        b = active.get(r["id"])
        spots.append({"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"],
                      "pts": json.loads(r["pts"]),
                      "status": b["status"] if b else "free",
                      "mine": bool(b and user_id and b["user_id"] == user_id),
                      "plate": b["plate"] if b else None})
    my = None
    if user_id:
        r = conn.execute("SELECT * FROM bookings WHERE user_id=? AND created_by != 'history' ORDER BY id DESC LIMIT 1",
                         (user_id,)).fetchone()
        if r:
            my = dict(r)
            if r["status"] == "hold":
                mins = (now - r["created_at"]) / 60
                my["live_minutes"] = int(mins)
                my["live_cost"] = parking.hold_so_far(r, mins)
                my["mult"] = pricing.hold_mult(int((r["held_before"] or 0) + mins))
                my["cancel_cost"] = parking.cancel_cost(r, now)          # said on the button before anybody presses it
                route = search.best_spots(spot_dicts(), {r["spot_id"]}, lambda s: True, limit=1)   # A*: gate -> my spot
                my["route"] = route[0]["path"] if route else None
                my["foot"] = search.walk_from(spot_dicts(), r["spot_id"], set(active))[1]     # A*: my spot -> the building
                # "are you still coming?": the question stands while a promise waits
                if r["asked_at"] is not None and conn.execute("SELECT 1 FROM bookings WHERE status='promise'").fetchone():
                    my["kept_until"] = promises.kept_until(conn, r)
            elif r["status"] == "parked":
                my["live_minutes"] = int((now - r["arrived_at"]) / 60)
                price_fn = parking.booking_price(conn, r)
                my["live_cost"] = 0.0 if r["free"] else pricing.park_cost(price_fn, r["arrived_at"], now)
                my["bill"] = parking.bill(conn, r, now)
                my["at_exit"] = lane_waits(r["plate"]) and not lanes["exit"].get("quote")
                my["price_now"] = price_fn(now)
                pool = models.pool(r["id"], r["arrived_at"], r["role"] or "student", r["user_id"])
                my["can_report"] = disputes.can_report(r, now)
                if r["moved_at"] and now - r["moved_at"] < 10 * 60:        # sent to another spot: the way there (A*)
                    my["route"] = search.between(spot_dicts(), r["moved_from"], r["spot_id"])[1]
                my["leave_pred"] = models.stay.predict_leave(pool, r["arrived_at"], now, r["leave_at"])
            elif r["status"] == "done":
                my["paid_by"] = parking.paid_by(conn, r["id"])
            elif r["status"] == "promise":
                my["assign_at"] = r["eta_at"] - promises.LEAD_MIN * 60
                my["minutes_to_assign"] = max(0, int((my["assign_at"] - now) / 60))
    d0 = day_start(now)
    revenue = conn.execute("SELECT COALESCE(SUM(hold_cost+park_cost-compensation),0) FROM bookings "
                           "WHERE status IN ('done','cancelled','expired','released','failed') AND left_at>=?",
                           (d0,)).fetchone()[0]
    arrivals = [dict(r) for r in conn.execute(
        "SELECT plate, spot_id, eta_at, arrived_at, created_by, guest_name FROM bookings "
        "WHERE arrived_at IS NOT NULL AND arrived_at>=? ORDER BY arrived_at DESC LIMIT 15", (d0,))]
    events = [{"ts": r["ts"], "kind": r["kind"], **json.loads(r["data"])}
              for r in conn.execute("SELECT * FROM events ORDER BY ts DESC, id DESC LIMIT 25")]
    # Uncertainty: reliability of each driver and no-show chance of each active booking
    rel = {}
    for u in conn.execute("SELECT id FROM users"):
        rel[u["id"]] = promises._reliability(conn, u["id"])
    holds = []
    for b in conn.execute("SELECT * FROM bookings WHERE status='hold' ORDER BY created_at"):
        r = rel.get(b["user_id"]) or uncertainty.reliability([])
        holds.append({"plate": b["plate"], "spot": b["spot_id"], "minutes": int((now - b["created_at"]) / 60),
                      "p_show": r["p_show"], "p_noshow": promises.no_show(conn, b, now, r),
                      "asked": b["asked_at"] is not None})
    # ML + Optimization: today's and tomorrow's hourly prices, and a hint about a cheaper hour soon
    today_key, tomorrow_key = ((datetime.fromtimestamp(now) + timedelta(days=d)).strftime("%Y-%m-%d") for d in (0, 1))
    price_rows = [dict(r) for r in conn.execute("SELECT * FROM prices ORDER BY day, hour")]
    hint = None
    for k in range(1, 4):
        t = now + k * 3600
        hour_start = datetime.fromtimestamp(t).replace(minute=0, second=0, microsecond=0)
        p = price_at(hour_start.timestamp())
        if p <= price - 0.2:
            hint = {"at": hour_start.timestamp(), "price": p}
            break
    counts = {"free": sum(s["status"] == "free" for s in spots),
              "hold": sum(s["status"] == "hold" for s in spots),
              "parked": sum(s["status"] == "parked" for s in spots)}
    # promises: the waiting ones (with their current chance) and the predicted departures of parked cars
    names = {u["id"]: u["name"] for u in conn.execute("SELECT id, name FROM users")}
    plist = [{"id": b["id"], "plate": b["plate"], "name": names.get(b["user_id"]) or b["guest_name"], "invited": b["created_by"] == "admin", "t": b["eta_at"], "p": b["p_accept"],
              "risk": b["risk"], "status": b["status"], "spot": b["spot_id"], "made": b["promised_at"]}
             for b in conn.execute("SELECT * FROM bookings WHERE kind='promise' AND (status='promise' OR "
                                   "(status IN ('hold','parked','failed','done') AND promised_at>=?)) ORDER BY eta_at",
                                   (d0,))]
    preds = promises.predictions(conn, now, models)
    for s in spots:
        p = preds.get(s["id"]) if s["status"] == "parked" else None
        s["leave"] = round(p["median"]) if p else None
        s["leave_declared"] = bool(p and p["declared"])
    free_for_me = None
    if user_id:
        u = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if u:
            types = promises.allowed_types(u)
            free_for_me = sum(1 for s in spots if s["status"] == "free" and s["type"] in types)
    out = {"now": now, "epoch": (conn.execute("SELECT v FROM settings WHERE k='epoch'").fetchone() or [""])[0], "speed": clock.speed, "load": load, "park_price": price,
            "promises": plist, "free_for_me": free_for_me, "theta": promises.threshold(conn),
            "lead_min": promises.LEAD_MIN, "grace_min": promises.GRACE_MIN,
            "held_before": parking.held_before(conn, now, user_id) if user_id else 0, "hold_rate": price * pricing.hold_pct(load), "hold_pct": pricing.hold_pct(load),
            "spots": spots, "tariffs": tariffs, "my": my, "counts": counts,
            "revenue": revenue, "arrivals": arrivals, "events": events,
            "users": [{**dict(r), "cars": [x["plate"] for x in conn.execute("SELECT plate FROM cars WHERE user_id=? ORDER BY plate", (r["id"],))], "reliability": rel[r["id"]], "usual_stay": models.usual.get(r["id"])}
                      for r in conn.execute("SELECT * FROM users")],
            "holds": holds, "expected_arrivals": sum(1 - h["p_noshow"] for h in holds),
            "dynamic": parking.dynamic_on(conn), "live": promises.live_on(conn), "hint": hint, "opt": {**opt_report, "stay_real": models.real},
            "prices_today": [r for r in price_rows if r["day"] == today_key],
            "prices_tomorrow": [r for r in price_rows if r["day"] == tomorrow_key],
            "calls": open_calls(), "my_call": (conn.execute("SELECT ts FROM calls WHERE user_id=? AND closed_at IS NULL", (user_id,)).fetchone() or [None])[0],
            "cases": disputes.cases(conn), "barrier": barrier.status(), "ai": ai_card() if role in ("guard", "admin") else None,
            "parked_list": [{**{k: r[k] for k in ("plate", "spot_id", "arrived_at", "created_by", "guest_name")},
                             "name": names.get(r["user_id"]) or r["guest_name"], "app_user": r["user_id"] is not None,
                             "cash_chosen": bool(r["cash_chosen"]), **{k: v for k, v in parking.bill(conn, r, now, price_at).items() if k in ("due", "minutes", "free", "paid")}}
                            for r in conn.execute("SELECT * FROM bookings WHERE status='parked' ORDER BY arrived_at DESC")],
            "lanes": {k: {**v, "age": round(time.time() - v["real"])} if v else {} for k, v in lanes.items()}, "moves": moves(names, d0), "cash": dict(conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS sum, COUNT(*) AS n FROM payments WHERE method='cash' AND ts>=?", (d0,)).fetchone())}
    return out if role in ("guard", "admin") else driver_view(out, user_id)


def moves(names, since, limit=8):
    """The last cars through the gate, newest first: who, where, when, and how they paid."""
    rows = [{"kind": k, "plate": r["plate"], "spot": r["spot_id"], "t": r["t"], "name": names.get(r["user_id"]) or r["guest_name"],
             "by_guard": r["created_by"] == "guard", **({} if k == "enter" else {
                 "total": round(r["hold_cost"] + r["park_cost"], 2), "method": parking.paid_by(conn, r["id"]) or ("free" if r["free"] else None)})}
            for k, col, st in (("enter", "arrived_at", "'parked','done'"), ("exit", "left_at", "'done'"))
            for r in conn.execute(f"SELECT *, {col} AS t FROM bookings WHERE status IN ({st}) AND {col}>=? AND created_by != 'history' "
                                  f"ORDER BY {col} DESC LIMIT ?", (since, limit))]
    return sorted(rows, key=lambda x: -x["t"])[:limit]


def driver_view(s, user_id):
    """Data minimisation: a driver's phone never receives whose car stands where, other drivers' plates,
    reliability, balances, promises or the journal, so it cannot show (or leak) them. The first names stay
    only because the demo switches between drivers without a login."""
    hidden = ("promises", "events", "holds", "arrivals", "parked_list", "revenue", "opt", "expected_arrivals", "cases", "calls",
              "lanes", "moves", "cash", "ai", "barrier")
    s = {k: v for k, v in s.items() if k not in hidden}
    s["spots"] = [{k: v for k, v in x.items() if k not in ("plate", "leave_declared")} for x in s["spots"]]
    s["users"] = [u if u["id"] == user_id else {k: u[k] for k in ("id", "name")} for u in s["users"]]
    return s


def run(fn, *args):
    """Do one action under the lock. Promises are brought up to date first; if the action is
    refused, nothing it started is kept (rollback)."""
    with lock:
        now = catch_up()
        try:
            return jsonify({"ok": True, "result": fn(conn, now, *args)})
        except parking.ParkingError as e:
            conn.rollback()
            if e.data.get("refused"):                # the yard is full: this demand is not in any booking
                forecast.refuse(conn, now, e.data.pop("refused"))
                conn.commit()
            return jsonify({"ok": False, "error": e.code, **e.data}), 400


PHONE_PORT = 5443
phone = {"ip": None}          # the laptop's address for the phones, kept current by watch_network


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/phone")
def phone_page():
    """QR codes for the phones; the addresses change by themselves with the Wi-Fi."""
    return send_from_directory(STATIC, "phone.html")


@app.get("/api/phone")
def api_phone():
    ip = phone["ip"]
    with lock:                    # the drivers of the three toy cars: each gets a code that opens their own account
        drivers = [dict(r) for r in conn.execute("SELECT id, name FROM users WHERE id IN (1, 2, 3) ORDER BY id")]
    return jsonify({"ip": ip, "url": f"https://{ip}:{PHONE_PORT}" if ip else None, "hotspot": ip == make_cert.HOTSPOT,
                    "drivers": drivers})


@app.get("/gate")
def gate_page():
    """A phone on a stand plays the barrier camera: it watches the lane and opens by itself."""
    return send_from_directory(STATIC, "gate.html")


@app.get("/api/state")
def api_state():
    with lock:
        return jsonify(state(request.args.get("user_id", type=int), request.args.get("role", "driver")))


@app.get("/api/best")
def api_best():
    """Search: the best free spot for this driver, with alternatives."""
    with lock:
        catch_up()
        user = conn.execute("SELECT * FROM users WHERE id=?", (request.args.get("user_id", type=int),)).fetchone()
        ranked = parking.rank_spots(conn, parking.allowed_types(user) if user else ("regular", "vip", "staff", "disabled"),
                                    special_first=bool(user))
    return jsonify({"ok": bool(ranked), "best": ranked})


@app.post("/api/nlp")
def api_nlp():
    """NLP: understand a typed request and act on it (book now, promise, cancel, late, leave, ask)."""
    b = body()
    text, uid = b.get("text") or "", user_of(b, 0, 0)
    if not isinstance(text, str):
        raise parking.ParkingError("bad_input", field="text")
    said = text.strip()[:200]
    with lock:
        now = catch_up()
        r = parser.read(said)
        text, intent, conf = r["text"], r["intent"], r["p"]
        meant = b.get("intent")                                          # the driver tapped "did you mean ..."
        if meant is not None:
            if meant not in nlp.EXAMPLES or not text:
                raise parking.ParkingError("bad_input", field="intent")
            intent, conf = "taken" if intent == "taken" else meant, 1.0
        slots = nlp.slots(text, now)
        out = {"intent": intent, "confidence": round(conf, 2), "top": r["top"], "slots": slots, "ok": True}
        user = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        mine = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status IN ('hold','parked','promise')",
                            (uid,)).fetchone()
        try:
            if not user:
                raise parking.ParkingError("not_found")
            if intent == "taken":                                        # nothing moves before the driver confirms
                if mine and mine["status"] == "parked":
                    plate = nlp.plate(text)
                    out.update(reply="nlp_taken_plate" if plate else "nlp_taken", confirm="taken", params={"plate": plate})
                else:
                    out.update(ok=False, reply="e_not_parked")
            elif intent == "problem" and (r["act"] or meant):              # no answer helps here: a person has to come
                out.update(reply="nlp_problem", params=call_guard(now, uid, said))
            elif not any(ch.isalpha() for ch in text):
                out.update(reply="nlp_unknown")
            elif mine and mine["status"] == "hold" and nlp.coming(text) and "eta" not in slots and not (intent == "late" and (r["act"] or meant)):
                if mine["asked_at"]:                                       # the answer to "are you still coming?"
                    out.update(intent="late", confidence=1.0, reply="nlp_late",
                               params={"t": parking.update_eta(conn, now, uid, 10)["eta"]})
                else:
                    out.update(intent="status", confidence=1.0, reply="nlp_status_hold", params={"spot": mine["spot_id"]})
            elif meant is None and not r["act"]:                           # in doubt: ask, and change nothing
                out.update(reply="nlp_ask", confirm="intent", text=said)
            elif intent == "other":
                out.update(reply="nlp_other")
            elif slots.get("bad_time"):                                    # "25:99"
                out.update(ok=False, reply="e_bad_time")
            elif slots.get("passed") and intent in ("book", "late", "leave"):      # "today at 9", and it is 10:20
                out.update(ok=False, reply="nlp_passed", params={"t": slots["at"]})
            elif intent == "book":
                out.update(nlp_book(now, uid, user, {**slots, "asks_spot": nlp.wants_spot(text)}, mine, nlp.lecture(text)))
            elif intent == "cancel":
                # cancelling costs money (or gives up a promise): ask first, the driver confirms with a button
                if mine and mine["status"] == "hold":
                    out.update(reply="nlp_cancel_confirm", params={"spot": mine["spot_id"]}, confirm="cancel")
                elif mine and mine["status"] == "promise":
                    out.update(reply="nlp_cancel_promise_confirm", params={"t": mine["eta_at"]}, confirm="cancel")
                else:
                    out.update(ok=False, reply="e_no_hold")
            elif intent == "late":
                when = slots.get("at") or (now + slots["eta"] * 60 if slots.get("eta") and nlp.WITHIN.search(text) else None)
                if when and mine:                                              # "I will be there in 20 minutes": a moment,
                    minutes = max(1, round((when - max(mine["eta_at"] or now, now)) / 60))
                else:                                                          # "20 minutes late": added to the booked time
                    minutes = slots.get("eta") or slots.get("length") or 10       # "half an hour late": how long, not when
                res = promises.late(conn, now, models, uid, minutes)
                out.update(reply="nlp_late", params={"t": res["eta"]})
            elif intent == "leave":
                minutes = slots.get("eta") or slots.get("length")
                ts = slots.get("until") or slots.get("at") or (now + minutes * 60 if minutes else None)
                if ts is None:
                    out.update(reply="nlp_leave_when")
                else:
                    parking.declare_leave(conn, now, uid, ts)
                    out.update(reply="nlp_leave", params={"t": ts})
            elif intent == "status":
                if mine and mine["status"] == "promise":
                    out.update(reply="nlp_status_promise",
                               params={"t": mine["eta_at"], "a": mine["eta_at"] - promises.LEAD_MIN * 60})
                elif mine:
                    due = parking.bill(conn, mine, now)["due"] if mine["status"] == "parked" else None
                    out.update(reply="nlp_status_" + mine["status"], params={"spot": mine["spot_id"], "m": due})
                else:
                    out.update(reply="nlp_status_none")
            elif intent == "price":
                out.update(nlp_price(now, slots, text))
            elif intent == "free":
                out.update(nlp_free(now, uid, user, slots, mine))
        except parking.ParkingError as e:
            conn.rollback()
            out.update(ok=False, reply="e_" + e.code, params=e.data)
            if e.code == "late_unsafe":                                    # the promise stays; a safe time is one tap away
                out["confirm"] = "promise_move"
        if meant is not None and out["ok"] and parser.teach(text, meant):
            conn.execute("INSERT OR REPLACE INTO phrases VALUES (?,?,?)", (text, meant, now))
            out["learned"] = True
        db.log(conn, now, "nlp", text=said, intent=out["intent"])
        ai_did("nlp", text=said[:60], intent=out["intent"], p=out["confidence"], asked=out.get("reply") == "nlp_ask")
        conn.commit()
    return jsonify(out)


LECTURE_MIN = 15           # a driver whose lecture starts at 12:10 has to be in the yard this much earlier


def nlp_price(now, slots, text):
    """The price of the time that was asked about: "what does an hour cost at 18:00", "tomorrow", "for 3 hours",
    "when is it cheapest"; without a time, the price now."""
    price_at, at, day = parking.price_at(conn), slots.get("at"), slots.get("day") or 0
    minutes = slots.get("length") or (slots.get("eta") if not at else None)
    if minutes and minutes < 1440:
        start = at or now
        return {"reply": "nlp_price_for", "params": {"t": start, "d": minutes, "m": round(pricing.park_cost(price_at, start, start + minutes * 60), 2)}}
    if at:
        return {"reply": "nlp_price_at", "params": {"t": at, "m": round(price_at(at), 2)}}
    if day or nlp.CHEAP.search(text):
        midnight = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=day)
        hours = [t for t in ((midnight + timedelta(hours=h)).timestamp() for h in forecast.OPEN_HOURS) if t + 3600 > now]
        if hours:
            best = min(hours, key=price_at)
            return {"reply": "nlp_price_day", "params": {"t": max(best, now), "a": round(price_at(best), 2), "b": round(max(map(price_at, hours)), 2)}}
    return {"reply": "nlp_price", "params": {"p": round(price_at(now), 2)}}


def nlp_free(now, uid, user, slots, mine):
    """Free spots for this driver, in the zone they asked about; for a later time, the chance of a spot."""
    if (slots.get("at") or 0) > now + pricing.MAX_ETA_MIN * 60 and not mine:
        q = chance(now, uid, slots["at"])
        params = {"t": q["t"], "p": q["p"], "alt_t": q["t"]}
        return {"reply": "nlp_chance", "params": params, "confirm": "promise_alt" if q["ok"] else None}
    free = set(promises._free_spots(conn, promises.allowed_types(user)))
    zone = slots.get("zone")
    if zone:
        n = sum(r["zone"] == zone for r in conn.execute("SELECT id, zone FROM spots") if r["id"] in free)
        return {"reply": "nlp_free_zone", "params": {"n": n, "zone": zone, "all": len(free)}}
    return {"reply": "nlp_free", "params": {"n": len(free)}}


def nlp_again(now, uid, mine, slots, when):
    """"I will come at 11" from a driver who already has a booking or a promise: another time for it, not another spot."""
    if when is None or mine["status"] == "parked" or (mine["status"] == "hold" and slots["asks_spot"]):
        raise parking.ParkingError("one_booking")
    if mine["status"] == "hold":
        if when > (mine["eta_at"] or now) + 60:
            return {"reply": "nlp_late", "params": {"t": parking.update_eta(conn, now, uid, round((when - max(mine["eta_at"] or now, now)) / 60))["eta"]}}
        return {"reply": "nlp_status_hold", "params": {"spot": mine["spot_id"]}}          # earlier: the spot is already kept
    q = chance(now, uid, when)
    if abs(q["t"] - mine["eta_at"]) < 60:
        return {"reply": "nlp_status_promise", "params": {"t": mine["eta_at"], "a": mine["eta_at"] - promises.LEAD_MIN * 60}}
    if q["ok"]:
        return {"ok": False, "reply": "nlp_move", "confirm": "promise_move", "params": {"old_t": mine["eta_at"], "alt_t": q["t"], "alt_p": q["p"]}}
    alt = q["nearest"]
    return {"ok": False, "reply": "nlp_promise_low" if alt else "nlp_promise_none", "confirm": "promise_move" if alt else None,
            "params": {"t": q["t"], "p": q["p"], **({"alt_t": alt["t"], "alt_p": alt["p"]} if alt else {})}}


def nlp_book(now, uid, user, slots, mine=None, lecture=False):
    """'Book' by text. Soon and a spot free -> a normal booking now (A* picks the spot, the zone the
    driver asked for or avoided is respected). Later (a held spot would end before the driver is here), or the
    yard is full -> a promise, if the chance is high enough; otherwise the nearest safe time is offered, with a
    button. lecture: the time said is when the lecture starts, so the driver comes 15 minutes before it."""
    eta, day, at = slots.get("eta"), slots.get("day"), slots.get("at")
    if lecture and eta is not None:
        starts = at or now + eta * 60
        eta, at = max(0, eta - LECTURE_MIN), max(now, starts - LECTURE_MIN * 60)
        return {**nlp_book(now, uid, user, {**slots, "eta": eta, "at": at}, mine), "lecture": starts, "before": LECTURE_MIN}
    if (day or 0) > 1:                                     # "on Monday": further than promises can see, also without an hour
        raise parking.ParkingError("too_far")
    when = at or (now + eta * 60 if eta is not None else None)
    if mine:
        return nlp_again(now, uid, mine, slots, when)
    types = promises.allowed_types(user)
    free = promises._free_spots(conn, types)
    if day or (eta is not None and eta > pricing.MAX_ETA_MIN) or not free:
        if when is None:
            return {"reply": "nlp_full_when"}
        q = chance(now, uid, when)
        if q["ok"]:
            res = promises.create(conn, now, models, uid, q["t"])
            return {"reply": "nlp_promised", "params": {"t": res["t"], "p": res["p"]}}
        alt, taken = q["nearest"], q["taken"]             # taken: a spot is likely, but it was promised to others
        if alt:
            return {"ok": False, "reply": "nlp_promise_taken" if taken else "nlp_promise_low", "confirm": "promise_alt",
                    "params": {"t": q["t"], "p": q["p"], "alt_t": alt["t"], "alt_p": alt["p"]}}
        return {"ok": False, "reply": "e_promises_full" if taken else "nlp_promise_none",
                "params": {"t": q["t"], "p": q["p"]}}
    spot, zone, avoid = slots.get("spot"), slots.get("zone"), slots.get("avoid_zone")
    eta = eta if eta and eta > 0 else None
    if not spot or not conn.execute("SELECT 1 FROM spots WHERE id=?", (spot,)).fetchone() or \
            conn.execute("SELECT 1 FROM bookings WHERE spot_id=? AND status IN ('hold','parked')", (spot,)).fetchone():
        ranked = parking.rank_spots(conn, types, limit=1, fits=lambda s: not spot and (
            (not zone or s["zone"] == zone) and s["zone"] != avoid)) or parking.rank_spots(conn, types, limit=1)
        best = ranked[0]["spot"]
        if spot or zone and best[0] != zone or best[0] == avoid:       # not what was asked for: offer it, do not book it
            return {"ok": False, "reply": "nlp_other_spot", "confirm": "spot", "params": {"want": spot or zone or avoid, "spot": best, "eta": eta}}
        spot = best
    parking.book(conn, now, uid, spot, eta)
    return {"reply": "nlp_booked", "params": {"spot": spot, "eta": eta}}


@app.post("/api/book")
def api_book():
    b = body()
    eta = None if b.get("eta") is None else number(b, "eta", 1, pricing.MAX_ETA_MIN)
    return run(parking.book, user_of(b), text_of(b, "spot_id", 10), eta)


@app.post("/api/cancel")
def api_cancel():
    """Cancel the driver's promise (free) or their booking (the hold rules apply)."""
    uid = user_of(body())

    def cancel(conn, now):
        if conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status='promise'", (uid,)).fetchone():
            return promises.cancel(conn, now, uid)
        return parking.cancel(conn, now, uid)
    return run(cancel)


def when(b, now):
    """Arrival time of a request: 't' (timestamp), 'in' (minutes from now) or 'hhmm' with 'day' (0 today, 1 tomorrow)."""
    if b.get("t") is not None:
        return number(b, "t", 0, now + 10 * 86400, error="bad_time")
    if b.get("in") is not None:
        return now + number(b, "in", -1440, 10 * 1440, error="bad_time") * 60
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", str(b.get("hhmm")))
    if not m:
        raise parking.ParkingError("bad_time")
    d = datetime.fromtimestamp(now).replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
    return (d + timedelta(days=int(number(b, "day", 0, 7, default=0, error="bad_time")))).timestamp()


@app.post("/api/promise/quote")
def api_promise_quote():
    """Uncertainty + ML + Optimization: the chance of a spot at the asked time, the curve, alternatives."""
    b = body()

    return run(lambda c, now: chance(now, user_of(b), when(b, now)))


def chance(now, uid, T):
    """The chance of a spot at T, asked by a button or by a sentence. No safe spot then: that demand is remembered."""
    q = promises.quote(conn, now, models, uid, T)
    ai_did("uncertainty", at=q["t"], p=q["p"])
    if not q["ok"]:
        forecast.refuse(conn, q["t"], conn.execute("SELECT plate FROM users WHERE id=?", (uid,)).fetchone()[0])
        conn.commit()
    return q


@app.post("/api/promise")
def api_promise():
    """Knowledge: give the promise if the chance is high enough and the rules allow it."""
    b = body()
    return run(lambda c, now: promises.create(c, now, models, user_of(b), when(b, now)))


@app.post("/api/promise/move")
def api_promise_move():
    b = body()
    return run(lambda c, now: promises.move(c, now, models, user_of(b), when(b, now)))


@app.post("/api/eta")
def api_eta():
    """'I'm running N minutes late'."""
    b = body()
    uid, minutes = user_of(b), number(b, "minutes", -10 ** 6, 10 ** 6, default=10)
    return run(lambda c, now: promises.late(c, now, models, uid, minutes))


@app.post("/api/leave")
def api_leave():
    """'I'll stay until HH:MM' (optional)."""
    b = body()
    return run(lambda c, now: parking.declare_leave(c, now, user_of(b), when(b, now)))


def plate_of(b, name="plate"):
    plate = parking.clean_plate(text_of(b, name, 20))
    if not plate:
        raise parking.ParkingError("bad_plate")
    return plate


@app.post("/api/spot/taken")
def api_spot_taken():
    """'Somebody stands on my spot' (plate: optional)."""
    b = body()
    return run(disputes.report, user_of(b), plate_of(b) if b.get("plate") else None)


def call_guard(now, uid, text=""):
    """A driver has a problem that the app cannot solve: the guard sees who, where and what. One open call per
    driver: another message replaces the first one. Call with the lock held."""
    old = conn.execute("SELECT * FROM calls WHERE user_id=? AND closed_at IS NULL", (uid,)).fetchone()
    if old:
        conn.execute("UPDATE calls SET text=?, ts=? WHERE id=?", (text or old["text"], now, old["id"]))
    else:
        conn.execute("INSERT INTO calls (ts, user_id, text) VALUES (?,?,?)", (now, uid, text))
        plate = conn.execute("SELECT plate FROM users WHERE id=?", (uid,)).fetchone()["plate"]
        db.log(conn, now, "call", plate=plate)
    conn.commit()
    return {}


@app.post("/api/problem")
def api_problem():
    """The driver calls the guard, or (done: true) no longer needs help."""
    b = body()
    uid, text, done = user_of(b), text_of(b, "text", 200, default=""), b.get("done") is True

    def call(conn, now):
        if not conn.execute("SELECT 1 FROM users WHERE id=?", (uid,)).fetchone():
            raise parking.ParkingError("not_found")
        if done:
            conn.execute("UPDATE calls SET closed_at=? WHERE user_id=? AND closed_at IS NULL", (now, uid))
            conn.commit()
            return {}
        return call_guard(now, uid, text)
    return run(call)


@app.post("/api/guard/solved")
def api_guard_solved():
    """The guard has dealt with a driver's call."""
    call_id = int(number(body(), "id", 1, 10 ** 9))

    def solved(conn, now):
        if not conn.execute("UPDATE calls SET closed_at=? WHERE id=? AND closed_at IS NULL", (now, call_id)).rowcount:
            raise parking.ParkingError("not_found")
        conn.commit()
        return {}
    return run(solved)


def open_calls():
    """Drivers who called the guard: the oldest first, with the place where their car should be."""
    return [dict(r) for r in conn.execute(
        "SELECT c.id, c.ts, c.text, c.user_id, u.name, u.plate, b.spot_id AS spot, b.status FROM calls c JOIN users u ON u.id=c.user_id "
        "LEFT JOIN bookings b ON b.user_id=c.user_id AND b.status IN ('hold','parked','promise') WHERE c.closed_at IS NULL ORDER BY c.ts")]


@app.post("/api/guard/gone")
def api_guard_gone():
    """This car is not in the yard any more: its spot is free again, the barrier stays as it is."""
    return run(parking.close_gone, plate_of(body()))


@app.post("/api/guard/saw")
def api_guard_saw():
    """The guard checked a suspect's spot: empty or occupied."""
    b = body()
    return run(disputes.guard_saw, int(number(b, "case", 1, 10 ** 9)), text_of(b, "spot_id", 10), bool(b.get("empty")))


def enter_gate(conn, now, plate, confidence=None, confirmed=False, by="guard"):
    """The entrance: opens for a booking; otherwise the guard sees which spot the car would get."""
    require_barrier()
    r = {"plate": plate, **parking.gate_enter(conn, now, plate, confidence, confirmed)}
    if r.get("reason") in ("no_booking", "promise_wait"):
        r["suggest"] = parking.suggest_for(conn, plate)
    return at_gate("enter", {**r, "arrived_at": now if r["open"] else None}, by)


def exit_gate(conn, now, plate, pay=None, amount=None, quote=False, by="guard"):
    if not quote:
        require_barrier()
    r = parking.gate_exit(conn, now, plate, pay, amount, quote)
    if r["open"] and not quote and pay != "sim":           # a real visit has ended: the stay model learns from it at once
        before = models.real
        models.fit(conn)
        if models.real > before:
            ai_did("ml", plate=r["plate"], stay=round((r["left_at"] - r["arrived_at"]) / 60), real=models.real)
    return at_gate("exit", r, by)


@app.post("/api/gate/enter")
def api_enter():
    b = body()
    conf = None if b.get("confidence") is None else number(b, "confidence", 0, 1)
    return run(enter_gate, plate_of(b), conf, bool(b.get("confirmed")))


@app.post("/api/gate/check")
def api_check():
    """The guard typed a plate; the system knows what comes next. Inside: the bill. A booking: the barrier opens.
    Neither: may the guard let it in, or was it a typing mistake?"""
    plate = plate_of(body())

    def check(conn, now):
        if conn.execute("SELECT 1 FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone():
            return {"kind": "exit", **exit_gate(conn, now, plate, quote=True)}
        r = enter_gate(conn, now, plate)
        if r["open"] is False:
            lanes["enter"].update(similar=parking.similar_inside(conn, plate), odd=not parking.georgian_plate(plate))
        return {"kind": "enter", **r}
    return run(check)


@app.post("/api/gate/clear")
def api_clear():
    """The guard closes a card: the car drove away, or it was a mistake."""
    kind = body().get("kind")
    if kind not in lanes:
        raise parking.ParkingError("bad_input", field="kind")
    with lock:
        at_gate(kind, {"open": False, "reason": "cleared"}, "guard")
    return jsonify({"ok": True})


@app.post("/api/gate/again")
def api_again():
    """The real barrier did not move, or closed too early: raise it once more, only for the car that was let through."""
    kind = body().get("kind")
    if kind not in lanes:
        raise parking.ParkingError("bad_input", field="kind")
    with lock:
        x = lanes[kind]
        last = barrier.last or {}
        failed = x.get("order") is not None and last == {"id": x["order"], "state": "failed"}
        if x.get("open") is not True or time.time() - x["real"] > (AGAIN_FAILED_S if failed else AGAIN_S):
            raise parking.ParkingError("not_let_through")
        require_barrier()
        x["order"] = barrier.raise_it()
    return jsonify({"ok": True})


@app.post("/api/gate/virtual")
def api_virtual():
    """The guard goes on without the real barrier (on), or uses it again (off)."""
    with lock:
        barrier.virtual = body().get("on") is True
    return jsonify({"ok": True})


@app.get("/api/camera/status")
def api_camera_status():
    report = {}
    path = os.path.join(os.path.dirname(vision.MODEL_PATH), "report.json")
    if os.path.exists(path):
        report = json.load(open(path, encoding="utf-8"))
    return jsonify({"ready": recogniser.ready, "error": recogniser.error, "report": report, "plates": vision.PLATES,
                    "room": recogniser.room})


room_lock = threading.Lock()


@app.post("/api/camera/room")
def api_camera_room():
    """One minute of learning in a new room: {label, images: [...]}, or {forget: true}."""
    b = body()
    if not recogniser.ready:
        return jsonify({"ok": False, "error": recogniser.error or "loading"}), 503
    label, images = b.get("label"), b.get("images")
    if b.get("forget") is not True and (label not in recogniser.labels or not isinstance(images, list) or not 3 <= len(images) <= 20):
        raise parking.ParkingError("bad_input", field="images")
    try:
        with room_lock:
            room = recogniser.forget_room() if b.get("forget") is True else recogniser.add_room(label, images)
    except Exception as e:
        return jsonify({"ok": False, "error": "bad_image", "detail": str(e)[:120]}), 400
    return jsonify({"ok": True, "room": room})


def expected_cars(gate):
    """Who could be at the gate now: entering needs a held spot (or a waiting promise, or a spot handed
    over in the last hours), leaving needs a car inside. {toy car label: 0..1}"""
    exp = {}
    for label, plate in vision.PLATES.items():
        if gate == "exit":
            r = conn.execute("SELECT 1 FROM bookings WHERE plate=? AND status='parked'", (plate,)).fetchone()
            exp[label] = 1.0 if r else 0.0
        else:
            u = parking.owner(conn, plate)                    # any car of the driver who booked
            who = (plate, u["id"] if u else None)
            hold = conn.execute("SELECT 1 FROM bookings WHERE (plate=? OR user_id=?) AND status='hold'", who).fetchone()
            promise = conn.execute("SELECT * FROM bookings WHERE (plate=? OR user_id=?) AND status='promise'", who).fetchone()
            hold = hold or (promise and parking.early_spot(conn, clock.now(), promise))       # came early, and a spot is to spare
            soft = conn.execute("SELECT 1 FROM bookings WHERE plate=? AND (status='promise' OR (status='released'"
                                " AND released_at>=?))", (plate, clock.now() - 3 * 3600)).fetchone()
            exp[label] = 1.0 if hold else .6 if soft else 0.0
    return exp


@app.post("/api/camera")
def api_camera():
    """Neural network + Bayes: what the picture looks like, combined with who is expected; then the gate rules."""
    b = body()
    if not recogniser.ready:
        return jsonify({"ok": False, "error": recogniser.error or "loading"}), 503
    try:
        seen = recogniser.predict(b["image"])
    except Exception as e:
        return jsonify({"ok": False, "error": "bad_image", "detail": str(e)[:120]}), 400
    if seen.get("probs"):
        seen.update(recogniser.vote(str(b.get("cam") or "")[:40], seen["probs"]))       # the last frames together
        with lock:
            catch_up()
            exp = expected_cars("exit" if b.get("gate") == "exit" else "enter")
        post = uncertainty.fuse_camera(seen["probs"], exp)
        best = max(post, key=post.get)
        seen.update(raw_label=seen["label"], raw_plate=seen["plate"], raw_confidence=seen["confidence"],
                    label=best, plate=vision.PLATES.get(best), confidence=post[best],
                    expected=[vision.PLATES[k] for k, v in exp.items() if v > 0],
                    ready=exp.get(best) == 1.0)            # has a spot by now: a refused car is asked again
    out = {"ok": True, "vision": seen, "gate": None}
    if seen["plate"]:
        with lock:
            u = parking.owner(conn, seen["plate"])
        out["driver"] = u["name"] if u else None
    if seen["plate"]:
        ai_did("camera", plate=seen["plate"], name=out["driver"], p=seen["confidence"])
    # the barrier-camera phone looks at every frame with act=false and only asks the
    # gate once the same car has been seen in a row (no log spam, one decision per car)
    if seen["plate"] and b.get("act", True):
        with lock:
            way, until = passed.get(seen["plate"], (None, 0))
            if b.get("paired") is True and way not in (None, "exit" if b.get("gate") == "exit" else "enter") and time.monotonic() < until:
                return jsonify({**out, "passing": True})
            now = catch_up()
            if b.get("gate") == "exit":
                if seen["confidence"] >= parking.CAMERA_THRESHOLD:
                    out["gate"] = {"kind": "exit", **exit_gate(conn, now, seen["plate"], by="camera")}
                else:
                    out["gate"] = {"kind": "exit", **at_gate("exit", {
                        "open": False, "reason": "confirm", "plate": seen["plate"], "confidence": seen["confidence"]}, "camera")}
            else:
                out["gate"] = {"kind": "enter", **enter_gate(conn, now, seen["plate"], seen["confidence"], by="camera")}
    with lock:
        out["lane"] = lanes["exit" if b.get("gate") == "exit" else "enter"]
    return jsonify(out)


@app.post("/api/topup")
def api_topup():
    """Simulated payment: add money to a demo driver's virtual balance. If this driver's car stands at the exit
    only because the balance was too small, it is charged now and the barrier opens."""
    b = body()
    uid, amount = user_of(b), round(number(b, "amount", .01, 500, default=10, error="bad_amount"), 2)

    def topup(conn, now):
        if not conn.execute("UPDATE users SET balance = balance + ? WHERE id=?", (amount, uid)).rowcount:
            raise parking.ParkingError("not_found")
        conn.execute("UPDATE bookings SET cash_chosen=0 WHERE user_id=? AND status='parked'", (uid,))      # not in cash after all
        db.log(conn, now, "topup", user=uid, amount=amount)
        conn.commit()
        plate = conn.execute("SELECT plate FROM users WHERE id=?", (uid,)).fetchone()["plate"]
        if not lane_waits(plate):
            return {}
        # the guard was only looking at the bill: show the new balance, the car may still be on its spot
        return {"gate": exit_gate(conn, now, plate, quote=bool(lanes["exit"].get("quote")) or barrier.lost(), by="app")}
    return run(topup)


@app.post("/api/cash")
def api_cash():
    """The driver's other choice when the balance is too small: "I will pay in cash" (on: false = changed their mind)."""
    b = body()
    uid, on = user_of(b), b.get("on", True) is not False

    def choose(conn, now):
        r = parking.choose_cash(conn, now, uid, on)
        if lane_waits(r["plate"]):                      # already at the barrier: the guard sees it at once, same amount
            at_gate("exit", {**lanes["exit"], "cash_chosen": on}, lanes["exit"]["by"])
        return r
    return run(choose)


@app.post("/api/gate/exit")
def api_exit():
    """pay: "cash" = the guard has the money in hand, "balance" = charge the app; without it: see parking.gate_exit"""
    b = body()
    if b.get("pay") not in (None, "cash", "balance"):
        raise parking.ParkingError("bad_input", field="pay")
    amount = None if b.get("amount") is None else number(b, "amount", 0, 10 ** 4, error="bad_amount")
    return run(exit_gate, plate_of(b), b.get("pay"), amount)


@app.post("/api/guard/register")
def api_register():
    b = body()

    def register(conn, now, *args):
        require_barrier()
        r = parking.guard_register(conn, now, *args)
        at_gate("enter", {**r, "by_guard": True}, "guard")
        return r
    return run(register, plate_of(b), text_of({"name": b.get("name") or ""}, "name"),
               text_of(b, "spot_id", 10) if b.get("spot_id") else None)


@app.post("/api/admin/clock")
def api_clock():
    b = body()                                           # both are checked before anything changes
    speed = number(b, "speed", 0.1, 600) if "speed" in b else None
    jump = number(b, "jump", 0, 2 * 1440) if "jump" in b else None      # the time never runs backwards
    with lock:
        if speed is not None:
            clock.set_speed(speed)
        if jump is not None:
            clock.jump(jump)
        save_clock(force=True)
    return jsonify({"ok": True})


@app.post("/api/admin/spot")
def api_spot_type():
    b = body()
    if b.get("type") not in ("regular", "vip", "staff", "disabled"):
        return jsonify({"ok": False, "error": "bad_type"}), 400
    spot = text_of(b, "spot_id", 10)
    with lock:
        if not conn.execute("UPDATE spots SET type=? WHERE id=?", (b["type"], spot)).rowcount:
            raise parking.ParkingError("not_found")
        db.log(conn, clock.now(), "spot_type", spot=spot, type=b["type"])
        conn.commit()
    return jsonify({"ok": True})


@app.post("/api/admin/driver")
def api_add_driver():
    """A new driver: name, plate, role (student | staff | vip), accessible."""
    b = body()
    return run(people.add_driver, text_of(b, "name", 40), plate_of(b), text_of(b, "role", 10, default="student"), b.get("accessible") is True)


@app.post("/api/admin/driver/remove")
def api_remove_driver():
    return run(people.remove_driver, user_of(body()))


@app.post("/api/admin/car")
def api_add_car():
    """One more car of a driver: either of them opens the barrier."""
    b = body()
    return run(people.add_car, user_of(b), plate_of(b))


@app.post("/api/admin/car/remove")
def api_remove_car():
    return run(people.remove_car, plate_of(body()))


@app.post("/api/admin/guest")
def api_invite():
    """A VIP guest: name, plate, day (0 today .. 7) and time. The spot is free and kept for them."""
    b = body()
    return run(lambda c, now: people.invite(c, now, text_of(b, "name", 40), plate_of(b), when(b, now)))


@app.post("/api/admin/guest/cancel")
def api_uninvite():
    return run(people.uninvite, int(number(body(), "id", 1, 10 ** 9)))


@app.post("/api/admin/tariffs")
def api_tariffs():
    items = body().get("tariffs", [])
    if not isinstance(items, list) or not all(isinstance(t, dict) for t in items):
        raise parking.ParkingError("bad_input", field="tariffs")
    # validate everything before changing anything
    rows = [(round(number(t, "price", 0, 20, error="bad_price"), 2), int(number(t, "id", 1, 10 ** 6)), t.get("manual")) for t in items]
    with lock:
        old = {t["id"]: t for t in parking.tariffs(conn)}
        if not {tid for _, tid, _ in rows} <= set(old):
            raise parking.ParkingError("not_found")
        for price, tid, manual in rows:
            # a new price is a decision of the administrator: the optimiser leaves it alone until it gets the hours back
            if manual is False and old[tid]["manual"]:         # given back to the AI: it starts from the usual table again
                price = next(t[3] for t in db.TARIFFS if t[0] == tid)
            manual = manual if isinstance(manual, bool) else bool(old[tid]["manual"]) or price != old[tid]["price"]
            conn.execute("UPDATE tariffs SET price=?, manual=? WHERE id=?", (price, int(manual), tid))
        db.log(conn, clock.now(), "tariffs")
        conn.commit()
        recompute()          # the optimised hourly prices are built on the table: rebuild them at once
    return jsonify({"ok": True})


@app.post("/api/admin/reset")
def api_reset():
    with lock:
        clock.reset()
        clear_lanes()
        db.reset(conn, clock.now())
        recompute()
        keep_simulation()
        save_clock(force=True)
    return jsonify({"ok": True})


DEMO_COHORTS = [   # (how many, role, arrived at, leaves at): a peak-hour morning; times are minutes since midnight
    (4, "guest", [568, 575, 581, 587], [647, 651, 655, 659]),                      # visitors: ~75 min meetings
    (14, "student", list(range(520, 535)), [652, 657, 664] + [740 + 2 * i for i in range(7)] + [835, 842, 848, 855]),
    (11, "student", [608] + list(range(610, 620)), [741 + 3 * i for i in range(6)] + [836 + 3 * i for i in range(5)]),
    (6, "staff", [515, 528, 540, 552, 565, 575], [940, 965, 990, 1005, 1020, 1030]),
]


def demo_plate(rnd):
    letters = "ABGKLMNTX"
    return f"{rnd.choice(letters)}{rnd.choice(letters)}-{rnd.randint(100, 999)}-{rnd.choice(letters)}{rnd.choice(letters)}"


JURY_STAY_MIN = 3 * 24 * 60      # the jury scene: the anonymous cars stay for days, so the yard changes only by the jury's cars


def api_demo_state(now, jury=False):
    """10:20, the busiest hour: every spot a student may use is taken. Luka booked at 10:00 and said
    he would come at 10:10 (he is unreliable and late); Ana parked in the accessible spot; the VIP
    spots wait for leadership. Four visitors and a few students will leave at 10:47-11:04 (the
    "live yard" lets them really leave), so a promise for 11:00 is safe while booking now is not.
    jury: exactly two spots (B10, D6) are free. Two jury members take them, the third one gets a promise,
    and the spot of whoever leaves goes to the third."""
    import random
    rnd = random.Random(2412)
    d0 = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    if not jury:
        conn.execute("UPDATE users SET balance = 15 WHERE id = 6")
        parking.book(conn, d0 + 600 * 60, 6, "B10", 10)                    # Luka: 10:00, "I'll be there at 10:10"
    parking.book(conn, d0 + 590 * 60, 4, "C1", 10)                         # Ana: accessible spot, arrived on time
    parking.gate_enter(conn, d0 + 600 * 60, "DD-004-DD")
    # Davit (the yellow truck) is recorded on D6, 7 m from B10: for the scene "somebody stands on my spot"
    if not jury:
        parking.book(conn, d0 + 605 * 60, 3, "D6", 5)
        parking.gate_enter(conn, d0 + 609 * 60, "CC-003-CC")
    free = [r["id"] for r in conn.execute("SELECT id FROM spots WHERE type='regular' AND id NOT IN ('B10', 'D6') ORDER BY id")]
    rnd.shuffle(free)
    k = 0
    for n, role, arrive, leave in DEMO_COHORTS:
        for i in range(n):
            a, l = d0 + arrive[i] * 60, d0 + (leave[i] + (JURY_STAY_MIN if jury else 0)) * 60
            conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at, base_rate, arrived_at,"
                         " role, kind, sim_leave) VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (demo_plate(rnd), free[k], "app", "parked", a - 600, 0.9, a, role, "now", l))
            k += 1
    conn.execute("INSERT OR REPLACE INTO settings VALUES ('live', '1')")


@app.post("/api/admin/demo")
def api_demo():
    """One click before the defense: the peak-hour morning of the defense story (see api_demo_state).
    {"jury": true}: the scene in which three jury members play the drivers."""
    jury = body().get("jury") is True
    with lock:
        clock.reset(10, 20, speed=10)          # peak hour, 1 s = 10 s
        now = clock.now()
        clear_lanes()
        db.reset(conn, now, seed_live=False)
        recompute()
        api_demo_state(now, jury)
        keep_simulation()
        db.log(conn, now, "demo")
        conn.commit()
        save_clock(force=True)
    return jsonify({"ok": True})


@app.get("/api/sim")
def api_sim():
    """Proof of impact: the averages of the day simulation (today's rules vs promises)."""
    return jsonify(SIM)


@app.post("/api/admin/sim")
def api_sim_run():
    days = int(number(body(), "days", 1, 20, default=8))
    with lock:
        start_simulation(days=days)
    return jsonify({"ok": True, "status": SIM["status"]})


@app.post("/api/admin/live")
def api_live():
    """Live yard on/off: anonymous cars leave at their simulated time (demo only)."""
    with lock:
        conn.execute("INSERT OR REPLACE INTO settings VALUES ('live', ?)", ("1" if body().get("on") else "0",))
        conn.commit()
    return jsonify({"ok": True})


@app.post("/api/admin/recompute")
def api_recompute():
    with lock:
        recompute()
        db.log(conn, clock.now(), "recompute", mae=opt_report.get("mae"))
        conn.commit()
    return jsonify({"ok": True, "opt": opt_report})


@app.post("/api/admin/dynamic")
def api_dynamic():
    with lock:
        conn.execute("INSERT OR REPLACE INTO settings VALUES ('dynamic', ?)", ("1" if body().get("on") else "0",))
        conn.commit()
    return jsonify({"ok": True})


def https_server(host, port, cert, key):
    """The server for the phones. A phone that disappears in the middle of connecting (screen off, another Wi-Fi)
    must not keep the others waiting, so the TLS handshake happens in the thread of its own connection and not
    where new connections are accepted; a silent connection is closed after a minute."""
    from werkzeug.serving import WSGIRequestHandler, make_server

    class Handler(WSGIRequestHandler):
        timeout = 60
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server = make_server(host, port, app, threaded=True, ssl_context=context, request_handler=Handler)
    server.socket.do_handshake_on_connect = False
    return server


def follow_network(context, cert, key):
    """One look at the network: the laptop has another address -> a certificate for it, used from the next
    connection on without a restart, and only then the new address appears on the QR page."""
    ip = make_cert.phone_ip()
    if ip == phone["ip"]:
        return False
    if ip and make_cert.ensure(ip):
        context.load_cert_chain(cert, key)
    phone["ip"] = ip
    print(f"Phones: https://{ip}:{PHONE_PORT}  (QR code: http://localhost:5000/phone)" if ip else "No Wi-Fi: phones cannot connect")
    return True


def watch_network(context, cert, key):
    while True:
        try:
            follow_network(context, cert, key)
        except Exception as e:                      # e.g. the network is just changing: look again in a moment
            print("Network:", e)
        time.sleep(3)


def open_when_ready(url="http://localhost:5000/phone"):
    """start.bat: show the QR page in the browser as soon as the server answers."""
    import webbrowser
    for _ in range(120):
        if running():
            return webbrowser.open(url)
        time.sleep(.5)


def running():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", 5000)) == 0


if __name__ == "__main__":
    if "--open" in sys.argv:
        threading.Thread(target=open_when_ready, daemon=True).start()
        if running():                               # started already: only show the page
            time.sleep(2)
            sys.exit()
    barrier = Barrier(os.environ.get("CU_GATE_PORT", "auto"))
    barrier.start()
    # HTTPS on 5443: phones may use the camera only over HTTPS
    make_cert.ensure(make_cert.phone_ip())
    pem = [os.path.join(make_cert.OUT, name) for name in ("cert.pem", "key.pem")]
    https = https_server("0.0.0.0", PHONE_PORT, *pem)
    threading.Thread(target=https.serve_forever, daemon=True).start()
    threading.Thread(target=watch_network, args=(https.ssl_context, *pem), daemon=True).start()
    threading.Thread(target=heartbeat, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
