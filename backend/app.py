"""CU Parking: Flask server. Run: python backend/app.py, then open http://localhost:5000"""
import json
import os
import threading
import time
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory

import db
import parking
import pricing
import ml
import nlp
import optimize
import promises
import search
import simulate
import uncertainty
import vision
from clock import SimClock

STATIC = os.path.join(os.path.dirname(__file__), "..", "static")
app = Flask(__name__, static_folder=STATIC, static_url_path="")
clock = SimClock()
conn = db.connect()
lock = threading.Lock()
db.init(conn, clock.now())
forecaster = ml.Forecaster()
models = promises.Models()       # departure model + arrival rates for promises
parser = nlp.Parser()
NLP_CV = nlp.cross_validate()     # honest NLP accuracy: 5-fold cross-validation on the training phrases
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


def recompute():
    """ML + Optimization: forecast today and tomorrow, then choose hourly prices (the "nightly" job)."""
    global opt_report
    from datetime import timedelta
    forecaster.fit([dict(r) for r in conn.execute("SELECT * FROM occupancy")])
    models.fit(conn)
    table = parking.tariffs(conn)
    today = datetime.fromtimestamp(clock.now()).replace(hour=0, minute=0, second=0, microsecond=0)
    conn.execute("DELETE FROM prices")
    for day in (today, today + timedelta(days=1)):
        fc = forecaster.day(day)
        base = [pricing.park_price(table, day.replace(hour=f["hour"]).timestamp()) for f in fc]
        prices, report = optimize.optimise([f["busy"] for f in fc], base)
        for f, b, p in zip(fc, base, prices):
            conn.execute("INSERT INTO prices VALUES (?,?,?,?,?)", (day.strftime("%Y-%m-%d"), f["hour"], b, p, f["busy"]))
        if day != today:
            opt_report = {**report, "day": day.strftime("%Y-%m-%d"), "mae": round(forecaster.mae, 2),
                          "trained_on": forecaster.n, "k": ml.K,
                          "stay_mae": round(models.stay.mae), "stay_base": round(models.stay.mae_base),
                          "stay_n": models.stay.n, "stay_k": ml.StayModel.K,
                          "nlp_acc": round(NLP_CV[0], 3), "nlp_n": NLP_CV[1]}
    conn.commit()


recompute()
SIM = {"status": "idle", "result": None, "error": None}     # day simulation: today's rules vs promises
_row = conn.execute("SELECT v FROM settings WHERE k='sim'").fetchone()
if _row:
    SIM.update(status="done", result=json.loads(_row[0]))


def start_simulation(days=3):
    """Play simulated weekdays with both policies in the background (about 20 s of work);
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


if not SIM["result"] and __name__ == "__main__":
    # wait until TensorFlow has loaded before spending the CPU on the simulation
    threading.Timer(25, lambda: start_with_lock()).start()


def start_with_lock():
    with lock:
        start_simulation()


recogniser = vision.Recogniser()
threading.Thread(target=recogniser.load, daemon=True).start()   # TensorFlow loads in the background


def body():
    return request.get_json(silent=True) or {}


def day_start(ts):
    return datetime.fromtimestamp(ts).replace(hour=0, minute=0, second=0).timestamp()


def spot_dicts():
    return [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"], "pts": json.loads(r["pts"])}
            for r in conn.execute("SELECT * FROM spots")]


def state(user_id):
    now = clock.now()
    save_clock()
    parking.expire_holds(conn, now)
    promises.live_yard(conn, now, models)     # demo: anonymous cars leave at their simulated time
    promises.tick(conn, now, models)          # promises get their spots / are watched / fail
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
                my["live_cost"] = pricing.hold_cost(r["base_rate"], mins)
                my["mult"] = pricing.hold_mult(int(mins))
                route = search.best_spots(spot_dicts(), {r["spot_id"]}, lambda s: True, limit=1)   # A*: gate -> my spot
                my["route"] = route[0]["path"] if route else None
            elif r["status"] == "parked":
                my["live_minutes"] = int((now - r["arrived_at"]) / 60)
                price_fn = parking.booking_price(conn, r)
                my["live_cost"] = 0.0 if r["free"] else pricing.park_cost(price_fn, r["arrived_at"], now)
                my["price_now"] = price_fn(now)
                pool = models.pool(r["id"], r["arrived_at"], r["role"] or "student", r["user_id"])
                my["leave_pred"] = models.stay.predict_leave(pool, r["arrived_at"], now, r["leave_at"])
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
              for r in conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT 25")]
    # Uncertainty: reliability of each driver and no-show chance of each active booking
    rel = {}
    for u in conn.execute("SELECT id FROM users"):
        hist = conn.execute("SELECT status, eta_at, arrived_at FROM bookings WHERE user_id=? AND status IN ('done','expired')",
                            (u["id"],)).fetchall()
        rel[u["id"]] = uncertainty.reliability(hist)
    holds = []
    for b in conn.execute("SELECT * FROM bookings WHERE status='hold' ORDER BY created_at"):
        r = rel.get(b["user_id"]) or uncertainty.reliability([])
        mins = (now - b["created_at"]) / 60
        eta_min = (b["eta_at"] - b["created_at"]) / 60 if b["eta_at"] else None
        holds.append({"plate": b["plate"], "spot": b["spot_id"], "minutes": int(mins),
                      "p_show": r["p_show"], "p_noshow": uncertainty.no_show_probability(r["p_show"], mins, eta_min)})
    # ML + Optimization: today's and tomorrow's hourly prices, and a hint about a cheaper hour soon
    today_key = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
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
    plist = [{"plate": b["plate"], "name": names.get(b["user_id"]), "t": b["eta_at"], "p": b["p_accept"],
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
    return {"now": now, "speed": clock.speed, "load": load, "park_price": price,
            "promises": plist, "free_for_me": free_for_me, "theta": promises.threshold(conn),
            "lead_min": promises.LEAD_MIN, "grace_min": promises.GRACE_MIN,
            "hold_rate": price * pricing.hold_pct(load), "hold_pct": pricing.hold_pct(load),
            "spots": spots, "tariffs": tariffs, "my": my, "counts": counts,
            "revenue": revenue, "arrivals": arrivals, "events": events,
            "users": [{**dict(r), "reliability": rel[r["id"]], "usual_stay": models.usual.get(r["id"])}
                      for r in conn.execute("SELECT * FROM users")],
            "holds": holds, "expected_arrivals": sum(1 - h["p_noshow"] for h in holds),
            "dynamic": parking.dynamic_on(conn), "live": promises.live_on(conn), "hint": hint, "opt": opt_report,
            "prices_today": [r for r in price_rows if r["day"] == today_key],
            "prices_tomorrow": [r for r in price_rows if r["day"] != today_key],
            "parked_list": [dict(r) for r in conn.execute(
                "SELECT plate, spot_id, arrived_at, created_by, guest_name FROM bookings "
                "WHERE status='parked' ORDER BY arrived_at DESC")]}


def run(fn, *args):
    """Do one action under the lock. Promises are brought up to date first; if the action is
    refused, nothing it started is kept (rollback)."""
    with lock:
        now = clock.now()
        parking.expire_holds(conn, now)
        promises.live_yard(conn, now, models)
        promises.tick(conn, now, models)
        try:
            return jsonify({"ok": True, "result": fn(conn, now, *args)})
        except parking.ParkingError as e:
            conn.rollback()
            return jsonify({"ok": False, "error": e.code, **e.data}), 400


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/gate")
def gate_page():
    """A phone on a stand plays the barrier camera: it watches the lane and opens by itself."""
    return send_from_directory(STATIC, "gate.html")


@app.get("/api/state")
def api_state():
    with lock:
        return jsonify(state(request.args.get("user_id", type=int)))


@app.get("/api/best")
def api_best():
    """Search: the best free spot for this driver, with alternatives."""
    with lock:
        user = conn.execute("SELECT * FROM users WHERE id=?", (request.args.get("user_id", type=int),)).fetchone()
        rows = conn.execute("SELECT * FROM spots").fetchall()
        spots = [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"],
                  "pts": json.loads(r["pts"])} for r in rows]
        busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
        free = {s["id"] for s in spots} - busy
        def preferred(s):
            if user is None or s["type"] == "regular":
                return False
            return bool((s["type"] == "disabled" and user["disabled"]) or (s["type"] == "vip" and user["role"] in ("vip", "guest"))
                        or (s["type"] == "staff" and user["role"] == "staff"))
        ranked = search.best_spots(spots, free, lambda s: user is None or parking.can_use(user, s), preferred=preferred)
    return jsonify({"ok": bool(ranked), "best": ranked})


@app.post("/api/nlp")
def api_nlp():
    """NLP: understand a typed request and act on it (book now, promise, cancel, late, leave, ask)."""
    b = body()
    text, uid = (b.get("text") or "").strip()[:200], int(b.get("user_id") or 0)
    with lock:
        now = clock.now()
        parking.expire_holds(conn, now)
        promises.tick(conn, now, models)
        intent, conf, top = parser.intent(text)
        slots = parser.slots(text, now)
        out = {"intent": intent, "confidence": round(conf, 2), "top": top, "slots": slots, "ok": True}
        user = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        mine = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status IN ('hold','parked','promise')",
                            (uid,)).fetchone()
        try:
            if not user:
                raise parking.ParkingError("not_found")
            if conf < 0.7 or not text:
                out.update(reply="nlp_unknown")
            elif intent == "other":
                out.update(reply="nlp_other")
            elif intent == "book":
                out.update(nlp_book(now, uid, user, slots))
            elif intent == "cancel":
                # cancelling costs money (or gives up a promise): ask first, the driver confirms with a button
                if mine and mine["status"] == "hold":
                    out.update(reply="nlp_cancel_confirm", params={"spot": mine["spot_id"]}, confirm="cancel")
                elif mine and mine["status"] == "promise":
                    out.update(reply="nlp_cancel_promise_confirm", params={"t": mine["eta_at"]}, confirm="cancel")
                else:
                    out.update(ok=False, reply="e_no_hold")
            elif intent == "late":
                if slots.get("at"):
                    minutes = max(1, round((slots["at"] - max(mine["eta_at"] or now, now)) / 60)) if mine else 10
                else:
                    minutes = slots.get("eta") or 10
                res = parking.update_eta(conn, now, uid, minutes)
                out.update(reply="nlp_late", params={"t": res["eta"]})
            elif intent == "leave":
                ts = slots.get("at") or (now + slots["eta"] * 60 if slots.get("eta") else None)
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
                    out.update(reply="nlp_status_" + mine["status"], params={"spot": mine["spot_id"]})
                else:
                    out.update(reply="nlp_status_none")
            elif intent == "price":
                out.update(reply="nlp_price", params={"p": round(parking.price_at(conn)(now), 2)})
            elif intent == "free":
                types = promises.allowed_types(user)
                out.update(reply="nlp_free", params={"n": len(promises._free_spots(conn, types))})
        except parking.ParkingError as e:
            conn.rollback()
            out.update(ok=False, reply="e_" + e.code, params=e.data)
        db.log(conn, now, "nlp", text=text, intent=intent)
        conn.commit()
    return jsonify(out)


def nlp_book(now, uid, user, slots):
    """'Book' by text. Soon and a spot free -> a normal booking now (A* picks the spot, the zone the
    driver asked for or avoided is respected). Later, or the yard is full -> a promise, if the chance
    is high enough; otherwise the nearest safe time is offered, with a button."""
    eta, day, at = slots.get("eta"), slots.get("day"), slots.get("at")
    when = at or (now + eta * 60 if eta is not None else None)
    types = promises.allowed_types(user)
    free = promises._free_spots(conn, types)
    if day or (eta is not None and eta > 60) or not free:
        if when is None:
            return {"reply": "nlp_full_when"}
        q = promises.quote(conn, now, models, uid, when)
        if q["ok"]:
            res = promises.create(conn, now, models, uid, q["t"])
            return {"reply": "nlp_promised", "params": {"t": res["t"], "p": res["p"]}}
        alt = q["nearest"]
        if alt:
            return {"ok": False, "reply": "nlp_promise_low", "confirm": "promise_alt",
                    "params": {"t": q["t"], "p": q["p"], "alt_t": alt["t"], "alt_p": alt["p"]}}
        return {"ok": False, "reply": "nlp_promise_none", "params": {"t": q["t"], "p": q["p"]}}
    spot = slots.get("spot")
    if not spot:
        zone, avoid = slots.get("zone"), slots.get("avoid_zone")
        ranked = search.best_spots(spot_dicts(), set(free),
                                   lambda s: (not zone or s["zone"] == zone) and s["zone"] != avoid, limit=1)
        if not ranked:
            raise parking.ParkingError("lot_full")
        spot = ranked[0]["spot"]
    parking.book(conn, now, uid, spot, eta if eta and eta > 0 else None)
    return {"reply": "nlp_booked", "params": {"spot": spot, "eta": eta if eta and eta > 0 else None}}


@app.post("/api/book")
def api_book():
    b = body()
    return run(parking.book, int(b["user_id"]), b["spot_id"], b.get("eta"))


@app.post("/api/cancel")
def api_cancel():
    """Cancel the driver's promise (free) or their booking (the hold rules apply)."""
    uid = int(body()["user_id"])

    def cancel(conn, now):
        if conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status='promise'", (uid,)).fetchone():
            return promises.cancel(conn, now, uid)
        return parking.cancel(conn, now, uid)
    return run(cancel)


def when(b, now):
    """Arrival time of a request: 't' (timestamp), 'in' (minutes from now) or 'hhmm' with 'day' (0 today, 1 tomorrow)."""
    from datetime import timedelta
    if b.get("t"):
        return float(b["t"])
    if b.get("in") is not None:
        return now + float(b["in"]) * 60
    if b.get("hhmm"):
        h, m = (int(x) for x in str(b["hhmm"]).split(":"))
        d = datetime.fromtimestamp(now).replace(hour=h % 24, minute=m % 60, second=0, microsecond=0)
        return (d + timedelta(days=int(b.get("day") or 0))).timestamp()
    raise parking.ParkingError("bad_time")


@app.post("/api/promise/quote")
def api_promise_quote():
    """Uncertainty + ML + Optimization: the chance of a spot at the asked time, the curve, alternatives."""
    b = body()
    return run(lambda c, now: promises.quote(c, now, models, int(b["user_id"]), when(b, now)))


@app.post("/api/promise")
def api_promise():
    """Knowledge: give the promise if the chance is high enough and the rules allow it."""
    b = body()
    return run(lambda c, now: promises.create(c, now, models, int(b["user_id"]), when(b, now)))


@app.post("/api/promise/move")
def api_promise_move():
    b = body()
    return run(lambda c, now: promises.move(c, now, models, int(b["user_id"]), when(b, now)))


@app.post("/api/eta")
def api_eta():
    """'I'm running N minutes late'."""
    b = body()
    return run(parking.update_eta, int(b["user_id"]), int(b.get("minutes", 10)))


@app.post("/api/leave")
def api_leave():
    """'I'll stay until HH:MM' (optional)."""
    b = body()
    return run(lambda c, now: parking.declare_leave(c, now, int(b["user_id"]), when(b, now)))


@app.post("/api/gate/enter")
def api_enter():
    b = body()
    conf = b.get("confidence")
    return run(parking.gate_enter, b["plate"], None if conf is None else float(conf), bool(b.get("confirmed")))


@app.get("/api/camera/status")
def api_camera_status():
    report = {}
    path = os.path.join(os.path.dirname(vision.MODEL_PATH), "report.json")
    if os.path.exists(path):
        report = json.load(open(path, encoding="utf-8"))
    return jsonify({"ready": recogniser.ready, "error": recogniser.error, "report": report, "plates": vision.PLATES})


@app.post("/api/camera")
def api_camera():
    """Neural network: recognise the car in a camera frame, then ask the gate rules."""
    b = body()
    if not recogniser.ready:
        return jsonify({"ok": False, "error": recogniser.error or "loading"}), 503
    try:
        seen = recogniser.predict(b["image"])
    except Exception as e:
        return jsonify({"ok": False, "error": "bad_image", "detail": str(e)[:120]}), 400
    out = {"ok": True, "vision": seen, "gate": None}
    if seen["plate"]:
        with lock:
            u = conn.execute("SELECT name FROM users WHERE plate=?", (seen["plate"],)).fetchone()
        out["driver"] = u["name"] if u else None
    # the barrier-camera phone looks at every frame with act=false and only asks the
    # gate once the same car has been seen in a row (no log spam, one decision per car)
    if seen["plate"] and b.get("act", True):
        with lock:
            now = clock.now()
            if b.get("gate") == "exit":
                if seen["confidence"] >= parking.CAMERA_THRESHOLD:
                    out["gate"] = {"kind": "exit", **parking.gate_exit(conn, now, seen["plate"])}
                else:
                    out["gate"] = {"kind": "exit", "open": False, "reason": "confirm", "plate": seen["plate"],
                                   "confidence": seen["confidence"]}
            else:
                out["gate"] = {"kind": "enter", **parking.gate_enter(conn, now, seen["plate"], seen["confidence"])}
    return jsonify(out)


@app.post("/api/topup")
def api_topup():
    """Simulated payment: add money to a demo driver's virtual balance."""
    b = body()
    with lock:
        conn.execute("UPDATE users SET balance = balance + ? WHERE id=?", (float(b.get("amount", 10)), int(b["user_id"])))
        db.log(conn, clock.now(), "topup", user=int(b["user_id"]), amount=float(b.get("amount", 10)))
        conn.commit()
    return jsonify({"ok": True})


@app.post("/api/gate/exit")
def api_exit():
    return run(parking.gate_exit, body()["plate"])


@app.post("/api/guard/register")
def api_register():
    b = body()
    return run(parking.guard_register, b["plate"], b.get("name") or "", b.get("spot_id"))


@app.post("/api/admin/clock")
def api_clock():
    b = body()
    with lock:
        if "speed" in b:
            clock.set_speed(b["speed"])
        if "jump" in b:
            clock.jump(float(b["jump"]))
        save_clock(force=True)
    return jsonify({"ok": True})


@app.post("/api/admin/spot")
def api_spot_type():
    b = body()
    if b.get("type") not in ("regular", "vip", "staff", "disabled"):
        return jsonify({"ok": False, "error": "bad_type"}), 400
    with lock:
        conn.execute("UPDATE spots SET type=? WHERE id=?", (b["type"], b["spot_id"]))
        db.log(conn, clock.now(), "spot_type", spot=b["spot_id"], type=b["type"])
        conn.commit()
    return jsonify({"ok": True})


@app.post("/api/admin/tariffs")
def api_tariffs():
    with lock:
        rows = [(round(float(t["price"]), 2), int(t["id"])) for t in body().get("tariffs", [])]
        if any(not 0 <= p <= 20 for p, _ in rows):        # validate everything before changing anything
            return jsonify({"ok": False, "error": "bad_price"}), 400
        for price, tid in rows:
            conn.execute("UPDATE tariffs SET price=? WHERE id=?", (price, tid))
        db.log(conn, clock.now(), "tariffs")
        conn.commit()
        recompute()          # the optimised hourly prices are built on the table: rebuild them at once
    return jsonify({"ok": True})


@app.post("/api/admin/reset")
def api_reset():
    with lock:
        clock.reset()
        db.reset(conn, clock.now())
        recompute()
        keep_simulation()
        save_clock(force=True)
    return jsonify({"ok": True})


DEMO_COHORTS = [   # (how many, role, arrived at, leaves at): a peak-hour morning; times are minutes since midnight
    (4, "guest", [568, 575, 581, 587], [647, 651, 655, 659]),                      # visitors: ~75 min meetings
    (14, "student", list(range(520, 535)), [652, 657, 664] + [740 + 2 * i for i in range(7)] + [835, 842, 848, 855]),
    (12, "student", list(range(608, 620)), [741 + 3 * i for i in range(6)] + [836 + 3 * i for i in range(6)]),
    (6, "staff", [515, 528, 540, 552, 565, 575], [940, 965, 990, 1005, 1020, 1030]),
]


def demo_plate(rnd):
    letters = "ABGKLMNTX"
    return f"{rnd.choice(letters)}{rnd.choice(letters)}-{rnd.randint(100, 999)}-{rnd.choice(letters)}{rnd.choice(letters)}"


def api_demo_state(now):
    """10:20, the busiest hour: every spot a student may use is taken. Luka booked at 10:00 and said
    he would come at 10:10 (he is unreliable and late); Ana parked in the accessible spot; the VIP
    spots wait for leadership. Four visitors and a few students will leave at 10:47-11:04 (the
    "live yard" lets them really leave), so a promise for 11:00 is safe while booking now is not."""
    import random
    rnd = random.Random(2412)
    d0 = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    conn.execute("UPDATE users SET balance = 15 WHERE id = 6")
    parking.book(conn, d0 + 600 * 60, 6, "B10", 10)                        # Luka: 10:00, "I'll be there at 10:10"
    parking.book(conn, d0 + 590 * 60, 4, "C1", 10)                         # Ana: accessible spot, arrived on time
    parking.gate_enter(conn, d0 + 600 * 60, "DD-004-DD")
    free = [r["id"] for r in conn.execute("SELECT id FROM spots WHERE type='regular' AND id != 'B10' ORDER BY id")]
    rnd.shuffle(free)
    k = 0
    for n, role, arrive, leave in DEMO_COHORTS:
        for i in range(n):
            a, l = d0 + arrive[i] * 60, d0 + leave[i] * 60
            conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at, base_rate, arrived_at,"
                         " role, kind, sim_leave) VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (demo_plate(rnd), free[k], "app", "parked", a - 600, 0.9, a, role, "now", l))
            k += 1
    conn.execute("INSERT OR REPLACE INTO settings VALUES ('live', '1')")


@app.post("/api/admin/demo")
def api_demo():
    """One click before the defense: the peak-hour morning of the defense story (see api_demo_state)."""
    with lock:
        clock.reset(10, 20, speed=10)          # peak hour, 1 s = 10 s
        now = clock.now()
        db.reset(conn, now, seed_live=False)
        recompute()
        api_demo_state(now)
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
    with lock:
        start_simulation(days=int(body().get("days", 3)))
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


if __name__ == "__main__":
    # HTTPS on 5443 (phone camera over Wi-Fi) if backend/make_cert.py has made a certificate
    certs = os.path.join(os.path.dirname(__file__), "..", "certs")
    cert, key = os.path.join(certs, "cert.pem"), os.path.join(certs, "key.pem")
    if os.path.exists(cert) and os.path.exists(key):
        from werkzeug.serving import make_server
        https = make_server("0.0.0.0", 5443, app, threaded=True, ssl_context=(cert, key))
        threading.Thread(target=https.serve_forever, daemon=True).start()
        print("HTTPS on https://<this computer's IP>:5443")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
