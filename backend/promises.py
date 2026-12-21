"""Promises ("დაპირება"): a spot at your arrival time, even when the yard is full now.

A normal booking holds a concrete, free spot from this moment. A promise is
for later: the driver states when they will arrive (T), the system works out
the chance that a spot they may use will be free then, and gives its promise
only if that chance is high enough (90%). The spot itself is chosen 15
minutes before T, among the spots that are free by then; from that moment the
promise is a normal booking with the normal hold rules.

How the AI directions work together here:
  ML           ml.StayModel: when will each parked car leave (a distribution)
  Uncertainty  uncertainty.availability: Monte Carlo over possible futures -> P(spot at T);
               Bayes no-show probability of every booked driver
  Knowledge    knowledge.decide_promise / decide_release: may we promise, may we
               give a late no-show's spot away; each decision comes with its reasons
  Optimization best_alternative: the time that best trades certainty, price and
               closeness to what the driver asked for
  Search       A* picks the concrete spot at conversion time (search.best_spots)

Agreed rules (2026-12-22):
  - promise threshold 90% (setting 'promise_threshold'); possible until tomorrow 22:00
  - free until the spot is assigned (T - 15 min); then the normal hold tariff
  - the arrival hour's parking price is fixed by the promise
  - a late no-show's spot (P(no-show) >= 90%) is handed over only when a promise waits for it
  - a promise that cannot be kept by T + 15 min fails: the driver gets 1 GEL
  - one active booking or promise per driver
"""
import json
import math
import time
from datetime import datetime, timedelta

import numpy as np

import knowledge
import ml
import parking
import pricing
import search
import uncertainty
from db import log

THRESHOLD = 0.90
LEAD_MIN = 15          # the spot is chosen this many minutes before the arrival time
GRACE_MIN = 15         # after T + GRACE without a spot, the promise has failed
WAIT_MIN = 5           # "a spot is there" = free at most 5 minutes after the driver arrives
RELEASE_P = 0.90       # no-show probability at which a waiting promise may take a held spot
COMPENSATION = 1.0     # GEL, when a promise fails
MIN_AHEAD_MIN = 10
SAMPLES = 400
RISK_EVERY_S = 15      # real seconds between risk checks of the waiting promises
STEP_MIN = 5


class Models:
    """The learned parts the promise needs, fitted from the (simulated) history."""

    def __init__(self):
        self.stay, self.rates, self.hour_pools, self._pools, self.usual = None, None, {}, {}, {}
        self.last_risk_check = 0.0

    def fit(self, conn):
        visits = [dict(r) for r in conn.execute("SELECT * FROM visits")]
        self.stay = ml.StayModel().fit(visits)
        self.rates = ml.ArrivalRates().fit([dict(r) for r in conn.execute("SELECT * FROM attempts")])
        pools = {}
        for v in visits:
            pools.setdefault(datetime.fromtimestamp(v["arrive_ts"]).hour, []).append((v["leave_ts"] - v["arrive_ts"]) / 60)
        self.hour_pools = {h: np.array(s) for h, s in pools.items()}
        self._pools = {}
        # each demo driver's usual stay (median of their own visits), for the price estimate before booking
        self.usual = {uid: float(np.median(v)) for uid, v in self.stay.own.items() if len(v) >= 3}
        return self

    def pool(self, key, arrive_ts, role, user_id):
        """Stay distribution of one car (cached: it only depends on who arrived when)."""
        k = (key, round(arrive_ts))
        if k not in self._pools:
            self._pools[k] = self.stay.pool(arrive_ts, role, user_id)
        return self._pools[k]

    def walkin_stay(self, rng, ts):
        pool = self.hour_pools.get(datetime.fromtimestamp(ts).hour)
        if pool is None or not len(pool):
            return 120.0
        return float(rng.choice(pool))


def threshold(conn):
    r = conn.execute("SELECT v FROM settings WHERE k='promise_threshold'").fetchone()
    return float(r[0]) if r else THRESHOLD


def horizon_end(now):
    """Promises are possible until tomorrow 22:00."""
    d = datetime.fromtimestamp(now) + timedelta(days=1)
    return d.replace(hour=22, minute=0, second=0, microsecond=0).timestamp()


def allowed_types(user):
    """Spot types this driver may use (rules R1-R5 of the knowledge base)."""
    return [t for t in ("regular", "vip", "staff", "disabled") if parking.can_use(user, {"type": t})]


def _reliability(conn, user_id):
    if not user_id:
        return uncertainty.reliability([])
    hist = conn.execute("SELECT status, eta_at, arrived_at FROM bookings WHERE user_id=? AND status IN ('done','expired')",
                        (user_id,)).fetchall()
    return uncertainty.reliability(hist)


def _user(conn, user_id):
    return conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()


def world(conn, now, models, exclude_booking=None):
    """The current yard, turned into samplers for the Monte Carlo simulation."""
    spots = {r["id"]: r["type"] for r in conn.execute("SELECT id, type FROM spots")}
    parked, holds, promises = [], [], []
    for b in conn.execute("SELECT * FROM bookings WHERE status IN ('parked','hold','promise')").fetchall():
        if b["id"] == exclude_booking:
            continue
        role = b["role"] or "student"
        if b["status"] == "parked":
            pool = models.pool(b["id"], b["arrived_at"], role, b["user_id"])
            parked.append((b["spot_id"], lambda rng, p=pool, a=b["arrived_at"], d=b["leave_at"]:
                           models.stay.sample_leave(p, a, now, rng, d)))
        elif b["status"] == "hold":
            rel = _reliability(conn, b["user_id"])
            m = (now - b["created_at"]) / 60
            eta_min = (b["eta_at"] - b["created_at"]) / 60 if b["eta_at"] else None
            p_come = 1 - uncertainty.no_show_probability(rel["p_show"], m, eta_min)
            rel_min = uncertainty.release_minute(rel["p_show"], eta_min, RELEASE_P)
            free_if_noshow = b["created_at"] + (rel_min if rel_min is not None else pricing.MAX_HOLD_MIN) * 60
            pool = models.pool(("h", b["id"]), b["eta_at"] or now, role, b["user_id"])
            holds.append((b["spot_id"], p_come,
                          lambda rng, c=b["created_at"], mm=m, e=eta_min: max(now, c + uncertainty.sample_arrival_minute(rng, mm, e) * 60),
                          lambda rng, a, p=pool: float(rng.choice(p)),
                          max(now, free_if_noshow)))
        else:
            user = _user(conn, b["user_id"])
            rel = _reliability(conn, b["user_id"])
            pool = models.pool(("p", b["id"]), b["eta_at"], role, b["user_id"])
            promises.append((b["eta_at"], allowed_types(user) if user else ["regular"], rel["p_show"],
                             lambda rng, a, p=pool: float(rng.choice(p))))
    promises.sort(key=lambda p: p[0])
    return {"spots": spots, "parked": parked, "holds": holds, "promises": promises,
            "rate": models.rates.per_minute, "walkin_stay": models.walkin_stay}


def _rng(now, *keys):
    """Same inputs within the same minute -> the same random futures (stable numbers on screen)."""
    return np.random.default_rng(abs(hash((int(now // 60),) + keys)) % (2 ** 32))


def best_alternative(curve, asked, price_of, theta):
    """Optimization: among the times whose chance is >= theta, pick the one with the lowest cost
        cost(t) = 1.0 * |t - asked| in hours + 0.8 * price(t) + 3.0 * (1 - P(t))
    (being late or early costs, paying costs, risk costs). Also report the nearest safe time."""
    safe = [(t, p) for t, p in curve if p >= theta]
    if not safe:
        return None, None
    nearest = min(safe, key=lambda tp: (abs(tp[0] - asked), tp[0]))
    best = min(safe, key=lambda tp: abs(tp[0] - asked) / 3600 + 0.8 * price_of(tp[0]) + 3.0 * (1 - tp[1]))
    return nearest, best


def explain(conn, now, models, T, user):
    """The facts behind the number, for the driver: who will probably leave before T, who will not come.
    For a time more than 3 hours away today's cars do not matter: the forecast and the usual demand do."""
    if T - now > 3 * 3600:
        d = datetime.fromtimestamp(T)
        row = conn.execute("SELECT forecast FROM prices WHERE day=? AND hour=?", (d.strftime("%Y-%m-%d"), d.hour)).fetchone()
        return {"far": True, "forecast": round(row[0]) if row else None, "capacity": conn.execute("SELECT COUNT(*) FROM spots").fetchone()[0],
                "rate": round(models.rates.per_minute(T) * 60), "free_now": None}
    leaving = []
    for b in conn.execute("SELECT * FROM bookings WHERE status='parked'").fetchall():
        spot_type = conn.execute("SELECT type FROM spots WHERE id=?", (b["spot_id"],)).fetchone()["type"]
        if spot_type not in allowed_types(user):
            continue
        pool = models.pool(b["id"], b["arrived_at"], b["role"] or "student", b["user_id"])
        pred = models.stay.predict_leave(pool, b["arrived_at"], now, b["leave_at"])
        if pred["median"] <= T:
            leaving.append(pred["median"])
    noshow = None
    for b in conn.execute("SELECT * FROM bookings WHERE status='hold'").fetchall():
        rel = _reliability(conn, b["user_id"])
        m = (now - b["created_at"]) / 60
        eta_min = (b["eta_at"] - b["created_at"]) / 60 if b["eta_at"] else None
        p = uncertainty.no_show_probability(rel["p_show"], m, eta_min)
        if noshow is None or p > noshow["p"]:
            noshow = {"plate": b["plate"], "spot": b["spot_id"], "p": round(p, 2)}
    leaving.sort()
    free_now = len(_free_spots(conn, allowed_types(user)))
    return {"leaving": len(leaving), "first": leaving[0] if leaving else None, "last": leaving[-1] if leaving else None,
            "noshow": noshow if noshow and noshow["p"] >= 0.5 else None, "free_now": free_now}


def _free_spots(conn, types):
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked') AND spot_id IS NOT NULL")}
    return [r["id"] for r in conn.execute("SELECT id, type FROM spots") if r["id"] not in busy and r["type"] in types]


def quote(conn, now, models, user_id, T, n=SAMPLES):
    """The chance of a spot at T, the curve around it, the best alternatives, the price, the reasons."""
    user = _user(conn, user_id)
    if not user:
        raise parking.ParkingError("not_found")
    T = _round_time(max(T, now + MIN_AHEAD_MIN * 60))
    end = horizon_end(now)
    times = [t for t in (T + k * STEP_MIN * 60 for k in range(-8, 13)) if now + MIN_AHEAD_MIN * 60 <= t <= end]
    if T not in times:
        times.append(T)
        times.sort()
    types = allowed_types(user)
    res = uncertainty.availability(world(conn, now, models), now, types, times, _rng(now, user_id, int(T // 60)), n=n,
                                   wait_min=WAIT_MIN, lead_min=LEAD_MIN)
    curve = list(zip(times, res["p"]))
    p_T = dict(curve)[T]
    theta = threshold(conn)
    price_at = parking.price_at(conn)
    nearest, best = best_alternative(curve, T, price_at, theta)
    return {"t": T, "p": round(p_T, 3), "theta": theta, "ok": p_T >= theta, "types": types,
            "curve": [{"t": t, "p": round(p, 3)} for t, p in curve],
            "price": price_at(T), "price_now": price_at(now),
            "nearest": {"t": nearest[0], "p": round(nearest[1], 3), "price": price_at(nearest[0])} if nearest else None,
            "best": {"t": best[0], "p": round(best[1], 3), "price": price_at(best[0])} if best else None,
            "why": explain(conn, now, models, T, user), "samples": n, "horizon": end}


def _round_time(ts):
    """Round to the 5-minute grid used by the curve."""
    return math.floor(ts / (STEP_MIN * 60) + 0.5) * STEP_MIN * 60


def create(conn, now, models, user_id, T):
    """Give a promise, if the knowledge base allows it; returns the decision and its reasons."""
    user = _user(conn, user_id)
    if not user:
        raise parking.ParkingError("not_found")
    T = _round_time(T)
    has_active = bool(conn.execute("SELECT 1 FROM bookings WHERE user_id=? AND status IN ('hold','parked','promise')",
                                   (user_id,)).fetchone())
    in_horizon = now + MIN_AHEAD_MIN * 60 - 1 <= T <= horizon_end(now)
    types = allowed_types(user)
    theta = threshold(conn)
    p, safe = 0.0, True
    if in_horizon and not has_active:
        rel = _reliability(conn, user_id)
        pool = models.pool(("new", user_id), T, user["role"], user_id)
        mine = (T, types, rel["p_show"], lambda rng, a, p=pool: float(rng.choice(p)))
        w = world(conn, now, models)
        res = uncertainty.availability(w, now, types, [T], _rng(now, user_id, int(T // 60)), n=SAMPLES,
                                       wait_min=WAIT_MIN, lead_min=LEAD_MIN, extra_promise=mine)
        p = res["p"][0]
        # promises given earlier must stay safe when this one is added (they keep their priority)
        safe = all(k >= theta - 0.03 for k in res["promises"][:-1])
    regular_price = parking.price_at(conn)(T)
    balance_ok = user["balance"] >= parking.MIN_BALANCE or user["role"] == "vip"   # leadership: free VIP spots
    ok, kb = knowledge.decide_promise(p >= theta, not has_active, balance_ok, in_horizon, safe)
    if not ok:
        # which premise of rule P1 failed (in the rule's order), as the reason shown to the driver
        codes = {"no_active_booking": "one_booking", "balance_ok": "low_balance", "within_horizon": "too_far",
                 "earlier_promises_safe": "promises_full", "chance_high_enough": "low_chance"}
        missing = [premise for premise in knowledge.premises("P1") if not kb.holds(premise)]
        raise parking.ParkingError(codes[missing[0]], missing=missing, p=round(p, 3), theta=theta)
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at, base_rate,"
                 " role, kind, promised_at, p_accept, risk, locked_rate) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (user_id, user["plate"], None, "app", "promise", now, T, 0, user["role"], "promise", now,
                  round(p, 3), round(p, 3), regular_price))
    log(conn, now, "promised", plate=user["plate"], t=T, p=round(p * 100))
    conn.commit()
    return {"t": T, "p": round(p, 3), "proof": [r for _, r, _ in kb.why("can_promise")], "price": regular_price}


def cancel(conn, now, user_id):
    """Cancel a promise that has no spot yet: free of charge."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='promise'", (user_id,)).fetchone()
    if not b:
        raise parking.ParkingError("no_promise")
    conn.execute("UPDATE bookings SET status='cancelled', left_at=? WHERE id=?", (now, b["id"]))
    log(conn, now, "promise_cancelled", plate=b["plate"])
    conn.commit()


def move(conn, now, models, user_id, T):
    """Move an existing promise to another time (e.g. the alternative the system suggested)."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='promise'", (user_id,)).fetchone()
    if not b:
        raise parking.ParkingError("no_promise")
    conn.execute("UPDATE bookings SET status='cancelled', left_at=? WHERE id=?", (now, b["id"]))
    try:
        return create(conn, now, models, user_id, T)
    except parking.ParkingError:
        conn.execute("UPDATE bookings SET status='promise', left_at=NULL WHERE id=?", (b["id"],))   # keep the old one
        conn.commit()
        raise


def _convert(conn, now, b, spot_id):
    """The promise gets its spot: from now on it is a normal booking (hold) with the normal rules."""
    spot = conn.execute("SELECT * FROM spots WHERE id=?", (spot_id,)).fetchone()
    user = _user(conn, b["user_id"])
    free = bool(user and spot["type"] == "vip" and parking.can_use(user, spot))
    base = 0.0 if free else parking.price_at(conn)(now) * pricing.hold_pct(parking.load(conn))
    conn.execute("UPDATE bookings SET status='hold', spot_id=?, created_at=?, converted_at=?, base_rate=?, free=? WHERE id=?",
                 (spot_id, now, now, base, int(free), b["id"]))
    log(conn, now, "promise_ready", plate=b["plate"], spot=spot_id, t=b["eta_at"])


def _release_candidate(conn, now, types):
    """A held spot whose driver will almost surely not come (Bayes), of a type the waiting driver may use."""
    best = None
    for h in conn.execute("SELECT b.*, s.type AS spot_type FROM bookings b JOIN spots s ON s.id=b.spot_id"
                          " WHERE b.status='hold'").fetchall():
        if h["spot_type"] not in types:
            continue
        rel = _reliability(conn, h["user_id"])
        m = (now - h["created_at"]) / 60
        eta_min = (h["eta_at"] - h["created_at"]) / 60 if h["eta_at"] else None
        p = uncertainty.no_show_probability(rel["p_show"], m, eta_min)
        if best is None or p > best[1]:
            best = (h, p)
    return best


def tick(conn, now, models):
    """Run every time the yard is looked at: give due promises their spots, hand over
    late no-shows' spots, close failed promises, and watch the risk of the waiting ones."""
    changed = False
    due = conn.execute("SELECT * FROM bookings WHERE status='promise' AND eta_at - ? <= ? ORDER BY eta_at",
                       (LEAD_MIN * 60, now)).fetchall()
    for b in due:
        user = _user(conn, b["user_id"])
        types = allowed_types(user) if user else ["regular"]
        free = _free_spots(conn, types)
        if free:
            spots = [{"id": r["id"], "zone": r["zone"], "kind": r["kind"], "type": r["type"], "pts": json.loads(r["pts"])}
                     for r in conn.execute("SELECT * FROM spots")]
            ranked = search.best_spots(spots, set(free), lambda s: True, limit=1,
                                       preferred=lambda s: s["type"] != "regular")
            _convert(conn, now, b, ranked[0]["spot"] if ranked else free[0])
            changed = True
            continue
        cand = _release_candidate(conn, now, types)
        if cand:
            h, p = cand
            ok, kb = knowledge.decide_release(True, False, p >= RELEASE_P)
            if ok:
                minutes = (now - h["created_at"]) / 60
                cost = 0.0 if h["free"] else pricing.hold_cost(h["base_rate"], minutes)
                conn.execute("UPDATE bookings SET status='released', released_at=?, left_at=?, hold_cost=? WHERE id=?",
                             (now, now, cost, h["id"]))
                parking._charge(conn, h, cost)
                log(conn, now, "released", plate=h["plate"], spot=h["spot_id"], p=round(p * 100), to=b["plate"])
                _convert(conn, now, b, h["spot_id"])
                changed = True
                continue
        if now > b["eta_at"] + GRACE_MIN * 60:
            conn.execute("UPDATE bookings SET status='failed', left_at=?, compensation=? WHERE id=?",
                         (now, COMPENSATION, b["id"]))
            if b["user_id"]:
                conn.execute("UPDATE users SET balance = balance + ? WHERE id=?", (COMPENSATION, b["user_id"]))
            log(conn, now, "promise_failed", plate=b["plate"], comp=COMPENSATION)
            changed = True
    # risk watch: how likely is each waiting promise now? (a few hundred futures, not every second)
    if time.time() - models.last_risk_check >= RISK_EVERY_S:
        models.last_risk_check = time.time()
        for b in conn.execute("SELECT * FROM bookings WHERE status='promise'").fetchall():
            user = _user(conn, b["user_id"])
            types = allowed_types(user) if user else ["regular"]
            w = world(conn, now, models, exclude_booking=b["id"])
            # the other promises keep their priority; this one is asked as a question
            res = uncertainty.availability(w, now, types, [max(b["eta_at"], now + 60)], _rng(now, b["id"]), n=200,
                                           wait_min=WAIT_MIN, lead_min=LEAD_MIN)
            conn.execute("UPDATE bookings SET risk=? WHERE id=?", (round(res["p"][0], 3), b["id"]))
            changed = True
    if changed:
        conn.commit()
    return changed


def live_on(conn):
    r = conn.execute("SELECT v FROM settings WHERE k='live'").fetchone()
    return bool(r and r[0] == "1")


def live_yard(conn, now, models):
    """Simulation for the demo ("live yard"): anonymous cars really leave, at a time drawn once
    from the departure model (hidden from the models), and the exit camera records it.
    The demo drivers never leave by themselves: the presenters move their toy cars."""
    if not live_on(conn):
        return False
    changed = False
    for b in conn.execute("SELECT * FROM bookings WHERE status='parked' AND user_id IS NULL").fetchall():
        leave = b["sim_leave"]
        if leave is None:
            pool = models.pool(b["id"], b["arrived_at"], b["role"] or "student", None)
            leave = models.stay.sample_leave(pool, b["arrived_at"], now, np.random.default_rng(b["id"]))
            conn.execute("UPDATE bookings SET sim_leave=? WHERE id=?", (leave, b["id"]))
            changed = True
        if leave <= now:
            parking.gate_exit(conn, leave, b["plate"])
            changed = True
    if changed:
        conn.commit()
    return changed


def predictions(conn, now, models):
    """Predicted departure of every parked car (median and 80% interval), for the map and dashboard."""
    out = {}
    for b in conn.execute("SELECT * FROM bookings WHERE status='parked'").fetchall():
        pool = models.pool(b["id"], b["arrived_at"], b["role"] or "student", b["user_id"])
        out[b["spot_id"]] = models.stay.predict_leave(pool, b["arrived_at"], now, b["leave_at"])
    return out
