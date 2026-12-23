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
  - a late no-show's spot (P(no-show) >= 90%) is handed over only when a promise waits for it. The late
    driver is asked "are you still coming?" first, but silence costs nothing: the spot stays theirs until
    15 minutes after their own time at least, answer or not (2026-12-23)
  - a promise that cannot be kept by T + 15 min fails: the driver gets 1 GEL
  - one active booking or promise per driver
  - promises given earlier have priority: a new one is refused if it would take their spot
"""
import math
import time
from datetime import datetime, timedelta

import numpy as np

import knowledge
import ml
import parking
import pricing
import uncertainty
from db import log
from parking import LEAD_MIN, allowed_types      # LEAD_MIN: the spot is chosen this many minutes before the arrival

THRESHOLD = 0.90
GRACE_MIN = 15         # after T + GRACE without a spot, the promise has failed
WAIT_MIN = 5           # "a spot is there" = free at most 5 minutes after the driver arrives
RELEASE_P = 0.90       # no-show probability at which a waiting promise may take a held spot
ASK_P = 0.70           # a late driver this likely not to come is asked, if a promise will need the spot...
ASK_AHEAD_MIN = 15     # ...within this many minutes
ANSWER_MIN = 5         # the question comes at least this many minutes before the spot is handed over
COMPENSATION = 1.0     # GEL, when a promise fails
MIN_AHEAD_MIN = 10
SAMPLES = 400
SEED = 2026            # every question looks at the same 400 imagined futures (uncertainty.stream)
HARM = 0.03            # a new promise may cost an earlier one at most this much of its chance...
SLACK = 0.05           # ...unless the earlier one stays within this distance of the threshold anyway
RISK_EVERY_S = 15      # real seconds between risk checks of the waiting promises
STEP_MIN = 5
WIDE_H = 4             # hours on both sides of the asked time in which an alternative is looked for


class Models:
    """The learned parts the promise needs, fitted from the (simulated) history."""

    def __init__(self):
        self.stay, self.rates, self.hour_pools, self._pools, self.usual = None, None, {}, {}, {}
        self.real = 0                              # visits that really happened in this yard (the rest is simulated)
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
        self.real = sum(1 for v in visits if v["real"])
        # each demo driver's usual stay (median of their own visits), for the price estimate before booking
        self.usual = {uid: float(np.median(v)) for uid, v in self.stay.own.items() if len(v) >= 3}
        return self

    def pool(self, key, arrive_ts, role, user_id):
        """Stay distribution of one car (cached: it only depends on who arrived when)."""
        k = (key, round(arrive_ts))
        if k not in self._pools:
            self._pools[k] = self.stay.pool(arrive_ts, role, user_id)
        return self._pools[k]

    def walkin_stay(self, rng, ts, n):
        """Stays (minutes) of n drivers we know nothing about, who arrive in the hour of ts."""
        pool = self.hour_pools.get(datetime.fromtimestamp(ts).hour)
        if pool is None or not len(pool):
            return np.full(n, 120.0)
        return rng.choice(pool, n)


def threshold(conn):
    r = conn.execute("SELECT v FROM settings WHERE k='promise_threshold'").fetchone()
    return float(r[0]) if r else THRESHOLD


def horizon_end(now):
    """Promises are possible until tomorrow 22:00."""
    d = datetime.fromtimestamp(now) + timedelta(days=1)
    return d.replace(hour=22, minute=0, second=0, microsecond=0).timestamp()


def _reliability(conn, user_id):
    return uncertainty.reliability(history(conn, user_id) if user_id else [])


def history(conn, user_id):
    """The driver's finished bookings. A spot handed over to somebody else is a no-show too, unless the
    driver still came and got in (rule G7 makes a new row with the same planned time: that one counts)."""
    return conn.execute("""
        SELECT CASE status WHEN 'released' THEN 'expired' ELSE status END AS status, eta_at, arrived_at FROM bookings b
        WHERE user_id=? AND (status IN ('done','expired') OR (status='released' AND NOT EXISTS (
            SELECT 1 FROM bookings r WHERE r.user_id=b.user_id AND r.id>b.id AND r.arrived_at IS NOT NULL
            AND r.created_at=r.arrived_at AND r.eta_at IS b.eta_at)))""", (user_id,)).fetchall()


def no_show(conn, b, now, rel=None):
    """The chance that the driver of this held spot will not come: reliability + how late they are.
    The only place where it is computed."""
    rel = rel or _reliability(conn, b["user_id"])
    return uncertainty.no_show_probability(rel["p_show"], (now - b["created_at"]) / 60, _eta_min(b))


def _eta_min(b):
    return (b["eta_at"] - b["created_at"]) / 60 if b["eta_at"] else None


def kept_until(conn, b, rel=None):
    """Until when this held spot belongs to its driver, even if a promise waits and nobody answers us."""
    p_show = (rel or _reliability(conn, b["user_id"]))["p_show"]
    until = b["created_at"] + uncertainty.kept_minutes(p_show, _eta_min(b), RELEASE_P, pricing.MAX_HOLD_MIN, GRACE_MIN) * 60
    return max(until, b["asked_at"] + ANSWER_MIN * 60) if b["asked_at"] is not None else until


def _user(conn, user_id):
    return conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()


def world(conn, now, models, exclude_booking=None):
    """The current yard, turned into samplers for the Monte Carlo simulation
    (the formats are described in uncertainty.availability)."""
    spots = {r["id"]: r["type"] for r in conn.execute("SELECT id, type FROM spots")}
    parked, holds, promises, ids, known = [], [], [], [], []
    for b in conn.execute("SELECT * FROM bookings WHERE status IN ('parked','hold','promise') ORDER BY eta_at, id").fetchall():
        if b["id"] == exclude_booking or b["status"] == "promise" and b["eta_at"] > horizon_end(now):
            continue                                         # a guest invited for the day after tomorrow changes nothing yet
        role = b["role"] or "student"
        if b["status"] == "parked":
            pool = models.pool(b["id"], b["arrived_at"], role, b["user_id"])
            parked.append((b["spot_id"], b["id"], lambda rng, n, p=pool, a=b["arrived_at"], d=b["leave_at"]:
                           models.stay.sample_leaves(p, a, now, rng, n, d)))
        elif b["status"] == "hold":
            rel = _reliability(conn, b["user_id"])
            m = (now - b["created_at"]) / 60
            eta_min = _eta_min(b)
            p_come = 1 - no_show(conn, b, now, rel)
            known.append((b["eta_at"] or b["created_at"] + 20 * 60, p_come))
            free_if_noshow = kept_until(conn, b, rel)
            pool = models.pool(("h", b["id"]), b["eta_at"] or now, role, b["user_id"])
            holds.append((b["spot_id"], b["id"], p_come,
                          lambda rng, n, c=b["created_at"], mm=m, e=eta_min:
                          np.maximum(now, c + uncertainty.sample_arrival_minutes(rng, n, mm, e) * 60),
                          lambda rng, n, p=pool: rng.choice(p, n), max(now, free_if_noshow)))
        else:
            promises.append(_plan(conn, now, models, _user(conn, b["user_id"]), b["eta_at"], b["id"], parking.types_of(conn, b), role))
            ids.append(b["id"])
            known.append((promises[-1][0], promises[-1][3]))
    return {"spots": spots, "parked": parked, "holds": holds, "promises": promises, "promise_ids": ids,
            "rate": models.rates.per_minute, "walkin_stay": models.walkin_stay, "known": known}


def _plan(conn, now, models, user, T, booking_id=None, types=None, role=None):
    """One promise as the simulation sees it: (T, spot types, key, P(comes), stay sampler). The key is the
    driver, so the futures are the same before the promise is given (a question) and after it."""
    uid = user["id"] if user else None
    pool = models.pool(("p", uid or booking_id), T, user["role"] if user else role or "student", uid)
    return (max(T, now + 60), types or allowed_types(user), ("u", uid) if uid else ("b", booking_id),
            _reliability(conn, uid)["p_show"], lambda rng, n, p=pool: rng.choice(p, n))


def _simulate(w, now, types, times, extra=None):
    return uncertainty.availability(w, now, types, times, SEED, n=SAMPLES, wait_min=WAIT_MIN, lead_min=LEAD_MIN, extra=extra)


def no_harm(before, after, theta):
    """Promises given earlier have priority. before / after: the chance of each one without / with the new
    promise, in the same futures. The new one is fine if each stays at the threshold, or loses (almost)
    nothing: a promise that is failing anyway is no reason to refuse other drivers."""
    return all(a >= theta - SLACK or a >= b - HARM for b, a in zip(before, after))


def best_alternative(curve, asked, price_of, theta, harmless=lambda t: True):
    """Optimization: among the times whose chance is >= theta (and which take no earlier promise's spot),
    pick the one with the lowest cost
        cost(t) = 1.0 * |t - asked| in hours + 0.8 * price(t) + 3.0 * (1 - P(t))
    (being late or early costs, paying costs, risk costs). Also report the nearest such time."""
    safe = [(t, p) for t, p in curve if p >= theta]

    def first(cost):
        return next((tp for tp in sorted(safe, key=cost) if harmless(tp[0])), None)
    return (first(lambda tp: (abs(tp[0] - asked), tp[0])),
            first(lambda tp: abs(tp[0] - asked) / 3600 + 0.8 * price_of(tp[0]) + 3.0 * (1 - tp[1])))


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
        p = no_show(conn, b, now)
        if noshow is None or p > noshow["p"]:
            noshow = {"p": round(p, 2)}                      # never whose car it is: the driver sees this
    leaving.sort()
    free_now = len(_free_spots(conn, allowed_types(user)))
    return {"leaving": len(leaving), "first": leaving[0] if leaving else None, "last": leaving[-1] if leaving else None,
            "noshow": noshow if noshow and noshow["p"] >= 0.5 else None, "free_now": free_now}


def _free_spots(conn, types):
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked') AND spot_id IS NOT NULL")}
    return [r["id"] for r in conn.execute("SELECT id, type FROM spots") if r["id"] not in busy and r["type"] in types]


def quote(conn, now, models, user_id, T):
    """The chance of a spot at T, the curve around it, the best alternatives, the price, the reasons.
    What the quote says and what create() decides are the same: same futures, same rules."""
    user = _user(conn, user_id)
    if not user:
        raise parking.ParkingError("not_found")
    step, soonest, end = STEP_MIN * 60, now + MIN_AHEAD_MIN * 60, horizon_end(now)
    T = max(_round_time(T), math.ceil(soonest / step) * step)
    if T > end:
        raise parking.ParkingError("too_far")
    times = [t for t in (T + k * step for k in range(-8, 13)) if soonest <= t <= end]
    types, theta = allowed_types(user), threshold(conn)
    # a driver who already has a promise is asking about moving it: it does not compete with itself
    own = conn.execute("SELECT id FROM bookings WHERE user_id=? AND status='promise'", (user_id,)).fetchone()
    w = world(conn, now, models, exclude_booking=own["id"] if own else None)
    res = _simulate(w, now, types, times)
    curve = list(zip(times, res["p"]))
    checked = {}

    def harmless(t):
        if t not in checked:
            checked[t] = not w["promises"] or no_harm(
                res["promises"], _simulate(w, now, types, [], _plan(conn, now, models, user, t))["promises"], theta)
        return checked[t]
    p_T = dict(curve)[T]
    price_at = parking.price_at(conn)
    nearest, best = best_alternative(curve, T, price_at, theta, harmless)
    if not nearest:                                          # nothing safe around T (the busiest hours): look wider
        wide = [t for t in (T + k * 900 for k in range(-WIDE_H * 4, WIDE_H * 4 + 1)) if soonest <= t <= end and t not in dict(curve)]
        nearest, best = best_alternative(list(zip(wide, _simulate(w, now, types, wide)["p"])), T, price_at, theta, harmless)
    taken = p_T >= theta and not harmless(T)                 # a spot is likely, but it is somebody's promise
    return {"t": T, "p": round(p_T, 3), "theta": theta, "ok": p_T >= theta and not taken, "taken": taken, "types": types,
            "curve": [{"t": t, "p": round(p, 3)} for t, p in curve],
            "price": price_at(T), "price_now": price_at(now),
            "nearest": {"t": nearest[0], "p": round(nearest[1], 3), "price": price_at(nearest[0])} if nearest else None,
            "best": {"t": best[0], "p": round(best[1], 3), "price": price_at(best[0])} if best else None,
            "why": explain(conn, now, models, T, user), "samples": SAMPLES, "horizon": end}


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
    if T <= now:
        raise parking.ParkingError("bad_time")               # the time has passed while the driver was deciding
    in_horizon = T <= horizon_end(now)
    theta = threshold(conn)
    p, safe = 0.0, True
    if in_horizon and not has_active:
        w = world(conn, now, models)
        after = _simulate(w, now, [], [], _plan(conn, now, models, user, T))["promises"]
        p = after[-1]                                        # the share of futures in which this promise is kept
        safe = not w["promises"] or no_harm(_simulate(w, now, [], [])["promises"], after, theta)
    regular_price = parking.price_at(conn)(T)
    need = parking.balance_needed(regular_price, 1.0)        # the promise becomes a hold at a busy time
    balance_ok = user["balance"] >= need or user["role"] == "vip"   # leadership: free VIP spots
    ok, kb = knowledge.decide_promise(p >= theta, not has_active, balance_ok, in_horizon, safe)
    if not ok:
        # which premise of rule P1 failed (in the rule's order), as the reason shown to the driver
        codes = {"no_active_booking": "one_booking", "balance_ok": "low_balance", "within_horizon": "too_far",
                 "earlier_promises_safe": "promises_full", "chance_high_enough": "low_chance"}
        missing = [premise for premise in knowledge.premises("P1") if not kb.holds(premise)]
        raise parking.ParkingError(codes[missing[0]], missing=missing, p=round(p, 3), theta=theta, need=need)
    conn.execute("INSERT INTO bookings (user_id, plate, spot_id, created_by, status, created_at, eta_at, base_rate,"
                 " role, kind, promised_at, p_accept, risk, locked_rate) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (user_id, user["plate"], None, "app", "promise", now, T, 0, user["role"], "promise", now,
                  round(p, 3), round(p, 3), regular_price))
    log(conn, now, "promised", plate=user["plate"], t=T, p=min(99, round(p * 100)))      # never "100%": it is a simulation
    ask_late(conn, now)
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


def late(conn, now, models, user_id, minutes):
    """"I'm N minutes late". A held spot simply waits longer. A promise that still waits for its spot is
    checked again at the new time: it moves only if it stays above the threshold and hurts nobody."""
    b = conn.execute("SELECT * FROM bookings WHERE user_id=? AND status='promise'", (user_id,)).fetchone()
    if b:
        new_T = max(b["eta_at"], now) + max(1, min(int(minutes), 120)) * 60
        q = quote(conn, now, models, user_id, new_T)
        if not q["ok"]:
            alt = q["nearest"] or {}
            raise parking.ParkingError("late_unsafe" if alt else "late_unsafe_none", t=q["t"], p=q["p"], old_t=b["eta_at"],
                                       alt_t=alt.get("t"), alt_p=alt.get("p"))
    return parking.update_eta(conn, now, user_id, minutes)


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


def ask_late(conn, now):
    """Before a late driver's spot can go to a waiting promise, the driver is heard: "someone is waiting
    for your spot, are you still coming?". Only when the answer matters: a promise needs a spot within
    ASK_AHEAD_MIN and no free (or already asked) spot is left for it. Returns how many were asked."""
    waiting = conn.execute("SELECT * FROM bookings WHERE status='promise' AND eta_at <= ? ORDER BY eta_at, id",
                           (now + (LEAD_MIN + ASK_AHEAD_MIN) * 60,)).fetchall()
    if not waiting:
        return 0
    kinds = {r["id"]: r["type"] for r in conn.execute("SELECT id, type FROM spots")}
    busy = {r[0] for r in conn.execute("SELECT spot_id FROM bookings WHERE status IN ('hold','parked')")}
    holds = sorted(((no_show(conn, h, now), h) for h in conn.execute(
        "SELECT * FROM bookings WHERE status='hold' AND created_by != 'admin'").fetchall()), key=lambda x: -x[0])
    supply = [s for s in kinds if s not in busy] + [h["spot_id"] for _, h in holds if h["asked_at"] is not None]
    asked = 0
    for b in waiting:
        types = parking.types_of(conn, b)
        have = next((s for s in supply if kinds[s] in types), None)
        if have:
            supply.remove(have)
            continue
        late = next((h for p, h in holds if p >= ASK_P and h["asked_at"] is None and kinds[h["spot_id"]] in types), None)
        if late:
            holds = [(p, h) for p, h in holds if h["id"] != late["id"]]
            conn.execute("UPDATE bookings SET asked_at=? WHERE id=?", (now, late["id"]))
            log(conn, now, "asked", plate=late["plate"], spot=late["spot_id"])
            asked += 1
    return asked


def _release_candidate(conn, now, types):
    """The held spot whose driver is the least likely to come (Bayes), of a type the waiting driver may use.
    First the ones that were asked and have had their time."""
    best = None
    for h in conn.execute("SELECT b.*, s.type AS spot_type FROM bookings b JOIN spots s ON s.id=b.spot_id"
                          " WHERE b.status='hold' AND b.created_by != 'admin'").fetchall():       # an invited guest's spot is never taken
        if h["spot_type"] not in types:
            continue
        found = (h["asked_at"] is not None and now >= kept_until(conn, h), no_show(conn, h, now))
        if best is None or found > best[1:]:
            best = (h, *found)
    return best


def tick(conn, now, models):
    """Run every time the yard is looked at: give due promises their spots, hand over
    late no-shows' spots, close failed promises, and watch the risk of the waiting ones."""
    changed = ask_late(conn, now) > 0
    due = conn.execute("SELECT * FROM bookings WHERE status='promise' AND eta_at - ? <= ? ORDER BY eta_at, id",
                       (LEAD_MIN * 60, now)).fetchall()
    for b in due:
        # rules P5, P6: too late is too late, also if a spot is free by now (nobody waits hours for it)
        failed, kb = knowledge.decide_failure(now > b["eta_at"] + GRACE_MIN * 60, assigned=False)
        if failed:
            comp = COMPENSATION if kb.holds("compensate") and b["user_id"] else 0.0
            conn.execute("UPDATE bookings SET status='failed', left_at=?, compensation=? WHERE id=?", (now, comp, b["id"]))
            conn.execute("UPDATE users SET balance = balance + ? WHERE id=?", (comp, b["user_id"]))
            log(conn, now, "promise_failed", plate=b["plate"], comp=comp)
            changed = True
            continue
        types = parking.types_of(conn, b)
        spot = parking.suggest_spot(conn, types)              # A*: the best free one, the driver's own kind first
        if spot:
            parking.give_spot(conn, now, b, spot)
            changed = True
            continue
        cand = _release_candidate(conn, now, types)
        if cand:
            h, waited, p = cand
            ok, kb = knowledge.decide_release(True, False, p >= RELEASE_P, h["asked_at"] is not None, waited)
            if ok:
                minutes = (now - h["created_at"]) / 60
                cost = parking._charge(conn, h, 0.0 if h["free"] else pricing.hold_cost(h["base_rate"], minutes))
                conn.execute("UPDATE bookings SET status='released', released_at=?, left_at=?, hold_cost=? WHERE id=?",
                             (now, now, cost, h["id"]))
                log(conn, now, "released", plate=h["plate"], spot=h["spot_id"], p=min(99, round(p * 100)), to=b["plate"])
                parking.give_spot(conn, now, b, h["spot_id"])
                changed = True
    # risk watch: how likely is each waiting promise now? (400 futures, not every second)
    if time.time() - models.last_risk_check >= RISK_EVERY_S:
        models.last_risk_check = time.time()
        w = world(conn, now, models)
        if w["promises"]:
            for bid, p in zip(w["promise_ids"], _simulate(w, now, [], [])["promises"]):
                conn.execute("UPDATE bookings SET risk=? WHERE id=?", (round(p, 3), bid))
            changed = True
    if changed:
        conn.commit()
    return changed


def live_on(conn):
    r = conn.execute("SELECT v FROM settings WHERE k='live'").fetchone()
    return bool(r and r[0] == "1")


def live_yard(conn, now, models, at_exit=()):
    """Simulation for the demo ("live yard"): anonymous cars really leave, at a time drawn once
    from the departure model (hidden from the models), and the exit camera records it.
    The demo drivers never leave by themselves: the presenters move their toy cars. Neither do cars
    the guard or the administrator let in: they pay the guard in cash. at_exit: plates now standing at the exit barrier."""
    if not live_on(conn):
        return False
    changed = False
    for b in conn.execute("SELECT * FROM bookings WHERE status='parked' AND user_id IS NULL"
                          " AND created_by NOT IN ('guard','admin')").fetchall():
        if b["plate"] in at_exit:
            continue
        leave = b["sim_leave"]
        if leave is None:
            pool = models.pool(b["id"], b["arrived_at"], b["role"] or "student", None)
            leave = float(models.stay.sample_leaves(pool, b["arrived_at"], now, np.random.default_rng(b["id"]), 1)[0])
            conn.execute("UPDATE bookings SET sim_leave=? WHERE id=?", (leave, b["id"]))
            changed = True
        if leave <= now:
            parking.gate_exit(conn, leave, b["plate"], pay="sim")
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
