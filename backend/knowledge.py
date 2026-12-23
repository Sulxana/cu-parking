"""AI direction 2 — Knowledge: a rule base with logical inference.

Facts are propositional symbols ("user_vip", "spot_free", ...).
Rules are Horn clauses: if all premises hold, the conclusion holds.
Forward chaining applies rules until nothing new can be inferred
(the same idea as CS50 "Knowledge": a knowledge base + inference).

Every conclusion keeps the rule that produced it, so the app can explain
a decision ("the gate opened because ...") and say what was missing when
a goal could not be proved ("you cannot book because ...").
"""

# (name, premises, conclusion)
RULES = [
    # who may use which kind of spot
    ("R1", ["spot_regular"], "type_allowed"),
    ("R2", ["spot_vip", "user_vip"], "type_allowed"),
    ("R3", ["spot_vip", "user_guest"], "type_allowed"),
    ("R4", ["spot_staff", "user_staff"], "type_allowed"),
    ("R5", ["spot_disabled", "user_disabled"], "type_allowed"),
    # booking
    ("R6", ["spot_vip"], "free_of_charge"),
    ("R7", ["free_of_charge"], "balance_ok"),
    ("R8", ["balance_enough"], "balance_ok"),
    ("R9", ["type_allowed", "spot_free", "no_active_booking", "balance_ok"], "can_book"),
    # gate
    ("G1", ["has_hold"], "booking_found"),
    ("G2", ["registered_by_guard"], "booking_found"),
    ("G3", ["camera_confident"], "plate_trusted"),
    ("G4", ["guard_confirmed"], "plate_trusted"),
    ("G5", ["typed_by_guard"], "plate_trusted"),
    ("G6", ["booking_found", "plate_trusted", "not_inside"], "open_gate"),
    # a driver whose late booking was handed to a waiting promise still comes: let them in if a spot is free
    ("G7", ["was_released", "spot_available"], "booking_found"),
    # a driver with a promise came early, and a free spot is left that no earlier promise needs
    ("G8", ["has_promise", "spot_to_spare"], "booking_found"),
    # leaving: the barrier opens only when nothing is left to pay
    ("X1", ["free_of_charge_stay"], "nothing_to_pay"),
    ("X2", ["paid_in_full"], "nothing_to_pay"),
    ("X3", ["balance_charged"], "nothing_to_pay"),
    ("X4", ["cash_confirmed_by_guard"], "nothing_to_pay"),
    ("X5", ["is_inside", "nothing_to_pay"], "open_exit"),
    # promises: a spot at the arrival time
    # premises in the order a driver would fix them: the chance comes last (it depends on the time asked)
    ("P1", ["no_active_booking", "balance_ok", "within_horizon", "earlier_promises_safe", "chance_high_enough"],
     "can_promise"),
    ("P2", ["promise_due", "spot_available"], "assign_spot"),
    # (silence is not a premise: a driver at the wheel cannot answer)
    ("P3", ["promise_due", "no_spot_available", "driver_was_asked", "waited_after_their_time", "noshow_likely"],
     "release_held_spot"),
    ("P4", ["release_held_spot"], "assign_spot"),
    ("P5", ["past_grace", "not_assigned"], "promise_failed"),
    ("P6", ["promise_failed"], "compensate"),
    # "somebody stands on my spot": a fact about one spot tells us something about another one
    ("T1", ["reported_taken", "car_identified"], "its_own_spot_empty"),
    ("T2", ["its_own_spot_empty", "type_allowed"], "swap_allowed"),
    ("T3", ["swap_allowed"], "move_driver"),
    ("T4", ["reported_taken", "spot_available"], "move_driver"),
]


class KnowledgeBase:
    def __init__(self, facts, rules=RULES):
        self.rules = rules
        self.known = {f: ("fact", []) for f in facts}   # symbol -> (rule name, premises)

    def infer(self):
        """Forward chaining to a fixed point."""
        changed = True
        while changed:
            changed = False
            for name, premises, conclusion in self.rules:
                if conclusion not in self.known and all(p in self.known for p in premises):
                    self.known[conclusion] = (name, premises)
                    changed = True
        return self

    def holds(self, symbol):
        return symbol in self.known

    def why(self, symbol):
        """Proof of a symbol as a list of (conclusion, rule, premises)."""
        out, seen = [], set()

        def walk(s):
            if s in seen or s not in self.known:
                return
            seen.add(s)
            rule, prem = self.known[s]
            for p in prem:
                walk(p)
            if rule != "fact":
                out.append((s, rule, prem))
        walk(symbol)
        return out

    def why_not(self, symbol):
        """Missing facts: for the rule closest to firing, which premises do not hold."""
        best = None
        for name, premises, conclusion in self.rules:
            if conclusion != symbol:
                continue
            missing = []
            for p in premises:
                if self.holds(p):
                    continue
                deeper = self.why_not(p) if any(c == p for _, _, c in self.rules) else []
                missing.extend(deeper or [p])
            if best is None or len(missing) < len(best):
                best = missing
        return best or [symbol]


def premises(rule_name):
    return next(prem for name, prem, _ in RULES if name == rule_name)


def booking_facts(user, spot, spot_free, has_active, balance_ok):
    facts = {f"spot_{spot['type']}", f"user_{user['role']}"}
    if user["disabled"]:
        facts.add("user_disabled")
    if spot_free:
        facts.add("spot_free")
    if not has_active:
        facts.add("no_active_booking")
    if balance_ok:
        facts.add("balance_enough")
    return facts


def decide_booking(user, spot, spot_free, has_active, balance_ok):
    kb = KnowledgeBase(booking_facts(user, spot, spot_free, has_active, balance_ok)).infer()
    return kb.holds("can_book"), kb


def decide_promise(chance_ok, no_active, balance_ok, within_horizon, earlier_safe):
    """May we promise this driver a spot at the time they asked for? (rule P1)"""
    facts = {name for name, v in (("chance_high_enough", chance_ok), ("no_active_booking", no_active),
                                  ("balance_ok", balance_ok), ("within_horizon", within_horizon),
                                  ("earlier_promises_safe", earlier_safe)) if v}
    kb = KnowledgeBase(facts).infer()
    return kb.holds("can_promise"), kb


def decide_release(promise_due, spot_available, noshow_likely, was_asked, waited=True):
    """May a waiting promise take a held spot whose driver will almost surely not come? Only after that
    driver was asked, and never before their own time and 15 minutes have passed. (rules P2-P4)"""
    facts = set()
    if promise_due:
        facts.add("promise_due")
    facts.add("spot_available" if spot_available else "no_spot_available")
    if noshow_likely:
        facts.add("noshow_likely")
    if was_asked:
        facts.add("driver_was_asked")
    if waited:
        facts.add("waited_after_their_time")
    kb = KnowledgeBase(facts).infer()
    return kb.holds("release_held_spot"), kb


def decide_failure(past_grace, assigned):
    """Has a promise failed, and does the driver get the compensation? (rules P5, P6)"""
    facts = {name for name, v in (("past_grace", past_grace), ("not_assigned", not assigned)) if v}
    kb = KnowledgeBase(facts).infer()
    return kb.holds("promise_failed"), kb


def decide_taken(car_identified, type_allowed, spot_available):
    """A driver reports that a car stands on their spot (rules T1-T4)."""
    facts = {"reported_taken"} | {name for name, v in (("car_identified", car_identified), ("type_allowed", type_allowed),
                                                       ("spot_available", spot_available)) if v}
    return KnowledgeBase(facts).infer()


def decide_gate(has_hold, registered_by_guard, inside, confidence=None, guard_confirmed=False,
                was_released=False, spot_available=False, promise_spot=False):
    """promise_spot: the driver has a promise and there is a free spot to spare for it now.
    confidence: camera certainty 0..1, or None when security typed the plate."""
    facts = set()
    if has_hold:
        facts.add("has_hold")
    if registered_by_guard:
        facts.add("registered_by_guard")
    if was_released:
        facts.add("was_released")
    if spot_available:
        facts.add("spot_available")
    if promise_spot:
        facts |= {"has_promise", "spot_to_spare"}
    if not inside:
        facts.add("not_inside")
    if confidence is None:
        facts.add("typed_by_guard")
    elif confidence >= 0.8:
        facts.add("camera_confident")
    if guard_confirmed:
        facts.add("guard_confirmed")
    kb = KnowledgeBase(facts).infer()
    return kb.holds("open_gate"), kb


def decide_exit(inside, free=False, paid=False, charged=False, cash=False):
    """May the exit barrier open? Only for a car that is inside and has nothing left to pay (rules X1-X5)."""
    facts = {name for name, v in (("is_inside", inside), ("free_of_charge_stay", free), ("paid_in_full", paid),
                                  ("balance_charged", charged), ("cash_confirmed_by_guard", cash)) if v}
    kb = KnowledgeBase(facts).infer()
    return kb.holds("open_exit"), kb
