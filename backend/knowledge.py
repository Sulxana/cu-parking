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
    ("R9", ["type_allowed", "spot_free", "no_active_booking", "balance_ok", "no_cancel_pause"], "can_book"),
    # gate
    ("G1", ["has_hold"], "booking_found"),
    ("G2", ["registered_by_guard"], "booking_found"),
    ("G3", ["camera_confident"], "plate_trusted"),
    ("G4", ["guard_confirmed"], "plate_trusted"),
    ("G5", ["typed_by_guard"], "plate_trusted"),
    ("G6", ["booking_found", "plate_trusted", "not_inside"], "open_gate"),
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


def booking_facts(user, spot, spot_free, has_active, balance_ok, paused=False):
    facts = {f"spot_{spot['type']}", f"user_{user['role']}"}
    if user["disabled"]:
        facts.add("user_disabled")
    if spot_free:
        facts.add("spot_free")
    if not has_active:
        facts.add("no_active_booking")
    if balance_ok:
        facts.add("balance_enough")
    if not paused:                       # used up the free cancellations a moment ago?
        facts.add("no_cancel_pause")
    return facts


def decide_booking(user, spot, spot_free, has_active, balance_ok, paused=False):
    kb = KnowledgeBase(booking_facts(user, spot, spot_free, has_active, balance_ok, paused)).infer()
    return kb.holds("can_book"), kb


def decide_gate(has_hold, registered_by_guard, inside, confidence=None, guard_confirmed=False):
    """confidence: camera certainty 0..1, or None when security typed the plate."""
    facts = set()
    if has_hold:
        facts.add("has_hold")
    if registered_by_guard:
        facts.add("registered_by_guard")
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
