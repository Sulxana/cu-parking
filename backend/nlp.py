"""AI direction 6 — Natural Language Processing: booking by text.

The driver types a sentence in Georgian or English, e.g.
    "დამიჯავშნე ადგილი ღობესთან 20 წუთში"
    "book me a spot near the entrance at 15:00"

1. Letters: Georgian typed with Latin letters ("dajavshna minda") is turned into Georgian letters first (class
   Latin); Naive Bayes over letter groups decides whether such a sentence is Georgian at all.
2. Meaning (intent): supervised learning. The sentence becomes a bag of letter groups (2-5 letters inside words,
   weighted by TF-IDF: a group that is in every sentence says little). Letter groups suit Georgian, where one word
   has many endings (ჯავშანი, დაჯავშნე, დამიჯავშნე share "ჯავშ"), and they survive a typing error. Logistic
   regression learns from nlp_examples.py how strongly every group speaks for every intent.
   The first version was Naive Bayes. It treats overlapping letter groups as independent evidence, so it was almost
   always "99% sure", also when wrong; on unseen sentences logistic regression was better (evaluate_nlp.py).
3. Doubt: the app acts alone only if the best intent is far enough ahead of the second one. The cut-off is measured
   on sentences the model has not seen (cross_validate). Otherwise it asks "did you mean ...?", and the answer
   becomes a new example (teach).
4. Rules where a mistake is expensive or a rule is simply right: trouble at the barrier, a taken spot, and the
   details of the sentence: times, days, spots, zones (nlp_slots.py).
"""
import re

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from nlp_examples import EXAMPLES
from nlp_slots import NEAR_WORDS, NUMBERS, WITHIN, ZONES, slots


def _train(texts, labels):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True)
    return vec, LogisticRegression(C=20, max_iter=500).fit(vec.fit_transform(texts), labels)       # C: little matters from 5 to 100


def cross_validate(k=5, seed=0, sure=0.92):
    """Honest accuracy: train on 4/5 of the phrases, test on the 1/5 it never saw, five times (stratified,
    so every intent is in every fold). Phrases that a fixed rule decides (problem) never reach the classifier, so
    they are not counted. Also the cut-off for acting alone: the smallest probability above
    which at least `sure` of these unseen phrases were understood correctly.
    Returns (accuracy, number of phrases, cut-off, share of phrases above it)."""
    import random
    rnd = random.Random(seed)
    folds = [[] for _ in range(k)]
    for intent, examples in EXAMPLES.items():
        ex = list(examples)
        rnd.shuffle(ex)
        for i, text in enumerate(ex):
            folds[i % k].append((text, intent))
    seen = []                                             # (probability, understood?) of every phrase, when unseen
    for i in range(k):
        train = [x for j, f in enumerate(folds) if j != i for x in f]
        vec, clf = _train([t for t, _ in train], [y for _, y in train])
        probs = clf.predict_proba(vec.transform([t for t, _ in folds[i]]))
        seen += [(float(p.max()), bool(clf.classes_[p.argmax()] == y)) for p, (t, y) in zip(probs, folds[i]) if not problem(t)]
    seen.sort(reverse=True)
    right, cut, acts = 0, seen[0][0], 0
    for n, (p, ok) in enumerate(seen, 1):
        right += ok
        if right / n >= sure:
            cut, acts = p, n
    return right / len(seen), len(seen), cut, acts / len(seen)


TAKEN = re.compile(r"ჩემს?ი? ადგილ\w*[^.!?]*(დგას|დაკავებ|უჭირავს|სხვა)|(დგას|აყენია|სხვა\w*)[^.!?]* ჩემს ადგილ|"
                   r"(in|on|took|taken|occupied|stole) my (parking )?(spot|place)|my (parking )?(spot|place) is (taken|occupied)", re.I)
PLATE = re.compile(r"\b([A-Z]{2})[ -]?(\d{3})[ -]?([A-Z]{2})\b", re.I)


PROBLEM = re.compile(
    r"პრობლემ|დაცვა\w*\s+(?:დამიძახ|დაუძახ|გამოიძახ|მჭირდება|მინდა)|(?:დამიძახ|დაუძახ|გამოიძახ)\w*\s+დაცვა"
    r"|\b(?:არ|ვერ|აღარ)\s+(?:იღება|გაიღო|იხსნება|გაიხსნა|იწევა|აიწია|მუშაობს)"
    r"|(?:შლაგბაუმ|ჭიშკარ|ბარიერ|\bკარი)\w*[^.!?]*(?:არაფერი|ჭედ|გაფუჭ|კეტ|\b(?:არ|ვერ)\s+\w*(?:ღებ|აღო|ხსნ))"
    r"|(?:ზედმეტ|ორჯერ|მეტი)[^.!?]*(?:ჩამომეჭრ|ჩამომაჭრ|გადამახდევინ)|(?:ჩამომეჭრ|ჩამომაჭრ)\w*[^.!?]*(?:ზედმეტ|ორჯერ|მეტი)"
    r"|გამიფხაჭნ|დამიზიანეს|დამეჯახ|დაეჯახ|ვერ გავდივარ|ვერ გამოვდივარ|ვერ შემოვდივარ|ჩამიკეტ|გადამიკეტ|გადაკეტილ"
    r"|\bproblem\b|call (?:the )?(?:security|guard)|charged (?:me )?(?:twice|too much)|overcharged|(?:scratched|hit) my car|accident"
    r"|(?:barrier|gate)[^.!?]*(?:\bnot\b|n.t\b|stuck|broken)|(?:my car is|i.?m|i am) (?:blocked|stuck in the (?:yard|lot))", re.I)


def problem(text):
    """Something is wrong at the barrier, with the money or with the car: a person has to look at it. Fixed phrases,
    because a mistake here is expensive ("the barrier does not open" was once read as "cancel")."""
    return bool(PROBLEM.search(text)) or bool(re.search(r"დახმარებ|\bhelp\b", text, re.I)) and not wants_spot(text)


KEEP = re.compile(r"\b(?:არ|ნუ)\s+(?:გა|და)?(?:მი)?(?:უქმ|აუქმ)|\b(?:don.?t|do not|never)\s+cancel", re.I)        # "do not cancel it"
NOT_WANTED = re.compile(r"\b(?:აღარ|არ|ვეღარ|ვერ)\s+(?:მინდა|მჭირდება|დამჭირდება|მოვალ|მოვდივარ|დამიჯავშნო)"
                        r"|\b(?:don.?t|do not|no longer|won.?t|will not|can.?t|cannot)\s+(?:\w+\s+)?(?:want|need|come|be coming|make it|book)", re.I)
WANTED = re.compile(r"დამიჯავშნე|დაჯავშნე|მომეცი|სხვაგან|\bbut\b|\binstead\b|\bbook me\b", re.I)
PLACES = re.compile("|".join(NEAR_WORDS + ["ჭიშკართან", "gate"] + [w for words in ZONES.values() for w in words]), re.I)
CHEAP = re.compile(r"იაფ|ნაკლებ|\bcheap|\blow(?:est|er)?\b|\bless\b", re.I)
LECTURE = re.compile(r"ლექცი|სემინარ|გამოცდ|ქვიზ|შუალედურ|ფინალურ|პრაქტიკულ|შეხვედრ|\b(?:lecture|class|seminar|exam|midterm|quiz|meeting)", re.I)
LECTURE_OVER = re.compile(r"მთავრდება|დამთავრ|მორჩ|შემდეგ|მერე|\b(?:after|ends?|finish\w*|over)\b", re.I)


def lecture(text):
    """The time in this sentence is when a lecture starts, so the car has to be here earlier."""
    return bool(LECTURE.search(text)) and not LECTURE_OVER.search(text)


def corrected(text):
    """"I cannot come at 11, I will come at 12": only the time that still holds is left."""
    parts = re.split(r"[,.;!]\s+|\s(?:მაგრამ|but)\s", text)
    left = [p for p in parts if not (NOT_WANTED.search(p) and re.search(r"\d", p))]
    return ", ".join(left) if len(left) < len(parts) and re.search(r"\d", " ".join(left)) else text


def spot_taken(text):
    """"Someone is on my spot": a fixed phrase, so a rule and not the classifier (which knows only "book" near it)."""
    return bool(TAKEN.search(text))


def plate(text):
    m = PLATE.search(text)
    return "-".join(m.groups()).upper() if m else None


COMING = re.compile(r"(?:^|[\s,.!?])(მოვდივარ|გზაში ვარ|on my way|i.?m coming|still coming)(?=$|[\s,.!?])", re.I)
NOT_COMING = re.compile(r"(?:^|[\s,.!?])(აღარ|არ|ვერ|not|can.?t|won.?t)(?=$|[\s,.!?])", re.I)
ANSWERS = ("status", "price", "free", "other")           # these only give an answer, nothing changes: a lower cut-off
SCRIPT = {"11-ზე მოვალ": "book", "10 წუთით ვაგვიანებ": "late", "14:00-მდე ვრჩები": "leave",
          "გააუქმე ჯავშანი": "cancel", "სად არის ჩემი ადგილი?": "status"}      # must survive every lesson


def wants_spot(text):
    """"I'm coming at 12, I need parking": more than "I am on my way", so it is an ordinary request."""
    return bool(re.search(r"ადგილ|პარკ|დამიჯავშნ|parking|spot|place|space|book", text, re.I))


def coming(text):
    """"I am on my way" from a driver with a booking: a fixed phrase (the classifier has read it as "cancel")."""
    return bool(COMING.search(text)) and not NOT_COMING.search(text)


# ---- Georgian typed with Latin letters ----
# One code per Georgian letter; letters that people type the same way (თ/ტ, კ/ქ/ყ, პ/ფ, ც/წ, ჩ/ჭ ...) share a code.
_CODE = dict(zip("აბგდევზთიკლმნოპჟრსტუფქღყშჩცძწჭხჯჰ", "abgdevztiklmnopjrstupkgkSCcZcCxjx"))
_TYPED = {"sh": "შ", "ch": "ჩ", "zh": "ჟ", "kh": "ხ", "gh": "ღ", "dz": "ძ", "dj": "ჯ", "ts": "ც", "tz": "ც", "th": "თ", "ph": "ფ", "a": "ა", "b": "ბ",
          "c": "ც", "d": "დ", "e": "ე", "f": "ფ", "g": "გ", "h": "ჰ", "i": "ი", "j": "ჯ", "k": "კ", "l": "ლ", "m": "მ", "n": "ნ", "o": "ო",
          "p": "პ", "q": "ქ", "r": "რ", "s": "ს", "t": "თ", "u": "უ", "v": "ვ", "w": "წ", "x": "ხ", "y": "ყ", "z": "ზ"}
_UNIT = re.compile("|".join(u + ("(?!h)" if u in ("ts", "dz") else "") for u in sorted(_TYPED, key=len, reverse=True)))    # "wutshi": t + sh
_KEEP = r"\b[a-z]{2}[ -]?\d{3}[ -]?[a-z]{2}\b|\b[a-g]\s?\d{1,2}\b"             # a plate, a spot
MORE_WORDS = ("დღეს ხვალ ზეგ დილით დილის საღამოს წუთში წუთით წუთი წუთს წთ საათში საათი საათს საათზე საათამდე საათნახევარში ნახევარ ნახევარზე "
              "ჩრდილოეთით ბაქანზე ღობესთან სამხრეთით გალიასთან ნაგებობასთან შესასვლელთან ახლოს საუკეთესო ლექცია ლექციაზე გამოცდა "
              "ორშაბათს სამშაბათს ოთხშაბათს ხუთშაბათს პარასკევს შაბათს კვირას შემდეგ მომავალ შუადღისას შუადღის აკლია ზონა ზონაში "
              "სემინარი მძღოლი თუ არის არა კი და მე შენ ჩემს ჩემი დგას სხვა მანქანა დაცვა დაცვას ჯარიმა გაიღოს თავისუფლდება").split()


def _codes(word):
    return "".join(_CODE.get(ch, ch) for ch in word)


class Latin:
    """"dajavshna minda 20 wutshi" -> "დაჯავშნა მინდა 20 წუთში". Is the sentence Georgian at all? The same Naive Bayes
    as for the intents answers that: it has seen our English examples and our Georgian ones in letter codes.
    One Latin letter can stand for several Georgian ones, so a word takes the spelling of the known word that starts
    the same way; only the rest is written letter by letter."""

    def __init__(self):
        phrases = [t.lower() for examples in EXAMPLES.values() for t in examples]
        ka = [t for t in phrases if re.search("[ა-ჰ]", t)]
        en = [t for t in phrases if not re.search("[ა-ჰ]", t)]
        self.vec = CountVectorizer(analyzer="char_wb", ngram_range=(1, 3), lowercase=False)
        self.clf = MultinomialNB(alpha=0.1).fit(self.vec.fit_transform([_codes(t) for t in ka] + [self._typed(t) for t in en]),
                                                ["ka"] * len(ka) + ["en"] * len(en))
        self.words = {}
        numbers = [w + end for w in NUMBERS for end in ("", "ი", "ზე", "ამდე")]
        for w in re.findall("[ა-ჰ]+", " ".join(ka)) + MORE_WORDS + numbers:
            if re.fullmatch("[ა-ჰ]+", w):
                self.words.setdefault(_codes(w), w)

    @staticmethod
    def _typed(text):
        return _UNIT.sub(lambda m: _CODE[_TYPED[m.group()]], text)

    def _word(self, word):
        for units in (_UNIT.findall(word), list(word)):                # "sh" is one letter, but "tz" in "saatze" is two
            letters = [_TYPED.get(u, u) for u in units]
            codes = _codes("".join(letters))
            if codes in self.words:
                return self.words[codes]
        letters = [_TYPED[u] for u in _UNIT.findall(word)]             # letter by letter
        codes = _codes("".join(letters))
        for n in range(len(codes) - 1, 2, -1):                         # the longest known beginning
            hit = next((w for c, w in self.words.items() if c.startswith(codes[:n])), None)
            if hit:
                return hit[:n] + "".join(letters[n:])
        return "".join(letters)

    def georgian(self, text):
        """The sentence in Georgian letters, or unchanged if it is not Georgian in Latin letters."""
        bare = re.sub(_KEEP, " ", text, flags=re.I).lower()
        if re.search("[ა-ჰ]", text) or not re.search("[a-z]{2}", bare):
            return text
        if self.clf.predict(self.vec.transform([self._typed(bare)]))[0] != "ka":
            return text
        return re.sub(_KEEP + "|[a-z]+", lambda m: m.group() if re.search(r"\d", m.group()) else self._word(m.group().lower()), text, flags=re.I)


ONLY_TIME = re.compile(r"^(?:(?:დღეს|ხვალ|ზეგ|today|tomorrow|at)\s+)*\d{1,2}(?:[:.]\d{2})?\s*(?:-?\s*ზე|საათზე|am|pm)?\W*$", re.I)


def _plain(text):
    """The sentence without punctuation and with every number as #: "10 წუთით ვაგვიანებ" = "25 წუთით ვაგვიანებ"."""
    return " ".join(re.sub(r"\d+", "#", re.sub(r"[^\w:]+", " ", text.lower())).split())


class Parser:
    def __init__(self):
        self.phrases = [(t, intent) for intent, examples in EXAMPLES.items() for t in examples]
        self.accuracy, self.n, self.cut, self.acts = cross_validate()
        self.georgian = Latin().georgian
        self._fit([])

    def _fit(self, lessons):
        """Train on the examples + what drivers taught by a tap (a lesson counts three times)."""
        rows = self.phrases + 3 * lessons
        self.vec, self.clf = _train([t for t, _ in rows], [i for _, i in rows])
        self.known = {_plain(t): i for t, i in self.phrases + lessons}
        self.lessons = lessons

    def load(self, lessons):
        """The lessons kept in the database (none after a reset)."""
        if lessons != self.lessons:
            self._fit(lessons)

    def teach(self, text, intent):
        """One tap on "did you mean": the sentence joins the examples and the model is trained again
        (about 50 ms). A lesson that would change the meaning of a basic phrase is dropped."""
        old = self.lessons
        self._fit([x for x in old if _plain(x[0]) != _plain(text)] + [(text, intent)])
        if any(self.intent(t)[0] != i for t, i in SCRIPT.items()):
            self._fit(old)
            return False
        return True

    def intent(self, text):
        probs = self.clf.predict_proba(self.vec.transform([text]))[0]
        ranked = sorted(zip(self.clf.classes_, probs), key=lambda x: -x[1])
        top = [(str(c), round(float(p), 2)) for c, p in ranked[:3]]
        known = self.known.get(_plain(text))
        return (known, 1.0, top) if known else (str(ranked[0][0]), float(ranked[0][1]), top)

    def read(self, said):
        """Everything about one sentence before anything is done with it: its Georgian letters, what the driver
        means (also "taken" and "problem", which rules find) and whether the app may act on it without asking."""
        text = corrected(self.georgian(said))
        intent, p, top = self.intent(text)
        if spot_taken(text):
            intent, p, act = "taken", 1.0, True
        elif problem(text):
            intent, p, act = "problem", 1.0, True
        elif not any(ch.isalpha() for ch in text):
            intent, p, act = "other", 1.0, False                      # digits alone are not a request
        elif KEEP.search(text):
            intent, p, act = "status", 1.0, True                      # letters do not see the "not": answer that the spot is kept
        elif intent in ("book", "late") and NOT_WANTED.search(text) and not WANTED.search(text) and not PLACES.search(text):
            intent, p, act = "cancel", 1.0, True                      # "I do not want a spot" must never book one
        else:                                                         # "I am on my way" is no request by itself, but
            act = self.sure(text) and (wants_spot(text) or not coming(text) or intent == "late")      # "... slowly" is
        return {"text": text, "intent": intent, "p": p, "top": top, "act": act}

    def sure(self, text):
        """May the app act alone? Yes for a known sentence, or if the best intent is probable enough."""
        intent, p, _ = self.intent(text)
        if ONLY_TIME.match(text.strip()) and intent == "book":
            return True                                   # just "tomorrow at 11"
        return p >= self.cut * (.8 if intent in ANSWERS else 1)
