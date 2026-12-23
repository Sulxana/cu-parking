"""AI direction 6 — Natural Language Processing: booking by text.

The driver types a sentence in Georgian or English, e.g.
    "დამიჯავშნე ადგილი ღობესთან 20 წუთში"
    "book me a spot near the entrance at 15:00"

1. Intent classification — Naive Bayes (as in CS50 "Language").
   Text becomes a bag of character n-grams (2-4 letters inside words);
   n-grams suit Georgian, where one word has many endings
   (ჯავშანი, დაჯავშნე, დამიჯავშნე share "ჯავშ"). Multinomial Naive Bayes
   learns P(intent | n-grams) from the example sentences below.
2. Slot extraction — rules: time ("15:00", "20 წუთში", "in 20 min",
   "ნახევარ საათში"), zone ("ღობესთან", "south"), spot ("B3"),
   wish to be near the entrance.
3. The intent and slots become an action in the app.

Georgian typed with Latin letters ("dajavshna minda") is turned into Georgian
letters first (class Latin); the same classifier decides whether a sentence in
Latin letters is English or Georgian.
"""
import re
from datetime import datetime, timedelta

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

EXAMPLES = {
    "book": [
        "დამიჯავშნე ადგილი", "მინდა დაჯავშნა", "დაჯავშნე ადგილი 20 წუთში", "ადგილი მჭირდება",
        "დამიჯავშნე ღობესთან", "ჯავშანი გავაკეთო", "დაჯავშნე B3", "პარკინგი მინდა 15:00-ზე",
        "დამიტოვე ადგილი", "ადგილი დამიჭირე ნახევარ საათში", "დამიჯავშნე შესასვლელთან ახლოს",
        "book a spot", "reserve a place for me", "i need a parking spot", "book me a spot at 15:00",
        "reserve near the fence", "book B3", "hold a spot for me in 20 minutes", "i want to park",
        "find me a place near the entrance", "book the best spot", "reserve at the cage",
        "reserve a spot in half an hour", "reserve", "book something in the south", "park me near the building",
        "მინდა ადგილი სამხრეთით", "დაჯავშნე გალიასთან", "ადგილი ბაქანზე", "დამიჯავშნე ერთ საათში",
        # "I'll come in ..." is a booking, not a cancellation ("ვეღარ მოვალ" is)
        "20 წუთში მოვალ", "ნახევარ საათში მოვალ", "ათ წუთში ვიქნები", "მალე მოვალ ადგილი დამიტოვე",
        "10-ზე მოვალ", "ორ საათში მოვალ", "ერთ საათში მოვალ", "ხვალ 10-ზე დამიჯავშნე", "ხვალ დილით ადგილი მჭირდება",
        "i'll be there in 10 minutes", "i'm coming in 20 min", "book tomorrow at 9", "save me a spot",
        "11-ზე მოვალ", "ხვალ 9-ზე მოვალ", "11 საათზე ვიქნები", "ადგილი მინდა 12:30-ზე", "დამპირდი ადგილს 11-ზე",
        "promise me a spot at 11", "i'll come at 11", "i need a place tomorrow morning", "i will arrive at 12:30",
        "ადგილი მომიძებნე", "დამეხმარე ადგილის პოვნაში", "სადმე დამაყენე", "დაჯავშნა მინდა ახლავე", "ერთი ადგილი გთხოვ", "დავჯავშნი ადგილს",
        "can i get a spot", "get me a parking place", "i'm on my way, hold a spot", "booking please",
        "ლექცია 12:10-ზე მაქვს", "გამოცდა მაქვს 10-ზე, ადგილი მინდა", "ლექცია მეწყება 9-ზე", "ხვალ ლექცია მაქვს 10:35-ზე",
        "i have a lecture at 12:10", "my class starts at 10:35", "i have an exam at 10, need a spot",
    ],
    "cancel": [
        "გააუქმე ჯავშანი", "აღარ მჭირდება", "ჯავშნის გაუქმება", "გააუქმე", "ვეღარ მოვალ",
        "მოხსენი ჯავშანი", "ჯავშანი აღარ მინდა", "აღარ მოვდივარ", "გეგმები შემეცვალა", "ჯავშანს ვაუქმებ",
        "cancel my booking", "cancel", "i don't need it anymore", "i can't come", "remove my reservation",
        "i changed my mind", "don't hold my spot",
        "არ ვჭირდები ადგილი", "გადავიფიქრე", "ჯავშანი წაშალე", "აღარ ვაპირებ მოსვლას", "გააუქმე დაპირება",
        "delete my booking", "never mind, cancel it", "i won't make it today",
    ],
    "status": [
        "სად არის ჩემი ადგილი", "რომელი ადგილი მაქვს", "ჩემი ჯავშანი", "რამდენი დამიჯდა",
        "რა ხდება ჩემს ჯავშანზე", "რამდენი ვიხდი ახლა", "ჩემი მანქანა სად დგას", "სად დგას ჩემი მანქანა",
        "where is my spot", "my booking", "what is my spot", "how much have i paid", "status", "where is my car",
        "რომელ ადგილზე ვდგავარ", "ჩემი დაპირება რა მდგომარეობაშია", "რამდენი დამერიცხა", "ჯერ რამდენს ვიხდი",
        "which spot did i get", "how much do i owe", "what about my promise",
    ],
    "price": [
        "რა ღირს", "რამდენია ფასი", "ფასი ახლა", "როდის არის იაფი", "ტარიფი რა არის",
        "რამდენი ღირს საათი", "იაფი დრო როდისაა",
        "how much is it", "what is the price", "price now", "when is it cheaper", "what does an hour cost",
        "რა ღირს ერთი საათი", "ძვირია ახლა?", "საღამოს რამდენია", "ტარიფები მითხარი",
        "is it expensive now", "evening price", "tell me the tariffs",
    ],
    "free": [
        "რამდენი ადგილია თავისუფალი", "არის თავისუფალი ადგილი", "თავისუფალი ადგილები",
        "სად არის თავისუფალი", "დაკავებულია ყველაფერი?", "სად დავაყენო მანქანა", "სად შემიძლია დავაყენო",
        "how many free spots", "is there a free spot", "free places", "is the lot full", "where can i park",
        "ცარიელი ადგილი თუ არის", "ეზოში ადგილი არის?", "სავსეა ეზო?", "რამდენი ადგილი დარჩა",
        "any free space", "how full is the yard", "are there spaces left",
    ],
    "late": [
        "10 წუთით ვაგვიანებ", "ვაგვიანებ", "ცოტა დავაგვიანებ", "საცობში ვარ, დავაგვიანებ", "15 წუთით გვიან მოვალ",
        "გზაში ვარ, ცოტა მაგვიანდება", "ნახევარი საათით დავაგვიანებ", "მაგვიანდება", "დამაგვიანდება 20 წუთი",
        "გვიან მოვალ", "ცოტა გვიან ვიქნები",
        "i'm late", "running 10 minutes late", "i'll be late", "stuck in traffic", "i'm 15 min late",
        "delayed by 20 minutes", "i will be a bit late", "late by half an hour",
    ],
    "leave": [
        "14:00-მდე ვრჩები", "14:00-ზე წავალ", "ორ საათში წავალ", "ორ საათს დავრჩები", "ლექციის მერე წავალ",
        "მალე წავალ", "15:30-ზე გავალ", "ერთ საათში გავდივარ", "სამ საათს ვიქნები", "საღამომდე ვრჩები",
        "i'll leave at 2", "i'm staying until 14:00", "leaving in an hour", "i will stay two hours",
        "i'm leaving at 15:30", "i stay until the evening", "i'll go after the lecture",
    ],
    # something is wrong: no answer of the app can solve it, so a person is called (see problem())
    "problem": [
        "შლაგბაუმი არ იღება", "ჭიშკარი არ გაიღო", "ბარიერი გაიჭედა", "კამერამ ვერ მიცნო", "პრობლემა მაქვს",
        "ფული ზედმეტი ჩამომეჭრა", "ორჯერ ჩამომეჭრა თანხა", "დაცვა დამიძახე", "დახმარება მჭირდება", "ვერ გავდივარ ეზოდან",
        "მანქანა გამიფხაჭნეს", "ვიღაც დამეჯახა", "გასასვლელი ჩამიკეტეს", "აპი არ მუშაობს", "ვერ შემოვდივარ",
        "the barrier does not open", "the gate is stuck", "i was charged twice", "call security", "i need help",
        "someone hit my car", "my car is blocked", "the camera does not see me", "i have a problem", "the app is broken",
    ],
    # Out of scope: without this class Naive Bayes must pick one of the five intents, and it did so
    # with ~100% confidence ("გამარჯობა" became "cancel" and cancelled the booking).
    "other": [
        "გამარჯობა", "სალამი", "მადლობა", "დიდი მადლობა", "როგორ ხარ", "რა ამინდია", "ვინ ხარ",
        "კარგი", "ხო", "რას შვები", "ნახვამდის", "დილა მშვიდობისა", "საღამო მშვიდობისა", "ტესტი",
        "ლექცია როდის იწყება", "სად არის ბიბლიოთეკა", "რა არის ეს", "გაიხარე",
        "hello", "hi", "thanks", "thank you", "how are you", "what's the weather", "who are you", "ok",
        "good morning", "bye", "when does the lecture start", "where is the library", "test", "lol",
    ],
}

NEGATION = re.compile(r"(?:^|[\s,.!?])(?:არ|არა|ნუ|გარდა|not|no|avoid|except|but|away)(?=$|[\s,.!?])")
HOUR_WORDS = {"ერთ": 1, "ორ": 2, "სამ": 3, "ოთხ": 4, "ხუთ": 5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}

# numbers said in words: "სამ საათზე", "ათ წუთში", "ოთხის ნახევარზე" (half to four = 3:30)
NUMBERS = {"პირველ": 1, "ერთ": 1, "ორ": 2, "სამ": 3, "ოთხ": 4, "ხუთ": 5, "ექვს": 6, "შვიდ": 7, "რვა": 8, "ცხრა": 9, "ათ": 10,
           "თერთმეტ": 11, "თორმეტ": 12, "თხუთმეტ": 15, "ოც": 20, "ოცდახუთ": 25, "ოცდაათ": 30, "ორმოც": 40, "ორმოცდახუთ": 45}
_WORD = "|".join(sorted(NUMBERS, key=len, reverse=True))
_HALF = {k[:-1] + "ის" if k.endswith("ა") else k + "ის": v for k, v in NUMBERS.items() if v <= 12}


def digits(low):
    """The same sentence with its time words as digits, so one set of rules reads both ways of saying it."""
    low = re.sub(rf"\b({'|'.join(_HALF)})\s+ნახევარ(ზე|ამდე)", lambda m: f"{(_HALF[m.group(1)] - 2) % 12 + 1}:30", low)
    low = re.sub(rf"\b({_WORD})(ი?\s*(?:საათზე|საათამდე|წუთ|წთ)|ზე\b|ამდე\b|მდე\b)", lambda m: str(NUMBERS[m.group(1)]) + (
        "-ზე" if m.group(2) in ("ზე", "ამდე", "მდე") else " " + m.group(2).removeprefix("ი").strip()), low)
    return re.sub(r"\bat (one|two|three|four|five)\b", lambda m: f"at {HOUR_WORDS[m.group(1)]}", low)


ZONES = {
    "A": ["ჩრდილო", "north"], "B": ["ბაქან", "pad", "platform"], "C": ["შშმ", "disabled", "accessible"],
    "D": ["ღობ", "fence"], "E": ["სამხრეთ", "south"], "F": ["ნაგებობ", "technical", "building"],
    "G": ["გალია", "cage"],
}
NEAR_WORDS = ["შესასვლელ", "ახლოს", "entrance", "near the door", "closest", "საუკეთესო", "best"]


def _train(texts, labels):
    vec = CountVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
    return vec, MultinomialNB(alpha=0.1).fit(vec.fit_transform(texts), labels)     # alpha chosen by cross-validation


def _gap(vec, clf, text):
    """How far the best intent is ahead of the second one, in log-probability. Naive Bayes multiplies many
    overlapping letter groups as if they were independent, so its percentage is almost always 99%;
    this distance still tells a clear sentence from a doubtful one."""
    s = sorted(clf.predict_joint_log_proba(vec.transform([text]))[0])
    return float(s[-1] - s[-2])


def cross_validate(k=5, seed=0, sure=0.9):
    """Honest accuracy: train on 4/5 of the phrases, test on the 1/5 it never saw, five times (stratified,
    so every intent is in every fold). Phrases that a fixed rule decides (problem) never reach the classifier, so
    they are not counted. Also the cut-off for acting alone: the smallest gap above which at
    least `sure` of these unseen phrases were understood correctly.
    Returns (accuracy, number of phrases, cut-off, share of phrases above it)."""
    import random
    rnd = random.Random(seed)
    folds = [[] for _ in range(k)]
    for intent, examples in EXAMPLES.items():
        ex = list(examples)
        rnd.shuffle(ex)
        for i, text in enumerate(ex):
            folds[i % k].append((text, intent))
    seen = []                                             # (gap, understood?) of every phrase, when unseen
    for i in range(k):
        train = [x for j, f in enumerate(folds) if j != i for x in f]
        vec, clf = _train([t for t, _ in train], [y for _, y in train])
        pred = clf.predict(vec.transform([t for t, _ in folds[i]]))
        seen += [(_gap(vec, clf, t), p == y) for p, (t, y) in zip(pred, folds[i]) if not problem(t)]
    seen.sort(reverse=True)
    right, cut, acts = 0, seen[0][0], 0
    for n, (gap, ok) in enumerate(seen, 1):
        right += ok
        if right / n >= sure:
            cut, acts = gap, n
    return right / len(seen), len(seen), cut, acts / len(seen)


TAKEN = re.compile(r"ჩემს?ი? ადგილ\w*[^.!?]*(დგას|დაკავებ|უჭირავს|სხვა)|(დგას|აყენია|სხვა\w*)[^.!?]* ჩემს ადგილ|"
                   r"(in|on) my (spot|place)|my (spot|place) is (taken|occupied)", re.I)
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


LECTURE = re.compile(r"ლექცი|სემინარ|გამოცდ|ქვიზ|შუალედურ|ფინალურ|პრაქტიკულ|შეხვედრ|\b(?:lecture|class|seminar|exam|midterm|quiz|meeting)", re.I)
LECTURE_OVER = re.compile(r"მთავრდება|დამთავრ|მორჩ|შემდეგ|მერე|\b(?:after|ends?|finish\w*|over)\b", re.I)


def lecture(text):
    """The time in this sentence is when a lecture starts, so the car has to be here earlier."""
    return bool(LECTURE.search(text)) and not LECTURE_OVER.search(text)


def spot_taken(text):
    """"Someone is on my spot": a fixed phrase, so a rule and not the classifier (which knows only "book" near it)."""
    return bool(TAKEN.search(text))


def plate(text):
    m = PLATE.search(text)
    return "-".join(m.groups()).upper() if m else None


COMING = re.compile(r"(?:^|[\s,.!?])(მოვდივარ|გზაში ვარ|on my way|i.?m coming|still coming)(?=$|[\s,.!?])", re.I)
NOT_COMING = re.compile(r"(?:^|[\s,.!?])(აღარ|არ|ვერ|not|can.?t|won.?t)(?=$|[\s,.!?])", re.I)
ANSWERS = ("status", "price", "free", "other")           # these only give an answer, nothing changes: half the cut-off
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
        for w in re.findall("[ა-ჰ]+", " ".join(ka)) + MORE_WORDS + numbers + list(HOUR_WORDS):
            if re.fullmatch("[ა-ჰ]+", w):
                self.words.setdefault(_codes(w), w)

    @staticmethod
    def _typed(text):
        return _UNIT.sub(lambda m: _CODE[_TYPED[m.group()]], text)

    def _word(self, word):
        letters = [_TYPED[u] for u in _UNIT.findall(word)]             # letter by letter
        codes = _codes("".join(letters))
        if codes in self.words:
            return self.words[codes]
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

    def sure(self, text):
        """May the app act alone? Yes for a known sentence, or if the best intent is far enough ahead."""
        if _plain(text) in self.known or (ONLY_TIME.match(text.strip()) and self.intent(text)[0] == "book"):
            return True                                   # a known sentence, or just "tomorrow at 11"
        return _gap(self.vec, self.clf, text) >= self.cut * (.5 if self.intent(text)[0] in ANSWERS else 1)

    @staticmethod
    def slots(text, now_ts):
        """Rules for the details. eta = minutes from now until arrival; day = 1 tomorrow, 2 the day after;
        avoid_zone = a zone the driver said they do NOT want ("არ მინდა ღობესთან", "not near the fence")."""
        low = digits(text.lower())
        out = {}
        now = datetime.fromtimestamp(now_ts)
        spot = re.search(r"\b([a-gA-G])\s?(\d{1,2})\b", text)
        if spot:
            out["spot"] = f"{spot.group(1).upper()}{int(spot.group(2))}"
        day = 2 if re.search(r"ზეგ|day after tomorrow", low) else 1 if re.search(r"ხვალ|tomorrow", low) else 0
        if day:
            out["day"] = day
        clock = re.search(r"\b(\d{1,2})[:.](\d{2})\b", low)
        mins = re.search(r"(\d{1,3})\s*(წთ|წუთ|min|minute)", low)
        hours = (re.search(r"(\d{1,2}|ერთ|ორ|სამ|ოთხ|ხუთ)\s*საათ(?:ში|ს)\b", low)
                 or re.search(r"\b(\d{1,2}|one|two|three|four|five)\s+hours?\b", low))
        at_hour = (re.search(r"\b(\d{1,2})\s*(?:-?\s*(?:ზე|მდე)|საათზე|საათამდე)", low)
                   or re.search(r"\bat\s+(\d{1,2})\s*(am|pm)?(?!\s*(?:min|hour|\d))", low)
                   or re.search(r"\b(\d{1,2})\s*(am|pm)\b", low))
        morning = re.search(r"დილ|morning|\bam\b", low)
        rel = None                                          # relative: minutes from now
        if (clock and (int(clock.group(1)) > 23 or int(clock.group(2)) > 59)) or (
                at_hour and not clock and not mins and int(at_hour.group(1)) > 23):
            out["bad_time"] = True                          # "25:99": say so instead of guessing
        elif clock or (at_hour and not mins):
            if clock:
                h, m = int(clock.group(1)) % 24, int(clock.group(2))
                if 1 <= h <= 7 and not clock.group(1).startswith("0") and not morning:      # "3:30" is 15:30, "03:30" is night
                    h += 12
            else:
                h, m = int(at_hour.group(1)) % 24, 0
                ampm = at_hour.group(2) if at_hour.lastindex and at_hour.lastindex >= 2 else None
                if ampm == "pm" and h < 12:
                    h += 12
                elif ampm is None and 1 <= h <= 7 and not morning:          # "2-ზე" means 14:00: the lot works 08-22
                    h += 12
            target = now.replace(hour=h, minute=m, second=0, microsecond=0) + timedelta(days=day)
            if not day and target < now - timedelta(minutes=5):
                target += timedelta(days=1)                 # a time already past today means tomorrow
            out["eta"] = max(0, round((target.timestamp() - now_ts) / 60))
            out["at"] = target.timestamp()
        elif mins:
            rel = int(mins.group(1))
        elif "საათნახევარ" in low or "hour and a half" in low:
            rel = 90
        elif "ნახევარ საათ" in low or "half an hour" in low:
            rel = 30
        elif hours:
            n = hours.group(1)
            rel = 60 * (int(n) if n.isdigit() else HOUR_WORDS[n])
        elif re.search(r"\ban hour\b|in one hour", low):
            rel = 60
        if rel is not None:
            out["eta"] = rel + day * 1440
        for zone, words in ZONES.items():
            hit = next(((low.find(w), w) for w in words if w in low), None)
            if hit:
                i, w = hit
                around = " " + low[max(0, i - 25):i] + " " + low[i + len(w):i + len(w) + 14] + " "
                out["avoid_zone" if NEGATION.search(around) else "zone"] = zone
                break
        if any(w in low for w in NEAR_WORDS):
            out["near"] = True
        return out
