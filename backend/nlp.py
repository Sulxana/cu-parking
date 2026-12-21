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
        "10-ზე მოვალ", "ორ საათში მოვალ", "ხვალ 10-ზე დამიჯავშნე", "ხვალ დილით ადგილი მჭირდება",
        "i'll be there in 10 minutes", "i'm coming in 20 min", "book tomorrow at 9", "save me a spot",
    ],
    "cancel": [
        "გააუქმე ჯავშანი", "აღარ მჭირდება", "ჯავშნის გაუქმება", "გააუქმე", "ვეღარ მოვალ",
        "მოხსენი ჯავშანი", "ჯავშანი აღარ მინდა", "აღარ მოვდივარ", "გეგმები შემეცვალა", "ჯავშანს ვაუქმებ",
        "cancel my booking", "cancel", "i don't need it anymore", "i can't come", "remove my reservation",
        "i changed my mind", "don't hold my spot",
    ],
    "status": [
        "სად არის ჩემი ადგილი", "რომელი ადგილი მაქვს", "ჩემი ჯავშანი", "რამდენი დამიჯდა",
        "რა ხდება ჩემს ჯავშანზე", "რამდენი ვიხდი ახლა", "ჩემი მანქანა სად დგას", "სად დგას ჩემი მანქანა",
        "where is my spot", "my booking", "what is my spot", "how much have i paid", "status", "where is my car",
    ],
    "price": [
        "რა ღირს", "რამდენია ფასი", "ფასი ახლა", "როდის არის იაფი", "ტარიფი რა არის",
        "რამდენი ღირს საათი", "იაფი დრო როდისაა",
        "how much is it", "what is the price", "price now", "when is it cheaper", "what does an hour cost",
    ],
    "free": [
        "რამდენი ადგილია თავისუფალი", "არის თავისუფალი ადგილი", "თავისუფალი ადგილები",
        "სად არის თავისუფალი", "დაკავებულია ყველაფერი?", "სად დავაყენო მანქანა", "სად შემიძლია დავაყენო",
        "how many free spots", "is there a free spot", "free places", "is the lot full", "where can i park",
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

ZONES = {
    "A": ["ჩრდილო", "north"], "B": ["ბაქან", "pad", "platform"], "C": ["შშმ", "disabled", "accessible"],
    "D": ["ღობ", "fence"], "E": ["სამხრეთ", "south"], "F": ["ნაგებობ", "technical", "building"],
    "G": ["გალია", "cage"],
}
NEAR_WORDS = ["შესასვლელ", "ახლოს", "entrance", "near the door", "closest", "საუკეთესო", "best"]


class Parser:
    def __init__(self):
        texts, labels = [], []
        for intent, examples in EXAMPLES.items():
            texts += examples
            labels += [intent] * len(examples)
        self.vec = CountVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self.clf = MultinomialNB(alpha=0.3).fit(self.vec.fit_transform(texts), labels)

    def intent(self, text):
        probs = self.clf.predict_proba(self.vec.transform([text]))[0]
        ranked = sorted(zip(self.clf.classes_, probs), key=lambda x: -x[1])
        return ranked[0][0], float(ranked[0][1]), [(c, round(float(p), 2)) for c, p in ranked[:3]]

    @staticmethod
    def slots(text, now_ts):
        """Rules for the details. eta = minutes from now until arrival; day = 1 tomorrow, 2 the day after;
        avoid_zone = a zone the driver said they do NOT want ("არ მინდა ღობესთან", "not near the fence")."""
        low = text.lower()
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
        hours = (re.search(r"(\d{1,2}|ერთ|ორ|სამ|ოთხ|ხუთ)\s*საათში", low)
                 or re.search(r"\b(\d{1,2}|one|two|three|four|five)\s+hours?\b", low))
        at_hour = (re.search(r"\b(\d{1,2})\s*(?:-?\s*ზე|საათზე)", low)
                   or re.search(r"\bat\s+(\d{1,2})\s*(am|pm)?(?!\s*(?:min|hour|\d))", low)
                   or re.search(r"\b(\d{1,2})\s*(am|pm)\b", low))
        rel = None                                          # relative: minutes from now
        if clock or (at_hour and not mins):
            if clock:
                h, m = int(clock.group(1)) % 24, int(clock.group(2))
            else:
                h, m = int(at_hour.group(1)) % 24, 0
                ampm = at_hour.group(2) if at_hour.lastindex and at_hour.lastindex >= 2 else None
                if ampm == "pm" and h < 12:
                    h += 12
                elif ampm is None and 1 <= h <= 7:          # "2-ზე" means 14:00: the lot works 08-22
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
