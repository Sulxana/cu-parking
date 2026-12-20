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
from datetime import datetime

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
    ],
    "cancel": [
        "გააუქმე ჯავშანი", "აღარ მჭირდება", "ჯავშნის გაუქმება", "გააუქმე", "ვეღარ მოვალ",
        "მოხსენი ჯავშანი", "ჯავშანი აღარ მინდა",
        "cancel my booking", "cancel", "i don't need it anymore", "i can't come", "remove my reservation",
    ],
    "status": [
        "სად არის ჩემი ადგილი", "რომელი ადგილი მაქვს", "ჩემი ჯავშანი", "რამდენი დამიჯდა",
        "რა ხდება ჩემს ჯავშანზე", "რამდენი ვიხდი ახლა",
        "where is my spot", "my booking", "what is my spot", "how much have i paid", "status",
    ],
    "price": [
        "რა ღირს", "რამდენია ფასი", "ფასი ახლა", "როდის არის იაფი", "ტარიფი რა არის",
        "რამდენი ღირს საათი", "იაფი დრო როდისაა",
        "how much is it", "what is the price", "price now", "when is it cheaper", "what does an hour cost",
    ],
    "free": [
        "რამდენი ადგილია თავისუფალი", "არის თავისუფალი ადგილი", "თავისუფალი ადგილები",
        "სად არის თავისუფალი", "დაკავებულია ყველაფერი?",
        "how many free spots", "is there a free spot", "free places", "is the lot full",
    ],
}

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
        low = text.lower()
        out = {}
        spot = re.search(r"\b([a-gA-G])\s?(\d{1,2})\b", text)
        if spot:
            out["spot"] = f"{spot.group(1).upper()}{int(spot.group(2))}"
        clock = re.search(r"\b(\d{1,2})[:.](\d{2})\b", low)
        mins = re.search(r"(\d{1,3})\s*(წთ|წუთ|min|minute)", low)
        if clock:
            now = datetime.fromtimestamp(now_ts)
            target = now.replace(hour=int(clock.group(1)) % 24, minute=int(clock.group(2)), second=0, microsecond=0)
            out["eta"] = round((target.timestamp() - now_ts) / 60)
            out["at"] = target.timestamp()
        elif mins:
            out["eta"] = int(mins.group(1))
        elif "ნახევარ საათ" in low or "half an hour" in low:
            out["eta"] = 30
        elif re.search(r"\b(ერთ|1)\s*საათ|an hour|in one hour", low):
            out["eta"] = 60
        for zone, words in ZONES.items():
            if any(w in low for w in words):
                out["zone"] = zone
                break
        if any(w in low for w in NEAR_WORDS):
            out["near"] = True
        return out
