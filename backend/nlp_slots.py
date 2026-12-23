"""The details of a sentence (slots): when, which spot, which zone. Rules and not learning: a time is either right or
wrong, and a rule can be checked (used by nlp.py; tests/test_words.py).

    slots("ხვალ 11-ის ნახევარზე ღობესთან", now) -> {"day": 1, "at": ..., "eta": ..., "zone": "D"}

    at, eta      the moment, and the minutes from now until it
    day          1 tomorrow, 2 the day after ... (also from "ორშაბათს", "on monday", "28 დეკემბერს")
    until        the end of "10-დან 12-მდე" / "from 10 to 12" (at is the start)
    length       minutes of "2 საათით" / "for 2 hours": how long, not when
    bad_time     "25:99", "31 February"      passed: "today at 9" said at 10:20
    spot, zone, avoid_zone ("not near the fence"), near (the entrance)
"""
import re
from datetime import datetime, timedelta

NEGATION = re.compile(r"(?:^|[\s,.!?])(?:არ|არა|ნუ|გარდა|not|no|avoid|except|but|away)(?=$|[\s,.!?])")
ZONES = {
    "A": ["ჩრდილო", "north"], "B": ["ბაქან", "pad", "platform"], "C": ["შშმ", "disabled", "accessible"],
    "D": ["ღობ", "fence"], "E": ["სამხრეთ", "south"], "F": ["ნაგებობ", "technical", "building"],
    "G": ["გალია", "cage"],
}
NEAR_WORDS = ["შესასვლელ", "ახლოს", "entrance", "near the door", "closest", "საუკეთესო", "best"]

# ---- numbers said in words: "სამ საათზე", "ათ წუთში", "at eleven", "in twenty minutes"
NUMBERS = {"პირველ": 1, "ერთ": 1, "ორ": 2, "სამ": 3, "ოთხ": 4, "ხუთ": 5, "ექვს": 6, "შვიდ": 7, "რვა": 8, "ცხრა": 9, "ათ": 10,
           "თერთმეტ": 11, "თორმეტ": 12, "ცამეტ": 13, "თოთხმეტ": 14, "თხუთმეტ": 15, "თექვსმეტ": 16, "ჩვიდმეტ": 17, "თვრამეტ": 18,
           "ცხრამეტ": 19, "ოც": 20, "ოცდახუთ": 25, "ოცდაათ": 30, "ორმოც": 40, "ორმოცდახუთ": 45, "ორმოცდაათ": 50}
ENGLISH = {w: i for i, w in enumerate("two three four five six seven eight nine ten eleven twelve".split(), 2)} | {
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_WORD = "|".join(sorted(NUMBERS, key=len, reverse=True))
_HALF = {k[:-1] + "ის" if k.endswith("ა") else k + "ის": v for k, v in NUMBERS.items() if v <= 12}
_TO = {"ზე", "ამდე", "მდე", "დან", "იდან", "ში", "ისთვის", "ისათვის", "სთვის", "თვის"}       # endings of an hour: "სამზე", "სამიდან"

WEEKDAYS = ["ორშაბათ|monday", "სამშაბათ|tuesday", "ოთხშაბათ|wednesday", "ხუთშაბათ|thursday", "პარასკევ|friday", "შაბათ|saturday", "კვირას|sunday"]
MONTHS = ["იანვ|jan", "თებერვ|feb", "მარტ|mar", "აპრილ|apr", "მაის|may", "ივნის|jun", "ივლის|jul", "აგვისტ|aug", "სექტემბ|sep", "ოქტომბ|oct",
          "ნოემბ|nov", "დეკემბ|dec"]


def digits(low):
    """The same sentence with its time words as digits, so one set of rules reads every way of saying it."""
    for w, n in ENGLISH.items():
        low = re.sub(rf"\b{w}\b", str(n), low)
    low = re.sub(r"\b([2-5]0)[ -]([1-9])\b(?=\s*min)", lambda m: str(int(m.group(1)) + int(m.group(2))), low)      # "twenty five minutes"
    low = re.sub(r"\b(at|until|till|by|from|past|to) one\b|\bone(?= (?:more )?(?:hour|minute))", lambda m: f"{m.group(1)} 1" if m.group(1) else "1", low)
    low = re.sub(rf"\b({_WORD})(ი?\s*(?=საათ|წუთ|წთ)|(?:{'|'.join(sorted(_TO, key=len, reverse=True))})\b)",
                 lambda m: str(NUMBERS[m.group(1)]) + ("-" + m.group(2) if m.group(2) in _TO else " "), low)
    # "half to eleven" (თერთმეტის ნახევარი) = 10:30, "11-ის 15 წუთი" = 10:15
    low = re.sub(rf"\b({'|'.join(_HALF)})(?=\s+(?:ნახევა?რ|\d))", lambda m: f"{_HALF[m.group(1)]}-ის", low)
    before = lambda h: (int(h) - 2) % 12 + 1
    low = re.sub(r"\b(\d{1,2})\s*-?\s*ის\s+ნახევა?რ(?!\w*\s*საათ)\w*", lambda m: f"{before(m.group(1))}:30 ", low)
    low = re.sub(r"\b(\d{1,2})\s*-?\s*ის\s+(\d{1,2})\s*წუთ\w*", lambda m: f"{before(m.group(1))}:{int(m.group(2)):02d} ", low)
    low = re.sub(r"\b(\d{1,2})\s*-?\s*ს\s+(\d{1,2})\s*წუთი?\s+(?:აკლია|უკლია)", lambda m: f"{before(m.group(1))}:{60 - int(m.group(2)) % 60:02d} ", low)
    low = re.sub(r"\b(\d{1,2})\s*საათ(?:ზე|სა)?\s+და\s+(\d{1,2})\s*წუთზე", lambda m: f"{m.group(1)}:{int(m.group(2)):02d} ", low)
    low = re.sub(r"\b([01]\d|2[0-3])([0-5]\d)(?=\s*-?\s*ზე\b)", r"\1:\2", low)                       # "1030ზე"
    low = re.sub(r"\bhalf past (\d{1,2})\b", r"\1:30", low)
    low = re.sub(r"\b(?:a )?quarter past (\d{1,2})\b", r"\1:15", low)
    low = re.sub(r"\b(?:a )?quarter to (\d{1,2})\b", lambda m: f"{before(m.group(1))}:45", low)
    return re.sub(r"\bnoon\b|\bmidday\b|შუადღი?(?:სას|ეს|ეზე)\b", "12:00", low)


def _day(low, now):
    """(days from today; None: no day said; False: no such date, the sentence without the date)."""
    if re.search(r"ზეგ|day after tomorrow", low):
        return 2, low
    if re.search(r"ხვალ|tomorrow", low):
        return 1, low
    for month, names in enumerate(MONTHS, 1):
        m = re.search(rf"\b(\d{{1,2}})\s*(?:{names})\w*|\b(?:{names.split('|')[1]})\w*\s+(\d{{1,2}})\b(?!:)", low)
        dotted = re.search(rf"\b(\d{{1,2}})\.{month:02d}\b(?:\s*-?\s*(?:ზე|ში))?()", low)
        if dotted and not m:                                                       # "30.12-ზე 10 საათზე": a date only if an hour
            rest = low[:dotted.start()] + " " + low[dotted.end():]                 # is said too ("10.12-ზე" alone is a time)
            m = dotted if CLOCK.search(rest) or HOUR.search(rest) else None
        if m:
            try:
                date = now.replace(month=month, day=int(m.group(1) or m.group(2)))
            except ValueError:
                return False, low                                                  # 31 February
            if date.date() < now.date():
                date = date.replace(year=now.year + 1)
            return (date.date() - now.date()).days, low[:m.start()] + " " + low[m.end():]
    for wd, names in enumerate(WEEKDAYS):
        if re.search(rf"\b(?:{names})", low):
            return (wd - now.weekday()) % 7 + (7 if re.search(r"შემდეგ|მომავალ|\bnext\b", low) else 0), low
    if re.search(r"(?:შემდეგ|მომავალ|ერთ|1)\s+კვირა|next week|in a week", low):
        return 7, low
    return 0 if re.search(r"დღეს|\btoday\b|\btonight\b", low) else None, low


_PLAIN = r"(?!\s*(?:min|hour|hr|day|car|people|person|spot|place|space|ადგილ|კაც|მანქან|%|\d|[:.]\d))"
CLOCK = re.compile(r"\b(\d{1,2})[:.](\d{2})(?!\d)")                                    # also "18:00ზე", typed together
HOUR = re.compile(r"\b(?<![:.])(\d{1,2})\s*(?:-?\s*(?:ზე|ამდე|მდე|ში\b|დან|იდან|ისთვის|ისათვის|სთვის|თვის)|საათ(?:ზე|ამდე|იდან|ისთვის|ისათვის))"
                  rf"|\b(?:at|until|till|by|around|before|after|for|from)\s+(\d{{1,2}})\b(?!\d){_PLAIN}|\b(\d{{1,2}})\s*(?:am\b|pm\b|o.?clock)")
RANGE = re.compile(r"\b(\d{1,2}(?:[:.]\d{2})?)\s*(?:-?\s*(?:დან|იდან)|საათიდან)\s+(\d{1,2}(?:[:.]\d{2})?)\s*(?:-?\s*(?:მდე|ამდე)|საათამდე)"
                   r"|\b(?:from|between)\s+(\d{1,2}(?:[:.]\d{2})?)\s*(?:am|pm)?\s*(?:to|until|till|-|and)\s*(\d{1,2}(?:[:.]\d{2})?)")
MORNING, EVENING = re.compile(r"დილ|morning|\d\s*am\b"), re.compile(r"საღამო|evening|tonight|\d\s*pm\b")


def _moment(low, now, day):
    """The time of day said in the sentence: a datetime, None (nothing said) or False (no such time)."""
    clock = CLOCK.search(low)
    hour = clock or HOUR.search(low)
    if not hour:
        return None
    first = next(g for g in hour.groups() if g)
    h, m = int(first), int(clock.group(2)) if clock else 0
    if h > 23 or m > 59:
        return False
    if EVENING.search(low) and 1 <= h <= 11:
        h += 12
    elif 1 <= h <= 7 and not MORNING.search(low) and not first.startswith("0"):       # "2-ზე", "3:30": the yard works 08-22,
        h += 12                                                                        # but "03:30" is night
    return now.replace(hour=h, minute=m, second=0, microsecond=0) + timedelta(days=day)


def _minutes(low):
    """(minutes, True if it says how long and not when): "საათსა და 15 წუთში" -> (75, False), "2 საათით" -> (120, True)."""
    total, how_long = 0, bool(re.search(r"\bfor\s+(?:about\s+)?(?:\d|an?\b|half)", low))
    half = re.search(r"ნახევარი?\s+საათ(\w*)|\bhalf (?:an )?hour", low)
    if half:
        return 30, how_long or half.group(1) == "ით"
    ka = re.search(r"(?:\b(\d{1,3}(?:[.,]5)?)\s*|\b)საათ(ნახევარ\w*|ში\b|სა\b|ს\b|ით\b|ი\b)(\s+და\s+ნახევარ\w*)?", low)
    en = re.search(r"\b(\d{1,3}(?:\.5)?|an?|another)\s+(?:more\s+)?(?:hours?|hrs?)\b(\s+and a half)?", low)
    if ka and (ka.group(1) or ka.group(2) not in ("ი", "ით", "ს")):
        total = 60 * float((ka.group(1) or "1").replace(",", ".")) + (30 if ka.group(3) or ka.group(2).startswith("ნახევარ") else 0)
        how_long |= ka.group(2) == "ით"
    elif en:
        total = 60 * (float(en.group(1)) if en.group(1)[0].isdigit() else 1) + (30 if en.group(2) else 0)
    mins = re.search(r"(\d{1,4})\s*(?:more\s+)?(?:(?:წუთ|წთ)(\w*)|min)", low)
    if mins:
        total += int(mins.group(1))
        how_long |= mins.group(2) == "ით"
    return (round(total), how_long) if total or mins else (None, False)


WITHIN = re.compile(r"(?:წუთ|წთ|საათ)ში|\bin\b")                       # "20 წუთში": when; "20 წუთი", "20 წუთით": how long


def slots(text, now_ts):
    now, low, out = datetime.fromtimestamp(now_ts), text.lower(), {}
    low = re.sub(r"\b[a-z]{2}[ -]?\d{3}[ -]?[a-z]{2}\b", " ", low)                     # a plate is not a time
    low = re.sub(r"\b([აბცდეფგ])(?=\d{1,2}\b)", lambda m: "abcdefg"["აბცდეფგ".index(m.group())], low)      # "ბ5" is B5
    spot = re.search(r"\b([a-g])(\d{1,2})\b", low) or re.search(
        r"\b([b-g])[ -](\d{1,2})\b(?![:.]\d|\s*(?:-?\s*(?:ზე|მდე)|საათ|წუთ|წთ|min|hour|am\b|pm\b))", low)
    if spot:
        out["spot"] = f"{spot.group(1).upper()}{int(spot.group(2))}"
        low = low[:spot.start()] + " " + low[spot.end():]
    low = digits(low)
    said, low = _day(low, now)
    if said is False:
        return {**out, "bad_time": True}
    day = said or 0
    span = RANGE.search(low)
    if span:                                                                       # from ... to ...: the start is the arrival
        start, end = (g for g in span.groups() if g)
        rest = low[:span.start()] + " " + low[span.end():]
        until = _moment(f"{rest} at {end}", now, day)
        low = f"{rest} at {start}"
        if until:
            out["until"] = until.timestamp()
    at = _moment(low, now, day)
    minutes, how_long = _minutes(low)
    if at is False:
        out["bad_time"] = True                                                     # "25:99": say so instead of guessing
    elif at and (CLOCK.search(low) or minutes is None or how_long):
        if at < now - timedelta(minutes=5) and not day:
            if said == 0 and not re.search("ხუთშაბათ|thursday" if now.weekday() == 3 else WEEKDAYS[now.weekday()], low):
                out["passed"] = True                                               # "today at 9", and it is 10:20
            else:                                                                  # a time already past means tomorrow;
                day = 7 if said == 0 else 1                                        # "on Thursday", said on Thursday: in a week
                at += timedelta(days=day)
        out["at"], out["eta"] = at.timestamp(), max(0, round((at.timestamp() - now_ts) / 60))
    elif minutes is not None and not how_long:
        out["eta"] = minutes + day * 1440
    if how_long and minutes:
        out["length"] = minutes
    if day:
        out["day"] = day
    letter = re.search(r"\bzone ([a-g])\b|\b([a-g])[ -]?(?:zone|ზონ)|ზონა\w*\s+([a-g])\b", low)
    for zone, words in ZONES.items():
        named = [letter.group()] if letter and zone.lower() in letter.groups() else []
        hit = next(((low.find(w), w) for w in named + words if w in low), None)
        if hit:
            i, w = hit
            around = " " + low[max(0, i - 25):i] + " " + low[i + len(w):i + len(w) + 14] + " "
            out["avoid_zone" if NEGATION.search(around) else "zone"] = zone
            break
    if any(w in low for w in NEAR_WORDS):
        out["near"] = True
    return out
