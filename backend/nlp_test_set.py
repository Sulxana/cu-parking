"""Sentences that the assistant has never been taught, with what the driver meant.

Written by the team before the model was changed, not collected from real drivers. A half of them (dev, chosen at
random) was used to find weak spots; the other half (test) is only for the final measurement: evaluate_nlp.py.
Typing errors, Latin letters and half sentences are here on purpose. `None` = no request can be recognised.
"""
import random

SENTENCES = {
    "book": """ხვალ 10-ზე ადგილი რომ დამიჯავშნო|გამარჯობა, ერთი ადგილი მჭირდება თორმეტზე|დამიჯავშნე რამე შესასვლელთან|ადგილი დამიკავე
შემინახე ადგილი პირველ საათზე|დღეს 2-ზე მოვალ და სადმე უნდა დავაყენო|მინდა პარკინგის დაჯავშნა ხვალისთვის|ჯავშანი მინდა|დამიჯვშნე ადგილი
დამიჯავშმე ადგილი|ადგლი მინდა|მინდა ადგილი ეხლა|ადგილი|პარკინგი|ჯავშანი|მოვდივარ 15 წუთში და ადგილი მინდა|თუ შეიძლება ღობესთან ადგილი
დაჯავშნე რომელიმე, სულ ერთია|B5 დამიჯავშნე|იქნებ ადგილი გამომინახო 3 საათისთვის|მანქანით მოვდივარ, სად დავდგე, დამიჯავშნე|11-ის ნახევარზე მოვალ
დილით 9-ზე ადგილი მჭირდება|ათ წუთში მოვალ|ოც წუთში მანდ ვიქნები|ხვალ ცხრა საათზე სემინარი მაქვს|10:35-ზე ლექცია მეწყება, ადგილი მინდა
შემიძლია დავჯავშნო?|dajavshne adgili|adgili minda 12ze|damijavshne xval 10 saatze|10 wutshi moval|adgili mchirdeba|javshani minda|damijavshne B3
book me smth near the entrance pls|need parking at noon|could you save a place for 10:30|reserv a spot|bok a spot|i wanna park my car
spot for tomorrow 9am please|arriving in 15 mins|i'd like to make a reservation|parking for 1pm|get me a spot asap|any spot will do, book it""",
    "cancel": """ჯავშანი გამიუქმე|აღარ მოვალ|დღეს ვერ მოვალ|გააუქმეთ ჩემი ჯავშანი გთხოვთ|აღარ მინდა ადგილი|ადგილი აღარ მჭირდება|გადავიფიქრე, არ მოვდივარ
ლექცია გადაიდო, აღარ მოვალ|ავად გავხდი და ვერ მოვალ|გაუქმება|გაუქმე|გააუქმე ჯავშნი|მოაშორე ჯავშანი|ადგილი გაათავისუფლე, აღარ მჭირდება|არ მოვალ დღეს
არ მინდა ჯავშანი|gaauqme javshani|agar minda|ver moval dges|cancel it please|cancle my booking|i'm not coming anymore|not coming today
please remove my booking|forget it, i don't need a spot|release my spot|drop the reservation|lecture is cancelled so i won't come""",
    "status": """სად დავაყენე მანქანა|რომელ ადგილზეა ჩემი მანქანა|მაჩვენე ჩემი ჯავშანი|რომელზე უნდა დავდგე|რამდენი მაქვს გადასახდელი|რამდენი დამემატა უკვე
ჩემი ადგილის ნომერი მითხარი|მაქვს ჯავშანი?|ჯავშანი გაკეთდა?|დამიჯავშნა თუ არა|რამდენი ხანია ვდგავარ|ჩემი ადგილი რომელია|chemi adgili sad aris
ramdeni maqvs gadasaxdeli|sad aris chemi manqana|what's my bill|do i have a booking|show my reservation|what do i owe so far|where did i park
did my booking go through|how much did it cost me so far|my spot number?|is my promise still ok""",
    "price": """რა ღირს პარკინგი|საათი რა ღირს|რა ფასია დღეს|ხვალ რა ეღირება|როდის არის ყველაზე იაფი|ფასები მაინტერესებს|რამდენია ერთი საათი დგომა
პარკინგი ფასიანია?|უფასოა?|რამდენი ლარია საათში|დღეს რატომ არის ძვირი|ra girs|ra girs parkingi|fasi ramdenia|whats the price per hour|how much per hour
cost?|is parking free of charge|what's the rate at noon|cheapest time to park|how much will 3 hours cost|price tomorrow""",
    "free": """თავისუფალი ადგილი არის?|არის სადმე ადგილი?|რამდენი ადგილია|ადგილები არის კიდე?|ეზო სავსეა?|ბევრი თავისუფალია?|ღობესთან არის ადგილი?
ახლა რამდენი ცარიელია|არის ადგილი თუ არა|ყველაფერი დაკავებულია?|ადგილი თუ არის ეხლა|სტუდენტისთვის არის ადგილი?|aris adgili?|tavisufali adgili aris
ramdeni adgilia tavisufali|anything available?|how many spots left|is it full?|any parking available now|is there space in the yard|free spot near the fence?
are all places taken""",
    "late": """დამაგვიანდება|ცოტა დამაგვიანდება, არ გააუქმოთ|20 წუთით დავაგვიანებ|საცობია, გვიან ვიქნები|ვაგვიანებ ცოტათი|5 წუთით გვიან მოვალ|გზაში გავიჭედე
ათი წუთი დამაგვიანდება|ვერ ვასწრებ დროზე|ტრაფიკში ვარ გაჭედილი|ვაგვიანბ|cota vagvianeb|15 wutit davagvianeb|sacobshi var|vagvianeb|im late
gonna be late 10 min|traffic is terrible, will be late|running late|be there 20 min later than planned|i'm delayed|sorry, 15 minutes late
won't make it on time|late for 5 mins""",
    "leave": """3 საათში გავალ|ოთხზე მივდივარ|17:00-ზე გავდივარ|საღამოს 6-მდე ვიქნები|კიდევ ერთი საათი ვდგავარ|მალე გავდივარ|ნახევარ საათში წავალ
5-მდე დავრჩები|ლექცია 2-ზე მთავრდება და მერე წავალ|კიდევ ორი საათი ვარ|გავდივარ 16:30-ზე|3 saatshi waval|14:00mde vrchebi|male waval|leaving at 4
i will leave in 30 minutes|staying till 5pm|i'll be here until 3|heading out in 20 minutes|my last class ends at 4, leaving then|going home at 6
another two hours here""",
    "problem": """ბარიერი არ მუშაობს|შლაგბაუმმა არ გამიშვა|კამერა ვერ მცნობს|ზედმეტი თანხა ჩამომეჭრა|მანქანა გადამიკეტეს|გასვლა არ შემიძლია, გზა ჩაკეტილია
დამეხმარეთ|დაცვას დაუძახეთ|ტელეფონი მიჯდება, რა ვქნა ჭიშკართან|ფული ჩამომეჭრა და შლაგბაუმი არ გაიხსნა|ვიღაცამ მანქანა დამირტყა|არ იხსნება
shlagbaumi ar igeba|kamera ver mcnobs|the gate won't open|barrier stuck|wrong amount charged|nobody is at the gate, help|camera doesn't recognize my car
my car got scratched|i can't get out|the payment failed""",
    "taken": """ჩემს ადგილზე ვიღაც დგას|ჩემი ადგილი დაკავებულია|სხვა მანქანა დგას ჩემს ადგილზე|ჩემს ადგილას სხვა აყენია|B10-ზე სხვისი მანქანა დგას
chems adgilze sxva dgas|someone is parked in my spot|my spot is taken|there is another car in my place|somebody took my spot""",
    "other": """როგორ ხარ?|შენ ვინ ხარ|კაი|გაგიმარჯოს|ბოდიში|მაგარია|კაფე სად არის|დეკანატი რომელ სართულზეა|ხვალ ლექცია გვაქვს?|რა დღეა დღეს|ხუმრობა მითხარი
ასდფგჰ|მშია|gamarjoba|madloba|rogor xar|what can you do|tell me a joke|good evening|nice|asdfgh|who won the match|where's the cafeteria
what time is it|კი|არა|yes|no""",
}

# (the clock says Thursday 10:20) -> the details that must be found; None = must not be there
SLOTS = [
    ("11-ის ნახევარზე მოვალ", {"clock": "10:30"}), ("პირველ საათზე მოვალ", {"clock": "13:00"}), ("იქნებ ადგილი გამომინახო 3 საათისთვის", {"clock": "15:00"}),
    ("ერთი ადგილი მჭირდება თორმეტზე", {"clock": "12:00"}), ("need parking at noon", {"clock": "12:00"}), ("parking for 1pm", {"clock": "13:00"}),
    ("spot for tomorrow 9am please", {"clock": "09:00", "day": 1}), ("ხვალ ცხრა საათზე სემინარი მაქვს", {"clock": "09:00", "day": 1}),
    ("საღამოს 6-მდე ვიქნები", {"clock": "18:00"}), ("კიდევ ერთი საათი ვდგავარ", {"eta": 60}), ("საათსა და 15 წუთში მოვალ", {"eta": 75}),
    ("i'll be there in an hour and 20 minutes", {"eta": 80}), ("ოც წუთში მანდ ვიქნები", {"eta": 20}), ("14 საათზე მოვალ", {"clock": "14:00"}),
    ("14.30-ზე მოვალ", {"clock": "14:30"}), ("ორშაბათს 10-ზე დამიჯავშნე", {"clock": "10:00", "day": 4}), ("პარასკევს 10-ზე ადგილი მინდა", {"clock": "10:00", "day": 1}),
    ("book a spot on monday at 10", {"clock": "10:00", "day": 4}), ("ადგილი მინდა ორი საათით", {"eta": None}), ("book a spot for 2 hours", {"eta": None}),
    ("10-დან 12-მდე მინდა ადგილი", {"clock": "10:00"}), ("i need parking from 11 to 13", {"clock": "11:00"}), ("could you save a place for 10:30", {"clock": "10:30"}),
    ("თორმეტის ნახევარზე მოვალ", {"clock": "11:30"}), ("B 5 დამიჯავშნე", {"spot": "B5"}), ("ღობესთან არ მინდა, სადმე სხვაგან", {"zone": None, "avoid_zone": "D"}),
    ("5-მდე დავრჩები", {"clock": "17:00"}), ("leaving at half past 4", {"clock": "16:30"}), ("ნახევარ საათში წავალ", {"eta": 30}),
    ("book quarter past 11", {"clock": "11:15"}), ("ხვალ ღობესთან 12:10-ზე", {"clock": "12:10", "day": 1, "zone": "D"}), ("20-25 წუთში მოვალ", {"eta": 25}),
    ("ერთი ადგილი მინდა", {"eta": None}), ("2 ადგილი მჭირდება", {"eta": None}), ("დღეს 2-ზე მოვალ", {"clock": "14:00", "day": None}),
    ("შუადღისას მოვალ", {"clock": "12:00"}), ("მოვალ 11ზე", {"clock": "11:00"}), ("11 ის 15 წუთზე", {"clock": "10:15"}), ("25:70-ზე მოვალ", {"bad_time": True}),
    ("ხვალ დილით ადგილი მჭირდება", {"day": 1, "eta": None}),
]


def split(seed=2026):
    """[(sentence, meaning)] for finding weak spots, and for the final measurement."""
    rnd, dev, test = random.Random(seed), [], []
    for intent, block in SENTENCES.items():
        rows = [s.strip() for line in block.split("\n") for s in line.split("|") if s.strip()]
        rnd.shuffle(rows)
        half = (len(rows) + 1) // 2
        dev += [(s, intent) for s in rows[:half]]
        test += [(s, intent) for s in rows[half:]]
    return dev, test

# Written after the rules for SLOTS were finished, to see whether they hold for other sentences: 32 of these 38 were
# read exactly at the first try. The six mistakes are corrected now, so this list measures nothing new any more; it
# only guards. (tests/test_nlp.py)
SLOTS_LATER = [
    ("ხვალ დილის 8:30-ზე ვიქნები", {"clock": "08:30", "day": 1}),
    ("დაახლოებით 12-თვის", {"clock": "12:00"}),
    ("მოვალ ორის ნახევრისთვის", {"clock": "13:30"}),
    ("შაბათს ვარ მანდ 11-ზე", {"clock": "11:00", "day": 2}),
    ("კვირას დილით", {"day": 3, "eta": None}),
    ("see you around 1", {"clock": "13:00"}),
    ("book it for 11:45 tomorrow", {"clock": "11:45", "day": 1}),
    ("be there by twelve", {"clock": "12:00"}),
    ("i'll come in about twenty five minutes", {'eta': 25}),
    ("in 1 hour and 30 mins", {"eta": 90}),
    ("ნახევარი საათით დავაგვიანებ", {"length": 30}),
    ("ერთი საათით გვიან მოვალ", {"length": 60}),
    ("9-დან 11 საათამდე ადგილი მინდა ხვალ", {"clock": "09:00", "day": 1}),
    ("between 12 and 14 tomorrow", {"clock": "12:00", "day": 1}),
    ("28 დეკემბერს 10-ზე", {"clock": "10:00", "day": 4}),
    ("on dec 28 at 10", {"clock": "10:00", "day": 4}),
    ("ადგილი მინდა ორი მანქანისთვის", {"eta": None}),
    ("AA-001-AA მოვა 11-ზე", {"clock": "11:00"}),
    ("a 11:30 spot please", {"clock": "11:30", "spot": None}),
    ("book e2 at 11", {"spot": "E2", "clock": "11:00"}),
    ("საღამოს 8-ზე", {"clock": "20:00"}),
    ("tonight at 8", {"clock": "20:00"}),
    ("xval 9 saatze moval", {"clock": "09:00", "day": 1}),
    ("naxevar saatshi", {"eta": 30}),
    ("12-ს 10 წუთი აკლია მაშინ მოვალ", {"clock": "11:50"}),
    ("10 წუთში ან 15-ში", {"eta": 10}),
    ("მეორე ლექციაზე მოვალ", {"eta": None}),
    ("დღეს 9-ზე", {"passed": True}),
    ("1 საათზე", {"clock": "13:00"}),
    ("13 საათზე და 30 წუთზე", {"clock": "13:30"}),
    ("ხუთშაბათს 12-ზე", {"clock": "12:00", "day": None}),
    ("ხუთშაბათს 9-ზე", {"clock": "09:00", "day": 7}),
    ("მომავალ კვირას 10-ზე", {"day": 10}),
    ("ერთ საათში და ოც წუთში", {"eta": 80}),
    ("5 საათი ვიქნები", {"at": None}),
    ("not at the cage, somewhere else", {"zone": None, "avoid_zone": "G"}),
    ("i need 2 spots", {"eta": None, "at": None}),
    ("ადგილი 3 საათით 12-დან", {"clock": "12:00", "length": 180}),
]
