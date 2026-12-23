"""How well does the assistant understand sentences it was never taught? (nlp_test_set.py)

    .venv/Scripts/python backend/evaluate_nlp.py            (half a minute)

right: the app did, without asking, what was meant. asked: it was not sure and asked "did you mean ...?".
wrong: it was sure and mistaken; this is the number to keep small.
The lines with typing errors repeat the same sentences with one or two random mistakes (a letter lost, doubled,
swapped or replaced by its neighbour). The last table compares the learning methods on the examples themselves
(five-fold cross-validation).
"""
import random
import sys
import warnings
from datetime import datetime

import numpy as np

import nlp
from nlp_test_set import SLOTS, split

NOW = datetime(2026, 12, 24, 10, 20).timestamp()                      # a Thursday


def spoil(text, n, rnd):
    """n typing errors at random letters."""
    s = list(text)
    for _ in range(n):
        spots = [i for i, ch in enumerate(s) if ch.isalpha()]
        if len(spots) < 4:
            break
        i, how = rnd.choice(spots), rnd.randrange(4)
        if how == 0:
            del s[i]
        elif how == 1:
            s.insert(i, s[i])
        elif how == 2 and i + 1 < len(s):
            s[i], s[i + 1] = s[i + 1], s[i]
        else:
            s[i] = rnd.choice("აეიოუნმრსთ" if s[i] >= "ა" else "aeiounmrst")
    return "".join(s)


def measure(parser, rows):
    n = {"right": 0, "asked": 0, "wrong": 0, "best guess right": 0}
    for text, meant in rows:
        r = parser.read(text)
        n["best guess right"] += r["intent"] == meant
        n["asked" if not r["act"] else "right" if r["intent"] == meant else "wrong"] += 1
    return {k: v / len(rows) for k, v in n.items()}


def slot_errors(cases=SLOTS):
    """The details that were read wrongly: [(sentence, detail, expected, found)]."""
    bad = []
    for text, want in cases:
        got = nlp.slots(text, NOW)
        if "at" in got:
            got["clock"] = datetime.fromtimestamp(got["at"]).strftime("%H:%M")
        bad += [(text, k, v, got.get(k)) for k, v in want.items() if got.get(k) != v]
    return bad


def methods():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    letters = dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    X, y = map(np.array, zip(*[(t, i) for i, e in nlp.EXAMPLES.items() for t in e]))
    for name, model in {
            "Naive Bayes, letter groups 2-4 (first version)": make_pipeline(CountVectorizer(analyzer="char_wb", ngram_range=(2, 4)), MultinomialNB(alpha=.1)),
            "Naive Bayes, TF-IDF": make_pipeline(TfidfVectorizer(**letters), MultinomialNB(alpha=.05)),
            "k-NN, cosine": make_pipeline(TfidfVectorizer(**letters), KNeighborsClassifier(5, metric="cosine", weights="distance")),
            "logistic regression, whole words": make_pipeline(TfidfVectorizer(token_pattern=r"\S+"), LogisticRegression(C=20, max_iter=500)),
            "linear SVM": make_pipeline(TfidfVectorizer(**letters), LinearSVC()),
            "LOGISTIC REGRESSION, letter groups (nlp.py)": make_pipeline(TfidfVectorizer(**letters), LogisticRegression(C=20, max_iter=500))}.items():
        yield name, (cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)) == y).mean()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    parser = nlp.Parser()
    dev, test = split()
    print(f"{parser.n} examples; cross-validation: {parser.accuracy:.0%} right, acts alone on {parser.acts:.0%} (when at least {parser.cut:.0%} sure)\n")
    print(f"{'':42}{'right':>7}{'asked':>7}{'wrong':>7}   best guess right")
    for name, rows in {f"dev half ({len(dev)}), used for improving": dev, f"TEST half ({len(test)}), only measured": test}.items():
        for errors in (0, 1, 2):
            runs = [measure(parser, [(spoil(t, errors, random.Random(f"{seed}{t}")), i) for t, i in rows]) for seed in range(3 if errors else 1)]
            m = {k: np.mean([r[k] for r in runs]) for k in runs[0]}
            print(f"{name if not errors else f'    with {errors} typing error' + 's' * (errors > 1):42}{m['right']:7.0%}{m['asked']:7.0%}{m['wrong']:7.0%}{m['best guess right']:12.0%}")
    bad = slot_errors()
    print(f"\ntimes, days, spots, zones: {len(SLOTS) - len({b[0] for b in bad})} of {len(SLOTS)} sentences read exactly", *bad, sep="\n   ")
    print("\nlearning methods, cross-validated on the examples")
    for name, acc in methods():
        print(f"  {name:50}{acc:.1%}")
