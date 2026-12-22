"""Honest stratified 5-fold cross-validation of the toy-car CNN.

Every photo gets exactly one prediction, from a network that never trained on it. Each fold uses
the same recipe as the network at the gate (vision.fit). The held-out photos are also tested in
difficult light (dark, warm and cold lamps, blur, half covered, noise: vision.STRESS), because the
defense room will not look like the place where the photos were taken; the light is changed by code.
Merges cv_* keys into models/report.json; never touches car_cnn.keras/labels.json.

Run (about 20 minutes):  .venv/Scripts/python backend/evaluate_camera.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import vision  # noqa: E402

FOLDS, GATE, SEED = 5, 0.80, 0


def folds(y, n_cls):
    """Stratified: every fold has the same share of every class."""
    rnd = np.random.default_rng(SEED)
    fold_of = np.zeros(len(y), int)
    for c in range(n_cls):
        for k, i in enumerate(rnd.permutation(np.where(y == c)[0])):
            fold_of[i] = k % FOLDS
    return fold_of


def main():
    X, y, labels = vision.load_dataset()
    print(f"{len(X)} images, classes: {labels}", flush=True)
    fold_of, t0 = folds(y, len(labels)), time.time()
    probs = {k: np.zeros((len(y), len(labels))) for k in vision.STRESS}
    for f in range(FOLDS):
        te, tr = np.where(fold_of == f)[0], np.where(fold_of != f)[0]
        model = vision.fit(X[tr], y[tr], len(labels), seed=f)
        for k, Xs in vision.stress(X[te]).items():
            probs[k][te] = model.predict(Xs, verbose=0)
        print(f"fold {f + 1}/{FOLDS}: train {len(tr)} test {len(te)}, "
              f"acc {(probs['clean'][te].argmax(1) == y[te]).mean():.3f}, {time.time() - t0:.0f}s", flush=True)
    return report(y, probs, labels)


def report(y, probs, labels):
    """Accuracy and the errors that matter at the gate, saved to models/report.json."""
    n_cls = len(labels)
    pred, conf = probs["clean"].argmax(1), probs["clean"].max(1)
    ok = pred == y
    conf_m = np.zeros((n_cls, n_cls), int)
    for t, p_ in zip(y, pred):
        conf_m[t, p_] += 1
    per_class = {labels[c]: round(float(ok[y == c].mean()), 3) for c in range(n_cls)}
    wrong_conf = int((~ok & (conf >= GATE)).sum())
    right_unsure = int((ok & (conf < GATE)).sum())
    acc = float(ok.mean())

    none = labels.index("none") if "none" in labels else -1
    table = {}
    for k in vision.STRESS:
        sp, sc = probs[k].argmax(1), probs[k].max(1)
        right, cars = sp == y, y != none
        table[k] = {"accuracy": round(float(right.mean()), 3),
                    "opens": round(float((right & (sc >= GATE))[cars].mean()), 3),
                    "wrong_car_confident": int((~right & (sc >= GATE) & cars & (sp != none)).sum())}

    path = os.path.join(os.path.dirname(vision.MODEL_PATH), "report.json")
    rep = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    rep.update({"cv_accuracy": round(acc, 3), "cv_folds": FOLDS, "cv_images": int(len(y)),
                "cv_per_class": per_class, "cv_confusion": conf_m.tolist(), "cv_labels": labels,
                "cv_wrong_but_confident": wrong_conf, "cv_correct_but_unsure": right_unsure, "cv_stress": table})
    json.dump(rep, open(path, "w", encoding="utf-8"))

    print("\n=== Cross-validation summary ===")
    print(f"overall accuracy: {acc:.1%} ({int(ok.sum())}/{len(y)}), {FOLDS} folds")
    for k, v in per_class.items():
        print(f"  {k}: {v:.1%}")
    print("confusion (rows true, cols predicted):", labels)
    for c in range(n_cls):
        print(f"  {labels[c]:>6}: {conf_m[c].tolist()}")
    print("held-out photos in difficult light (accuracy | car opens the gate | wrong car, confident):")
    for k, r in table.items():
        print(f"  {k:13} {r['accuracy']:.0%} | {r['opens']:.0%} | {r['wrong_car_confident']}")
    print(f"wrong with confidence >= {GATE}: {wrong_conf}")
    print(f"correct with confidence < {GATE}: {right_unsure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
