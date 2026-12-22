"""Train the toy-car CNN on photos/<class>/*.jpg and save it to models/.

Run from the project folder:
    .venv/Scripts/python backend/train_camera.py            (uses photos/, about 15 minutes)
    .venv/Scripts/python backend/train_camera.py some/dir   (another folder)
Trains on our photos and on made-up scenes with the same cars (scenes.py; the cut-outs are in photos/cutouts/,
made by cut_cars.py). All photos are used for training. How good this recipe is on photos it never saw is
measured separately: evaluate_camera.py (5-fold cross-validation).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import vision  # noqa: E402


def main(folder):
    X, y, labels, names = vision.load_dataset(folder)
    if len(X) < 10 or len(labels) < 2:
        print(f"Not enough photos: {len(X)} images in {len(labels)} classes ({folder}).")
        return 1
    print(f"{len(X)} images:", dict(zip(labels, np.bincount(y, minlength=len(labels)).tolist())))
    model = vision.fit(X, y, labels, *vision.parts(names, folder), seed=5, verbose=2)
    acc = float((model.predict(vision.balance(X), verbose=0).argmax(1) == y).mean())
    print(f"On its own training photos: {acc:.1%} (not a measure of quality; run evaluate_camera.py)")
    os.makedirs(os.path.dirname(vision.MODEL_PATH), exist_ok=True)
    model.save(vision.MODEL_PATH)
    json.dump(labels, open(vision.LABELS_PATH, "w", encoding="utf-8"))
    path = os.path.join(os.path.dirname(vision.MODEL_PATH), "report.json")
    rep = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    rep.pop("accuracy", None), rep.pop("per_class", None)
    rep.update({"images": int(len(X)), "classes": labels})
    json.dump(rep, open(path, "w", encoding="utf-8"))
    print("Saved", vision.MODEL_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else vision.PHOTOS))
