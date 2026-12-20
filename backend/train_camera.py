"""Train the toy-car CNN on photos/<class>/*.jpg and save it to models/.

Run from the project folder:
    .venv/Scripts/python backend/train_camera.py            (uses photos/)
    .venv/Scripts/python backend/train_camera.py some/dir   (another folder)
Prints the accuracy on 20% of the photos the network never saw.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import vision  # noqa: E402


def main(folder):
    X, y, labels = vision.load_dataset(folder)
    if len(X) < 10 or len(labels) < 2:
        print(f"Not enough photos: {len(X)} images in {len(labels)} classes ({folder}).")
        return 1
    print(f"{len(X)} images, classes: {labels}")
    # stratified split: 20% of every class is kept aside as unseen test photos
    rnd = np.random.default_rng(0)
    tr, te = [], []
    for c in range(len(labels)):
        ids = rnd.permutation(np.where(y == c)[0])
        k = max(1, round(len(ids) * 0.2))
        te += list(ids[:k]); tr += list(ids[k:])
    tr, te = np.array(tr), np.array(te)
    # classes with fewer photos weigh more, so the network cannot just guess the big class
    counts = np.bincount(y[tr], minlength=len(labels))
    weights = {c: len(tr) / (len(labels) * max(1, n)) for c, n in enumerate(counts)}
    print("photos per class:", dict(zip(labels, np.bincount(y, minlength=len(labels)).tolist())))
    model = vision.build_model(len(labels))
    import tensorflow as tf
    callbacks = [  # keep the best epoch, not the last one (small data makes training jumpy)
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=12, min_lr=1e-5),
    ]
    model.fit(X[tr], y[tr], validation_data=(X[te], y[te]), epochs=250, batch_size=16,
              class_weight=weights, callbacks=callbacks, verbose=2)
    loss, acc = model.evaluate(X[te], y[te], verbose=0)
    pred = model.predict(X[te], verbose=0).argmax(1)
    per_class = {}
    for c, name in enumerate(labels):
        m = y[te] == c
        per_class[name] = round(float((pred[m] == c).mean()), 3) if m.any() else None
        print(f"  {name}: {int((pred[m] == c).sum())}/{int(m.sum())} correct")
    print(f"Test accuracy: {acc:.1%} on {len(te)} unseen photos")
    os.makedirs(os.path.dirname(vision.MODEL_PATH), exist_ok=True)
    model.save(vision.MODEL_PATH)
    json.dump(labels, open(vision.LABELS_PATH, "w", encoding="utf-8"))
    json.dump({"accuracy": round(float(acc), 3), "images": int(len(X)), "classes": labels,
               "per_class": per_class},
              open(os.path.join(os.path.dirname(vision.MODEL_PATH), "report.json"), "w", encoding="utf-8"))
    print("Saved", vision.MODEL_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else vision.PHOTOS))
