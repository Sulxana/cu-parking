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
    rnd = np.random.default_rng(0)
    idx = rnd.permutation(len(X))
    cut = int(len(X) * 0.8)
    tr, te = idx[:cut], idx[cut:]
    model = vision.build_model(len(labels))
    model.fit(X[tr], y[tr], validation_data=(X[te], y[te]), epochs=25, batch_size=16, verbose=2)
    loss, acc = model.evaluate(X[te], y[te], verbose=0)
    print(f"Test accuracy: {acc:.1%} on {len(te)} unseen photos")
    os.makedirs(os.path.dirname(vision.MODEL_PATH), exist_ok=True)
    model.save(vision.MODEL_PATH)
    json.dump(labels, open(vision.LABELS_PATH, "w", encoding="utf-8"))
    json.dump({"accuracy": round(float(acc), 3), "images": int(len(X)), "classes": labels},
              open(os.path.join(os.path.dirname(vision.MODEL_PATH), "report.json"), "w", encoding="utf-8"))
    print("Saved", vision.MODEL_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else vision.PHOTOS))
