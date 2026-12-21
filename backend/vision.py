"""AI direction 7 — Neural Networks: recognising the toy cars with a CNN.

A convolutional neural network, built like the CS50 "traffic" project:
    input 96x96 colour image
    -> data augmentation (random flip, rotation, zoom, brightness), so a
       few dozen photos per car are enough
    -> 4 blocks of Conv 3x3 + max-pooling with 32, 64, 96, 128 filters
       (edges and corners -> wheels and windows -> whole shapes)
    -> global average pooling (far fewer weights than flattening)
    -> dropout 0.3 -> dense 64 (ReLU) -> dropout 0.3
    -> dense with one output per class (softmax = probabilities)
Classes are the folders in photos/: car1, car2, car3 ... and "none"
(an empty scene). The softmax probability of the best class is the
camera's confidence; below 80% security must confirm (knowledge.py).

Train:   .venv/Scripts/python backend/train_camera.py
"""
import base64
import io
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
PHOTOS = os.path.join(ROOT, "photos")
MODEL_PATH = os.path.join(ROOT, "models", "car_cnn.keras")
LABELS_PATH = os.path.join(ROOT, "models", "labels.json")
SIZE = 96
# which demo driver owns which toy car
PLATES = {"car1": "AA-001-AA", "car2": "BB-002-BB", "car3": "CC-003-CC"}


def load_image(source):
    """bytes, a data URL or a file path -> float array SIZE x SIZE x 3 in 0..1"""
    if isinstance(source, str) and source.startswith("data:"):
        source = base64.b64decode(source.split(",", 1)[1])
    img = Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source)
    img = img.convert("RGB")
    w, h = img.size                          # centre crop to a square, then resize
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((SIZE, SIZE))
    return np.asarray(img, dtype=np.float32) / 255.0


def build_model(n_classes):
    import tensorflow as tf
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input((SIZE, SIZE, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.2),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.25, value_range=(0, 1)),
        layers.RandomContrast(0.2),
    ] + [l for f in (32, 64, 96, 128) for l in (            # 4 conv blocks
        layers.Conv2D(f, 3, padding="same", activation="relu"), layers.MaxPooling2D())] + [
        layers.GlobalAveragePooling2D(),                     # far fewer weights than Flatten
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_dataset(folder=PHOTOS):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".heic")
    labels = sorted(d for d in os.listdir(folder)
                    if os.path.isdir(os.path.join(folder, d)) and not d.startswith(".")
                    and any(n.lower().endswith(exts) for n in os.listdir(os.path.join(folder, d))))
    X, y = [], []
    for i, label in enumerate(labels):
        for name in os.listdir(os.path.join(folder, label)):
            if name.lower().endswith(exts):
                try:
                    X.append(load_image(os.path.join(folder, label, name)))
                    y.append(i)
                except Exception:
                    pass
    return np.array(X), np.array(y), labels


class Recogniser:
    """Loads the trained model once; predicts the class of a camera frame."""

    def __init__(self):
        self.model, self.labels, self.error = None, [], None

    def load(self):
        try:
            if not os.path.exists(MODEL_PATH):
                self.error = "no_model"
                return self
            import tensorflow as tf
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.labels = json.load(open(LABELS_PATH, encoding="utf-8"))
            self.error = None
        except Exception as e:  # keep the app running without a camera model
            self.error = str(e)
        return self

    @property
    def ready(self):
        return self.model is not None

    def predict(self, source):
        x = load_image(source)[None, ...]
        probs = self.model.predict(x, verbose=0)[0]
        order = np.argsort(probs)[::-1]
        best = self.labels[order[0]]
        return {"label": best, "plate": PLATES.get(best), "confidence": float(probs[order[0]]),
                "top": [(self.labels[i], round(float(probs[i]), 3)) for i in order[:3]]}
