"""AI direction 7 — Neural Networks: recognising the toy cars with a CNN.

A convolutional neural network, built like the CS50 "traffic" project:
    input 96x96 colour image
    -> white balance (balance below): the average colour of the picture is
       made neutral grey, so a warm lamp does not turn the blue truck red
    -> data augmentation (random flip, rotation, zoom, shift), so a
       few dozen photos per car are enough; before that, training photos are
       also re-lit: lamp colour (warm..cold), dark..bright room, blur, noise
       and a hand covering part of the picture (train_batches below), because
       the defense room will not look like the place of the photos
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


GREY = 0.42


def balance(X):
    """White balance ("grey world"): scale red, green and blue so that each has the same average in the
    picture. Lamp colour and room brightness disappear before the network looks at it. X: n x SIZE x SIZE x 3."""
    mean = X.mean(axis=(1, 2), keepdims=True) + 1e-3
    return np.clip(X * (GREY / mean), 0, 1).astype("float32")


def build_model(n_classes):
    import tensorflow as tf
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input((SIZE, SIZE, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.2),
        layers.RandomTranslation(0.1, 0.1),
    ] + [l for f in (32, 64, 96, 128) for l in (            # 4 conv blocks
        layers.Conv2D(f, 3, padding="same", activation="relu"), layers.MaxPooling2D())] + [
        layers.GlobalAveragePooling2D(),                     # far fewer weights than Flatten
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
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


# ---------------------------------------------------------------------------
# Training under difficult light, and a repeatable stress test
# ---------------------------------------------------------------------------
def _gauss_kernel(sigma, size=13):
    r = np.arange(size) - size // 2
    k = np.exp(-(r ** 2) / (2 * sigma ** 2))
    k = np.outer(k, k)
    return np.repeat((k / k.sum())[:, :, None, None], 3, axis=2).astype("float32")


def train_batches(X, y, batch=16, seed=0):
    """tf.data pipeline: every epoch about two thirds of the photos are seen in a new, randomly damaged
    version, the others clean; all of them white-balanced, like the pictures at the gate."""
    import tensorflow as tf
    kernels = tf.constant(np.stack([_gauss_kernel(s) for s in (0.8, 1.5, 2.2)]))

    def cover(img):
        """A grey strip over 10-40% of the picture, from the top, bottom, left or right."""
        n = tf.cast(tf.random.uniform([], .1, .4) * SIZE, tf.int32)
        strip = tf.random.uniform([], .15, .7) + tf.random.normal([n, SIZE, 3], 0, .05)
        side = tf.random.uniform([], 0, 4, tf.int32)
        if side >= 2:
            img = tf.transpose(img, [1, 0, 2])
        img = tf.concat([img[:SIZE - n], strip], 0) if side % 2 == 0 else tf.concat([strip, img[n:]], 0)
        if side >= 2:
            img = tf.transpose(img, [1, 0, 2])
        return img

    def relight(img):
        t = tf.random.uniform([], -1.0, 1.0)                                     # cold .. warm lamp
        gains = tf.stack([tf.exp(.28 * t), tf.exp(tf.random.normal([], 0, .04)), tf.exp(-.28 * t)])
        img = img * gains * tf.random.uniform([], .5, 1.4)                       # dark .. bright room
        mean = tf.reduce_mean(img)
        img = tf.clip_by_value((img - mean) * tf.random.uniform([], .8, 1.2) + mean, 0.0, 1.0)
        if tf.random.uniform([]) < .3:                                           # moving car or bad focus
            k = kernels[tf.random.uniform([], 0, 3, tf.int32)]
            img = tf.nn.depthwise_conv2d(img[None], k, [1, 1, 1, 1], "SAME")[0]
        if tf.random.uniform([]) < .25:                                          # a hand in front
            img = tf.ensure_shape(cover(img), [SIZE, SIZE, 3])
        img = img + tf.random.normal([SIZE, SIZE, 3], 0, tf.random.uniform([], 0, .04))
        return tf.ensure_shape(tf.clip_by_value(img, 0.0, 1.0), [SIZE, SIZE, 3])

    def prepare(img, label):
        if tf.random.uniform([]) >= .35:
            img = relight(img)
        img = tf.clip_by_value(img * (GREY / (tf.reduce_mean(img, [0, 1]) + 1e-3)), 0.0, 1.0)      # = balance()
        return tf.ensure_shape(img, [SIZE, SIZE, 3]), label

    ds = tf.data.Dataset.from_tensor_slices((X.astype("float32"), y)).shuffle(len(X), seed=seed)
    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(2)


def _apply(X, gains=(1, 1, 1), light=1.0, sigma=0, cover=0.0, noise=0.0, seed=0):
    out = np.clip(X * np.array(gains, dtype="float32") * light, 0, 1)
    if sigma:
        import tensorflow as tf
        out = tf.nn.depthwise_conv2d(tf.constant(out), _gauss_kernel(sigma), [1, 1, 1, 1], "SAME").numpy()
    if cover:
        n = int(SIZE * cover)
        out = out.copy()
        out[:, SIZE - n:] = .35
    if noise:
        out = np.clip(out + np.random.default_rng(seed).normal(0, noise, out.shape), 0, 1).astype("float32")
    return out


# the same difficult conditions every time, so two networks can be compared fairly
STRESS = {"clean": {}, "dark": {"light": .5}, "very_dark": {"light": .3}, "bright": {"light": 1.6},
          "warm_lamp": {"gains": (1.35, 1, .74)}, "cold_lamp": {"gains": (.74, 1, 1.35)}, "blur": {"sigma": 2.0},
          "half_covered": {"cover": .5}, "noise": {"noise": .1}}


def stress(X):
    """The photos in every difficult condition, as the network gets them (white-balanced)."""
    return {name: balance(_apply(X, **kw)) for name, kw in STRESS.items()}


EPOCHS = 350


def fit(X, y, n_classes, seed=0, epochs=EPOCHS, verbose=0):
    """The one recipe, used for the network at the gate (all photos) and for every fold of the
    cross-validation: a fixed number of epochs with a falling learning rate. No photo chooses "the best
    epoch", so no photo is wasted and the cross-validated accuracy describes this very recipe."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    model = build_model(n_classes)
    steps = int(np.ceil(len(X) / 16)) * epochs
    model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3, steps, alpha=.01)),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # classes with fewer photos weigh more, so the network cannot just guess the big class
    counts = np.bincount(y, minlength=n_classes)
    weights = {c: len(X) / (n_classes * max(1, k)) for c, k in enumerate(counts)}
    model.fit(train_batches(X, y, 16, seed), epochs=epochs, class_weight=weights, verbose=verbose)
    return model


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
        x = balance(load_image(source)[None, ...])
        probs = self.model.predict(x, verbose=0)[0]
        order = np.argsort(probs)[::-1]
        best = self.labels[order[0]]
        return {"label": best, "plate": PLATES.get(best), "confidence": float(probs[order[0]]),
                "top": [(self.labels[i], round(float(probs[i]), 3)) for i in order[:3]],
                "probs": {self.labels[i]: float(probs[i]) for i in range(len(self.labels))}}
