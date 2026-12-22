"""AI direction 7 — Neural Networks: recognising the toy cars with a CNN.

A convolutional neural network, built like the CS50 "traffic" project:
    input 96x96 colour image
    -> white balance (balance below): room brightness disappears, and lamp
       colour as far as a lamp can change it
    -> 4 blocks of Conv 3x3 (ReLU), each halving the picture, with
       32, 64, 96, 128 filters (edges and corners -> wheels and windows -> cars)
    -> global max-pooling: "was a piece of this car seen anywhere?", so a car
       far from the camera counts as much as one that fills the picture
    -> dropout 0.3 -> dense 64 (ReLU)
    -> dense with one output per class (softmax = probabilities)
What it is trained on: our photos, plus made-up scenes (scenes.py): the same
cars cut out and pasted on other floors, because a network that only saw one
table also learned the table. The photos are turned, moved and zoomed at random,
and everything is re-lit at random (train_batches below).
Classes are the folders in photos/: car1, car2, car3 ... and "none"
(an empty scene). The softmax probability of the best class is the
camera's confidence; below 80% security must confirm (knowledge.py).

Train:   .venv/Scripts/python backend/train_camera.py
"""
import base64
import glob
import io
import json
import os
import threading
import time

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
PHOTOS = os.path.join(ROOT, "photos")
ROOM = os.path.join(PHOTOS, "room")        # taken in the room of the demo; stays on this computer (.gitignore)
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


LAMP = 1.35


def balance(X):
    """White balance ("grey world" with a limit). Brightness: every picture gets the same average. Colour: red,
    green and blue move towards the same average, but at most LAMP times, as much as a warm or cold lamp changes
    them; without the limit a red car that fills the picture would be "corrected" to grey. X: n x SIZE x SIZE x 3."""
    mean = X.mean(axis=(1, 2), keepdims=True) + 1e-3
    grey = mean.mean(axis=-1, keepdims=True)
    return np.clip(X * (GREY / grey) * np.clip(grey / mean, 1 / LAMP, LAMP), 0, 1).astype("float32")


def build_model(n_classes):
    import tensorflow as tf
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input((SIZE, SIZE, 3)),
        layers.RandomFlip("horizontal"),
        layers.Conv2D(32, 3, strides=2, padding="same", activation="relu"),
    ] + [l for f in (64, 96, 128) for l in (
        layers.Conv2D(f, 3, padding="same", activation="relu"), layers.MaxPooling2D())] + [
        layers.GlobalMaxPooling2D(),                         # far fewer weights than Flatten
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    return model


def load_dataset(folder=PHOTOS):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".heic")
    labels = sorted(d for d in os.listdir(folder)
                    if os.path.isdir(os.path.join(folder, d)) and not d.startswith(".") and d not in ("cutouts", "room")
                    and any(n.lower().endswith(exts) for n in os.listdir(os.path.join(folder, d))))
    X, y, names = [], [], []
    for i, label in enumerate(labels):
        for name in sorted(os.listdir(os.path.join(folder, label))):
            if name.lower().endswith(exts):
                try:
                    X.append(load_image(os.path.join(folder, label, name)))
                    y.append(i), names.append((label, os.path.splitext(name)[0]))
                except Exception:
                    pass
    return np.array(X), np.array(y), labels, names


def parts(names, folder=PHOTOS):
    """The cut-out cars and the empty lanes that come from these photos: a held-out photo must not come back as a cut-out."""
    import scenes
    own = set(names)
    return ({k: c for k, c in scenes.cutouts(folder).items() if k in own},
            [im for k, im in scenes.empty_photos(folder).items() if ("none", k) in own])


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
        mean = tf.reduce_mean(img, [0, 1]) + 1e-3                                # = balance()
        grey = tf.reduce_mean(mean)
        img = tf.clip_by_value(img * (GREY / grey) * tf.clip_by_value(grey / mean, 1 / LAMP, LAMP), 0.0, 1.0)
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


EPOCHS, SCENES, BATCH = 16, 8000, 32


def fit(X, y, labels, cars, empties, seed=0, epochs=EPOCHS, scenes_n=SCENES, verbose=0):
    """The one recipe, used for the network at the gate (all photos) and for every fold of the
    cross-validation: our photos plus made-up scenes with the same cars, a fixed number of epochs and a
    falling learning rate. No photo chooses "the best epoch", so no photo is wasted.
    cars: scenes.cutouts of the training photos; empties: training photos without a car."""
    import tensorflow as tf
    import scenes
    Xs, ys = scenes.pool(scenes_n, cars, empties, labels, SIZE, seed=100 + seed)
    again = max(1, scenes_n // (2 * len(X)))                   # one third of what it sees are real photos
    X, y = np.concatenate([Xs, scenes.moved(X, again, seed)]), np.concatenate([ys, np.tile(y, again)])
    tf.keras.utils.set_random_seed(seed)
    model = build_model(len(labels))
    steps = int(np.ceil(len(X) / BATCH)) * epochs
    model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3, steps, alpha=.01)),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_batches(X, y, BATCH, seed), epochs=epochs, verbose=verbose)
    return model


class Recogniser:
    """Loads the trained model once; predicts the class of a camera frame."""

    def __init__(self):
        self.model, self.labels, self.error = None, [], None
        self.features, self.head, self.photos, self.room = None, None, None, {"counts": {}, "learned": False, "used": False, "right": None}
        self.frames, self.lock = {}, threading.Lock()       # the last frames of every barrier camera

    def load(self):
        try:
            if not os.path.exists(MODEL_PATH):
                self.error = "no_model"
                return self
            import tensorflow as tf
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.labels = json.load(open(LABELS_PATH, encoding="utf-8"))
            self.features = tf.keras.Model(self.model.inputs, self.model.layers[-2].output)      # what it saw, before deciding
            self.error = None
            try:
                self.remember_photos()
                self.learn_room()
            except Exception:                                   # the network works without the pictures of the room
                self.head = None
        except Exception as e:  # keep the app running without a camera model
            self.error = str(e)
        return self

    @property
    def ready(self):
        return self.model is not None

    def predict(self, source):
        x = balance(load_image(source)[None, ...])
        probs = self.model.predict(x, verbose=0)[0]
        if self.head is not None:                               # it has seen the cars in this very room
            here = self.head.predict_proba(self.features.predict(x, verbose=0))[0]
            probs = self.together(probs, here)
        order = np.argsort(probs)[::-1]
        best = self.labels[order[0]]
        return {"label": best, "plate": PLATES.get(best), "confidence": float(probs[order[0]]),
                "top": [(self.labels[i], round(float(probs[i]), 3)) for i in order[:3]],
                "probs": {self.labels[i]: float(probs[i]) for i in range(len(self.labels))}}

    @staticmethod
    def together(net, here):
        """The network and the layer learned in the room: a car must convince both to be sure."""
        p = np.sqrt((net + 1e-4) * (here + 1e-4))
        return p / p.sum(-1, keepdims=True)

    def vote(self, cam, probs):
        """The barrier camera sends about two frames a second: the last ones decide together, so one blurred frame
        or a hand in front of the car changes nothing. Average of the log-probabilities = the frames as independent
        witnesses, with the weight of one (they are alike). cam: which camera; "" (a single photo): no vote."""
        if not cam:
            return {}
        now = time.time()
        with self.lock:
            if len(self.frames) > 20:
                self.frames.clear()
            old = [f for f in self.frames.get(cam, []) if now - f[0] < 2.5][-3:]
            self.frames[cam] = old + [(now, np.log(np.array([probs[l] for l in self.labels]) + 1e-4))]
            mean = np.mean([f[1] for f in self.frames[cam]], axis=0)
        p = np.exp(mean) / np.exp(mean).sum()
        best = self.labels[int(p.argmax())]
        return {"label": best, "plate": PLATES.get(best), "confidence": float(p.max()), "frames": len(self.frames[cam]),
                "probs": dict(zip(self.labels, p.tolist()))}

    # ---- one minute of learning in a new room (transfer learning) ----

    def add_room(self, label, images):
        """Pictures of one car (or of the empty lane) taken by the barrier camera in the room of the demo."""
        new = [load_image(im) for im in images[:20]]            # a broken picture stops here: the old ones stay
        os.makedirs(ROOM, exist_ok=True)
        for old in glob.glob(os.path.join(ROOM, label + "_*.jpg")):
            os.remove(old)
        for i, im in enumerate(new):
            Image.fromarray((im * 255).astype("uint8")).save(os.path.join(ROOM, f"{label}_{i:02d}.jpg"), quality=95)
        return self.learn_room()

    def remember_photos(self):
        """What the network sees in our own photos: computed once at the start, so learning in the room takes seconds."""
        P, py = load_dataset()[:2]
        self.photos = (self.features.predict(balance(P), verbose=0, batch_size=64), py)

    def forget_room(self):
        for old in glob.glob(os.path.join(ROOM, "*.jpg")):
            os.remove(old)
        return self.learn_room()

    def learn_room(self):
        """The network keeps what it knows about shapes and colours; only its last layer is learned again, from
        these pictures (moved and re-lit) together with our photos. Takes seconds, because the network itself stays.
        Every third picture is held out first: the new layer is used only if it knows them better than the network
        alone ("used"). "right": the share of these held-out pictures recognised by the winner."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        import scenes
        X, y = [], []
        for i, label in enumerate(self.labels):
            for p in sorted(glob.glob(os.path.join(ROOM, label + "_*.jpg"))):
                X.append(load_image(p)), y.append(i)
        X, y = np.array(X, dtype="float32"), np.array(y, dtype=int)
        counts = {l: int((y == i).sum()) for i, l in enumerate(self.labels)}
        if min(counts.values()) < 3:
            self.head, self.room = None, {"counts": counts, "learned": False, "used": False, "right": None}
            return self.room
        look = lambda A: self.features.predict(balance(A), verbose=0, batch_size=64)
        if self.photos is None:
            self.remember_photos()

        def head(X, y):
            many = scenes.moved(X, 6)
            r = np.random.default_rng(0)
            many = np.clip(many * r.uniform(.6, 1.35, (len(many), 1, 1, 1)) * r.uniform(.9, 1.1, (len(many), 1, 1, 3)), 0, 1).astype("float32")
            w = np.concatenate([np.ones(len(many)), np.full(len(self.photos[1]), .3)])
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000))
            return m.fit(np.concatenate([look(many), self.photos[0]]), np.concatenate([np.tile(y, 6), self.photos[1]]),
                         logisticregression__sample_weight=w)
        test = np.arange(len(y)) % 3 == 2
        net = self.model.predict(balance(X[test]), verbose=0)
        both = self.together(net, head(X[~test], y[~test]).predict_proba(look(X[test])))
        sure = lambda p: float(np.log(p[np.arange(len(p)), y[test]] + 1e-4).mean())      # how strongly it believes the truth
        used = sure(both) > sure(net)
        self.head = head(X, y) if used else None
        self.room = {"counts": counts, "learned": True, "used": used,
                     "right": round(float(((both if used else net).argmax(1) == y[test]).mean()), 3)}
        return self.room
