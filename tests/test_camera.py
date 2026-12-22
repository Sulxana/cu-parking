"""The barrier camera around the network: frames voting together, learning in a new room, decisions sent to every screen.
A tiny stand-in replaces the network (it sees only the average colour), so these tests need no TensorFlow."""
import base64
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

from test_app import A  # noqa: F401  (first: it sets up the test database)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import vision  # noqa: E402

LABELS = ["car1", "car2", "car3", "none"]
COLOUR = {"car1": (40, 70, 190), "car2": (190, 40, 40), "car3": (230, 190, 40), "none": (150, 150, 150)}


class Colour:
    """Stands in for the network: features = average colours of a picture; probabilities = always "none"."""
    def __init__(self, probs=False):
        self.probs = probs

    def predict(self, x, **kw):
        if self.probs:
            return np.tile([.1, .1, .1, .7], (len(x), 1)).astype("float32")
        return x[:, 20:76, 20:76].mean((1, 2)) * 10


def shot(label, i=0):
    im = Image.fromarray(np.full((120, 120, 3), 120, "uint8"))
    im.paste(COLOUR[label], (25 + i, 25, 85 + i, 90))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=95)
    return b.getvalue()


@pytest.fixture
def cam(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "ROOM", str(tmp_path / "room"))
    r = vision.Recogniser()
    r.model, r.features, r.labels = Colour(True), Colour(), LABELS
    r.photos = (np.zeros((0, 3), "float32"), np.zeros(0, int))
    return r


def p(**kw):
    rest = (1 - sum(kw.values())) / (4 - len(kw))
    return {l: kw.get(l, rest) for l in LABELS}


def test_one_bad_frame_does_not_change_the_answer(cam):
    for _ in range(3):
        v = cam.vote("a", p(car1=.97))
    assert v["label"] == "car1" and v["confidence"] > .9
    v = cam.vote("a", p(car2=.7, car1=.2))                     # a hand, a blur
    assert v["label"] == "car1" and v["plate"] == "AA-001-AA"


def test_a_new_car_wins_after_a_few_frames(cam):
    for _ in range(4):
        cam.vote("a", p(car1=.97))
    seen = [cam.vote("a", p(car2=.97))["label"] for _ in range(4)]
    assert seen[-1] == "car2"


def test_every_camera_votes_alone_and_a_photo_does_not_vote(cam):
    for _ in range(4):
        cam.vote("enter", p(car1=.97))
    assert cam.vote("exit", p(car3=.97))["label"] == "car3"
    assert cam.vote("", p(car3=.97)) == {}


def test_old_frames_are_forgotten(cam, monkeypatch):
    for _ in range(4):
        cam.vote("a", p(car1=.97))
    now = vision.time.time()
    monkeypatch.setattr(vision.time, "time", lambda: now + 10)
    v = cam.vote("a", p(car2=.97))
    assert v["label"] == "car2" and v["frames"] == 1


def test_learning_in_the_room_needs_all_four_and_then_recognises(cam):
    for l in LABELS[:3]:
        assert not cam.add_room(l, [shot(l, i) for i in range(6)])["learned"]
    assert cam.head is None and cam.predict(shot("car1"))["label"] == "none"      # the stand-in network knows nothing
    room = cam.add_room("none", [shot("none", i) for i in range(6)])
    assert room["learned"] and room["right"] == 1.0 and room["counts"]["car2"] == 6
    for l in LABELS:
        assert cam.predict(shot(l, 3))["label"] == l
    assert not cam.forget_room()["learned"]
    assert cam.head is None and os.listdir(vision.ROOM) == []


def test_a_broken_picture_does_not_destroy_the_old_ones(cam):
    cam.add_room("car1", [shot("car1", i) for i in range(5)])
    with pytest.raises(Exception):
        cam.add_room("car1", [shot("car1"), b"not a picture", shot("car1")])
    assert len(os.listdir(vision.ROOM)) == 5


def test_the_room_survives_a_restart(cam):
    for l in LABELS:
        cam.add_room(l, [shot(l, i) for i in range(4)])
    again = vision.Recogniser()
    again.model, again.features, again.labels, again.photos = cam.model, cam.features, LABELS, cam.photos
    assert again.learn_room()["learned"] and again.predict(shot("car3"))["label"] == "car3"


# ---- the endpoint ----

@pytest.fixture
def client(cam, monkeypatch):
    monkeypatch.setattr(A, "recogniser", cam)
    A.app.config["TESTING"] = True
    return A.app.test_client()


def url(data):
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


@pytest.mark.parametrize("body", [{}, {"label": "car9", "images": ["x"] * 5}, {"label": "car1"}, {"label": "car1", "images": []},
                                  {"label": "car1", "images": "xxxxx"}, {"label": "car1", "images": ["x"] * 21},
                                  {"label": ["car1"], "images": ["x"] * 5}, {"forget": "yes"}])
def test_room_endpoint_refuses_junk(client, body):
    r = client.post("/api/camera/room", json=body)
    assert 400 <= r.status_code < 500 and r.get_json()["ok"] is False


def test_room_endpoint_learns_and_forgets(client, cam):
    for l in LABELS:
        r = client.post("/api/camera/room", json={"label": l, "images": [url(shot(l, i)) for i in range(4)]}).get_json()
    assert r["ok"] and r["room"]["learned"]
    assert client.get("/api/camera/status").get_json()["room"]["learned"]
    assert client.post("/api/camera/room", json={"forget": True}).get_json()["room"]["learned"] is False
    r = client.post("/api/camera/room", json={"label": "car1", "images": ["junk", "junk", "junk"]})
    assert r.status_code == 400
