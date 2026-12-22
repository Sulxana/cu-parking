"""Cut the three toy cars out of the training photos -> photos/cutouts/<class>_<photo>.png (transparent background).

Run once after new photos were added (needs an extra package: pip install opencv-python-headless):
    .venv/Scripts/python backend/cut_cars.py
vision.py pastes these cut-outs on other backgrounds, so the network learns the car and not the table under it.
GrabCut (graph cuts) finds the outline; it starts from the pixels that have the colour of the car.
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

import vision

HUE = {"car1": (100, 128), "car2": (170, 8), "car3": (14, 32)}      # OpenCV hue 0..179: blue, red, yellow
OUT = os.path.join(vision.PHOTOS, "cutouts")


def biggest(mask, near=.12):
    """The largest blob, plus blobs close to it (wheels and windows cut a car into pieces)."""
    n, lab, stat, cen = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if n < 2:
        return mask * 0
    k = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
    keep = (lab == k).astype("uint8")
    r = max(3, int(near * max(stat[k, 2], stat[k, 3])))
    zone = cv2.dilate(keep, np.ones((r, r), "uint8"))
    for i in range(1, n):
        if i != k and stat[i, cv2.CC_STAT_AREA] > .004 * stat[k, cv2.CC_STAT_AREA] and zone[lab == i].mean() > .5:
            keep[lab == i] = 1
    return keep


def cut(path, label, side=640):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((side, side))
    a = np.asarray(im)
    h, s, v = [c.astype(int) for c in cv2.split(cv2.cvtColor(a, cv2.COLOR_RGB2HSV))]
    lo, hi = HUE[label]
    hue = (h >= lo) & (h <= hi) if lo < hi else (h >= lo) | (h <= hi)
    seed = hue & (s > (150 if label != "car1" else 110)) & (v > (90 if label != "car1" else 50))
    if label == "car3":
        seed &= v > 120
    seed = biggest(cv2.morphologyEx(seed.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8")))
    if seed.sum() < 150:
        return None
    ys, xs = np.where(seed)
    size = max(np.ptp(ys), np.ptp(xs))
    near = cv2.dilate(seed, np.ones((max(3, size // 4),) * 2, "uint8"))
    mask = np.where(seed > 0, cv2.GC_FGD, np.where(near > 0, cv2.GC_PR_FGD, cv2.GC_BGD)).astype("uint8")
    # the ring around the car starts as "probably background"; close to the paint as "probably car"
    close = cv2.dilate(seed, np.ones((max(3, size // 12),) * 2, "uint8"))
    mask[(near > 0) & (close == 0)] = cv2.GC_PR_BGD
    cv2.grabCut(a[:, :, ::-1].copy(), mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype("uint8")
    m = biggest(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")))
    alpha = cv2.GaussianBlur(m * 255, (3, 3), 0)
    ys, xs = np.where(m)
    out = Image.fromarray(np.dstack([a, alpha])).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    out.thumbnail((160, 160))
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for label in HUE:
        for p in sorted(glob.glob(os.path.join(vision.PHOTOS, label, "*.jp*g"))):
            c = cut(p, label)
            name = f"{label}_{os.path.splitext(os.path.basename(p))[0]}.png"
            print(name, c.size if c else "no car found")
            if c:
                c.save(os.path.join(OUT, name), optimize=True)
