"""Made-up pictures for training the camera: the real toy cars, cut out of their photos, pasted on other backgrounds.

The 135 photos of the cars were taken on one table and one sheet of paper. A network trained only on them
partly learns the table. Here the same cars stand on any floor, far or near, turned in any direction, in any
light, next to other objects; and pictures without a car contain red, blue and yellow things that are not cars.
"""
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

S = 128      # drawn at this size, then reduced to the size of the network input


def cutouts(folder):
    """{photo name without extension: (label, RGBA image)}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "cutouts", "*.png"))):
        label, name = os.path.splitext(os.path.basename(p))[0].split("_", 1)
        out[(label, name)] = Image.open(p).convert("RGBA")
    return out


def empty_photos(folder):
    """{photo name without extension: a square picture without a car}"""
    return {os.path.splitext(os.path.basename(p))[0]:
            ImageOps.fit(ImageOps.exif_transpose(Image.open(p)).convert("RGB"), (320, 320))
            for p in sorted(glob.glob(os.path.join(folder, "none", "*.jp*g")))}


def _colour(r, grey=.6):
    c = r.uniform(20, 245, 3)
    if r.random() < grey:
        c = c.mean() + r.normal(0, 12, 3)
    return tuple(int(v) for v in np.clip(c, 0, 255))


def background(r, empties):
    """A floor: a piece of a real empty photo, or a drawn one (plain, wood, printed map, clutter)."""
    kind = r.random()
    if kind < .4 and len(empties):
        im = empties[r.integers(len(empties))]
        w = r.integers(im.width // 3, im.width + 1)
        x, y = r.integers(0, im.width - w + 1), r.integers(0, im.height - w + 1)
        im = im.crop((x, y, x + w, y + w)).resize((S, S)).rotate(90 * r.integers(4))
        a = np.asarray(im, dtype="float32")
        if r.random() < .5:                                    # another colour of table
            g = a.mean(2, keepdims=True)
            a = (g + (a - g) * r.uniform(0, 1.2)) * r.uniform(.7, 1.3, 3)
        return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    base = np.array(_colour(r), dtype="float32")
    ramp = np.linspace(-1, 1, S)
    shade = 1 + r.uniform(-.25, .25) * ramp[None, :] + r.uniform(-.25, .25) * ramp[:, None]
    a = base[None, None] * shade[..., None]
    if kind < .55:                                             # wood or tiles
        a *= (1 + r.uniform(.03, .2) * np.sin(ramp * r.uniform(5, 60) + r.normal(0, .4, S).cumsum() * .15))[None, :, None]
    a += r.normal(0, r.uniform(0, 7), (S, S, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    if .55 <= kind < .8:                                       # the printed map: spot lines, letters, coloured zones
        step, ink = int(r.integers(14, 48)), _colour(r, .8)
        for k in range(int(r.integers(-step, 0)), S, step):
            d.line((k, 0, k, S), fill=ink, width=int(r.integers(1, 3)))
        for _ in range(int(r.integers(0, 3))):
            y = int(r.integers(0, S))
            d.line((0, y, S, y + int(r.integers(-20, 20))), fill=ink, width=int(r.integers(1, 5)))
        if r.random() < .5:
            d.text((int(r.integers(0, S - 30)), int(r.integers(0, S - 12))), "B%d" % r.integers(1, 14), fill=ink)
    elif kind >= .8:                                           # a room out of focus
        for _ in range(int(r.integers(3, 10))):
            x, y, w, h = r.integers(-30, S), r.integers(-30, S), r.integers(10, 90), r.integers(10, 90)
            d.rectangle((int(x), int(y), int(x + w), int(y + h)), fill=_colour(r))
        im = im.filter(ImageFilter.GaussianBlur(float(r.uniform(1, 6))))
    return im.rotate(int(r.integers(4)) * 90)


def thing(r, im):
    """Something that is not a car: a pen, a finger, a cup, a red sleeve."""
    d, vivid = ImageDraw.Draw(im), [(190, 25, 35), (35, 70, 180), (235, 180, 30), (225, 170, 140), (30, 140, 70), (20, 20, 25)]
    c = tuple(int(v) for v in np.clip(np.array(vivid[r.integers(6)]) * r.uniform(.6, 1.2) + r.normal(0, 12, 3), 0, 255))
    x, y, w, h = r.integers(-10, S), r.integers(-10, S), r.integers(6, 70), r.integers(6, 70)
    kind = r.integers(4)
    if kind == 0:
        d.ellipse((int(x), int(y), int(x + w), int(y + h)), fill=c)
    elif kind == 1:
        d.line((int(x), int(y), int(r.integers(0, S)), int(r.integers(0, S))), fill=c, width=int(r.integers(2, 14)))
    elif kind == 2:
        d.polygon([(int(x + r.integers(-40, 40)), int(y + r.integers(-40, 40))) for _ in range(5)], fill=c)
    else:
        d.rounded_rectangle((int(x), int(y), int(x + w), int(y + h)), radius=5, fill=c)


def scene(r, car, empties):
    """One picture; car: an RGBA cut-out, or None for a lane without a car."""
    im = background(r, empties)
    for _ in range(int(r.choice([0, 0, 1, 2])) if car else int(r.choice([0, 1, 2, 3]))):
        thing(r, im)
    if car:
        c = car.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < .5 else car
        c = c.rotate(float(r.uniform(-180, 180) if r.random() < .5 else r.uniform(-25, 25)), expand=True, resample=Image.BICUBIC)
        c = c.crop(c.getbbox())
        k = S * r.uniform(.22, 1.05) / max(c.size)              # far .. filling the picture
        c = c.resize((max(4, int(c.width * k * r.uniform(.9, 1.1))), max(4, int(c.height * k))), Image.BICUBIC)
        x = int((S - c.width) / 2 + r.uniform(-.5, .5) * max(0, S - c.width) * .9)
        y = int((S - c.height) / 2 + r.uniform(-.5, .5) * max(0, S - c.height) * .9)
        alpha = c.getchannel("A")
        if r.random() < .8:                                     # a soft shadow under the car
            dark = Image.new("L", (S, S), 0)
            dark.paste(alpha.point(lambda v: int(v * .55)), (x + int(r.integers(-6, 7)), y + int(r.integers(0, 7))))
            im.paste((10, 10, 12), (0, 0), dark.filter(ImageFilter.GaussianBlur(float(r.uniform(2, 6)))))
        rgb = np.asarray(c.convert("RGB"), dtype="float32")
        rgb = np.clip((rgb - 60) * r.uniform(.85, 1.2) + 60 * r.uniform(.8, 1.3), 0, 255) * r.uniform(.8, 1.35)
        im.paste(Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")), (x, y), alpha)
    return im


def pool(n, cars, empties, labels, size, seed=0):
    """n pictures, the same number for every label. cars: {(label, name): cut-out} -> X, y"""
    r, by = np.random.default_rng(seed), {l: [c for (k, _), c in cars.items() if k == l] for l in labels}
    X, y = np.zeros((n, size, size, 3), "float32"), np.arange(n) % len(labels)
    for i in range(n):
        own = by[labels[y[i]]]
        im = scene(r, own[r.integers(len(own))] if own else None, empties)
        X[i] = np.asarray(im.resize((size, size), Image.BILINEAR), dtype="float32") / 255
    return X, y


def moved(X, times, seed=0):
    """The real photos again and again, each time turned, zoomed and shifted a little."""
    r, out = np.random.default_rng(seed), []
    for k in range(times):
        for x in X:
            if k == 0:
                out.append(x)
                continue
            n = x.shape[0]
            a, z = np.deg2rad(r.uniform(-30, 30)), r.uniform(.7, 1.2)
            c, s = np.cos(a) * z, np.sin(a) * z
            dx, dy = r.uniform(-.1, .1, 2) * n
            m = (c, s, n / 2 - c * n / 2 - s * n / 2 + dx, -s, c, n / 2 + s * n / 2 - c * n / 2 + dy)
            im = Image.fromarray((np.pad(x, ((n // 2,) * 2, (n // 2,) * 2, (0, 0)), "reflect") * 255).astype("uint8"))
            m = (m[0], m[1], m[2] + n / 2, m[3], m[4], m[5] + n / 2)
            out.append(np.asarray(im.transform((n, n), Image.AFFINE, m, Image.BILINEAR), dtype="float32") / 255)
    return np.array(out, dtype="float32")
