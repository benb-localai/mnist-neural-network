#!/usr/bin/env python3
"""
lidar_steer.py - kleines Lenk-Netz fuer das RC-Car (nur Lenkung, erste Stufe)

Das Netz sieht einen kleinen Ausschnitt um den LIDAR (1,5 m Durchmesser, oben = vorn,
64x64 Pixel) und eine Zielrichtung (Winkel zum naechsten Wegpunkt).
Das Auto sitzt so im Bild: Lidar in der Mitte, vorn 20 cm, hinten 27 cm, seitlich je 11 cm.

Eingabe = 5 Kanaele: Lidar-Punkte, Strahl in Zielrichtung und ein kleiner Merkzettel:
         'faehrt gerade rueckwaerts' und 'diese Seite hat eben nicht geklappt' (links/rechts).
         Der Merkzettel wird im Live-Betrieb automatisch gefuehrt (Seite vergisst sich nach ca. 5 s Vorwaertsfahrt).
Ausgabe = 41 Klassen: Lenkrichtung -90..90 Grad in 5-Grad-Schritten (0 = geradeaus), "Stopp"
         und "zurueck mit Gegenlenken" (Front schwenkt nach links / nach rechts). Eine Klasse
         ist unbenutzt (aus Kompatibilitaet mit frueheren Beispielen).

Lehrer (nur zum Beschriften): von allen freien Richtungen die, die der Zielrichtung am
naechsten ist. Keine freie Richtung vorwaerts: zurueck, wenn hinten frei (Front schwenkt zur
Seite mit mehr Platz), sonst Stopp. Kein Zeitgeber: das Bild aendert sich beim Fahren von selbst.
Der Lehrer arbeitet NUR auf dem Bild, also auch auf gemalten oder echten Bildern.

Start:   python3 lidar_steer.py            (Browser oeffnet sich, 127.0.0.1:8778)
Eigene Beispiele: Bild malen, richtige Richtung waehlen, "Beispiel speichern", dann
         "Mit eigenen nachtrainieren". Echte Scans gehen ueber /scan
         (360 Abstaende in Metern, Index = Grad, 0 = vorn, im Uhrzeigersinn).
"""
import argparse
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "lidar_steer.keras")
META_PATH = MODEL_PATH + ".meta.json"
OWN_PATH = os.path.join(HERE, "lidar_own.npz")

S = 64                      # Bildgroesse in Pixeln
R = 0.75                    # Radius des Ausschnitts in Metern (1,5 m Durchmesser)
M = 2 * R / S               # Meter pro Pixel

# Auto relativ zum Lidar (Meter)
BODY_F, BODY_B, BODY_H = 0.20, 0.27, 0.11            # gemessen: Front 20 cm, Heck 27 cm, Breite 22 cm (je 11 cm seitlich)
MARGIN_B = 0.20                                    # Sicherheitsraum nach hinten
DEFAULTS = {"margin_f": 0.25, "half_w": 0.17, "w_clear": 0.0}   # Lehrer: Raum vorn, halbe Korridorbreite, Abstandswunsch (Grad)
PARAMS = dict(DEFAULTS)
AUTOFIT = False      # True: beim Training den Lehrer aus den eigenen Beispielen anpassen (sonst bleiben DEINE Abstaende)
TEACHER_PATH = os.path.join(HERE, "lidar_teacher.json")

FWD = np.arange(-90, 91, 5)                        # Lenkrichtungen vorwaerts
NF = len(FWD)                                      # 37
BACK, STOP = NF, NF + 1                            # BACK (37) ist unbenutzt, bleibt nur damit alte Beispiele gueltig sind
BL, BR = NF + 2, NF + 3                            # zurueck, Front schwenkt nach links / rechts (Gegenlenken)
BG = NF + 4                                        # zurueck GERADE (Lenkung mittig), z. B. in engen Sackgassen
NB = NF + 5                                        # 42 Klassen
CA = np.deg2rad(FWD)
ANG = np.deg2rad(np.arange(360))
DIR = np.stack([np.cos(ANG), np.sin(ANG)], 1)      # (vorn, rechts)


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def action_of(k):
    """Klasse -> (Art, Winkel)"""
    if k < NF:
        return "vor", float(FWD[k])
    if k == BL:
        return "zl", None
    if k == BR:
        return "zr", None
    if k == BG:
        return "zg", None
    return "stopp", None


def mirror_class(k):
    if k < NF:
        return NF - 1 - k
    return {BL: BR, BR: BL}.get(k, k)             # BG ist symmetrisch


# ----------------------------------------------------------------- Szenen / Bild
def cast(segs, circs):
    """Strahlen (360) gegen Waende (Strecken) und Hindernisse (Kreise)."""
    out = np.full(360, np.inf)
    dx, dy = DIR[:, 0], DIR[:, 1]
    for x1, y1, x2, y2 in segs:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (x1 * ey - y1 * ex) / den
            s = (x1 * dy - y1 * dx) / den
        ok = (np.abs(den) > 1e-9) & (t > 0) & (s >= 0) & (s <= 1)
        out = np.where(ok & (t < out), t, out)
    for cx, cy, r in circs:
        b = dx * cx + dy * cy
        disc = b * b - (cx * cx + cy * cy - r * r)
        with np.errstate(invalid="ignore"):
            t = b - np.sqrt(disc)
        ok = (disc >= 0) & (t > 0)
        out = np.where(ok & (t < out), t, out)
    return out


def in_body(f, r, pad=0.0):
    return (f < BODY_F + pad) & (f > -BODY_B - pad) & (np.abs(r) < BODY_H + pad)


def _seg_hits_body(x1, y1, x2, y2):
    t = np.linspace(0, 1, 40)
    return bool(in_body(x1 + t * (x2 - x1), y1 + t * (y2 - y1), 0.04).any())


def random_scene(rng):
    segs, circs = [], []
    for _ in range(int(rng.integers(0, 4))):
        for _try in range(10):
            cx, cy = rng.uniform(-1, 1, 2)
            L, th = rng.uniform(0.3, 2.0), rng.uniform(0, np.pi)
            s = (cx - L / 2 * np.cos(th), cy - L / 2 * np.sin(th), cx + L / 2 * np.cos(th), cy + L / 2 * np.sin(th))
            if not _seg_hits_body(*s):
                segs.append(s)
                break
    for _ in range(int(rng.integers(0, 4))):
        d, a = rng.uniform(0.1, 0.9), rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.04, 0.2)
        cf, cr = d * np.cos(a), d * np.sin(a)
        df = max(-BODY_B - cf, cf - BODY_F, 0.0)
        dr = max(abs(cr) - BODY_H, 0.0)
        if np.hypot(df, dr) > r + 0.04:                      # Kreis beruehrt das Auto nicht
            circs.append((cf, cr, r))
    ranges = cast(segs, circs)
    ranges = ranges + rng.normal(0, 0.01, 360)                  # Messrauschen
    ranges[rng.random(360) < 0.03] = np.inf                     # ausgefallene Strahlen
    return ranges


def dead_end_scene(rng):
    """Sackgasse: Wand vorn, Waende seitlich, hinten meist offen (manchmal auch zu)."""
    segs, circs = [], []
    wf, tilt = rng.uniform(0.22, 0.45), rng.uniform(-0.4, 0.4)
    wl, wr = rng.uniform(0.15, 0.42), rng.uniform(0.15, 0.42)
    back = rng.uniform(-0.9, -0.15)
    segs.append((wf - tilt * wl - 0.0, -wl - 0.25, wf + tilt * wr, wr + 0.25))      # Wand vorn (leicht schief)
    for sign, w in ((-1, wl), (1, wr)):
        if rng.random() < 0.8:                                                       # manchmal nur eine Seitenwand (Ecke)
            segs.append((wf + tilt * sign * w, sign * w, back, sign * w))
    if rng.random() < 0.25:
        segs.append((-rng.uniform(0.33, 0.6), -1.0, -rng.uniform(0.33, 0.6), 1.0))   # hinten zu
    ranges = cast(segs, circs) + rng.normal(0, 0.01, 360)
    ranges[rng.random(360) < 0.03] = np.inf
    return ranges


def render(ranges):
    """360 Abstaende (m) -> 64x64 Bild, vorn = oben, Auto in der Mitte."""
    img = np.zeros((S, S), np.uint8)
    rg = np.asarray(ranges, dtype=float)
    ok = np.isfinite(rg) & (rg > 0.02) & (rg <= R)
    f, r = rg[ok] * DIR[ok, 0], rg[ok] * DIR[ok, 1]
    px = np.round(S / 2 + r / M).astype(int)
    py = np.round(S / 2 - f / M).astype(int)
    for ox, oy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        x, y = px + ox, py + oy
        k = (x >= 0) & (x < S) & (y >= 0) & (y < S)
        img[y[k], x[k]] = 1
    return img


def goal_channel(goal):
    ch = np.zeros((S, S), np.uint8)
    a = np.deg2rad(goal)
    t = np.linspace(0.04, R, 64)
    px = np.round(S / 2 + t * np.sin(a) / M).astype(int)
    py = np.round(S / 2 - t * np.cos(a) / M).astype(int)
    k = (px >= 0) & (px < S) & (py >= 0) & (py < S)
    ch[py[k], px[k]] = 1
    return ch


def stack(img, goal, rev=0, avoid=0):
    """Netz-Eingabe: Kanal 0 Lidar, 1 Ziel, 2 'faehrt gerade rueckwaerts', 3/4 'diese Seite hat nicht geklappt' (links/rechts)."""
    m = np.zeros((S, S, 3), np.uint8)
    m[..., 0], m[..., 1], m[..., 2] = int(bool(rev)), int(avoid < 0), int(avoid > 0)
    return np.concatenate([np.stack([img, goal_channel(goal)], -1), m], -1)


def mem_of(x):
    """(rueckwaerts, vermeiden -1/0/1) aus einer gespeicherten Eingabe."""
    return int(x[0, 0, 2] > 0), (-1 if x[0, 0, 3] else (1 if x[0, 0, 4] else 0))


# ----------------------------------------------------------------- Lehrer
def body_ext(a):
    """Abstand vom Lidar bis zum Rand des Autos in Richtung a (Grad)."""
    c, sn = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    tx = BODY_F / c if c > 1e-9 else (BODY_B / -c if c < -1e-9 else np.inf)
    ty = BODY_H / abs(sn) if abs(sn) > 1e-9 else np.inf
    return min(tx, ty)


def points(img):
    ys, xs = np.nonzero(img > 0)
    return (S / 2 - ys) * M, (xs - S / 2) * M


ALL = np.concatenate([FWD, [180]]).astype(float)           # 37 vorwaerts + zurueck
EXT = np.array([body_ext(a) for a in ALL])
FWDMASK = np.abs(ALL) <= 90
_C, _S = np.cos(np.deg2rad(ALL))[:, None], np.sin(np.deg2rad(ALL))[:, None]


def _blocked(f, r, margin_f, half_w):
    margin = np.where(FWDMASK, margin_f, MARGIN_B)
    hw = np.where(FWDMASK, half_w, BODY_H + 0.05)           # hinten nur Autobreite + 5 cm: auch enge Sackgassen gehen
    d = f[None] * _C + r[None] * _S
    l = -f[None] * _S + r[None] * _C
    hit = (d > 0) & (d < (EXT + margin)[:, None]) & (np.abs(l) < hw[:, None]) & ~in_body(f, r, 0.02)[None]
    return hit.any(1)


def side_room(f, r):
    """Mehr Platz rechts (+) oder links (-) vorn: Abstand zum naechsten Punkt je Seite (max 1 m)."""
    m = ~in_body(f, r, 0.0) & (f > 0)
    f, r = f[m], r[m]
    if not len(f):
        return 0.0
    bear = np.degrees(np.arctan2(r, f))
    d = np.hypot(f, r)
    left = d[(bear < -10) & (bear > -85)]
    right = d[(bear > 10) & (bear < 85)]
    return float(min(right.min() if len(right) else 1.0, 1.0) - min(left.min() if len(left) else 1.0, 1.0))


REV_EXTRA = 0.25      # beim Rueckwaertsfahren muss vorne so viel MEHR Platz sein, bevor er wieder vorwaerts darf (frueher 0.15 = kuerzer zurueck)


SWING = 0.15        # so weit schwenkt die Front beim Rueckwaerts-Gegenlenken seitlich aus (m)


def swing_blocked(f, r):
    """(links, rechts): ist neben dem vorderen Teil des Autos im Schwenkbereich etwas? Dann darf die Front dorthin nicht ausschwenken."""
    zone = (f > -0.05) & (f < BODY_F + 0.12) & ~in_body(f, r, 0.02)
    return bool((zone & (r < -BODY_H) & (r > -(BODY_H + SWING))).any()), bool((zone & (r > BODY_H) & (r < BODY_H + SWING)).any())


def free_sets(img, p=None):
    """(frei vorwaerts [37], frei rueckwaerts, Abstandswunsch-Sperre vorwaerts [37], Platz rechts minus links)."""
    p = p or PARAMS
    f, r = points(img)
    nb = _blocked(f, r, p["margin_f"], p["half_w"])
    wide = _blocked(f, r, p["margin_f"] + REV_EXTRA, p["half_w"])
    return ~nb[:NF], bool(~nb[NF]), wide[:NF], side_room(f, r), swing_blocked(f, r)


def teacher_class(free, goal, p=None, rev=0, avoid=0):
    """rev: faehrt gerade rueckwaerts (dann erst vorwaerts, wenn vorn mit mehr Reserve frei ist).
    avoid: -1/+1 = diese Seite hat eben nicht geklappt (Richtungen dorthin kosten 90 Grad extra, Rueckwaertsschwenk zur anderen Seite)."""
    p = p or PARAMS
    ff, fb, soft, side, swing = free
    ok = ff & ~soft if (rev and fb) else ff                # Hysterese: beim Zurueckfahren muss vorn mehr Platz sein
    if ok.any():
        cost = np.abs(wrap(FWD - goal)).astype(float) + p["w_clear"] * soft
        if avoid < 0:
            cost[FWD < -5] += 90.0
        elif avoid > 0:
            cost[FWD > 5] += 90.0
        cost[~ok] = np.inf
        return int(np.argmin(cost))
    if fb:                                                # Sackgasse, hinten frei: zurueck und gegenlenken,
        if avoid:                                         # Front schwenkt zur Seite, die nicht probiert wurde,
            want, cand = (BR if avoid < 0 else BL), 1
        else:                                             # sonst zur Seite mit mehr Platz
            if abs(side) < 0.02:
                side = goal
            want, cand = (BR if side > 0 else BL), 2
        other = BL if want == BR else BR
        okc = {BL: not swing[0], BR: not swing[1]}        # Schwenk nur, wenn dort neben der Front Platz ist
        for c in ([want, other] if cand == 2 else [want]):
            if okc[c]:
                return c
        return BG                                         # kein Platz zum Ausschwenken: einfach gerade zurueck
    return STOP


def class_free(free, k):
    if k < NF:
        return bool(free[0][k])
    return bool(free[1]) if k in (BACK, BL, BR, BG) else True


def usable_class(free, p, k):
    """Waehlt das Netz eine Richtung, die gerade nicht frei ist, faehrt das Auto stattdessen die naechste freie Richtung
    (hoechstens 30 Grad daneben). Sonst bleibt es bei der Netz-Wahl (= kein Gas). Gibt (Klasse, geaendert) zurueck."""
    if class_free(free, k) or k >= NF:
        return k, False
    cand = [j for j in range(NF) if free[0][j] and abs(FWD[j] - FWD[k]) <= 30]
    if not cand:
        return k, False
    return min(cand, key=lambda j: (abs(FWD[j] - FWD[k]), -p[j])), True


def goal_from(x):
    """Zielrichtung (Grad) aus dem Zielstrahl-Kanal eines gespeicherten Bildes."""
    ys, xs = np.nonzero(x[..., 1])
    if len(xs) == 0:
        return 0.0
    k = int(np.argmax((xs - S / 2) ** 2 + (S / 2 - ys) ** 2))
    return float(np.degrees(np.arctan2(xs[k] - S / 2, S / 2 - ys[k])))


def agreement(X, Y, p, cache=None):
    ok = 0
    for i, x in enumerate(X):
        free = free_sets(x[..., 0], p)
        ok += teacher_class(free, goal_from(x), p, *mem_of(x)) == Y[i]
    return ok / max(1, len(X))


def fit_teacher(X, Y):
    """Sucht die Lehrer-Zahlen, mit denen er am haeufigsten mit deinen Beispielen uebereinstimmt."""
    goals = [goal_from(x) for x in X]
    mems = [mem_of(x) for x in X]
    pts = [points(x[..., 0]) for x in X]
    best = None
    for mf in (0.20, 0.30, 0.40):
        for hw in (0.17, 0.20, 0.25):
            fr = []
            for f, r in pts:
                nb = _blocked(f, r, mf, hw)
                wide = _blocked(f, r, mf + REV_EXTRA, hw)
                fr.append((~nb[:NF], bool(~nb[NF]), wide[:NF], side_room(f, r), swing_blocked(f, r)))
            for w in (0.0, 15.0, 30.0, 60.0):
                p = {"margin_f": mf, "half_w": hw, "w_clear": w}
                ok = sum(teacher_class(fr[i], goals[i], p, *mems[i]) == Y[i] for i in range(len(X))) / len(X)
                dist = abs(mf - DEFAULTS["margin_f"]) / 0.1 + abs(hw - DEFAULTS["half_w"]) / 0.03 + w / 30
                key = (-round(ok, 6), dist)
                if best is None or key < best[0]:
                    best = (key, p, ok)
    return best[1], best[2]


def load_params():
    try:
        with open(TEACHER_PATH) as fh:
            PARAMS.update({k: float(v) for k, v in json.load(fh).items() if k in DEFAULTS})
    except Exception:
        pass


def save_params():
    with open(TEACHER_PATH, "w") as fh:
        json.dump(PARAMS, fh)


def describe_params(p=None):
    p = p or PARAMS
    return f"Raum vorn {p['margin_f']*100:.0f} cm, halbe Breite {p['half_w']*100:.0f} cm, Abstandswunsch {p['w_clear']:.0f}"


def make_dataset(n_scenes, per_scene=3, seed=0, progress=None):
    rng = np.random.default_rng(seed)
    X, Y, G = [], [], []
    for i in range(n_scenes):
        img = render(dead_end_scene(rng) if rng.random() < 0.12 else random_scene(rng))
        free = free_sets(img)
        for _ in range(per_scene):
            goal = rng.uniform(-60, 60) if rng.random() < 0.5 else rng.uniform(-180, 180)
            rev = rng.random() < 0.25                                   # Haken ("kommt nicht weiter")
            avoid = int(rng.choice([0, -1, 1], p=[0.4, 0.3, 0.3])) if rev else 0
            X.append(stack(img, goal, rev, avoid))
            Y.append(teacher_class(free, goal, None, rev, avoid))
            G.append(goal)
        if progress and i % 250 == 0:
            progress(i, n_scenes)
    return np.array(X, np.uint8), np.array(Y, np.int32), np.array(G, np.float32)


# ----------------------------------------------------------------- Modell
def build_model():
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = layers.Input((S, S, 5))
    h = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    h = layers.MaxPooling2D(2)(h)
    h = layers.Conv2D(32, 3, padding="same", activation="relu")(h)
    h = layers.MaxPooling2D(2)(h)
    h = layers.Conv2D(64, 3, padding="same", activation="relu")(h)
    h = layers.MaxPooling2D(2)(h)
    h = layers.Flatten()(h)
    mem = layers.Flatten()(layers.Cropping2D(((0, S - 1), (0, S - 1)))(inp))     # ein Pixel = die Gedaechtnis-Bits direkt
    h = layers.Concatenate()([h, mem])
    h = layers.Dense(128, activation="relu")(h)
    h = layers.Dropout(0.2)(h)
    m = keras.Model(inp, layers.Dense(NB, activation="softmax")(h))
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def mirror_x(x):
    y = np.roll(np.flip(x, axis=1), 1, axis=1)             # links <-> rechts um die Lidar-Mitte
    y[..., [3, 4]] = y[..., [4, 3]]                        # 'vermeide links' <-> 'vermeide rechts'
    return y


class Own:
    """Eigene Beispiele (Bild + Ziel + richtige Klasse), jeweils mit Spiegelbild."""
    def __init__(self):
        self.lock = threading.Lock()
        self.X = np.zeros((0, S, S, 5), np.uint8)
        self.Y = np.zeros((0,), np.int32)
        if os.path.exists(OWN_PATH):
            try:
                d = np.load(OWN_PATH)
                self.X, self.Y = d["X"], d["Y"]
                if self.X.shape[-1] == 2:                        # aeltere Beispiele ohne Gedaechtnis: Bits = 0
                    self.X = np.concatenate([self.X, np.zeros(self.X.shape[:3] + (3,), np.uint8)], -1)
                self.Y[self.Y == BACK] = STOP                    # alte zurueck-Beispiele zaehlen jetzt als Stopp
            except Exception:
                pass

    def count(self):
        return len(self.Y) // 2

    def _save(self):
        tmp = OWN_PATH + ".tmp.npz"
        np.savez_compressed(tmp, X=self.X, Y=self.Y)
        os.replace(tmp, OWN_PATH)

    def add(self, img, goal, k, rev=0, avoid=0):
        x = stack(img, goal, rev, avoid)
        with self.lock:
            self.X = np.concatenate([self.X, x[None], mirror_x(x)[None]])
            self.Y = np.concatenate([self.Y, [k, mirror_class(k)]]).astype(np.int32)
            self._save()
        return self.count()

    def find(self, img, goal, rev=0, avoid=0):
        """Klasse, die du fuer genau dieses Bild (mit diesem Ziel und Merkzettel) schon gespeichert hast, sonst None."""
        x = stack(img, goal, rev, avoid)
        with self.lock:
            if not len(self.Y):
                return None
            hit = np.nonzero((self.X == x[None]).all(axis=(1, 2, 3)))[0]
            return int(self.Y[hit[-1]]) if len(hit) else None

    def clear(self):
        """Alle eigenen Beispiele loeschen (Vollneustart). Eine Sicherung bleibt als lidar_own_alt.npz liegen."""
        with self.lock:
            if len(self.Y):
                np.savez_compressed(OWN_PATH.replace(".npz", "_alt.npz"), X=self.X, Y=self.Y)
            self.X = np.zeros((0, S, S, 5), np.uint8)
            self.Y = np.zeros((0,), np.int32)
            self._save()
        return 0

    def undo(self):
        with self.lock:
            if len(self.Y) >= 2:
                self.X, self.Y = self.X[:-2], self.Y[:-2]
                self._save()
        return self.count()


class Engine:
    def __init__(self):
        self.model = None
        self.meta = {}
        self.load()

    def load(self):
        if not os.path.exists(MODEL_PATH):
            return
        from tensorflow import keras
        m = keras.models.load_model(MODEL_PATH)
        if m.output_shape[-1] != NB or m.input_shape[-1] != 5:   # altes Modell (andere Klassen/Eingabe): sichern, neu trainieren
            alt = MODEL_PATH.replace(".keras", f"_alt_{m.input_shape[-1]}kanal_{m.output_shape[-1]}klassen.keras")
            if not os.path.exists(alt):
                os.replace(MODEL_PATH, alt)
            return
        self.model = m
        try:
            with open(META_PATH) as fh:
                self.meta = json.load(fh)
        except Exception:
            self.meta = {}

    def probs(self, img, goal, rev=0, avoid=0):
        p = self.model.predict(stack(img, goal, rev, avoid)[None], verbose=0)[0].astype(float)
        p[BACK] = 0.0                                    # Rueckwaerts wird nie gewaehlt
        return p / max(p.sum(), 1e-9)


def evaluate(model, X, Y):
    pred = model.predict(X, verbose=0).argmax(1)
    exact = float((pred == Y).mean())
    near = float(((pred == Y) | ((pred < NF) & (Y < NF) & (np.abs(pred - Y) <= 1))).mean())
    safe = float(np.mean([class_free(free_sets(x[..., 0]), int(p)) for x, p in zip(X, pred)]))
    return {"exact": exact, "within1": near, "free": safe, "val_n": int(len(X))}


def fmt(r):
    return f"genau {r['exact']:.1%} | max. 1 Stufe daneben {r['within1']:.1%} | Richtung frei {r['free']:.1%}"


class Trainer:
    def __init__(self, engine, own):
        self.engine, self.own = engine, own
        self.lock = threading.Lock()
        self.state = {"running": False, "phase": "", "epoch": 0, "epochs": 0, "history": [], "message": "", "result": None}
        self.stop_flag = False

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.state))

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def start(self, scenes, epochs, cont):
        if self.state["running"]:
            return False, "laeuft schon"
        self.stop_flag = False
        self._set(running=True, phase="Daten", epoch=0, epochs=epochs, history=[], message="Lehrer wird abgeglichen ...", result=None)
        threading.Thread(target=self._run, args=(scenes, epochs, cont), daemon=True).start()
        return True, ""

    def _run(self, scenes, epochs, cont):
        try:
            from tensorflow import keras
            notes = []
            ox, oy = self.own.X.copy(), self.own.Y.copy()
            pairs = len(oy) // 2

            # 1. Lehrer an deine Beispiele anpassen
            if pairs >= 10 and AUTOFIT:
                a0 = agreement(ox, oy, PARAMS)
                new, a1 = fit_teacher(ox, oy)
                PARAMS.update(new)
                save_params()
                notes.append(f"Lehrer stimmt mit dir ueberein: {a0:.0%} -> {a1:.0%} ({describe_params()})")
            else:
                notes.append(f"Lehrer fest nach deinen Abstaenden ({describe_params()})" + ("" if AUTOFIT else "; automatische Anpassung aus.") )
            self._set(message=notes[-1] + "\nSzenen werden erzeugt ...")

            # 2. frische Zufallsszenen mit dem eingestellten Lehrer
            X, Y, _ = make_dataset(scenes, 3, int(time.time()) % 100000,
                                   lambda i, n: self._set(message=notes[-1] + f"\nSzenen {i}/{n}"))
            nval = int(len(X) * 0.1) // 3 * 3
            Xt, Yt, Xv, Yv = X[:-nval], Y[:-nval], X[-nval:], Y[-nval:]

            # 3. eigene Beispiele: ein Fuenftel (ganze Paare) zur Pruefung zurueckhalten
            hold = np.zeros(len(oy), bool)
            if pairs >= 10:
                pick = np.random.default_rng(0).permutation(pairs)[:max(2, int(round(pairs * 0.2)))]
                hold[2 * pick] = hold[2 * pick + 1] = True
            otx, oty, ohx, ohy = ox[~hold], oy[~hold], ox[hold], oy[hold]
            repeat = 0
            if len(oty):
                repeat = int(max(3, min(30, round(0.05 * len(Xt) / len(oty)))))
                Xt = np.concatenate([Xt] + [otx] * repeat)
                Yt = np.concatenate([Yt] + [oty] * repeat)
                perm = np.random.default_rng(1).permutation(len(Xt))
                Xt, Yt = Xt[perm], Yt[perm]

            # 4. Modell: weitermachen oder neu
            old = self.engine.model
            before = before_h = None
            if old is not None:
                before = evaluate(old, Xv, Yv)
                if len(ohy):
                    before_h = float((old.predict(ohx, verbose=0).argmax(1) == ohy).mean())
                backup = MODEL_PATH.replace(".keras", time.strftime("_alt_%Y%m%d-%H%M%S.keras"))
                old.save(backup)
            if cont and old is not None and old.output_shape[-1] == NB and old.input_shape[-1] == 5:
                model = old
                model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
                how = "weiter mit bisherigem Stand"
            else:
                model = build_model()
                how = "neu" if not cont else "neu (kein Modell vorhanden)"
            self._set(phase="Training", message="\n".join(notes) + f"\n{how}: {len(Xt)} Trainings-, {len(Xv)} Pruefbilder, eigene x{repeat}")
            tr = self

            class CB(keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    with tr.lock:
                        tr.state["epoch"] = epoch + 1
                        tr.state["history"].append({k: float(v) for k, v in (logs or {}).items()})
                    if tr.stop_flag:
                        self.model.stop_training = True

            model.fit(Xt, Yt, validation_data=(Xv, Yv), epochs=epochs, batch_size=64, verbose=0, callbacks=[CB()])
            if self.stop_flag:
                self.engine.load()                               # Datei unveraendert -> altes Modell zurueck
                self._set(running=False, phase="Abgebrochen", message="Abgebrochen - Modell nicht veraendert")
                return
            res = evaluate(model, Xv, Yv)
            msg = "\n".join(notes) + f"\nFertig ({how}).\nZufallsszenen: {fmt(res)}"
            if before:
                msg += f"\nvorher: {fmt(before)}"
            if len(ohy):
                after_h = float((model.predict(ohx, verbose=0).argmax(1) == ohy).mean())
                msg += f"\nEigene Pruefbeispiele ({len(ohy)}, nie gelernt): " + (f"{before_h:.0%} -> " if before_h is not None else "") + f"{after_h:.0%} richtig"
            model.save(MODEL_PATH)
            with open(META_PATH, "w") as fh:
                json.dump(res, fh)
            self.engine.model, self.engine.meta = model, res
            self._set(running=False, phase="Fertig", result=res, message=msg)
        except Exception as e:                                   # noqa: BLE001
            self._set(running=False, phase="Fehler", message=f"Fehler: {e}")


# ----------------------------------------------------------------- Seite
PAGE = r"""<!doctype html><html lang="de"><meta charset="utf-8"><title>Lidar-Lenkung</title>
<style>
body{margin:0;background:#0b0e12;color:#cfd8e3;font:14px system-ui,sans-serif}
header{padding:10px 16px;border-bottom:1px solid #1f2a36;font-weight:600}
main{position:relative;min-height:300px;margin:0}
canvas{background:#05080b;border:1px solid #1f2a36;cursor:crosshair;touch-action:none;max-width:100%;height:auto}
.pn{position:absolute;box-sizing:border-box;width:420px;min-width:260px;max-width:100vw;resize:horizontal;overflow:auto;background:#0e141b;border:1px solid #1f2a36;border-radius:8px}
.pn.drag{box-shadow:0 8px 28px rgba(0,0,0,.6);border-color:#58a6ff}
.wb{display:none}
.ph{display:flex;align-items:center;gap:8px;padding:6px 10px;border-bottom:1px solid #1f2a36;cursor:grab;font-weight:600;user-select:none;touch-action:none}
.ph .sp{flex:1}.ph button{margin:0;padding:1px 8px;font-size:13px}
.pb{padding:10px 12px}
.vc{border:1px solid #2b3a4a;border-radius:8px;padding:6px 10px;margin:6px 0;cursor:pointer}
.vc.on{border-color:#58a6ff;background:#13202e}
.vc .vt{font-weight:600}.vc .vx{font-size:16px;margin-top:2px}.vc label,.vc select{font-size:13px}
header button{float:right;margin:-3px 0 0;padding:2px 10px;font-size:12px}
button{background:#17212c;color:#cfd8e3;border:1px solid #2b3a4a;padding:6px 12px;border-radius:6px;cursor:pointer;margin:0 6px 6px 0}
button:hover{background:#1f2e3d}button.on{background:#264b73;border-color:#58a6ff}
.k{color:#7ee787}.b{color:#58a6ff}.g{color:#8b949e}.o{color:#ffa657}.y{color:#e3b341}
input[type=range]{width:100%;max-width:300px}
#bars{display:flex;gap:1px;align-items:flex-end;height:70px;margin-top:6px;width:100%;max-width:512px}
#bars div{flex:1;background:#264b73;min-height:1px}
#bars div.top{background:#58a6ff}
#lbl{display:flex;gap:1px;font-size:9px;color:#6b7785;width:100%;max-width:512px}#lbl span{flex:1;text-align:center;overflow:visible;white-space:nowrap}
#st{white-space:pre-wrap;color:#8b949e;margin-top:6px}
</style>
<header>Lidar-Lenkung &ndash; Ausschnitt 1,5 m um den Lidar, oben = vorn <button id="lay0" title="Alle Panels wieder automatisch anordnen">Layout zur&uuml;cksetzen</button></header>
<main id="pm">
 <section class="pn" data-id="bild">
  <div class="ph"><span>&#8942;&#8942; Bild</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
  <canvas id="cv" width="512" height="512"></canvas>
  <div id="bars"></div><div id="lbl"></div>
  </div>
 </section>
 <section class="pn" data-id="netz">
  <div class="ph"><span>&#8942;&#8942; Ziel &amp; Netz</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
  <p><span class="k">gruen</span> Hindernis &middot; <span class="o">orange</span> Zielrichtung &middot;
     <span class="b">blau</span> Netz &middot; <span class="g">grau</span> Lehrer &middot; <span class="y">gelb</span> deine Wahl</p>
  <button id="clr">Leeren</button><button id="rnd">Zufallsszene</button>
  <div class="g" style="font-size:12px;margin-bottom:6px">Malen im Bild (Shift/Rechtsklick radiert). Nach &bdquo;Richtung zeigen&ldquo; ins Bild klicken (Auto-Mitte = Lidar), danach wieder malen.</div>
  <p>Zielrichtung: <b id="gv">0</b>&deg;<br><input id="goal" type="range" min="-180" max="180" value="0"></p>
  <div class="vc on" id="vA" data-v="A"><div class="vt">&#9312; OHNE Haken <span class="g" style="font-weight:400">&ndash; normale Fahrt</span> <span id="vAl" class="y"></span></div><div class="vx" id="vAx">&ndash;</div></div>
  <div class="vc" id="vB" data-v="B"><div class="vt">&#9313; MIT Haken <span class="g" style="font-weight:400">&ndash; wenn das Auto &bdquo;nicht weiterkommt&ldquo; (Seite von &#9312; wird vermieden)</span> <span id="vBl" class="y"></span></div>
    <div class="g" id="vBs" style="font-size:12px"></div>
    <div class="vx" id="vBx">&ndash;</div></div>
  <div class="g" style="font-size:12px">Klick auf eine Karte = du bearbeitest und speicherst f&uuml;r diese. Das Bild zeigt die Pfeile der gew&auml;hlten Karte.</div>
  <p id="res" style="font-size:14px;margin:6px 0 0"></p>
  </div>
 </section>
 <section class="pn" data-id="bsp">
  <div class="ph"><span>&#8942;&#8942; Beispiel speichern</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
  <p style="margin:4px 0"><label style="font-size:15px"><input type="checkbox" id="gH"> <b>Haken</b></label> <span class="g">das Auto kommt nicht weiter (steht oder pendelt) &ndash; zweite Entscheidung, die andere Seite wird probiert. Beim Fahren setzt die Karte den Haken selbst. Das Bild zeigt dann die Pfeile von &#9313;.</span></p>
  <p>Richtig ist: <button id="cT" class="on">Lehrer</button><button id="cN">Netz</button>
     Eigene Eingabe: <button id="mD">Richtung zeigen</button><button id="cZL">zur&uuml;ck nach hinten rechts</button><button id="cZR">zur&uuml;ck nach hinten links</button><button id="cZG">zur&uuml;ck gerade</button><button id="cS">Stopp</button> <span id="ch" class="y"></span></p>
  <button id="save">Als Beispiel speichern</button><button id="undo">R&uuml;ckg&auml;ngig</button> <button id="ownclr" title="l&ouml;scht alle eigenen Beispiele und setzt den Lehrer auf Standard zur&uuml;ck (Sicherung bleibt)">Alle eigenen Beispiele l&ouml;schen</button>
  <div class="g" style="font-size:12px;margin-top:2px">Die Auswahl oben z&auml;hlt erst nach &bdquo;Speichern&ldquo;.</div>
  <div id="own" class="g" style="margin-top:4px"></div>
  </div>
 </section>
 <section class="pn" data-id="live">
  <div class="ph"><span>&#8942;&#8942; Live-Radar</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
  <div>Status: <span id="lst" class="g">nicht verbunden</span></div>
  <p style="margin:6px 0"><input id="wsu" value="ws://172.20.10.3/ws" style="width:210px">
  <button id="wsb">Verbinden</button><button id="frz" disabled>Einfrieren</button></p>
  <p style="margin:6px 0"><button id="cal">Front kalibrieren</button>
  <label><input type="checkbox" id="mir"> links/rechts tauschen</label> <span id="cals" class="g"></span></p>
  <canvas id="rc" width="360" height="360" style="cursor:default"></canvas>
  <div class="g" style="font-size:12px">Das Live-Radar liest nur (Karte &amp; Ortung: eigenes Panel). Kreis = Ausschnitt des Netzes (0,75 m).
  Beim Malen, Waehlen oder Speichern wird das Live-Bild eingefroren.</div>
  </div>
 </section>
 <section class="pn" data-id="lenk">
  <div class="ph"><span>&#8942;&#8942; Auto lenken</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
  <div>Status: <span id="mst" class="g">nicht verbunden</span></div>
  <p style="margin:6px 0"><input id="mwu" value="ws://172.20.10.2/ws" style="width:210px">
  <button id="mwb">Verbinden</button></p>
  <p style="margin:6px 0"><button id="mgo" disabled>Lenken: AUS</button>
  <button id="mnot" style="border-color:#f85149;color:#f85149">NOT-AUS (Leertaste)</button></p>
  <div style="font-size:13px;line-height:2">
   Lenkung links <input id="ml" type="number" value="-160" style="width:56px"> rechts <input id="mr" type="number" value="160" style="width:56px">
   bei Winkel <input id="mang" type="number" value="50" min="10" max="90" style="width:46px">&deg;<br>
   Mitte-Versatz <input id="moff" type="number" value="0" style="width:46px">
   Gl&auml;ttung <input id="msm" type="number" value="0.5" min="0" max="0.9" step="0.1" style="width:46px">
   Gas vorw&auml;rts <input id="mgas" type="number" value="0" min="0" max="100" style="width:46px"> (0 = nur lenken)<br>
   Gas r&uuml;ckw&auml;rts <input id="mrev" type="number" value="0" min="0" max="60" style="width:46px">
   Gegenlenken <input id="mcs" type="number" value="100" min="0" max="100" style="width:46px">%</div>
  <div id="mout" style="margin-top:4px">Sendet: nichts</div>
  <div class="g" style="font-size:12px">Es wird nur gesendet, solange &bdquo;Lenken: AN&ldquo; steht. Das Netz lenkt, Gas gibt es nur, wenn die Richtung (beim Zur&uuml;ckfahren: hinten) frei ist und das Netz nicht Stopp sagt.
  Anfassen, Malen, Einfrieren oder Wegklicken schaltet das Lenken sofort aus; es startet nach dem Laden immer auf AUS. Nicht gleichzeitig mit dem Handy steuern.</div>
  </div>
 </section>
 <section class="pn" data-id="train">
  <div class="ph"><span>&#8942;&#8942; Training</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
  <p>Szenen <input id="n" type="number" value="5000" style="width:70px"> Epochen <input id="ep" type="number" value="8" style="width:50px">
  <button id="train">Trainieren</button><button id="stop">Stopp</button><br>
  <label><input type="checkbox" id="cont"> mit bisherigem Stand weitermachen (schneller)</label></p>
  <p style="margin:4px 0"><b>Lehrer-Abst&auml;nde</b> (wirken sofort auf &bdquo;blockiert&ldquo; und Gas; das Netz lernt sie erst beim n&auml;chsten Training)<br>
   Raum vorn <input type="number" id="tmf" min="10" max="60" step="1" style="width:60px"> cm &middot; halbe Breite <input type="number" id="thw" min="12" max="35" step="1" style="width:60px"> cm <span class="g">(Auto: 11 cm &rarr; Luft je Seite = Wert &minus; 11)</span><br>
   <label><input type="checkbox" id="tauto"> beim Training aus meinen Beispielen anpassen (&uuml;berschreibt die Werte)</label></p>
  <div id="st"></div><canvas id="hc" width="300" height="110" style="cursor:default"></canvas>
  </div>
 </section>

 <section class="pn" data-id="karte">
  <div class="ph"><span>&#8942;&#8942; Karte &amp; Ortung</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
   <p style="margin:0 0 6px"><label><input type="checkbox" id="kon" checked> Karte aktiv</label>
   <button id="kre">Neu orten</button><button id="ksv">Speichern</button><button id="kld">Laden</button><button id="kcl">Leeren</button></p>
   <canvas id="kc" width="520" height="520" style="cursor:default"></canvas>
   <div id="kst" style="margin-top:4px">&ndash;</div>
   <div class="g" style="font-size:12px">L&auml;uft unabh&auml;ngig vom Lenken (eigener Thread, bekommt nur den neuesten Scan). Das Auto startet in der Karte bei (0|0), oben = Blick beim Start.
   Nach &Auml;ndern von &bdquo;Front kalibrieren&ldquo; oder &bdquo;links/rechts tauschen&ldquo; die Karte leeren.</div>
  </div>
 </section>

 <section class="pn" data-id="atlas">
  <div class="ph"><span>&#8942;&#8942; Feste Karte</span><span class="sp"></span><button class="wb" title="breiter / schmaler">&harr;</button></div>
  <div class="pb">
   <div class="g" style="font-size:12px;margin-bottom:6px">Eine Fahrt aufnehmen, <b>einmal</b> gemeinsam ausrichten (Schleifen schlie&szlig;en die Drift) und die Karte einfrieren. Danach wird nur noch geortet &ndash; die Karte &auml;ndert sich nie. Der Startpunkt der Aufnahme ist (0|0), z.&nbsp;B. die Station.</div>
   <p style="margin:0 0 6px"><b>1.</b> <button id="arec">&#9679; Aufnahme starten</button> <span class="g">Auto am Startpunkt hinstellen, langsam fahren, Orte mehrfach wieder besuchen, Karte aktiv lassen.</span></p>
   <p style="margin:0 0 6px"><b>2.</b> <button id="abuild">Karte bauen</button><button id="astop">Abbrechen</button> <span class="g">dauert je nach L&auml;nge Sekunden bis Minuten</span></p>
   <div style="background:#1b2230;border-radius:4px;height:8px;margin:2px 0 6px"><div id="aprog" style="background:#58a6ff;height:8px;width:0;border-radius:4px"></div></div>
   <p style="margin:0 0 6px"><b>3.</b> <button id="ause">Feste Karte benutzen</button><button id="astart">Auto steht am Startpunkt</button><button id="alive">Zur&uuml;ck zur Live-Karte (leer)</button></p>
   <div id="ast">&ndash;</div>
  </div>
 </section>
</main>
<script>
var BF=__BF__,BB=__BB__,BH=__BH__,S=64,SC=8,NF=__NF__,NB=NF+5,BACK=NF,STOP=NF+1,BL=NF+2,BR=NF+3,BG=NF+4,PX=512/1.5;
var img=new Uint8Array(S*S),goal=0,pred=null,tmr=null,mode='P',chosen=null;
var cv=document.getElementById('cv'),c=cv.getContext('2d');
function fa(k){return -90+5*k}
function draw(){
  c.fillStyle='#05080b';c.fillRect(0,0,512,512);
  c.strokeStyle='#14202b';c.lineWidth=1;c.beginPath();c.arc(256,256,255,0,7);c.stroke();
  c.beginPath();c.arc(256,256,0.45*PX,0,7);c.stroke();
  c.fillStyle='#3fb950';
  for(var y=0;y<S;y++)for(var x=0;x<S;x++)if(img[y*S+x])c.fillRect(x*SC,y*SC,SC,SC);
  // Auto: Lidar in der Mitte; Masse kommen aus Python (BODY_F/B/H)
  c.fillStyle='rgba(230,237,243,0.22)';c.fillRect(256-BH*PX,256-BF*PX,2*BH*PX,(BF+BB)*PX);
  c.strokeStyle='#e6edf3';c.lineWidth=1.5;c.strokeRect(256-BH*PX,256-BF*PX,2*BH*PX,(BF+BB)*PX);
  c.fillStyle='#f85149';c.fillRect(256-BH*PX,256-BF*PX,2*BH*PX,5);
  function arrow(a,col,len,w,dash){var r=a*Math.PI/180,x=256+Math.sin(r)*len,y=256-Math.cos(r)*len;
    c.strokeStyle=col;c.lineWidth=w;c.setLineDash(dash||[]);c.beginPath();c.moveTo(256,256);c.lineTo(x,y);c.stroke();c.setLineDash([]);
    c.beginPath();c.arc(x,y,4,0,7);c.fillStyle=col;c.fill();}
  function act(a){if(!a)return;if(a.kind=='vor')return a.angle;if(a.kind=='zl')return 150;if(a.kind=='zr')return 210;if(a.kind=='zg')return 180;return null}
  arrow(goal,'#ffa657',250,1,[4,4]);
  if(pred){var t=act({kind:pred.teacher_kind,angle:pred.teacher});if(t!==null)arrow(t,'#8b949e',150,3);
    var n=act({kind:pred.kind,angle:pred.angle});if(n!==null)arrow(n,'#58a6ff',190,4);}
  if(chosen){var q=act(chosen);if(q!==null)arrow(q,'#e3b341',120,3,[2,3]);}
  else if(pred&&pred.saved_kind){var q2=act({kind:pred.saved_kind,angle:pred.saved});if(q2!==null)arrow(q2,'#e3b341',120,3,[2,3]);}
  c.fillStyle='#fff';c.beginPath();c.arc(256,256,4,0,7);c.fill();
}
function bars(){
  var b=document.getElementById('bars'),l=document.getElementById('lbl');
  if(!b.children.length){for(var k=0;k<NB;k++){b.appendChild(document.createElement('div'));var s=document.createElement('span');
    s.textContent=k<NF?((k%6==0)?fa(k):''):(k==STOP?'stop':(k==BL?'hR':(k==BR?'hL':(k==BG?'hG':''))));l.appendChild(s);}}
  var mx=pred?Math.max.apply(null,pred.probs):0;
  for(var k=0;k<NB;k++){var d=b.children[k];d.style.height=(pred?pred.probs[k]*70:0)+'px';d.className=(pred&&pred.probs[k]==mx)?'top':'';}
}
function post(u,o,cb){var x=new XMLHttpRequest();x.open('POST',u);x.setRequestHeader('Content-Type','application/json');
  x.onload=function(){try{cb(JSON.parse(x.responseText))}catch(e){}};x.send(JSON.stringify(o));}
function name(kind,a){return kind=='vor'?(a+'&deg;'):(kind=='zl'?'zur&uuml;ck hinten rechts':(kind=='zr'?'zur&uuml;ck hinten links':(kind=='zg'?'zur&uuml;ck gerade':'STOPP')))}
var view='A',predA=null,predB=null,lastA=0;
var liveRev=0,liveAvoid=0,autoAvoid=0,chosenBy={A:null,B:null};
function sideOne(k,a){return k=='zl'?-1:(k=='zr'?1:((k=='vor'&&a!==null&&Math.abs(a)>=10)?(a<0?-1:1):0))}
function sideOf(r){if(!r)return 0;var q=(!r.error)?sideOne(r.kind,r.angle):0;return q||sideOne(r.teacher_kind,r.teacher)}
function memOf(v){if(v=='A')return {rev:0,avoid:0};
  if(live&&!frozen)return {rev:liveRev,avoid:liveAvoid};           // Live: der echte Merkzettel des Autos
  return {rev:1,avoid:autoAvoid}}                                  // Bearbeiten: Haken = gerade zurueckgesetzt, Seite von Karte 1 wird vermieden
function mem(){return memOf(view)}
function vlabel(v){var m=memOf(v);return v=='A'?'\u2460 ohne Haken':'\u2461 mit Haken ('+(m.avoid?(m.avoid<0?'links':'rechts')+' vermeiden':'keine Seite')+')'}
function norm(r){return r.error?{probs:new Array(NB).fill(0),teacher:r.teacher,teacher_kind:r.teacher_kind,kind:'stopp',angle:null,noModel:true,error:r.error,own:r.own,saved:r.saved,saved_kind:r.saved_kind}:r}
function savedTxt(r){return r.saved_kind?'<div class="y" style="margin-top:2px">\u2713 von dir gespeichert: <b>'+name(r.saved_kind,r.saved)+'</b> <span class="g">(gilt ab dem n\u00e4chsten Training)</span></div>':''}
function cardText(r){var tt=name(r.teacher_kind,r.teacher);
  return savedTxt(r)+(r.error?(r.error+'<br>Lehrer: <b>'+tt+'</b>'):'Netz: <b class="b">'+name(r.kind,r.angle)+'</b> &middot; Lehrer: <b>'+tt+'</b> &middot; '+(r.free?'<span class="k">frei</span>':'<b style="color:#f85149">BLOCKIERT</b>'))}
function setPred(v,r){
  r=norm(r);if(v=='A')predA=r;else predB=r;
  document.getElementById(v=='A'?'vAx':'vBx').innerHTML=cardText(r);
  refresh();
}
function refresh(){
  pred=view=='A'?predA:predB;
  document.getElementById('vA').className='vc'+(view=='A'?' on':'');document.getElementById('vB').className='vc'+(view=='B'?' on':'');
  document.getElementById('vBl').textContent=(live&&!frozen)?'\u2190 so entscheidet das Auto gerade':'';
  var mb=memOf('B');document.getElementById('vBs').textContent=(live&&!frozen)?hookText():
    (mb.avoid?('\u2460 lenkt nach '+(mb.avoid<0?'links':'rechts')+' \u2192 \u2461 vermeidet '+(mb.avoid<0?'links':'rechts')):'\u2460 lenkt (fast) geradeaus \u2192 keine Seite zu vermeiden');
  document.getElementById('gH').checked=(view=='B');
  var r=pred;if(r){document.getElementById('res').innerHTML='Du siehst: <b>'+vlabel(view)+'</b>';
    if(r.own!==undefined)document.getElementById('own').textContent='Eigene Beispiele: '+r.own;}
  draw();bars();saveText();
}
function setView(v){if(v==view)return;chosenBy[view]=chosen;view=v;chosen=chosenBy[v]||null;uiChosen();refresh();if(!live||frozen)ask()}
document.getElementById('vA').onclick=function(){setView('A')};
document.getElementById('vB').onclick=function(e){setView('B')};
document.getElementById('gH').onchange=function(){setView(this.checked?'B':'A')};
function ask(){var im=Array.prototype.slice.call(img),a=memOf('A');
  post('/predict',{img:im,goal:goal,rev:a.rev,avoid:a.avoid},function(r){setPred('A',r);
    autoAvoid=sideOf(norm(r));var b=memOf('B');
    post('/predict',{img:im,goal:goal,rev:b.rev,avoid:b.avoid},function(q){setPred('B',q)})})}
function applyPred(r){          // Live: das Ergebnis gehoert zum Merkzettel (Karte 2); Karte 1 wird gelegentlich mitgefuehrt
  setPred('B',r);
  if(Date.now()-lastA>600){lastA=Date.now();var a=memOf('A');
    post('/predict',{img:Array.prototype.slice.call(img),goal:goal,rev:a.rev,avoid:a.avoid},function(q){setPred('A',q)})}
}
function later(){clearTimeout(tmr);tmr=setTimeout(ask,70)}
function saveText(){
  var b=document.getElementById('save');
  var vl=' f\u00fcr '+vlabel(view);
  if(chosen){b.innerHTML='Speichern'+vl+': <b>'+name(chosen.kind,chosen.angle)+(chosen.src=='N'?' (Netz)':' (deine Wahl)')+'</b>';}
  else if(pred&&pred.saved_kind){b.innerHTML='Schon gespeichert'+vl+': <b>'+name(pred.saved_kind,pred.saved)+'</b> &ndash; nochmal speichern = Lehrer: <b>'+name(pred.teacher_kind,pred.teacher)+'</b>';}
  else if(pred&&pred.teacher_kind){b.innerHTML='Speichern'+vl+': <b>'+name(pred.teacher_kind,pred.teacher)+' (Lehrer)</b>';}
  else b.textContent='Als Beispiel speichern';
  b.className=chosen?'on':'';
}
function setChosen(ch,src){if(ch)freeze();chosen=ch;if(ch){ch.src=src;chosenBy[view]=ch}else{chosenBy.A=chosenBy.B=null}uiChosen()}
function uiChosen(){var ch=chosen,src=ch&&ch.src;
  document.getElementById('ch').textContent=ch?((src=='N'?'Netz: ':'gew\u00e4hlt: ')+name(ch.kind,ch.angle).replace(/&deg;/,'\u00b0').replace(/&uuml;/,'\u00fc')):'';
  document.getElementById('cT').className=ch?'':'on';document.getElementById('cN').className=src=='N'?'on':'';
  document.getElementById('mD').className=mode=='D'?'on':'';saveText();draw();}
var down=false,erase=false;
function pos(e){var r=cv.getBoundingClientRect();return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]}
function paint(e){freeze();var p=pos(e),x=Math.floor(p[0]*S),y=Math.floor(p[1]*S);
  for(var dy=-1;dy<=1;dy++)for(var dx=-1;dx<=1;dx++){var xx=x+dx,yy=y+dy;if(xx>=0&&xx<S&&yy>=0&&yy<S)img[yy*S+xx]=erase?0:1;}
  draw();later();}
cv.addEventListener('pointerdown',function(e){
  if(mode=='D'){var p=pos(e),dx=p[0]*512-256,dy=p[1]*512-256,a=Math.atan2(dx,-dy)*180/Math.PI;
    a=Math.max(-90,Math.min(90,Math.round(a/5)*5));setMode('P');setChosen({kind:'vor',angle:a},'E');return;}
  down=true;erase=e.shiftKey||e.button==2;cv.setPointerCapture(e.pointerId);paint(e)});
cv.addEventListener('pointermove',function(e){if(down)paint(e)});
cv.addEventListener('pointerup',function(){down=false});
cv.addEventListener('contextmenu',function(e){e.preventDefault()});
function setMode(m){mode=m;document.getElementById('mD').className=m=='D'?'on':'';cv.style.cursor=m=='D'?'pointer':'crosshair'}
document.getElementById('mD').onclick=function(){setMode(mode=='D'?'P':'D')};
document.getElementById('goal').oninput=function(){goal=+this.value;document.getElementById('gv').textContent=goal;if(chosen)setChosen(null);draw();later()};
document.getElementById('clr').onclick=function(){freeze();img.fill(0);setChosen(null);ask()};
document.getElementById('rnd').onclick=function(){freeze();post('/scene',{},function(r){img=Uint8Array.from(r.img);setChosen(null);ask()})};
document.getElementById('cT').onclick=function(){setMode('P');setChosen(null)};
document.getElementById('cN').onclick=function(){if(pred&&pred.kind&&!pred.noModel){setMode('P');setChosen({kind:pred.kind,angle:pred.angle},'N')}};
document.getElementById('cZL').onclick=function(){setMode('P');setChosen({kind:'zl'},'E')};
document.getElementById('cZR').onclick=function(){setMode('P');setChosen({kind:'zr'},'E')};
document.getElementById('cZG').onclick=function(){setMode('P');setChosen({kind:'zg'},'E')};
document.getElementById('cS').onclick=function(){setMode('P');setChosen({kind:'stopp'},'E')};
document.getElementById('save').onclick=function(){freeze();
  var ch=chosen||{kind:pred.teacher_kind,angle:pred.teacher,src:'L'};
  var what=vlabel(view)+': '+name(ch.kind,ch.angle)+' \u2013 '+(ch.src=='L'?'Lehrer':(ch.src=='N'?'Netz':'deine Wahl'));
  var m=mem();post('/own',{img:Array.prototype.slice.call(img),goal:goal,kind:ch.kind,angle:ch.angle,rev:m.rev,avoid:m.avoid},function(r){
    if(r.error){document.getElementById('own').textContent='NICHT gespeichert: '+r.error;return;}
    document.getElementById('own').innerHTML='<span class="k">\u2713 gespeichert ('+what+', mit Spiegelbild)</span> &middot; Eigene Beispiele: '+r.own;
    setChosen(null);ask();});};
function tset(o){post('/teacher',o,function(r){tshow(r);ask()})}
function tshow(r){var a=document.getElementById('tmf'),b=document.getElementById('thw');
  if(document.activeElement!==a)a.value=r.margin_cm;if(document.activeElement!==b)b.value=r.half_cm;document.getElementById('tauto').checked=!!r.auto}
document.getElementById('tmf').onchange=function(){tset({margin_cm:+this.value})};
document.getElementById('thw').onchange=function(){tset({half_cm:+this.value})};
document.getElementById('tauto').onchange=function(){tset({auto:this.checked})};
post('/teacher',{},tshow);
document.getElementById('ownclr').onclick=function(){
  if(!confirm('ALLE eigenen Beispiele loeschen und die Lehrer-Werte auf Standard zuruecksetzen?\nEine Sicherung bleibt als lidar_own_alt.npz liegen. Danach neu trainieren (ohne "weitermachen").'))return;
  post('/own_clear',{},function(r){document.getElementById('own').textContent='Alle eigenen Beispiele geloescht \u00b7 Eigene Beispiele: 0 \u00b7 jetzt neu trainieren';post('/teacher',{},tshow);ask()})};
document.getElementById('undo').onclick=function(){post('/own_undo',{},function(r){document.getElementById('own').textContent='letztes Beispiel entfernt \u00b7 Eigene Beispiele: '+r.own;ask()})};
document.getElementById('train').onclick=function(){post('/train',{scenes:+document.getElementById('n').value,epochs:+document.getElementById('ep').value,cont:document.getElementById('cont').checked},function(r){
  if(r.started)poll();else document.getElementById('st').textContent=r.message||'nicht gestartet'})};
document.getElementById('stop').onclick=function(){post('/stop',{},function(){})};
var hc=document.getElementById('hc').getContext('2d');
function hist(h){hc.fillStyle='#05080b';hc.fillRect(0,0,300,110);if(!h.length)return;
  function line(key,col,max){hc.strokeStyle=col;hc.beginPath();h.forEach(function(p,i){var x=i/Math.max(1,h.length-1)*290+5,y=105-Math.min(1,p[key]/max)*100;i?hc.lineTo(x,y):hc.moveTo(x,y)});hc.stroke();}
  line('loss','#f85149',Math.max.apply(null,h.map(function(p){return p.loss})));line('val_accuracy','#58a6ff',1);line('accuracy','#3fb950',1);}
function poll(){var x=new XMLHttpRequest();x.open('GET','/status');x.onload=function(){var s=JSON.parse(x.responseText);
  document.getElementById('st').textContent=s.phase+' '+(s.epochs?s.epoch+'/'+s.epochs:'')+'\n'+s.message+(s.running?'':'\nLehrer: '+s.teacher);hist(s.history||[]);
  if(s.running)setTimeout(poll,800);else if(s.phase=='Fertig')ask();};x.send();}

// ---------------- Live-Radar (nur lesen) ----------------
var ws=null,live=false,frozen=false,calF=0,mirror=false,lastScan=null,inflight=false,lastSend=0,scanN=0,calBuf=null,RC=document.getElementById('rc').getContext('2d');
try{calF=+localStorage.getItem('calF')||0;mirror=localStorage.getItem('mir')=='1';}catch(e){}
document.getElementById('mir').checked=mirror;
function parseScan(data){
  try{var str=String(data),tab=str.lastIndexOf('\t');if(tab>0)str=str.substring(0,tab).trim();
    var last=Math.max(str.lastIndexOf(']'),str.lastIndexOf('}'));if(last>0&&last<str.length-1)str=str.substring(0,last+1);
    var o=JSON.parse(str);
    if(Array.isArray(o)&&o.length>0&&o[0].angle!==undefined&&o[0].distance!==undefined)return o;
    if(o.scan)return o.scan;
    if(o.distances)return o.distances.map(function(d,i){return {angle:i,distance:d}});
  }catch(e){}
  return null;
}
function toRanges(scan){            // Radar (mm, Winkel links herum) -> 360 Werte in m, 0 = vorn, im Uhrzeigersinn
  var r=new Array(360).fill(null);
  scan.forEach(function(p){if(!(p.distance>20))return;
    var cw=mirror?(p.angle-calF):(calF-p.angle),i=((Math.round(cw)%360)+360)%360,m=p.distance/1000;
    if(r[i]===null||m<r[i])r[i]=m;});
  return r;
}
function drawRadar(rg){
  var SCR=72,cx=180,cy=180;RC.fillStyle='#05080b';RC.fillRect(0,0,360,360);
  RC.strokeStyle='#14202b';RC.lineWidth=1;[0.5,1,1.5,2,2.5].forEach(function(m){RC.beginPath();RC.arc(cx,cy,m*SCR,0,7);RC.stroke();});
  RC.fillStyle='rgba(230,237,243,0.22)';RC.fillRect(cx-BH*SCR,cy-BF*SCR,2*BH*SCR,(BF+BB)*SCR);
  RC.strokeStyle='#e6edf3';RC.strokeRect(cx-BH*SCR,cy-BF*SCR,2*BH*SCR,(BF+BB)*SCR);
  RC.fillStyle='#f85149';RC.fillRect(cx-BH*SCR,cy-BF*SCR,2*BH*SCR,3);
  RC.fillStyle='#3fb950';
  if(rg)for(var i=0;i<360;i++){if(rg[i]===null)continue;var a=i*Math.PI/180;
    RC.fillRect(cx+rg[i]*Math.sin(a)*SCR-1,cy-rg[i]*Math.cos(a)*SCR-1,3,3);}
  RC.strokeStyle='#58a6ff';RC.lineWidth=1.5;RC.beginPath();RC.arc(cx,cy,0.75*SCR,0,7);RC.stroke();RC.lineWidth=1;
}
function setFrozen(f){frozen=f;if(f&&typeof setArmed==='function'&&armed)setArmed(false,'Live-Bild eingefroren');var b=document.getElementById('frz');b.textContent=f?'Live fortsetzen':'Einfrieren';b.className=f?'on':'';if(f&&typeof later==='function')later();}
function freeze(){if(live&&!frozen)setFrozen(true)}
function liveStatus(t){document.getElementById('lst').textContent=t}
document.getElementById('wsb').onclick=function(){
  if(ws){ws.close();return}
  var url=document.getElementById('wsu').value;liveStatus('verbinde ...');
  try{ws=new WebSocket(url)}catch(e){liveStatus('Adresse ungueltig');ws=null;return}
  ws.onopen=function(){live=true;scanN=0;memReset();document.getElementById('wsb').textContent='Trennen';document.getElementById('frz').disabled=false;liveStatus('verbunden')};
  ws.onclose=function(){live=false;ws=null;setFrozen(false);document.getElementById('wsb').textContent='Verbinden';document.getElementById('frz').disabled=true;liveStatus('getrennt')};
  ws.onerror=function(){liveStatus('Fehler - Adresse/Netz pruefen')};
  ws.onmessage=function(ev){
    var scan=parseScan(ev.data);if(!scan||scan.length<=5)return;
    lastScan=scan;scanN++;liveStatus(scan.length+' Punkte | #'+scanN+(frozen?' | eingefroren':''));
    if(calBuf){calBuf.push(scan);if(calBuf.length>=15)finishCal();return}
    var rg=toRanges(scan);mapSend(rg);                      // Karte bekommt jeden Scan, auch wenn das Bild eingefroren ist
    if(frozen)return;
    drawRadar(rg);
    var now=Date.now();if(inflight||now-lastSend<200)return;
    inflight=true;lastSend=now;
    var m=memOf('B');
    post('/scan',{ranges:rg,goal:goal,rev:m.rev,avoid:m.avoid},function(r){inflight=false;if(frozen||r.img===undefined)return;
      img=Uint8Array.from(r.img);setChosen(null);applyPred(r);memUpdate(r);
      netCmd=r.error?null:{kind:r.use_kind,angle:r.use_angle,free:r.use_free,note:r.use_note||'',time:Date.now()};
      if(netCmd){if(!netCmd.free&&netCmd.kind!=='stopp'){if(!blockedSince)blockedSince=Date.now();
          if(Date.now()-blockedSince>1500&&r.plain_kind==='vor'){netCmd={kind:'vor',angle:r.plain,free:true,note:'Netz seit 1,5 s blockiert -> Lehrer (ohne Haken)',time:Date.now()}}}
        else blockedSince=0}});
  };
};
document.getElementById('frz').onclick=function(){setFrozen(!frozen)};
document.getElementById('mir').onchange=function(){mirror=this.checked;try{localStorage.setItem('mir',mirror?'1':'0')}catch(e){};if(lastScan)drawRadar(toRanges(lastScan))};
document.getElementById('cal').onclick=function(){
  if(!live){document.getElementById('cals').textContent='erst verbinden';return}
  document.getElementById('cals').textContent='Gegenstand ca. 40 cm vor das Auto stellen, nicht bewegen ...';calBuf=[];
};
function finishCal(){
  var buf=calBuf,sx=0,sy=0,ds=[],angs=[];calBuf=null;
  buf.forEach(function(sc){var best=null;sc.forEach(function(p){if(p.distance>100&&p.distance<1500&&(!best||p.distance<best.distance))best=p});
    if(!best)return;
    var cx=0,cy=0,n=0;                     // Mitte des Gegenstands: Punkte nahe am naechsten, nicht weiter als 20 Grad entfernt
    sc.forEach(function(p){var d=Math.abs(((p.angle-best.angle+540)%360)-180);
      if(d<=20&&p.distance>100&&p.distance<=best.distance+60){var a=p.angle*Math.PI/180;cx+=Math.cos(a);cy+=Math.sin(a);n++;}});
    var m=((Math.atan2(cy,cx)*180/Math.PI)+360)%360;
    angs.push(m);ds.push(best.distance);sx+=Math.cos(m*Math.PI/180);sy+=Math.sin(m*Math.PI/180);});
  var out=document.getElementById('cals');
  if(angs.length<10){out.textContent='kein Gegenstand gefunden (100-1500 mm)';return}
  var m=((Math.atan2(sy,sx)*180/Math.PI)+360)%360,spread=0;
  angs.forEach(function(a){var d=Math.abs(((a-m+540)%360)-180);spread=Math.max(spread,d)});
  if(spread>10){out.textContent='nicht eindeutig (streut '+Math.round(spread)+'\u00b0) - nur ein Gegenstand, ruhig halten';return}
  ds.sort(function(a,b){return a-b});
  calF=Math.round(m);try{localStorage.setItem('calF',String(calF))}catch(e){}
  out.textContent='Front = '+calF+'\u00b0 (Gegenstand bei '+Math.round(ds[ds.length>>1]/10)+' cm). Stimmt rechts/links? Sonst Haken setzen.';
  if(lastScan)drawRadar(toRanges(lastScan));
}


// ---- Haken im Live-Betrieb: "kommt nicht weiter" wird aus der Karten-Position erkannt (nicht vom Netz geraten)
var HK_STILL_S=1.5,HK_STILL_M=0.03,HK_PEND_S=9,HK_PEND_DIAG=0.7,HK_FREE_M=1.0,HK_MAX_S=60;
var hook=false,hookWhy='',hookAvoid=0,hookT=0,hookP=null,posH=[],gasH=[],lastBack=false,lastBackKind='',lastBackT=0,lastBackEnd=0,lastFwd=0,lastKind='';
function hkNow(){return Date.now()}
function noteGas(on){var n=hkNow();gasH.push([n,on?1:0]);while(gasH.length&&gasH[0][0]<n-15000)gasH.shift()}
function notePose(st){var n=hkNow();
  if(!st||!st.pose||st.q<0.35){posH=[];return}
  posH.push([n,st.pose[0],st.pose[1]]);while(posH.length&&posH[0][0]<n-15000)posH.shift()}
function gasFrac(sec){var n=hkNow(),a=0,b=0;
  if(!gasH.length||gasH[0][0]>n-sec*900)return -1;                  // Auto war nicht lange genug am Fahren (Lenken AN)
  gasH.forEach(function(g){if(g[0]>=n-sec*1000){b++;a+=g[1]}});return b?a/b:-1}
function hookOn(why){hook=true;hookWhy=why;hookT=hkNow();var p=posH[posH.length-1];hookP=p?[p[1],p[2]]:null;
  hookAvoid=(lastBackKind&&hkNow()-lastBackT<30000)?(lastBackKind=='zl'?-1:1):(Math.abs(lastFwd)>=10?(lastFwd<0?-1:1):0);
  syncMem()}
function hookOff(){if(!hook&&!posH.length)return;hook=false;hookWhy='';hookAvoid=0;hookP=null;posH=[];gasH=[];syncMem()}
function syncMem(){liveRev=hook?1:0;liveAvoid=hook?hookAvoid:0;if(typeof refresh==='function')refresh()}
function hookText(){
  if(!armed&&!hook)return 'Haken: aus (wird nur bei "Lenken: AN" und aktiver Karte erkannt)';
  if(!hook)return 'Haken: aus \u2013 das Auto kommt voran';
  var d=(hookP&&posH.length)?Math.hypot(posH[posH.length-1][1]-hookP[0],posH[posH.length-1][2]-hookP[1]):0;
  return 'Haken AN ('+hookWhy+', seit '+Math.round((hkNow()-hookT)/1000)+' s, '+(hookAvoid?(hookAvoid<0?'links':'rechts')+' wird vermieden':'keine Seite')+') \u2013 aus nach '+HK_FREE_M.toFixed(1)+' m Entfernung, jetzt '+d.toFixed(2)+' m'}
function checkProgress(){
  var n=hkNow();
  if(!armed){if(hook)hookOff();return}
  if(!posH.length)return;
  var cur=posH[posH.length-1];
  if(hook){
    var d=hookP?Math.hypot(cur[1]-hookP[0],cur[2]-hookP[1]):0;
    var still=false;                                                 // nach dem Zurueckfahren steht das Auto: alter Haken darf nicht festhalten
    if(!lastBack&&lastBackEnd>hookT&&n-lastBackEnd>2500){var o2=posH.filter(function(p){return p[0]>=n-2500});
      if(o2.length>=3&&o2[0][0]<=n-2200&&Math.hypot(cur[1]-o2[0][1],cur[2]-o2[0][2])<0.05)still=true}
    if(d>=HK_FREE_M||n-hookT>HK_MAX_S*1000||still)hookOff();else if(typeof refresh==='function')refresh();
    return}
  var g=gasFrac(HK_STILL_S);
  if(g>=0.8){var o=posH.filter(function(p){return p[0]>=n-HK_STILL_S*1000});
    if(o.length>=3&&o[0][0]<=n-HK_STILL_S*900&&Math.hypot(cur[1]-o[0][1],cur[2]-o[0][2])<HK_STILL_M){hookOn('Stillstand');return}}
  g=gasFrac(HK_PEND_S);
  if(g>=0.7&&posH[0][0]<=n-HK_PEND_S*900){
    var x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;posH.forEach(function(p){if(p[0]>=n-HK_PEND_S*1000){x0=Math.min(x0,p[1]);x1=Math.max(x1,p[1]);y0=Math.min(y0,p[2]);y1=Math.max(y1,p[2])}});
    if(Math.hypot(x1-x0,y1-y0)<HK_PEND_DIAG)hookOn('Pendeln')}
}
function memReset(){lastBack=false;lastBackKind='';lastFwd=0;hook=false;hookWhy='';hookAvoid=0;hookP=null;posH=[];gasH=[];liveRev=0;liveAvoid=0}
function memUpdate(r){
  if(r.error)return;
  var back=(r.kind=='zl'||r.kind=='zr'||r.kind=='zg');
  if(r.kind=='zl'||r.kind=='zr'){lastBackKind=r.kind;lastBackT=hkNow()}
  else if(r.kind=='vor')lastFwd=r.angle;
  if(lastBack&&!back&&hook){hookAvoid=(lastBackKind=='zl')?-1:1;syncMem()}   // Rueckwaertsfahrt beendet: naechstes Mal andere Seite
  if(lastBack&&!back)lastBackEnd=hkNow();
  lastBack=back;
}
// ---------------- Auto lenken (sendet nur bei "Lenken: AN") ----------------
var blockedSince=0,mws=null,armed=false,netCmd=null,smS=0,MID=['ml','mr','mang','moff','msm','mcs'];
function mnum(id,d){var v=parseFloat(document.getElementById(id).value);return isFinite(v)?v:d}
function mclamp(v,a,b){return Math.max(a,Math.min(b,v))}
try{MID.forEach(function(i){var v=localStorage.getItem('m_'+i);if(v!==null)document.getElementById(i).value=v});}catch(e){}
MID.forEach(function(i){document.getElementById(i).onchange=function(){try{localStorage.setItem('m_'+i,this.value)}catch(e){}}});
function mstat(t){document.getElementById('mst').textContent=t}
function msend(t,s){if(mws&&mws.readyState===1)mws.send(JSON.stringify({throttle:t,servoPosition:s}))}
function setArmed(on,why){
  var was=armed;armed=on&&!!mws&&mws.readyState===1&&live&&!frozen;
  if(on&&!armed){document.getElementById('mout').textContent='Lenken nicht moeglich: '+(!mws?'Auto-Verbindung fehlt':(!live?'Live-Radar nicht verbunden':'Live-Bild eingefroren'));}
  if(was&&!armed){msend(0,0);document.getElementById('mout').textContent='Lenken AUS'+(why?' ('+why+')':'')+' - 0/0 gesendet';}
  if(!armed)hookOff();
  smS=0;var b=document.getElementById('mgo');b.textContent=armed?'Lenken: AN':'Lenken: AUS';b.className=armed?'on':'';
}
function mtick(){
  if(!armed)return;
  if(!live||frozen||!mws||mws.readyState!==1){setArmed(false,'Radar/Auto getrennt');return}
  var t=0,target=0,txt;
  if(!netCmd||Date.now()-netCmd.time>700){txt='kein frisches Netz-Ergebnis - Stopp';}
  else if(netCmd.kind==='zl'||netCmd.kind==='zr'){      // rueckwaerts: Front soll zur Seite schwenken -> Servo zur Gegenseite
    var left=netCmd.kind==='zl',rv=mclamp(mnum('mrev',0),0,60),cs=mclamp(mnum('mcs',100),0,100)/100;
    target=(left?mnum('mr',160):mnum('ml',-160))*cs+mnum('moff',0);
    t=(netCmd.free&&rv>0)?-rv:0;
    txt='Netz: zurueck nach hinten '+(left?'rechts':'links')+' (Front schwenkt '+(left?'links':'rechts')+')'+(rv>0&&!netCmd.free?' | hinten nicht frei - kein Gas':'');
  }
  else if(netCmd.kind==='zg'){                          // rueckwaerts gerade: Lenkung mittig
    var rv2=mclamp(mnum('mrev',0),0,60);
    target=mnum('moff',0);
    t=(netCmd.free&&rv2>0)?-rv2:0;
    txt='Netz: zurueck gerade'+(rv2>0&&!netCmd.free?' | hinten nicht frei - kein Gas':'');
  }
  else if(netCmd.kind!=='vor'){txt='Netz sagt Stopp';}
  else{
    var L=mnum('ml',-160),R=mnum('mr',160),A=mclamp(mnum('mang',50),10,90),f=mclamp(netCmd.angle/A,-1,1);
    target=(f>=0?f*R:-f*L)+mnum('moff',0);
    var g=mclamp(mnum('mgas',0),0,100);
    t=(netCmd.free&&g>0)?g:0;
    txt='Netz '+netCmd.angle+'\u00b0'+(g>0&&!t?' | Richtung nicht frei - kein Gas':'');
  }
  var a=mclamp(mnum('msm',0.5),0,0.9);smS=a*smS+(1-a)*target;
  if(t<0&&Math.abs(smS-target)>40){t=0;txt+=' | Lenkung noch nicht eingeschlagen';}   // erst gegenlenken, dann rueckwaerts
  if(netCmd&&netCmd.note)txt+=' | '+netCmd.note;
  var s=Math.round(mclamp(smS,-255,255));
  noteGas(t!==0);
  msend(t,s);
  document.getElementById('mout').textContent='Sendet: Gas '+t+' | Lenkung '+s+'  ('+txt+')';
}
setInterval(mtick,100);
document.getElementById('mwb').onclick=function(){
  if(mws){mws.close();return}
  var url=document.getElementById('mwu').value;mstat('verbinde ...');
  try{mws=new WebSocket(url)}catch(e){mstat('Adresse ungueltig');mws=null;return}
  mws.onopen=function(){document.getElementById('mwb').textContent='Trennen';document.getElementById('mgo').disabled=false;mstat('verbunden - es wird noch nichts gesendet')};
  mws.onclose=function(){armed=false;mws=null;setArmed(false);document.getElementById('mwb').textContent='Verbinden';document.getElementById('mgo').disabled=true;mstat('getrennt')};
  mws.onerror=function(){mstat('Fehler - Adresse/Netz pruefen')};
};
document.getElementById('mgo').onclick=function(){setArmed(!armed,'von dir')};
function notaus(){var w=armed;armed=false;setArmed(false);msend(0,0);msend(0,0);document.getElementById('mout').textContent='NOT-AUS - 0/0 gesendet';var b=document.getElementById('mgo');b.textContent='Lenken: AUS';b.className=''}
document.getElementById('mnot').onclick=notaus;
document.addEventListener('keydown',function(e){if(e.key===' '&&e.target.tagName!=='INPUT'){e.preventDefault();notaus()}});
document.addEventListener('visibilitychange',function(){if(document.hidden)setArmed(false,'Fenster verdeckt')});
window.addEventListener('blur',function(){setArmed(false,'Fenster nicht aktiv')});
window.addEventListener('beforeunload',function(){if(armed)msend(0,0)});


// ---------------- Karte & Ortung (laeuft auf dem Server in eigenem Thread, nie im Weg des Lenkens) ----------------
var mapPend=false,lastMapSend=0,mapSt=null,mapImg=null,mapRev=-1,mapRg=null;
var atlasRec=false;
function mapSend(rg){
  mapRg=rg;
  if((!document.getElementById('kon').checked&&!atlasRec)||mapPend||Date.now()-lastMapSend<120)return;
  lastMapSend=Date.now();mapPend=true;
  var x=new XMLHttpRequest();x.open('POST','/map_scan');x.timeout=2000;x.setRequestHeader('Content-Type','application/json');
  x.onloadend=function(){mapPend=false};x.send(JSON.stringify({ranges:rg}));
}
function mapCmd(c){var x=new XMLHttpRequest();x.open('POST','/map_cmd');x.setRequestHeader('Content-Type','application/json');x.send(JSON.stringify({cmd:c}))}
document.getElementById('kon').onchange=function(){mapCmd(this.checked?'on':'off')};
document.getElementById('kre').onclick=function(){mapCmd('reloc')};
function atlasCmd(c,cb){var x=new XMLHttpRequest();x.open('POST','/atlas_cmd');x.setRequestHeader('Content-Type','application/json');x.onload=function(){try{atlasShow(JSON.parse(x.responseText))}catch(e){}if(cb)cb()};x.send(JSON.stringify({cmd:c}))}
function atlasShow(a){atlasRec=!!a.rec;
  var b=document.getElementById('arec');b.innerHTML=a.rec?'&#9632; Aufnahme beenden':'&#9679; Aufnahme starten';b.style.color=a.rec?'#f85149':'';
  document.getElementById('abuild').disabled=a.rec||a.building||a.n<40;document.getElementById('arec').disabled=a.building;
  document.getElementById('astop').disabled=!a.building;document.getElementById('ause').disabled=!a.has_map||a.building;
  document.getElementById('aprog').style.width=Math.round((a.progress||0)*100)+'%';
  var i=a.info||{},t='<b>'+a.state+'</b>';
  if(i.kf)t+='<br><span class="g">'+i.kf+' Schl\u00fcsselbilder aus '+i.scans+' Scans \u00b7 Fahrt '+i.path+' m \u00b7 Schleifen '+i.loops+' (aussortiert '+i.dropped+') \u00b7 Widerspruch an den Schleifen '+i.gap_before+' \u2192 '+i.gap_after+' cm \u00b7 '+i.sec+' s'+((i.notes&&i.notes.length)?' \u00b7 '+i.notes.join('; '):'')+'</span>';
  if(a.frozen)t+='<br><span class="k">FESTE KARTE ist aktiv &ndash; sie wird nicht mehr ver\u00e4ndert.</span>';
  document.getElementById('ast').innerHTML=t}
function apoll(){var x=new XMLHttpRequest();x.open('GET','/atlas_state');x.timeout=1500;x.onload=function(){try{atlasShow(JSON.parse(x.responseText))}catch(e){}};x.send()}
document.getElementById('arec').onclick=function(){atlasCmd(atlasRec?'rec_off':'rec_on')};
document.getElementById('abuild').onclick=function(){atlasCmd('build')};
document.getElementById('astop').onclick=function(){atlasCmd('stop')};
document.getElementById('ause').onclick=function(){if(confirm('Feste Karte laden? Die Live-Karte wird dadurch ersetzt.'))atlasCmd('use')};
document.getElementById('astart').onclick=function(){mapCmd('start')};
document.getElementById('alive').onclick=function(){if(confirm('Zur Live-Karte wechseln? Sie beginnt leer. Die feste Karte bleibt gespeichert.'))atlasCmd('live')};
setInterval(apoll,700);apoll();
document.getElementById('ksv').onclick=function(){mapCmd('save')};
document.getElementById('kld').onclick=function(){if(confirm('Gespeicherte Karte laden? Die aktuelle Karte wird ersetzt.'))mapCmd('load')};
document.getElementById('kcl').onclick=function(){if(confirm('Karte leeren und neu beginnen?'))mapCmd('clear')};
function kdraw(){
  var cvk=document.getElementById('kc'),k=cvk.getContext('2d');k.fillStyle='#05080b';k.fillRect(0,0,520,520);
  var st=mapSt;if(!st)return;
  var im=st.img,pz=st.pose,x0=-1.5,x1=1.5,y0=-1.5,y1=1.5;
  if(im){x0=Math.min(x0,im.x0);x1=Math.max(x1,im.x0+im.w*im.res);y1=Math.max(y1,im.ytop);y0=Math.min(y0,im.ytop-im.h*im.res)}
  if(pz){x0=Math.min(x0,pz[0]-0.6);x1=Math.max(x1,pz[0]+0.6);y0=Math.min(y0,pz[1]-0.6);y1=Math.max(y1,pz[1]+0.6)}
  var sc=Math.min(500/(x1-x0),500/(y1-y0)),ox=260-(x0+x1)/2*sc,oy=260+(y0+y1)/2*sc;
  function X(x){return ox+x*sc}function Y(y){return oy-y*sc}
  if(mapImg&&im){k.imageSmoothingEnabled=false;k.drawImage(mapImg,X(im.x0),Y(im.ytop),im.w*im.res*sc,im.h*im.res*sc)}
  if(st.trail.length>1){k.strokeStyle='#ffa657';k.lineWidth=1.5;k.beginPath();st.trail.forEach(function(p,i){i?k.lineTo(X(p[0]),Y(p[1])):k.moveTo(X(p[0]),Y(p[1]))});k.stroke()}
  if(pz){
    var th=pz[2]*Math.PI/180,s=Math.sin(th),c=Math.cos(th);
    if(mapRg){k.fillStyle='#58d6ff';for(var i=0;i<360;i++){var r=mapRg[i];if(r===null)continue;var a=i*Math.PI/180,f=r*Math.cos(a),rr=r*Math.sin(a);
      k.fillRect(X(pz[0]+f*s+rr*c)-1,Y(pz[1]+f*c-rr*s)-1,2,2)}}
    k.save();k.translate(X(pz[0]),Y(pz[1]));k.rotate(th);
    k.fillStyle='rgba(230,237,243,0.35)';k.fillRect(-BH*sc,-BF*sc,2*BH*sc,(BF+BB)*sc);
    k.strokeStyle='#e6edf3';k.strokeRect(-BH*sc,-BF*sc,2*BH*sc,(BF+BB)*sc);k.fillStyle='#f85149';k.fillRect(-BH*sc,-BF*sc,2*BH*sc,3);k.restore();
  }
  k.strokeStyle='#8b949e';k.lineWidth=2;k.beginPath();k.moveTo(14,508);k.lineTo(14+sc,508);k.stroke();k.fillStyle='#8b949e';k.font='11px sans-serif';k.fillText('1 m',14,500);
}
function kpoll(){
  var x=new XMLHttpRequest();x.open('GET','/map_state');x.timeout=1500;
  x.onload=function(){try{mapSt=JSON.parse(x.responseText)}catch(e){return}
    var st=mapSt;notePose(st);checkProgress();
    if(st.img&&st.img.rev!==mapRev){mapRev=st.img.rev;var im=new Image();im.onload=function(){mapImg=im;kdraw()};im.src='/map.png?r='+mapRev}
    document.getElementById('kst').innerHTML=(st.frozen?'<span class="k">FESTE KARTE</span> ':'')+'<b>'+st.state+'</b>'+(st.pose?' &middot; x '+st.pose[0].toFixed(2)+' m, y '+st.pose[1].toFixed(2)+' m, '+st.pose[2].toFixed(0)+'&deg;':'')
      +'<br><span class="g">G&uuml;te '+Math.round(st.q*100)+' % &middot; '+st.hz.toFixed(1)+' Scans/s &middot; '+st.ms.toFixed(0)+' ms pro Scan &middot; Scans '+st.n+(st.saved?' &middot; Karte gespeichert vorhanden':'')+'</span>';
    kdraw();};
  x.send();
}
setInterval(kpoll,300);
// ---------------- Layout: jedes Panel frei verschiebbar (am Kopf ziehen), rastet buendig an Kanten ein, Breite ziehbar (Ecke unten rechts), wird gemerkt ----------------
(function(){
  var main=document.getElementById('pm'),KEY='lidar_layout2',SNAP=12,zTop=1;
  var panels=[].slice.call(main.children),G={};
  try{G=JSON.parse(localStorage.getItem(KEY)||'{}')||{}}catch(e){G={}}
  function save(){var o={};panels.forEach(function(p){o[p.dataset.id]={x:p.offsetLeft,y:p.offsetTop,w:p.offsetWidth,z:+p.style.zIndex||1}});
    try{localStorage.setItem(KEY,JSON.stringify(o))}catch(e){}}
  function fit(){var b=0;panels.forEach(function(p){b=Math.max(b,p.offsetTop+p.offsetHeight)});main.style.height=(b+40)+'px'}
  function place(p,x,y){p.style.left=Math.max(0,x)+'px';p.style.top=Math.max(0,y)+'px'}
  var fresh=[];
  panels.forEach(function(p){var g=G[p.dataset.id];
    if(g){p.style.width=Math.max(260,g.w||420)+'px';place(p,g.x,g.y);p.style.zIndex=g.z||1;zTop=Math.max(zTop,g.z||1)}else fresh.push(p)});
  function packFresh(){                   // neue Panels: in die kuerzeste Spalte setzen (nur beim ersten Mal, nachdem die Inhalte ihre Hoehe haben)
    var W=main.clientWidth||1200,cw=420+10,nc=Math.max(1,Math.floor(W/cw)),col=[];
    for(var c=0;c<nc;c++)col.push(0);
    panels.forEach(function(p){if(fresh.indexOf(p)<0){var c=Math.round(p.offsetLeft/cw);if(c>=0&&c<nc)col[c]=Math.max(col[c],p.offsetTop+p.offsetHeight+10)}});
    fresh.forEach(function(p){var c=col.indexOf(Math.min.apply(null,col));p.style.width='420px';place(p,c*cw,col[c]);col[c]+=p.offsetHeight+10});
    fit();save();
  }
  if(fresh.length){fresh.forEach(function(p){p.style.visibility='hidden'});
    setTimeout(function(){packFresh();fresh.forEach(function(p){p.style.visibility=''})},900)}
  fit();
  function snap(p,x,y){
    var w=p.offsetWidth,h=p.offsetHeight,MW=main.clientWidth,bx=null,by=null,dx=SNAP+1,dy=SNAP+1;
    function tx(v){var d=Math.abs(v-x);if(d<dx){dx=d;bx=v}}
    function ty(v){var d=Math.abs(v-y);if(d<dy){dy=d;by=v}}
    tx(0);tx(MW-w);ty(0);
    panels.forEach(function(o){if(o===p)return;
      var ol=o.offsetLeft,ot=o.offsetTop,or=ol+o.offsetWidth,ob=ot+o.offsetHeight;
      var vov=y<ob+SNAP&&y+h>ot-SNAP,hov=x<or+SNAP&&x+w>ol-SNAP;
      if(vov){tx(or);tx(ol-w)}            // links/rechts buendig daneben
      tx(ol);tx(or-w);                    // Kanten buendig ausrichten
      if(hov){ty(ob);ty(ot-h)}            // buendig darunter/darueber
      ty(ot);ty(ob-h);
    });
    return [bx===null?x:bx,by===null?y:by];
  }
  panels.forEach(function(p){
    var h=p.querySelector('.ph'),st=null;
    p.addEventListener('pointerdown',function(){p.style.zIndex=++zTop});
    h.addEventListener('pointerdown',function(e){
      if(e.target.closest('button,input,select'))return;
      st={px:e.clientX,py:e.clientY,x:p.offsetLeft,y:p.offsetTop};h.setPointerCapture(e.pointerId);p.classList.add('drag');e.preventDefault()});
    h.addEventListener('pointermove',function(e){if(!st)return;
      var x=Math.max(0,st.x+e.clientX-st.px),y=Math.max(0,st.y+e.clientY-st.py);
      if(!e.altKey){var q=snap(p,x,y);x=q[0];y=q[1]}   // Alt gedrueckt = ohne Einrasten
      place(p,x,y);fit()});
    function end(){if(!st)return;st=null;p.classList.remove('drag');fit();save()}
    h.addEventListener('pointerup',end);h.addEventListener('pointercancel',end);
  });
  if(window.ResizeObserver){var t=null;new ResizeObserver(function(){fit();clearTimeout(t);t=setTimeout(save,400)}).observe(main);panels.forEach(function(p){new ResizeObserver(function(){fit();clearTimeout(t);t=setTimeout(save,400)}).observe(p)})}
  document.getElementById('lay0').onclick=function(){try{localStorage.removeItem(KEY)}catch(e){};location.reload()};
})();
// ---------------- Eingaben merken (Lenken selbst startet immer AUS) ----------------
['wsu','mwu','mgas','mrev','n','ep','cont','kon'].forEach(function(id){
  var e=document.getElementById(id),k='f_'+id;if(!e)return;
  try{var v=localStorage.getItem(k);if(v!==null){if(e.type==='checkbox')e.checked=(v==='1');else e.value=v}}catch(_){}
  function sv(){try{localStorage.setItem(k,e.type==='checkbox'?(e.checked?'1':'0'):e.value)}catch(_){}}
  e.addEventListener('change',sv);e.addEventListener('input',sv);
});
mapCmd(document.getElementById('kon').checked?'on':'off');
drawRadar(null);
draw();bars();ask();poll();
</script></html>"""



# ----------------------------------------------------------------- Karte + Ortung (unabhaengig vom Lenken)
MAP_PATH = os.path.join(HERE, "lidar_map.npz")


def _png_rgb(a):
    """(h, w, 3) uint8 -> PNG-Bytes (ohne zusaetzliche Pakete)."""
    import struct
    import zlib
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def _blur1(a):
    p = np.pad(a, ((0, 0), (2, 2)))
    return (p[:, :-4] + 4 * p[:, 1:-3] + 6 * p[:, 2:-2] + 4 * p[:, 3:-1] + p[:, 4:]) / 16.0


def _blur(a):
    return _blur1(_blur1(a).T).T


class Mapper:
    """Karte (Belegungsraster, 5 cm) + Ortung per Scan-Matching. Laeuft in einem eigenen Thread und
    bekommt nur den jeweils neuesten Scan: er kann das Lenken nie bremsen, hoechstens selbst nachhinken."""
    RES = 0.05
    MAXR = 8.0

    def __init__(self):
        self.lock = threading.Lock()
        self.ev = threading.Event()
        self.latest = None
        self.on = True
        self.cmds = []
        self.reset()
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- Zustand
    def reset(self):
        with self.lock:
            n = 240
            self.ox = self.oy = -n * self.RES / 2
            self.H = np.zeros((n, n), np.float32)           # Treffer (0..6)
            self.F = np.zeros((n, n), bool)                 # schon als frei gesehen
            self.Lf = np.zeros((n, n), np.float32)          # scharfes Feld (fein)
            self.Lc = np.zeros((n, n), np.float32)          # weiches Feld (grob / global)
            self.pose = None
            self.frozen = False                             # True: feste Karte, wird nie veraendert
            self.state = "wartet auf Scans"
            self.q, self.rev, self.nscan, self.lost = 0.0, 0, 0, 0
            self.ms, self.hz, self.ambig = 0.0, 0.0, False
            self.trail = []
            self._png, self._png_rev, self._png_t, self._geo = None, -1, 0.0, None
            self._tick = []

    def feed(self, ranges):
        self.latest = ranges
        self.ev.set()

    def command(self, cmd):
        with self.lock:
            self.cmds.append(cmd)
        self.ev.set()

    # ---- Geometrie
    @staticmethod
    def _world(pf, pr, x, y, th):
        s, c = np.sin(th), np.cos(th)
        return x + pf * s + pr * c, y + pf * c - pr * s

    def _points(self, ranges):
        if ranges is None or len(ranges) != 360:
            return None
        rg = np.array([np.inf if v is None else v for v in ranges], float)
        ok = np.isfinite(rg) & (rg > 0.12) & (rg < self.MAXR)
        pf, pr = rg[ok] * DIR[ok, 0], rg[ok] * DIR[ok, 1]
        keep = ~in_body(pf, pr, 0.05)
        return pf[keep], pr[keep]

    def _score(self, L, ox, oy, pf, pr, X, Y, T):
        out = np.empty(len(X))
        ny, nx = L.shape
        for i in range(0, len(X), 3000):
            sl = slice(i, i + 3000)
            wx, wy = self._world(pf[None], pr[None], X[sl, None], Y[sl, None], T[sl, None])
            ix = np.floor((wx - ox) / self.RES).astype(np.int32)
            iy = np.floor((wy - oy) / self.RES).astype(np.int32)
            inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            v = np.where(inb, L[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], 0.0)
            out[sl] = v.mean(1)
        return out

    def _search(self, L, ox, oy, pf, pr, p, rx, rth, sx, sth):
        d = np.arange(-rx, rx + 1e-9, sx)
        a = np.arange(-rth, rth + 1e-9, sth)
        DX, DY, DT = [m.ravel() for m in np.meshgrid(d, d, a, indexing="ij")]
        sc = self._score(L, ox, oy, pf, pr, p[0] + DX, p[1] + DY, p[2] + DT)
        sc = sc - 0.02 * (DX ** 2 + DY ** 2) / max(rx * rx, 1e-9)         # bei Gleichstand: kleine Bewegung bevorzugen
        k = int(np.argmax(sc))
        return (p[0] + DX[k], p[1] + DY[k], p[2] + DT[k]), float(sc[k])

    def _refine(self, maps, pf, pr, p, rx, rth):
        Lf, Lc, ox, oy = maps
        p, _ = self._search(Lc, ox, oy, pf, pr, p, rx, rth, 0.04, np.deg2rad(2.0))
        p, _ = self._search(Lf, ox, oy, pf, pr, p, 0.04, np.deg2rad(2.4), 0.01, np.deg2rad(0.6))
        return p, self._inliers(Lf, ox, oy, pf, pr, p)

    def _inliers(self, L, ox, oy, pf, pr, p):
        ny, nx = L.shape
        wx, wy = self._world(pf, pr, p[0], p[1], p[2])
        ix = np.floor((wx - ox) / self.RES).astype(int)
        iy = np.floor((wy - oy) / self.RES).astype(int)
        inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        v = np.where(inb, L[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], 0.0)
        return float((v > 0.25).mean())

    def _reloc(self, maps, H, pf, pr):
        """Globale Suche ueber die ganze Karte: wo muss das Auto stehen, damit der Scan passt?"""
        Lf, Lc, ox, oy = maps
        yy, xx = np.nonzero(H > 0.5)
        if not len(xx):
            return None, 0.0, False
        x0, x1 = ox + xx.min() * self.RES - 0.3, ox + (xx.max() + 1) * self.RES + 0.3
        y0, y1 = oy + yy.min() * self.RES - 0.3, oy + (yy.max() + 1) * self.RES + 0.3
        gx, gy = np.arange(x0, x1, 0.20), np.arange(y0, y1, 0.20)
        ga = np.deg2rad(np.arange(0, 360, 4))
        GX, GY, GA = [m.ravel() for m in np.meshgrid(gx, gy, ga, indexing="ij")]
        sub = slice(None, None, 3)
        sc = self._score(Lc, ox, oy, pf[sub], pr[sub], GX, GY, GA)
        order = np.argsort(-sc)[:400]
        cands = []
        for k in order:                                           # beste Kandidaten, nicht alle nebeneinander
            if all(np.hypot(GX[k] - c[0], GY[k] - c[1]) > 0.35 or abs(wrap(np.rad2deg(GA[k] - c[2]))) > 25 for c in cands):
                cands.append((GX[k], GY[k], GA[k]))
            if len(cands) >= 5:
                break
        res = []
        for c in cands:
            p, q = self._refine(maps, pf, pr, c, 0.25, np.deg2rad(8))
            res.append((q, p))
        res.sort(key=lambda t: -t[0])
        if not res:
            return None, 0.0, False
        amb = len(res) > 1 and res[1][0] > res[0][0] - 0.05 and (
            np.hypot(res[0][1][0] - res[1][1][0], res[0][1][1] - res[1][1][1]) > 0.3)
        return res[0][1], res[0][0], bool(amb)

    # ---- Karte fuehren
    def _grow(self, ix, iy):
        ny, nx = self.H.shape
        l = max(0, 12 - int(ix.min()))
        r = max(0, int(ix.max()) - (nx - 13))
        d = max(0, 12 - int(iy.min()))
        u = max(0, int(iy.max()) - (ny - 13))
        if not (l or r or d or u):
            return
        l, r, d, u = [(v + 60) if v else 0 for v in (l, r, d, u)]
        pad = ((d, u), (l, r))
        self.H, self.F = np.pad(self.H, pad), np.pad(self.F, pad)
        self.Lf, self.Lc = np.pad(self.Lf, pad), np.pad(self.Lc, pad)
        self.ox -= l * self.RES
        self.oy -= d * self.RES

    def _update(self, pf, pr, p):
        d = np.hypot(pf, pr)
        wx, wy = self._world(pf, pr, p[0], p[1], p[2])
        t = np.arange(0.15, self.MAXR, self.RES)
        m = t[None, :] < (d - 0.06)[:, None]
        fx, fy = self._world((pf / d)[:, None] * t[None], (pr / d)[:, None] * t[None], p[0], p[1], p[2])
        fx, fy = fx[m], fy[m]
        with self.lock:
            ax, ay = np.concatenate([wx, fx]), np.concatenate([wy, fy])
            self._grow(np.floor((ax - self.ox) / self.RES).astype(int), np.floor((ay - self.oy) / self.RES).astype(int))
            ix, iy = np.floor((wx - self.ox) / self.RES).astype(int), np.floor((wy - self.oy) / self.RES).astype(int)
            jx, jy = np.floor((fx - self.ox) / self.RES).astype(int), np.floor((fy - self.oy) / self.RES).astype(int)
            self.H[jy, jx] = np.maximum(self.H[jy, jx] - 0.22, 0)
            self.F[jy, jx] = True
            self.H[iy, ix] = np.minimum(self.H[iy, ix] + 1.0, 5.0)
            ny, nx = self.H.shape
            cx, cy = np.concatenate([ix, jx]), np.concatenate([iy, jy])
            r0, r1 = max(cy.min() - 8, 0), min(cy.max() + 9, ny)
            c0, c1 = max(cx.min() - 8, 0), min(cx.max() + 9, nx)
            e0, e1, f0, f1 = max(r0 - 6, 0), min(r1 + 6, ny), max(c0 - 6, 0), min(c1 + 6, nx)
            occ = np.clip(self.H[e0:e1, f0:f1], 0, 3) / 3.0
            b1 = _blur(occ)
            b3 = _blur(_blur(b1))
            sl = (slice(r0 - e0, r1 - e0), slice(c0 - f0, c1 - f0))
            self.Lf[r0:r1, c0:c1] = np.clip(b1 * 2.5, 0, 1)[sl]
            self.Lc[r0:r1, c0:c1] = np.clip(b3 * 4.0, 0, 1)[sl]
            self.rev += 1

    def _rebuild(self):
        occ = np.clip(self.H, 0, 3) / 3.0
        b1 = _blur(occ)
        self.Lf = np.clip(b1 * 2.5, 0, 1).astype(np.float32)
        self.Lc = np.clip(_blur(_blur(b1)) * 4.0, 0, 1).astype(np.float32)

    # ---- Befehle
    def _do(self, cmd):
        if cmd == "clear":
            self.reset()
        elif cmd == "reloc":
            self.pose, self.state, self.lost = None, "ortet neu ...", 0
        elif cmd == "start":                                        # Auto steht am (0|0) der Karte, z. B. an der Station
            self.pose, self.lost, self.state = (0.0, 0.0, 0.0), 0, "Start gesetzt"
        elif cmd == "on":
            self.on = True
        elif cmd == "off":
            self.on, self.state = False, "Karte pausiert"
        elif cmd == "atlas_use":
            try:
                d = np.load(ATLAS_PATH)
            except Exception as e:                                  # noqa: BLE001
                self.state = f"feste Karte nicht lesbar: {e}"
                return
            with self.lock:
                self.H, self.F = d["H"].astype(np.float32) / 40.0, d["F"].astype(bool)
                self.ox, self.oy = float(d["meta"][0]), float(d["meta"][1])
                self._rebuild()
                self.pose, self.trail, self.lost, self.frozen = None, [], 0, True
                self.rev += 1
                self.state = "feste Karte geladen - Position wird gesucht"
        elif cmd == "save" and self.frozen:
            self.state = "feste Karte: nichts zu speichern (sie bleibt unveraendert)"
        elif cmd == "load" and self.frozen:
            self.state = "feste Karte aktiv - erst \"Live-Karte\" waehlen"
        elif cmd == "save":
            with self.lock:
                if os.path.exists(MAP_PATH):
                    os.replace(MAP_PATH, MAP_PATH.replace(".npz", "_alt.npz"))
                np.savez_compressed(MAP_PATH, H=np.round(self.H * 40).astype(np.uint8), F=self.F,
                                    meta=np.array([self.ox, self.oy, self.RES]))
                self.state = "Karte gespeichert"
        elif cmd == "load":
            if not os.path.exists(MAP_PATH):
                self.state = "keine gespeicherte Karte da"
                return
            d = np.load(MAP_PATH)
            with self.lock:
                self.H, self.F = d["H"].astype(np.float32) / 40.0, d["F"].astype(bool)
                self.ox, self.oy = float(d["meta"][0]), float(d["meta"][1])
                self._rebuild()
                self.pose, self.trail, self.lost = None, [], 0
                self.rev += 1
                self.state = "Karte geladen - Position wird gesucht"

    # ---- Hauptschleife
    def _loop(self):
        while True:
            self.ev.wait()
            self.ev.clear()
            try:
                while True:
                    with self.lock:
                        cmd = self.cmds.pop(0) if self.cmds else None
                    if cmd is None:
                        break
                    self._do(cmd)
                rg, self.latest = self.latest, None
                if rg is not None and self.on:
                    t0 = time.time()
                    self.process(rg)
                    dt = time.time() - t0
                    self.ms = 0.8 * self.ms + 0.2 * dt * 1000
                    self._tick = [t for t in self._tick if t > t0 - 3.0] + [t0]
                    self.hz = len(self._tick) / 3.0
            except Exception as e:                              # noqa: BLE001
                self.state = f"Fehler: {e}"

    def process(self, ranges):
        pts = self._points(ranges)
        if pts is None or len(pts[0]) < 30:
            self.state = "zu wenige Punkte"
            return
        pf, pr = pts
        self.nscan += 1
        with self.lock:
            H, maps = self.H, (self.Lf, self.Lc, self.ox, self.oy)
        if self.pose is None:
            if not (H > 0.5).any() and not self.frozen:         # leere Karte: hier beginnt sie
                self.pose = (0.0, 0.0, 0.0)
                self._update(pf, pr, self.pose)
                self.q, self.state = 1.0, "Karte beginnt"
                return
            self.state = "ortet ..."
            p, q, amb = self._reloc(maps, H, pf, pr)
            self.ambig = amb
            if p is not None and q >= 0.5 and not amb:
                self.pose, self.q, self.lost, self.state = p, q, 0, "geortet"
            else:
                self.q = q
                self.state = "Position unklar - Auto bewegen" if amb else "Position nicht gefunden"
            return
        p, q = self._refine(maps, pf, pr, self.pose, 0.20, np.deg2rad(12))
        self.q = q
        if q < 0.25:
            self.lost += 1
            self.state = "unsicher"
            if self.lost >= 3:
                self.pose = None                                # naechster Scan: globale Suche
            return
        self.lost, self.pose = 0, p
        if self.state in ("unsicher", "geortet", "Karte beginnt", "ortet ...", "Start gesetzt") or self.state.startswith("Position"):
            self.state = "folgt"
        if q >= 0.35 and not self.frozen:
            self._update(pf, pr, p)
        if not self.trail or np.hypot(p[0] - self.trail[-1][0], p[1] - self.trail[-1][1]) > 0.05:
            self.trail = (self.trail + [(float(p[0]), float(p[1]))])[-500:]

    # ---- Ausgabe
    def snapshot(self):
        with self.lock:
            known = (self.H > 0.3) | self.F
            geo = None
            if known.any() and self.rev != self._png_rev and time.time() - self._png_t > 0.4:
                yy, xx = np.nonzero(known)
                r0, r1, c0, c1 = max(yy.min() - 10, 0), min(yy.max() + 11, known.shape[0]), max(xx.min() - 10, 0), min(xx.max() + 11, known.shape[1])
                i = np.clip((self.H[r0:r1, c0:c1] - 0.9) / 2.0, 0, 1)[..., None]   # einzelne Zufallstreffer werden nicht gezeichnet
                fr = self.F[r0:r1, c0:c1][..., None]
                rgb = np.where(fr, np.array([22, 32, 28]), np.array([6, 9, 12])) * (1 - i) + np.array([63, 185, 80]) * i
                self._png = _png_rgb(np.flipud(rgb).astype(np.uint8))
                self._geo = {"x0": self.ox + c0 * self.RES, "ytop": self.oy + r1 * self.RES, "w": int(c1 - c0), "h": int(r1 - r0), "res": self.RES}
                self._png_rev, self._png_t = self.rev, time.time()
            return {"state": self.state, "pose": None if self.pose is None else [float(self.pose[0]), float(self.pose[1]), float(np.rad2deg(self.pose[2]))],
                    "q": self.q, "ms": self.ms, "hz": self.hz, "n": self.nscan, "ambig": self.ambig, "on": self.on, "frozen": self.frozen,
                    "img": None if self._png is None else dict(self._geo, rev=self._png_rev),
                    "trail": [(round(a, 2), round(b, 2)) for a, b in self.trail[-300:]], "saved": os.path.exists(MAP_PATH)}

    def png(self):
        return self._png



# ----------------------------------------------------------------- Feste Karte (Aufnahme -> einmal bauen -> nur lesen)
REC_PATH = os.path.join(HERE, "lidar_rec.npz")          # Rohaufnahme der Fahrt (alle Scans)
ATLAS_PATH = os.path.join(HERE, "lidar_atlas.npz")      # fertige, feste Karte


def _wr(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rel(pi, pj):
    """Pose pj (x, y, th) im Rahmen von pi -> (vor/seitlich-Verschiebung, Drehung); th laeuft im Uhrzeigersinn ab Norden."""
    ai, aj = np.pi / 2 - pi[2], np.pi / 2 - pj[2]
    c, s = np.cos(ai), np.sin(ai)
    dx, dy = pj[0] - pi[0], pj[1] - pi[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, _wr(aj - ai)])


def _fields(H):
    b1 = _blur(np.clip(H, 0, 3) / 3.0)
    return np.clip(b1 * 2.5, 0, 1).astype(np.float32), np.clip(_blur(_blur(b1)) * 4.0, 0, 1).astype(np.float32)


class _Match:
    """Die Scan-Abgleich-Werkzeuge des Mappers, ohne dessen Thread und Karte."""
    RES, MAXR = Mapper.RES, Mapper.MAXR
    _world = staticmethod(Mapper._world)
    _points, _score, _search, _refine, _inliers = Mapper._points, Mapper._score, Mapper._search, Mapper._refine, Mapper._inliers


_M = _Match()


def _submap(kfs, idxs, poses):
    xs, ys = [], []
    for k in idxs:
        wx, wy = _M._world(kfs[k][0], kfs[k][1], *poses[k])
        xs.append(wx)
        ys.append(wy)
    ax, ay = np.concatenate(xs), np.concatenate(ys)
    ox, oy = ax.min() - 0.6, ay.min() - 0.6
    nx, ny = int((ax.max() - ox) / _M.RES) + 14, int((ay.max() - oy) / _M.RES) + 14
    H = np.zeros((ny, nx), np.float32)
    for wx, wy in zip(xs, ys):
        H[np.floor((wy - oy) / _M.RES).astype(int), np.floor((wx - ox) / _M.RES).astype(int)] += 1.0     # je Scan max. 1 je Zelle
    Lf, Lc = _fields(np.minimum(H, 5.0))
    return Lf, Lc, ox, oy


def _optimize(P0, edges):
    """Pose-Graph (nur numpy): P0 (n,3) = (x, y, a) mit a = pi/2 - th; edges = (i, j, z(3), sig_t, sig_a). Knoten 0 bleibt fest.
    Levenberg-Marquardt mit robuster Gewichtung (falsche Schleifen zaehlen weniger)."""
    n, E = len(P0), len(edges)
    I = np.array([e[0] for e in edges])
    J = np.array([e[1] for e in edges])
    Z = np.array([e[2] for e in edges])
    st = np.array([e[3] for e in edges])
    sa = np.array([e[4] for e in edges])
    FS = 2.0                                                      # ab ca. 2 Sigma wird ein Widerspruch weniger beachtet

    def resid(P):
        d = P[J, :2] - P[I, :2]
        c, s = np.cos(P[I, 2]), np.sin(P[I, 2])
        tx, ty = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        return np.stack([(tx - Z[:, 0]) / st, (ty - Z[:, 1]) / st, _wr(P[J, 2] - P[I, 2] - Z[:, 2]) / sa]), tx, ty, c, s

    def cost(r):
        z = (r / FS) ** 2
        return float(np.sum(2 * FS * FS * (np.sqrt(1 + z) - 1)))

    P = P0.copy()
    lam = 1e-3
    r, tx, ty, c, s = resid(P)
    cur = cost(r)
    cols = lambda k: slice(3 * (k - 1), 3 * (k - 1) + 3)           # noqa: E731
    for _ in range(40):
        # Normalgleichungen kantenweise aufbauen (kein grosses Jacobi-Feld im Speicher)
        N = 3 * (n - 1)
        A = np.zeros((N, N))
        g = np.zeros(N)
        for k in range(E):
            i, j = I[k], J[k]
            ci, si = c[k], s[k]
            idx = np.concatenate([np.arange(3 * (i - 1), 3 * i) if i >= 1 else np.array([], int),
                                  np.arange(3 * (j - 1), 3 * j) if j >= 1 else np.array([], int)])
            rows = (
                (np.array([-ci, -si, ty[k], ci, si, 0.0]), st[k], r[0, k]),
                (np.array([si, -ci, -tx[k], -si, ci, 0.0]), st[k], r[1, k]),
                (np.array([0.0, 0.0, -1.0, 0.0, 0.0, 1.0]), sa[k], r[2, k]),
            )
            sel = np.concatenate([np.arange(3) if i >= 1 else np.array([], int), np.arange(3, 6) if j >= 1 else np.array([], int)])
            for row, sg, rv in rows:
                jr = row[sel] / sg
                wq = 1.0 / np.sqrt(1 + (rv / FS) ** 2)
                A[np.ix_(idx, idx)] += wq * np.outer(jr, jr)
                g[idx] += wq * rv * jr
        step_ok = False
        for _ in range(8):
            try:
                dv = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            Pn = P.copy()
            Pn[1:] += dv.reshape(-1, 3)
            rn, txn, tyn, cn, sn = resid(Pn)
            cn_ = cost(rn)
            if cn_ < cur:
                P, r, tx, ty, c, s, cur, lam, step_ok = Pn, rn, txn, tyn, cn, sn, cn_, max(lam / 3, 1e-7), True
                break
            lam *= 4
        if not step_ok or np.max(np.abs(dv)) < 1e-5:
            break
    return P, np.sqrt((r ** 2).sum(0))


class Atlas:
    """Aufnahme einer Fahrt (alle Scans) und einmaliges Bauen einer festen Karte: Scans werden gemeinsam
    ausgerichtet, Schleifen (Orte, an die das Auto zurueckkommt) schliessen die Drift, danach wird die Karte
    eingefroren. Der Mapper benutzt sie nur noch zum Orten und aendert sie nie."""

    def __init__(self, mapper):
        self.mapper, self.lock = mapper, threading.Lock()
        self.rec, self.scans, self.state, self.progress, self.building, self.info = False, [], "keine Aufnahme", 0.0, False, {}
        self.stop = False
        try:
            d = np.load(REC_PATH)
            self.scans = [r for r in d["R"]]
            self.state = f"Aufnahme vorhanden: {len(self.scans)} Scans"
        except Exception:
            pass

    def add(self, ranges):
        if not self.rec or ranges is None or len(ranges) != 360:
            return
        with self.lock:
            if len(self.scans) < 12000:
                self.scans.append(np.array([np.nan if v is None else v for v in ranges], np.float32))
                self.state = f"Aufnahme laeuft: {len(self.scans)} Scans"

    def command(self, cmd):
        if cmd == "rec_on":
            if self.building:
                return
            with self.lock:
                self.scans, self.rec, self.info = [], True, {}
                self.state = "Aufnahme laeuft: 0 Scans"
        elif cmd == "rec_off":
            with self.lock:
                self.rec = False
                n = len(self.scans)
                if n:
                    np.savez_compressed(REC_PATH, R=np.array(self.scans, np.float32))
                self.state = f"Aufnahme beendet: {n} Scans gespeichert"
        elif cmd == "build":
            if self.building:
                return
            self.rec = False
            threading.Thread(target=self._build_safe, daemon=True).start()
        elif cmd == "stop":
            self.stop = True
        elif cmd == "use":
            if not os.path.exists(ATLAS_PATH):
                self.state = "noch keine feste Karte gebaut"
                return
            self.mapper.command("atlas_use")
        elif cmd == "live":
            self.mapper.command("clear")

    def snapshot(self):
        with self.lock:
            return {"rec": self.rec, "n": len(self.scans), "state": self.state, "progress": self.progress, "building": self.building,
                    "info": self.info, "has_map": os.path.exists(ATLAS_PATH), "frozen": self.mapper.frozen}

    def _set(self, state, progress=None):
        self.state = state
        if progress is not None:
            self.progress = progress

    def _build_safe(self):
        self.building, self.stop, self.progress = True, False, 0.0
        try:
            self._build()
        except Exception as e:                                  # noqa: BLE001
            self.state = f"Fehler beim Bauen: {e}"
        self.building = False

    # ---- Bauen
    def _build(self):
        with self.lock:
            raw = [r.copy() for r in self.scans]
        if len(raw) < 40:
            self.state = "zu wenig Scans (mindestens 40, besser ein paar Hundert)"
            return
        t0 = time.time()
        kfs, P, notes = [], [], []                              # kfs: (pf, pr, scan-Nr), P: Pose (x, y, th)
        maps, last, lost, br = None, (0.0, 0.0, 0.0), 0, None
        qs = []
        # 1. Fahrt Scan fuer Scan verfolgen (gegen die letzten Bilder), Schluesselbilder alle 15 cm / 8 Grad
        for i, r in enumerate(raw):
            if self.stop:
                self._set("abgebrochen")
                return
            pts = _M._points([None if np.isnan(v) else float(v) for v in r])
            if pts is None or len(pts[0]) < 30:
                continue
            pf, pr = pts
            if not kfs:
                kfs.append((pf, pr, i))
                P.append(last)
                maps = _submap(kfs, [0], P)
                continue
            p, q = _M._refine(maps, pf, pr, last, 0.20, np.deg2rad(12))
            if q < 0.25:
                lost += 1
                if lost >= 25:
                    notes.append(f"Verfolgung riss bei Scan {i} ab - es wird nur bis dahin gebaut")
                    break
                continue
            lost, last = 0, p
            qs.append(q)
            if np.hypot(p[0] - P[-1][0], p[1] - P[-1][1]) > 0.15 or abs(wrap(np.rad2deg(p[2] - P[-1][2]))) > 8:
                kfs.append((pf, pr, i))
                P.append(p)
                maps = _submap(kfs, list(range(max(0, len(kfs) - 8), len(kfs))), P)
            if i % 20 == 0:
                self._set(f"1/3 Fahrt verfolgen: Scan {i}/{len(raw)}", 0.45 * i / len(raw))
        n = len(kfs)
        if n < 10:
            self.state = "Fahrt zu kurz oder Verfolgung gescheitert (zu wenig Schluesselbilder)"
            return
        Po = [tuple(p) for p in P]
        cum = np.concatenate([[0.0], np.cumsum([np.hypot(Po[k][0] - Po[k - 1][0], Po[k][1] - Po[k - 1][1]) for k in range(1, n)])])
        edges = [(k - 1, k, _rel(Po[k - 1], Po[k]), 0.04, 0.015) for k in range(1, n)]
        # 2. Schleifen suchen: Orte, an die das Auto spaeter zurueckkommt
        loops, skip = [], -1
        for i in range(8, n):
            if self.stop:
                self._set("abgebrochen")
                return
            if i < skip:
                continue
            cand = [j for j in range(i) if cum[i] - cum[j] > 4.0 and np.hypot(Po[i][0] - Po[j][0], Po[i][1] - Po[j][1]) < 0.9]
            if not cand:
                continue
            cand.sort(key=lambda j: np.hypot(Po[i][0] - Po[j][0], Po[i][1] - Po[j][1]))
            pick = []
            for j in cand:
                if all(abs(j - c) > 6 for c in pick):
                    pick.append(j)
                if len(pick) >= 2:
                    break
            for j in pick:
                sm = _submap(kfs, list(range(max(0, j - 3), min(n, j + 4))), Po)
                p, q = _M._refine(sm, kfs[i][0], kfs[i][1], Po[i], 0.5, np.deg2rad(20))
                if q >= 0.65:
                    edges.append((j, i, _rel(Po[j], p), 0.06, 0.03))
                    loops.append((j, i, q))
                    skip = i + 3
            if i % 5 == 0:
                self._set(f"2/3 Schleifen suchen: {i}/{n} Bilder, gefunden {len(loops)}", 0.45 + 0.35 * i / n)
        # 3. alles gemeinsam ausrichten, falsche Schleifen aussortieren, Karte zeichnen
        self._set("3/3 gemeinsam ausrichten ...", 0.82)
        P0 = np.array([[p[0], p[1], np.pi / 2 - p[2]] for p in Po])
        Pa, r = _optimize(P0, edges)
        bad = [k for k in range(n - 1, len(edges)) if r[k] > 5.0]
        if bad:
            keep = [e for k, e in enumerate(edges) if k not in bad]
            Pa, r = _optimize(Pa, keep)
        Pf = [(float(a[0]), float(a[1]), float(np.pi / 2 - a[2])) for a in Pa]
        loop_e = [e for k, e in enumerate(edges) if k >= n - 1 and k not in bad]

        def gap(poses):                                          # mittlerer Widerspruch der Schleifen in cm
            return float(np.mean([np.hypot(*(_rel(poses[e[0]], poses[e[1]])[:2] - e[2][:2])) for e in loop_e])) * 100 if loop_e else 0.0
        gap0, gap1 = gap(Po), gap(Pf)
        self._set("3/3 Karte zeichnen ...", 0.92)
        H1, F1, ox, oy = self._render(kfs, Pf, True)
        Hf = np.where(H1 >= 2, np.minimum(H1, 5.0), 0).astype(np.float32)             # Einzeltreffer fliegen raus
        np.savez_compressed(ATLAS_PATH, H=np.round(Hf * 40).astype(np.uint8), F=F1, meta=np.array([ox, oy, _M.RES]))
        path = float(cum[-1])
        self.info = {"kf": n, "scans": len(raw), "loops": len(loops), "dropped": len(bad), "path": round(path, 1),
                     "gap_before": round(gap0, 1), "gap_after": round(gap1, 1), "sec": round(time.time() - t0), "notes": notes}
        self.dbg = {"idx": [k[2] for k in kfs], "odo": Po, "opt": Pf, "loops": loops}
        self._set(f"Karte gebaut: {n} Bilder, {path:.1f} m Fahrt, {len(loops) - len(bad)} Schleifen geschlossen"
                  f" - Widerspruch an den Schleifen {gap0:.0f} cm -> {gap1:.0f} cm - jetzt \"Feste Karte benutzen\"", 1.0)

    @staticmethod
    def _render(kfs, poses, carve):
        xs, ys = [], []
        for k, p in zip(kfs, poses):
            wx, wy = _M._world(k[0], k[1], *p)
            xs.append(wx)
            ys.append(wy)
        ax, ay = np.concatenate(xs), np.concatenate(ys)
        ox, oy = ax.min() - 1.0, ay.min() - 1.0
        nx, ny = int((ax.max() + 1.0 - ox) / _M.RES) + 2, int((ay.max() + 1.0 - oy) / _M.RES) + 2
        if carve:                                                # auch die Frei-Sicht soll innerhalb der Karte liegen
            ox, oy = ox - 4.0, oy - 4.0
            nx, ny = nx + 160, ny + 160
        H = np.zeros((ny, nx), np.float32)
        F = np.zeros((ny, nx), bool)
        t = np.arange(0.15, _M.MAXR, _M.RES)
        for k, p, wx, wy in zip(kfs, poses, xs, ys):
            H[np.floor((wy - oy) / _M.RES).astype(int), np.floor((wx - ox) / _M.RES).astype(int)] += 1.0
            if carve:
                d = np.hypot(k[0], k[1])
                m = t[None, :] < (d - 0.06)[:, None]
                fx, fy = _M._world((k[0] / d)[:, None] * t[None], (k[1] / d)[:, None] * t[None], *p)
                jx, jy = np.floor((fx[m] - ox) / _M.RES).astype(int), np.floor((fy[m] - oy) / _M.RES).astype(int)
                ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
                F[jy[ok], jx[ok]] = True
        return H, F, ox, oy


# ----------------------------------------------------------------- Server
def make_handler(engine, trainer, own, mapper, atlas):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200, ctype="application/json"):
            body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE.replace("__NF__", str(NF)).replace("__BF__", str(BODY_F)).replace("__BB__", str(BODY_B)).replace("__BH__", str(BODY_H)), ctype="text/html")
            elif self.path == "/map_state":
                self._send(mapper.snapshot())
            elif self.path == "/atlas_state":
                self._send(atlas.snapshot())
            elif self.path.startswith("/map.png"):
                body = mapper.png()
                if body is None:
                    self._send({"error": "noch keine Karte"}, 404)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
            elif self.path == "/status":
                s = trainer.snapshot()
                s["model"] = engine.model is not None
                s["meta"] = engine.meta
                s["own"] = own.count()
                s["teacher"] = describe_params()
                self._send(s)
            else:
                self._send({"error": "nicht gefunden"}, 404)

        def _predict(self, img, goal, rev=0, avoid=0, saved=False):
            free = free_sets(img)
            tk = teacher_class(free, goal, None, rev, avoid)
            tkind, tang = action_of(tk)
            pk, pang = action_of(teacher_class(free, goal, None, 0, 0))     # Lehrer ohne Haken/Merkzettel (fuer den Live-Rueckfall)
            out = {"teacher": tang, "teacher_kind": tkind, "plain": pang, "plain_kind": pk, "own": own.count()}
            if saved:
                sk = own.find(img, goal, rev, avoid)
                if sk is not None:
                    out["saved_kind"], out["saved"] = action_of(sk)
            if engine.model is None:
                out["error"] = "Noch kein Modell - rechts auf Trainieren klicken"
                return out
            p = engine.probs(img, goal, rev, avoid)
            k = int(np.argmax(p))
            kind, ang = action_of(k)
            out.update({"probs": [float(v) for v in p], "kind": kind, "angle": ang, "free": class_free(free, k)})
            ku, changed = usable_class(free, p, k)           # was das Auto wirklich ausfuehrt (Karte zeigt weiter die reine Netz-Wahl)
            ukind, uang = action_of(ku)
            out.update({"use_kind": ukind, "use_angle": uang, "use_free": class_free(free, ku),
                        "use_note": (f"Netz {ang:+.0f}\u00b0 blockiert -> naechste freie Richtung {uang:+.0f}\u00b0" if changed else "")})
            return out

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                d = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/predict":
                    img = np.array(d["img"], np.uint8).reshape(S, S)
                    self._send(self._predict(img, float(d["goal"]), int(d.get("rev", 0)), int(d.get("avoid", 0)), True))
                elif self.path == "/scan":                       # echte Lidar-Daten: 360 Abstaende in m
                    rg = np.array([np.inf if v is None else v for v in d["ranges"]], float)
                    img = render(rg)
                    out = self._predict(img, float(d.get("goal", 0)), int(d.get("rev", 0)), int(d.get("avoid", 0)))
                    out["img"] = img.flatten().tolist()
                    self._send(out)
                elif self.path == "/map_scan":                   # Scan fuer die Karte: wird nur abgelegt, nie gewartet
                    atlas.add(d.get("ranges"))
                    mapper.feed(d.get("ranges"))
                    self._send({"ok": True})
                elif self.path == "/atlas_cmd":
                    if d.get("cmd") not in ("rec_on", "rec_off", "build", "stop", "use", "live"):
                        raise ValueError("unbekannter Befehl")
                    atlas.command(d["cmd"])
                    self._send(atlas.snapshot())
                elif self.path == "/map_cmd":
                    if d.get("cmd") not in ("clear", "reloc", "save", "load", "on", "off", "start"):
                        raise ValueError("unbekannter Befehl")
                    mapper.command(d["cmd"])
                    self._send({"ok": True})
                elif self.path == "/scene":
                    img = render(random_scene(np.random.default_rng()))
                    self._send({"img": img.flatten().tolist()})
                elif self.path == "/own":
                    img = np.array(d["img"], np.uint8).reshape(S, S)
                    goal = float(d["goal"])
                    kind = d.get("kind")
                    if kind == "vor":
                        k = int(round((max(-90.0, min(90.0, float(d["angle"]))) + 90) / 5))
                    elif kind == "zl":
                        k = BL
                    elif kind == "zr":
                        k = BR
                    elif kind == "zg":
                        k = BG
                    elif kind in ("zurueck", "stopp"):
                        k = STOP
                    else:
                        raise ValueError("unbekannte Richtung")
                    self._send({"own": own.add(img, goal, k, int(d.get("rev", 0)), int(d.get("avoid", 0)))})
                elif self.path == "/teacher":                    # Lehrer-Abstaende lesen/setzen (cm)
                    global AUTOFIT
                    if "margin_cm" in d: PARAMS["margin_f"] = min(max(float(d["margin_cm"]), 10.0), 60.0) / 100
                    if "half_cm" in d: PARAMS["half_w"] = min(max(float(d["half_cm"]), 12.0), 35.0) / 100
                    if "auto" in d: AUTOFIT = bool(d["auto"])
                    if "margin_cm" in d or "half_cm" in d: save_params()
                    self._send({"margin_cm": round(PARAMS["margin_f"] * 100), "half_cm": round(PARAMS["half_w"] * 100), "auto": AUTOFIT})
                elif self.path == "/own_clear":
                    own.clear()
                    PARAMS.clear(); PARAMS.update(DEFAULTS); save_params()      # Lehrer-Werte zurueck auf Standard
                    self._send({"own": 0})
                elif self.path == "/own_undo":
                    self._send({"own": own.undo()})
                elif self.path == "/train":
                    ok, msg = trainer.start(max(500, min(int(d.get("scenes", 5000)), 40000)),
                                            max(1, min(int(d.get("epochs", 8)), 60)),
                                            bool(d.get("cont")))
                    self._send({"started": ok, "message": msg})
                elif self.path == "/stop":
                    trainer.stop_flag = True
                    self._send({"ok": True})
                else:
                    self._send({"error": "nicht gefunden"}, 404)
            except Exception as e:                               # noqa: BLE001
                self._send({"error": str(e)}, 400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8778)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    load_params()
    engine, own = Engine(), Own()
    trainer = Trainer(engine, own)
    mp = Mapper()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(engine, trainer, own, mp, Atlas(mp)))
    url = f"http://127.0.0.1:{a.port}/"
    print("Lidar-Lenkung:", url, "(Strg+C beendet)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
