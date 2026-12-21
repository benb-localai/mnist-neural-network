#!/usr/bin/env python3
"""
Ziffern & Buchstaben im Browser: zeichnen, testen, dem Training zusehen, eigene Beispiele sammeln.

    python3 draw_web.py            # CNN (Keras): Tabs "Zeichnen" und "Training"
    python3 draw_web.py --mlp      # MLP (weights.npz): nur Zeichnen
    python3 draw_web.py --port 9000 --no-browser

Tab "Zeichnen": eine oder mehrere Zeichen frei nebeneinander zeichnen. Die Seite trennt
sie (Luecken), bereitet jedes MNIST-gerecht vor (ausschneiden, skalieren, Schwerpunkt
zentrieren) und erkennt sie live einzeln. Falsch erkannt? Richtiges Zeichen waehlen und
"Als Beispiel speichern" - die Beispiele landen in own_samples/.
Tab "Training": Lernkurven live, danach Verwechslungsmatrix und falsch erkannte Beispiele.
"Mit eigenen Beispielen nachtrainieren" passt ein vorhandenes Modell an deine Schrift an
(mit Vorher/Nachher-Vergleich). Ein vorhandenes Modell wird vor dem Ueberschreiben als
*_alt_<datum>.keras gesichert; bei "Stopp" wird nichts gespeichert.

Neue Datensaetze: einen Eintrag in DATASETS (unten) ergaenzen.
"""

import argparse
import gzip
import json
import os
import shutil
import ssl
import struct
import sys
import threading
import time
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def file_info(path):
    """z. B. 'mnist_cnn.keras vom 21.12.2026 17:03' - zeigt, welches Training geladen ist."""
    return f"{os.path.basename(path)} vom {time.strftime('%d.%m.%Y %H:%M', time.localtime(os.path.getmtime(path)))}"


# =====================================================================
# Datensaetze (hier neue eintragen)
#   loader(report) -> (x_train, y_train), (x_test, y_test)
#   x: float32 (N, 28, 28, 1) in 0..1,  y: int (N,)   report(text): Statusmeldung fuers Training
# =====================================================================

def _load_mnist(report=None):
    import keras_cnn
    return keras_cnn.load_data()


EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
EMNIST_BALANCED = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("abdefghnqrt")


def _download(url, dest, report, what):
    tmp = dest + ".part"
    try:
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(url, timeout=60, context=ctx) as r, open(tmp, "wb") as f:
            total, got, last = int(r.headers.get("Content-Length") or 0), 0, 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if got - last >= 5 << 20:
                    last = got
                    report(f"Lade {what}: {got >> 20} von {(total >> 20) if total else '?'} MB ...")
        os.replace(tmp, dest)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"Download von {what} fehlgeschlagen ({e}). Lade {url} von Hand herunter "
                           f"und lege die Datei als {dest} ab, dann nochmal starten.")


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    nd = struct.unpack(">I", data[:4])[0] & 0xFF
    dims = struct.unpack(">" + "I" * nd, data[4:4 + 4 * nd])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)


def _load_emnist_balanced(report=None):
    report = report or (lambda m: None)
    d = os.path.join(HERE, "emnist_data")
    os.makedirs(d, exist_ok=True)
    pre = "emnist-balanced-"
    names = [pre + "train-images-idx3-ubyte.gz", pre + "train-labels-idx1-ubyte.gz",
             pre + "test-images-idx3-ubyte.gz", pre + "test-labels-idx1-ubyte.gz", pre + "mapping.txt"]
    if not all(os.path.exists(os.path.join(d, n)) for n in names):
        zpath = os.path.join(d, "gzip.zip")
        if not os.path.exists(zpath):
            _download(EMNIST_URL, zpath, report, "EMNIST (ca. 536 MB, einmalig)")
        report("Entpacke EMNIST ...")
        with zipfile.ZipFile(zpath) as z:
            for n in names:
                member = next((m for m in z.namelist() if m == n or m.endswith("/" + n)), None)
                if member is None:
                    raise RuntimeError(f"{n} nicht im Archiv gefunden")
                with z.open(member) as src, open(os.path.join(d, n), "wb") as dst:
                    shutil.copyfileobj(src, dst)
        os.remove(zpath)
    report("Lese EMNIST ...")
    mapping = {}
    with open(os.path.join(d, names[4])) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                mapping[int(parts[0])] = chr(int(parts[1]))
    labels = [mapping[i] for i in range(len(mapping))]
    if labels != EMNIST_BALANCED:
        raise RuntimeError("Klassenreihenfolge in EMNIST weicht ab: " + "".join(labels))

    def imgs(n):   # EMNIST liegt gedreht/gespiegelt vor -> transponieren richtet es auf
        return (_read_idx(os.path.join(d, n)).transpose(0, 2, 1).astype("float32") / 255.0).reshape(-1, 28, 28, 1)

    def labs(n):
        return _read_idx(os.path.join(d, n)).astype(int)
    return (imgs(names[0]), labs(names[1])), (imgs(names[2]), labs(names[3]))


DATASETS = {
    "mnist": {
        "title": "MNIST (Ziffern)",
        "labels": [str(i) for i in range(10)],
        "loader": _load_mnist,
        "model": "mnist_cnn.keras",
    },
    "emnist": {
        "title": "EMNIST balanced (Ziffern + Buchstaben)",
        "labels": EMNIST_BALANCED,
        "loader": _load_emnist_balanced,
        "model": "emnist_balanced_cnn.keras",
    },
}


# =====================================================================
# Hilfen: Zeichengroesse im Datensatz, Eigene Beispiele, Augmentierung
# =====================================================================

def estimate_box(x, n=3000):
    """Typische Kantenlaenge des Zeichens im Trainingsbild (MNIST ca. 20). Die Seite skaliert so."""
    a = x[:n, :, :, 0] > 0.2

    def span(m):
        first, last = m.argmax(1), 27 - m[:, ::-1].argmax(1)
        return np.where(m.any(1), last - first + 1, 0)
    side = np.maximum(span(a.any(2)), span(a.any(1)))
    side = side[side > 0]
    return int(np.clip(np.median(side), 12, 26)) if len(side) else 20


def meta_path(model_path):
    return model_path + ".meta.json"


def read_box(model_path):
    try:
        with open(meta_path(model_path)) as f:
            return int(json.load(f)["box"])
    except Exception:
        return 20


def augment_shifts(x, y, copies, rng):
    """Original + `copies` Kopien, jeweils um bis zu 2 Pixel verschoben."""
    xs, ys = [x], [y]
    for _ in range(copies):
        dy, dx = rng.integers(-2, 3, len(x)), rng.integers(-2, 3, len(x))
        xs.append(np.stack([np.roll(img, (a, b), axis=(0, 1)) for img, a, b in zip(x, dy, dx)]))
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


class Samples:
    """Eigene, korrigierte Beispiele je Datensatz in own_samples/<datensatz>.npz."""

    def __init__(self):
        self.lock = threading.Lock()

    def _path(self, key):
        return os.path.join(HERE, "own_samples", f"{key}.npz")

    def load(self, key):
        p = self._path(key)
        if not os.path.exists(p):
            return np.zeros((0, 784), np.uint8), np.zeros((0,), int)
        d = np.load(p)
        return d["x"], d["y"].astype(int)

    def count(self, key):
        with self.lock:
            return len(self.load(key)[1])

    def _save(self, key, x, y):
        p = self._path(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p[:-4] + ".tmp.npz"
        np.savez(tmp, x=x, y=y)
        os.replace(tmp, p)

    def add(self, key, px, label):
        with self.lock:
            x, y = self.load(key)
            self._save(key, np.vstack([x, px.reshape(1, 784)]), np.append(y, label))
            return len(y) + 1

    def undo(self, key):
        with self.lock:
            x, y = self.load(key)
            if len(y):
                self._save(key, x[:-1], y[:-1])
            return max(0, len(y) - 1)


# =====================================================================
# Modell / Vorhersage
# =====================================================================

class Engine:
    """Haelt das gerade aktive Modell (CNN je Datensatz oder MLP)."""

    def __init__(self, use_mlp):
        self.use_mlp = use_mlp
        self.lock = threading.Lock()
        self.key = "mnist"
        self.predict_fn = None
        self.batch_fn = None
        self.box = 20
        self.model_info = "kein Modell"
        self.error = ""
        self.load(self.key)

    @property
    def labels(self):
        return DATASETS[self.key]["labels"]

    def model_path(self, key):
        return os.path.join(HERE, "weights.npz" if self.use_mlp else DATASETS[key]["model"])

    def load(self, key):
        with self.lock:
            self.key, self.predict_fn, self.batch_fn, self.error, self.box = key, None, None, "", 20
            path = self.model_path(key)
            if not os.path.exists(path):
                self.model_info = f"{os.path.basename(path)} fehlt"
                return
            try:
                if self.use_mlp:
                    from mnist_nn import NeuralNetwork
                    nn = NeuralNetwork.load(path)
                    self.predict_fn = lambda px: np.asarray(nn.predict(px), dtype=float)
                    self.model_info = f"MLP (numpy) - {file_info(path)}"
                else:
                    import tensorflow as tf
                    model = tf.keras.models.load_model(path)
                    self.predict_fn = lambda px: model.predict(
                        px.reshape(1, 28, 28, 1).astype("float32"), verbose=0)[0].astype(float)
                    self.batch_fn = lambda px: model.predict(
                        px.reshape(-1, 28, 28, 1).astype("float32"), verbose=0).astype(float)
                    self.box = read_box(path)
                    self.model_info = f"CNN (Keras) - {file_info(path)}"
            except Exception as e:
                self.error = f"Modell konnte nicht geladen werden: {e}"
                self.model_info = "Ladefehler"

    def _need(self):
        if self.predict_fn is None:
            raise RuntimeError(self.error or f"Kein Modell fuer {DATASETS[self.key]['title']} - im Tab Training trainieren")

    def predict(self, px):
        with self.lock:
            self._need()
            return self.predict_fn(px)

    def predict_batch(self, px):
        """px: (n, 784) -> (n, Klassen)"""
        with self.lock:
            self._need()
            if self.batch_fn is not None:
                return self.batch_fn(px)
            return np.stack([self.predict_fn(p) for p in px])


# =====================================================================
# Training (laeuft in eigenem Thread, Zustand wird per /status gelesen)
# =====================================================================

class Trainer:
    MAX_BATCH_POINTS = 1500

    def __init__(self, engine, samples):
        self.engine = engine
        self.samples = samples
        self.lock = threading.Lock()
        self.stop_flag = False
        self.s = self._fresh()

    @staticmethod
    def _fresh(**kw):
        d = {"state": "idle", "mode": "", "dataset": "", "epochs": 0, "epoch": 0, "step": 0, "steps_total": 0,
             "batches": [], "history": [], "message": "", "result": None}
        d.update(kw)
        return d

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.s))

    def running(self):
        return self.s["state"] in ("loading", "training", "evaluating")

    def start(self, key, epochs, mode="scratch"):
        if self.engine.use_mlp:
            raise RuntimeError("Training im Browser nur fuer das CNN (ohne --mlp)")
        if key not in DATASETS:
            raise RuntimeError("Unbekannter Datensatz")
        if mode == "finetune":
            if not os.path.exists(os.path.join(HERE, DATASETS[key]["model"])):
                raise RuntimeError("Zum Nachtrainieren zuerst ein Modell trainieren")
            if self.samples.count(key) < 5:
                raise RuntimeError("Mindestens 5 eigene Beispiele noetig (im Tab Zeichnen speichern)")
        with self.lock:
            if self.running():
                raise RuntimeError("Es laeuft schon ein Training")
            self.stop_flag = False
            self.s = self._fresh(state="loading", mode=mode, dataset=key, epochs=epochs,
                                 message="Lade Daten und TensorFlow ...")
        threading.Thread(target=self._run, args=(key, epochs, mode), daemon=True).start()

    def stop(self):
        self.stop_flag = True

    def _set(self, **kw):
        with self.lock:
            self.s.update(kw)

    def _run(self, key, epochs, mode):
        try:
            import tensorflow as tf
            import keras_cnn
            ds = DATASETS[key]
            path = os.path.join(HERE, ds["model"])
            n_cls = len(ds["labels"])
            (x_tr, y_tr), (x_te, y_te) = ds["loader"](lambda m: self._set(message=m))
            self._set(message="Bereite Training vor ...")
            trainer = self
            fine = mode == "finetune"

            if fine:
                model = tf.keras.models.load_model(path)
                ox, oy = self.samples.load(key)
                rng = np.random.default_rng(0)
                idx = rng.permutation(len(oy))
                n_hold = int(round(0.2 * len(oy))) if len(oy) >= 30 else 0
                hold, own_tr = idx[:n_hold], idx[n_hold:]
                eval_idx = hold if n_hold else own_tr

                def own_img(ii):
                    return (ox[ii].astype("float32") / 255.0).reshape(-1, 28, 28, 1)
                own_before = float(model.evaluate(own_img(eval_idx), oy[eval_idx], verbose=0)[1])
                test_before = float(model.evaluate(x_te, y_te, batch_size=512, verbose=0)[1])
                ax, ay = augment_shifts(own_img(own_tr), oy[own_tr], 15, rng)
                sel = rng.choice(len(x_tr), min(15000, len(x_tr)), replace=False)
                x_fit = np.concatenate([ax, x_tr[sel]])
                y_fit = np.concatenate([ay, y_tr[sel]])
                perm = rng.permutation(len(x_fit))
                x_fit, y_fit = x_fit[perm], y_fit[perm]
                model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            else:
                model = keras_cnn.build_model(n_cls)
                x_fit, y_fit = x_tr, y_tr

            class CB(tf.keras.callbacks.Callback):
                def on_train_begin(self, logs=None):
                    steps = self.params.get("steps") or 1
                    trainer._set(state="training", steps_total=steps * epochs, message="Training laeuft")

                def on_train_batch_end(self, batch, logs=None):
                    if trainer.stop_flag:
                        self.model.stop_training = True
                    with trainer.lock:
                        trainer.s["step"] += 1
                        st = trainer.s["step"]
                        if st % 10 == 0 or st == 1:
                            b = trainer.s["batches"]
                            b.append([st, float(logs.get("loss", 0)), float(logs.get("accuracy", 0))])
                            if len(b) > trainer.MAX_BATCH_POINTS:
                                del b[1::2]

                def on_epoch_end(self, epoch, logs=None):
                    with trainer.lock:
                        trainer.s["epoch"] = epoch + 1
                        trainer.s["history"].append({
                            "epoch": epoch + 1, "step": trainer.s["step"],
                            "loss": float(logs.get("loss", 0)), "acc": float(logs.get("accuracy", 0)),
                            "val_loss": float(logs.get("val_loss", 0)), "val_acc": float(logs.get("val_accuracy", 0))})
                    if trainer.stop_flag:
                        self.model.stop_training = True

            model.fit(x_fit, y_fit, epochs=epochs, batch_size=128, validation_split=0.1,
                      callbacks=[CB()], verbose=0)

            if self.stop_flag:
                self._set(state="stopped", message="Abgebrochen - Modell wurde nicht gespeichert, das alte bleibt.")
                return

            self._set(state="evaluating", message="Werte Testdaten aus ...")
            probs = model.predict(x_te, batch_size=512, verbose=0)
            pred = probs.argmax(1)
            acc = float((pred == y_te).mean())
            conf = np.zeros((n_cls, n_cls), dtype=int)
            np.add.at(conf, (y_te, pred), 1)
            wrong = np.where(pred != y_te)[0]
            pick = np.random.default_rng(0).permutation(wrong)[:24]
            examples = [{"px": (x_te[i].reshape(-1) * 255).astype(int).tolist(),
                         "true": int(y_te[i]), "pred": int(pred[i]), "conf": float(probs[i, pred[i]])} for i in pick]

            extra = ""
            if fine:
                own_after = float(model.evaluate(own_img(eval_idx), oy[eval_idx], verbose=0)[1])
                what = "zurueckgehaltene eigene Beispiele" if n_hold else "eigene Beispiele (zu wenige zum Zurueckhalten, nur Trainingswerte)"
                extra = (f" | {what}: {own_before*100:.0f} % -> {own_after*100:.0f} %"
                         f" | Originaltest: {test_before*100:.2f} % -> {acc*100:.2f} %")
            note = ""
            if os.path.exists(path):
                stem, ext = os.path.splitext(path)
                backup = f"{stem}_alt_{time.strftime('%Y%m%d-%H%M%S')}{ext}"
                shutil.copy2(path, backup)
                note = f" | altes Modell gesichert als {os.path.basename(backup)}"
            model.save(path)
            if not fine:
                with open(meta_path(path), "w") as f:
                    json.dump({"box": estimate_box(x_tr)}, f)
            self.engine.load(key)
            self._set(state="done", message=f"Fertig: Testgenauigkeit {acc*100:.2f} %{extra}{note}",
                      result={"acc": acc, "confusion": conf.tolist(), "examples": examples,
                              "n_wrong": int(len(wrong)), "n_test": int(len(y_te))})
        except Exception as e:
            self._set(state="error", message=f"Fehler: {e}")


# =====================================================================
# Webseite
# =====================================================================

PAGE = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<title>Ziffern-Erkennung</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#1a1a2e; --panel:#16213e; --red:#e94560; --purple:#533483; --blue:#0f3460; --amber:#ffa62b; --ok:#3ecf8e; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:#fff; font-family:-apple-system,Helvetica,Arial,sans-serif;
         display:flex; flex-direction:column; align-items:center; padding:20px; gap:14px; }
  header { display:flex; gap:14px; align-items:center; flex-wrap:wrap; justify-content:center; }
  h1 { font-size:16px; font-weight:600; margin:0; opacity:.85; }
  select, input[type=number] { background:#0e1730; color:#fff; border:1px solid #333; border-radius:6px; padding:6px 8px; font-size:14px; }
  .tabs { display:flex; gap:6px; }
  .tab { background:#0e1730; color:#fff; opacity:.7; padding:8px 16px; border-radius:8px; }
  .tab.on { background:var(--blue); opacity:1; }
  .row { display:flex; gap:20px; flex-wrap:wrap; justify-content:center; }
  .card { background:var(--panel); border-radius:12px; padding:16px; }
  .wrap { position:relative; width:100%; max-width:960px; margin:0 auto; }
  #draw { background:#000; border:2px solid #333; border-radius:8px; touch-action:none; cursor:crosshair; width:100%; height:auto; aspect-ratio:960/280; display:block; }
  #boxes { position:absolute; inset:2px; pointer-events:none; }
  .box { position:absolute; top:3px; bottom:3px; border:2px solid rgba(233,69,96,.75); border-radius:6px; }
  .box.low { border-color:rgba(255,166,43,.9); }
  .box span { position:absolute; top:0; left:0; background:rgba(233,69,96,.9); color:#fff; font-size:13px; font-weight:700; padding:1px 6px; border-radius:4px 0 6px 0; }
  .box.low span { background:rgba(255,166,43,.95); color:#201400; }
  #combined { font-size:40px; font-weight:700; letter-spacing:4px; text-align:center; min-height:52px; }
  #tiles { display:flex; gap:10px; flex-wrap:wrap; justify-content:center; margin-top:8px; }
  .tile { background:#0e1730; border:2px solid transparent; border-radius:8px; padding:8px; text-align:center; cursor:pointer; width:92px; }
  .tile.sel { border-color:var(--blue); }
  .tile canvas { width:56px; height:56px; image-rendering:pixelated; background:#000; border-radius:4px; display:block; margin:0 auto 4px; }
  .tile b { font-size:24px; display:block; } .tile i { font-style:normal; font-size:12px; opacity:.75; }
  .tile.low b { color:var(--amber); }
  .hint { font-size:13px; opacity:.6; margin-top:8px; text-align:center; }
  .btns { display:flex; gap:10px; margin-top:12px; justify-content:center; align-items:center; flex-wrap:wrap; }
  button { border:0; border-radius:8px; padding:10px 18px; font-size:15px; font-weight:600; color:#fff; cursor:pointer; }
  button:disabled { opacity:.4; cursor:default; }
  button.sec { background:#2a3558; }
  #fix { align-items:center; }
  #clear, #stop { background:var(--red); } #go { background:var(--blue); } #start { background:var(--ok); color:#06210f; }
  .bars { width:300px; max-height:420px; overflow:auto; }
  .bar { display:flex; align-items:center; gap:8px; height:22px; font-size:13px; }
  .bar .lbl { width:22px; text-align:right; opacity:.85; }
  .bar .track { flex:1; background:#0e1730; border-radius:4px; height:14px; overflow:hidden; }
  .bar .fill { height:100%; width:0; background:var(--purple); transition:width .12s; }
  .bar.top .fill { background:var(--red); }
  .bar .pct { width:44px; text-align:right; font-variant-numeric:tabular-nums; opacity:.8; }
  #err { color:var(--amber); font-size:13px; min-height:18px; }
  .hide { display:none !important; }
  canvas.chart { background:#0e1730; border-radius:8px; display:block; }
  .legend { font-size:12px; opacity:.8; margin-top:6px; display:flex; gap:14px; flex-wrap:wrap; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; }
  .progress { height:8px; background:#0e1730; border-radius:4px; overflow:hidden; width:100%; margin-top:10px; }
  .progress div { height:100%; width:0; background:var(--ok); transition:width .3s; }
  #tmsg { font-size:14px; margin-top:8px; min-height:20px; }
  .ex { display:inline-block; text-align:center; font-size:11px; margin:4px; opacity:.9; }
  .ex canvas { width:56px; height:56px; image-rendering:pixelated; background:#000; border-radius:4px; display:block; margin:0 auto 2px; }
  h2 { font-size:14px; margin:0 0 8px; opacity:.85; font-weight:600; }
</style></head>
<body>
  <header>
    <h1 id="title">Ziffern-Erkennung</h1>
    <select id="dsel" title="Datensatz"></select>
    <div class="tabs"><button class="tab on" id="tab-draw">Zeichnen</button><button class="tab" id="tab-train">Training</button></div>
  </header>
  <div id="model" class="hint" style="margin:-6px 0 0"></div>

  <div id="view-draw" style="width:100%;max-width:980px;display:flex;flex-direction:column;gap:14px;align-items:center">
    <div class="card" style="width:100%">
      <div class="wrap"><canvas id="draw" width="960" height="280"></canvas><div id="boxes"></div></div>
      <div class="btns"><button id="clear">Löschen</button><button id="go">Vorhersage</button></div>
      <div class="hint">Zeichen nebeneinander schreiben &middot; zwischen zwei Zeichen absetzen (sie dürfen sich berühren) &middot; Enter = raten &middot; Esc = löschen</div>
    </div>
    <div class="card" style="width:100%">
      <div id="combined"></div>
      <div id="tiles"></div>
      <div class="btns" id="fix">
        <label>Richtig ist: <select id="lblsel"></select></label>
        <button id="save" class="sec">Als Beispiel speichern</button><button id="undo" class="sec">Rückgängig</button>
        <span id="ownc" class="hint" style="margin:0"></span>
      </div>
      <div class="hint">Jedes gefundene Zeichen wird einzeln zentriert (28×28) und erkannt. Klick auf eine Kachel wählt es aus (Balken unten, Korrektur oben). Gespeicherte Beispiele trainierst du im Tab Training nach.</div>
    </div>
    <div class="card"><div class="bars" id="bars"></div></div>
  </div>

  <div id="view-train" class="hide" style="width:100%;max-width:980px">
    <div class="card">
      <div class="btns" style="justify-content:flex-start;margin:0">
        <label>Epochen <input type="number" id="epochs" value="5" min="1" max="50" style="width:70px"></label>
        <button id="start">Training starten</button><button id="ft" class="sec" disabled>Mit eigenen Beispielen nachtrainieren</button><button id="stop" disabled>Stopp</button>
        <span id="ownt" class="hint" style="margin:0"></span>
        <span class="hint" style="margin:0">Datensatz oben wählen. Ein vorhandenes Modell wird vor dem Überschreiben gesichert. EMNIST lädt beim ersten Mal ca. 536 MB.</span>
      </div>
      <div class="progress"><div id="prog"></div></div>
      <div id="tmsg"></div>
    </div>
    <div class="row" style="margin-top:14px">
      <div class="card"><h2>Loss (sinkt = lernt)</h2><canvas id="c-loss" class="chart" width="440" height="240"></canvas>
        <div class="legend"><span><i class="dot" style="background:#e94560"></i>Training (Batch)</span><span><i class="dot" style="background:#ffa62b"></i>Test (nach Epoche)</span></div></div>
      <div class="card"><h2>Genauigkeit</h2><canvas id="c-acc" class="chart" width="440" height="240"></canvas>
        <div class="legend"><span><i class="dot" style="background:#3ecf8e"></i>Training (Batch)</span><span><i class="dot" style="background:#ffa62b"></i>Test (nach Epoche)</span></div></div>
    </div>
    <div class="row hide" id="res" style="margin-top:14px">
      <div class="card"><h2>Verwechslungsmatrix <span id="accl" style="opacity:.7"></span></h2><canvas id="c-conf" class="chart" width="360" height="360"></canvas>
        <div class="hint" style="text-align:left">Zeile = richtig, Spalte = erkannt. Rot außerhalb der Diagonale = Verwechslung.</div></div>
      <div class="card" style="max-width:520px"><h2>Falsch erkannt (Beispiele: richtig → erkannt)</h2><div id="wrong"></div></div>
    </div>
  </div>
  <div id="err"></div>

<script>
// ---- MNIST-Vorverarbeitung (reine Arrays, ohne Canvas -> testbar) ----------
// gray: Float32Array W*H (0..1, H = W wenn weggelassen); box = Zeichengroesse im Trainingsbild (MNIST 20).
// Gibt Float32Array(784) oder null (leer).
function prepareDigit(gray, W, H, box) {
  H = H || W; box = box || 20;
  var thr = 0.1, x0 = W, y0 = H, x1 = -1, y1 = -1, x, y;
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) if (gray[y*W+x] > thr) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  var w = x1 - x0 + 1, h = y1 - y0 + 1, s = box / Math.max(w, h);
  var nw = Math.max(1, Math.round(w*s)), nh = Math.max(1, Math.round(h*s));
  var small = new Float32Array(nw*nh);
  for (var j = 0; j < nh; j++) for (var i = 0; i < nw; i++) {
    var sx0 = x0 + i*w/nw, sx1 = x0 + (i+1)*w/nw, sy0 = y0 + j*h/nh, sy1 = y0 + (j+1)*h/nh;
    var sum = 0, wt = 0;
    for (var yy = Math.floor(sy0); yy < Math.ceil(sy1); yy++) {
      var fy = Math.min(yy+1, sy1) - Math.max(yy, sy0);
      for (var xx = Math.floor(sx0); xx < Math.ceil(sx1); xx++) {
        var fx = Math.min(xx+1, sx1) - Math.max(xx, sx0), f = fx*fy;
        sum += gray[yy*W+xx]*f; wt += f;
      }
    }
    small[j*nw+i] = wt ? sum/wt : 0;
  }
  var ox = Math.floor((28-nw)/2), oy = Math.floor((28-nh)/2), m = 0, cx = 0, cy = 0;
  for (j = 0; j < nh; j++) for (i = 0; i < nw; i++) {
    var v = small[j*nw+i]; m += v; cx += v*(ox+i); cy += v*(oy+j);
  }
  var dx = m ? Math.round(14 - cx/m) : 0, dy = m ? Math.round(14 - cy/m) : 0;
  var out = new Float32Array(784);
  for (j = 0; j < nh; j++) for (i = 0; i < nw; i++) {
    var X = ox+i+dx, Y = oy+j+dy;
    if (X >= 0 && X < 28 && Y >= 0 && Y < 28) out[Y*28+X] = small[j*nw+i];
  }
  return out;
}

// Trennt eine breite Zeichnung in einzelne Ziffern (freie Anordnung, von links nach rechts).
// gray: Float32Array W*H (0..1). Gibt [{x0, x1, px(784)}] zurueck. box wie bei prepareDigit.
// ratio: ab dieser Breite (im Verhaeltnis zur Hoehe) wird geteilt; unit: typische Zeichenbreite (Hoehe = 1).
function segmentDigits(gray, W, H, box, ratio, unit) {
  ratio = ratio || 1.15; unit = unit || 0.65;
  var thr = 0.1, GAP = 10, MIN_INK = 40, col = new Float32Array(W), x, y;
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) if (gray[y*W+x] > thr) col[x]++;
  var runs = [], start = -1, lastInk = -1;                       // Tintenspalten, kleine Luecken verschmelzen
  for (x = 0; x < W; x++) if (col[x] > 0) {
    if (start < 0) start = x; else if (x - lastInk > GAP + 1) { runs.push([start, lastInk]); start = x; }
    lastInk = x;
  }
  if (start >= 0) runs.push([start, lastInk]);
  function height(a, b) {
    var t = H, bt = -1;
    for (var yy = 0; yy < H; yy++) for (var xx = a; xx <= b; xx++) if (gray[yy*W+xx] > thr) { if (yy < t) t = yy; if (yy > bt) bt = yy; break; }
    return bt - t + 1;
  }
  function split(a, b, out) {                                    // zu breit fuer eine Ziffer -> in n Teile, Schnitt am duennsten Punkt nahe der Mitte
    var w = b - a + 1, h = height(a, b);
    if (w > 30 && w > ratio * h) {
      var n = Math.max(2, Math.round(w / (unit * h))), r = Math.floor(0.12 * w / n), from = a;
      for (var k = 1; k < n; k++) {
        var ideal = Math.round(a + w * k / n), best = ideal;
        for (var xx = ideal - r; xx <= ideal + r; xx++) if (col[xx] < col[best]) best = xx;
        out.push([from, best]); from = best + 1;
      }
      out.push([from, b]);
    } else out.push([a, b]);
  }
  var parts = []; runs.forEach(function (r) { split(r[0], r[1], parts); });
  var tallest = 0, result = [];
  parts.forEach(function (r) { r.push(height(r[0], r[1])); if (r[2] > tallest) tallest = r[2]; });
  parts.forEach(function (r) {
    var ink = 0, sw = r[1] - r[0] + 1, i, j;
    for (i = r[0]; i <= r[1]; i++) ink += col[i];
    if (ink < MIN_INK || r[2] < 0.3 * tallest) return;           // Staubkorn / Punkt neben echten Ziffern
    var crop = new Float32Array(sw * H);
    for (j = 0; j < H; j++) for (i = 0; i < sw; i++) crop[j*sw+i] = gray[j*W + r[0] + i];
    var px = prepareDigit(crop, sw, H, box);
    if (px) result.push({x0: r[0], x1: r[1], px: px});
  });
  return result;
}

// Ordnet Striche (je [[x,y],...]) zu Zeichen, in der Reihenfolge des Zeichnens: Ein Strich haengt sich an das
// Zeichen, mit dem er sich waagerecht am staerksten ueberdeckt (mindestens zur Haelfte des schmaleren) und das
// senkrecht nah liegt (i-Punkt, T-Balken, Kreuz). Sonst beginnt er ein neues Zeichen. So bleiben sich nur
// beruehrende Zeichen getrennt, und ein Strich zwischen zwei Zeichen zieht sie nicht zusammen.
// Gibt [{ids, x0, x1, y0, y1}] von links nach rechts zurueck. R = Pinselradius.
function groupStrokes(strokes, R) {
  var groups = [];
  strokes.forEach(function (st, id) {
    var a = 1e9, b = -1e9, c = 1e9, d = -1e9;
    st.forEach(function (p) { if (p[0] < a) a = p[0]; if (p[0] > b) b = p[0]; if (p[1] < c) c = p[1]; if (p[1] > d) d = p[1]; });
    var S = {x0: a - R, x1: b + R, y0: c - R, y1: d + R}, best = null, bestScore = 0;
    groups.forEach(function (g) {
      var ov = Math.min(S.x1, g.x1) - Math.max(S.x0, g.x0), mw = Math.min(S.x1 - S.x0, g.x1 - g.x0);
      var gap = Math.max(0, Math.max(S.y0, g.y0) - Math.min(S.y1, g.y1)), mh = Math.max(S.y1 - S.y0, g.y1 - g.y0);
      var score = ov > 0 ? ov / mw : 0;
      if (score >= 0.5 && gap <= 0.5 * mh && score > bestScore) { best = g; bestScore = score; }
    });
    if (!best) { groups.push({ids: [id], x0: S.x0, x1: S.x1, y0: S.y0, y1: S.y1}); return; }
    best.ids.push(id); best.x0 = Math.min(best.x0, S.x0); best.x1 = Math.max(best.x1, S.x1);
    best.y0 = Math.min(best.y0, S.y0); best.y1 = Math.max(best.y1, S.y1);
  });
  groups.forEach(function (g) { g.x0 = Math.floor(g.x0); g.x1 = Math.ceil(g.x1); });
  groups.sort(function (p, q) { return p.x0 - q.x0; });
  return groups;
}
// ---- Ende Vorverarbeitung ---------------------------------------------------

if (typeof document !== "undefined") (function () {
  var $ = function (id) { return document.getElementById(id); };
  var cv = $("draw"), ctx = cv.getContext("2d");
  var bars = $("bars"), err = $("err");
  var rows = [], labels = [], st = null, pollTimer = null;

  function post(url, obj) {
    return fetch(url, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(obj || {}) })
      .then(function (r) { return r.json(); })
      .then(function (o) { if (o.error) throw new Error(o.error); return o; });
  }
  function buildBars(l) {
    labels = l; bars.innerHTML = ""; rows = [];
    $("lblsel").innerHTML = "";
    l.forEach(function (name, i) { var op = document.createElement("option"); op.value = i; op.textContent = name; $("lblsel").appendChild(op); });
    l.forEach(function (name) {
      var el = document.createElement("div"); el.className = "bar";
      el.innerHTML = '<span class="lbl"></span><div class="track"><div class="fill"></div></div><span class="pct">0%</span>';
      el.querySelector(".lbl").textContent = name; bars.appendChild(el); rows.push(el);
    });
  }

  // ---------------- Zeichnen ----------------
  var CW = 960, CH = 280, boxes = $("boxes"), tiles = $("tiles"), combined = $("combined");
  var selected = 0, shown = [], boxSize = 20, ownCount = 0, strokes = [];
  function clearCanvas() { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, CW, CH); }
  function showBars(r) {
    rows.forEach(function (row, i) {
      row.className = "bar" + (r && i === r.digit ? " top" : "");
      row.querySelector(".fill").style.width = r ? (r.probs[i]*100).toFixed(1) + "%" : "0";
      row.querySelector(".pct").textContent = r ? (r.probs[i]*100).toFixed(0) + "%" : "0%";
    });
  }
  function reset() {
    clearCanvas(); strokes = []; boxes.innerHTML = ""; tiles.innerHTML = ""; shown = []; selected = 0; err.textContent = "";
    combined.textContent = "Zeichne etwas …"; combined.style.color = "#fff"; combined.style.fontSize = "22px"; showBars(null);
  }
  ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 22;
  var drawing = false, last = null, timer = null, busy = false, dirty = false;
  function pos(e) { var r = cv.getBoundingClientRect(); return [(e.clientX-r.left)*CW/r.width, (e.clientY-r.top)*CH/r.height]; }
  cv.addEventListener("pointerdown", function (e) {
    cv.setPointerCapture(e.pointerId); drawing = true; last = pos(e); strokes.push([last.slice()]);
    ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(last[0]+0.01, last[1]); ctx.stroke(); e.preventDefault();
  });
  cv.addEventListener("pointermove", function (e) {
    if (!drawing) return; var p = pos(e);
    ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(p[0], p[1]); ctx.stroke(); last = p; strokes[strokes.length - 1].push(p);
    if (!timer) timer = setTimeout(function () { timer = null; predict(); }, 250);
  });
  function up() { if (drawing) { drawing = false; predict(); } }
  cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);

  var rc = document.createElement("canvas");
  function renderGroup(g) {                       // nur die Striche dieses Zeichens neu zeichnen (Nachbarn bleiben draussen)
    var w = Math.max(1, g.x1 - g.x0 + 1); rc.width = w; rc.height = CH;
    var c = rc.getContext("2d"); c.fillStyle = "#000"; c.fillRect(0, 0, w, CH);
    c.lineCap = "round"; c.lineJoin = "round"; c.strokeStyle = "#fff"; c.lineWidth = 22;
    g.ids.forEach(function (id) {
      var pts = strokes[id]; c.beginPath(); c.moveTo(pts[0][0] - g.x0, pts[0][1]);
      if (pts.length === 1) c.lineTo(pts[0][0] - g.x0 + 0.01, pts[0][1]);
      for (var k = 1; k < pts.length; k++) c.lineTo(pts[k][0] - g.x0, pts[k][1]);
      c.stroke();
    });
    var d = c.getImageData(0, 0, w, CH).data, gr = new Float32Array(w * CH);
    for (var i = 0; i < gr.length; i++) gr[i] = d[i*4] / 255;
    return {gray: gr, w: w};
  }
  function grab() {
    var groups = groupStrokes(strokes, 11), tallest = 0, out = [];
    groups.forEach(function (g) { tallest = Math.max(tallest, g.y1 - g.y0); });
    groups.forEach(function (g) {
      var h = g.y1 - g.y0; if (h < 30 || h < 0.3 * tallest) return;     // Punkt/Fleck neben echten Zeichen
      var r = renderGroup(g);
      segmentDigits(r.gray, r.w, CH, boxSize, 1.9, 0.9).forEach(function (sg) {   // nur sehr breite Einzelstriche werden noch geteilt
        out.push({x0: sg.x0 + g.x0, x1: sg.x1 + g.x0, px: sg.px});
      });
    });
    out.sort(function (p, q) { return p.x0 - q.x0; });
    return out;
  }
  function drawTile(c, px) {
    var im = c.getContext("2d").createImageData(28, 28);
    for (var i = 0; i < 784; i++) { var v = Math.round(px[i]*255); im.data[i*4]=im.data[i*4+1]=im.data[i*4+2]=v; im.data[i*4+3]=255; }
    c.getContext("2d").putImageData(im, 0, 0);
  }
  function select(i) {
    selected = i; showBars(shown[i]); if (shown[i]) $("lblsel").value = shown[i].digit;
    Array.prototype.forEach.call(tiles.children, function (t, k) { t.classList.toggle("sel", k === i); });
  }
  function render(segs, res) {
    boxes.innerHTML = ""; tiles.innerHTML = ""; var text = "", anyLow = false;
    shown = segs.map(function (s, i) { return {digit: res[i].digit, probs: res[i].probs, px: s.px}; });
    segs.forEach(function (s, i) {
      var r = shown[i], conf = r.probs[r.digit], low = conf < 0.5; anyLow = anyLow || low; text += labels[r.digit];
      var box = document.createElement("div"); box.className = "box" + (low ? " low" : "");
      box.style.left = (s.x0/CW*100) + "%"; box.style.width = ((s.x1 - s.x0 + 1)/CW*100) + "%";
      box.innerHTML = "<span></span>"; box.firstChild.textContent = labels[r.digit]; boxes.appendChild(box);
      var t = document.createElement("div"); t.className = "tile" + (low ? " low" : "");
      var c = document.createElement("canvas"); c.width = 28; c.height = 28; drawTile(c, s.px); t.appendChild(c);
      t.insertAdjacentHTML("beforeend", "<b></b><i></i>"); t.querySelector("b").textContent = labels[r.digit];
      t.querySelector("i").textContent = (conf*100).toFixed(0) + " %";
      t.onclick = function () { select(i); }; tiles.appendChild(t);
    });
    combined.textContent = text; combined.style.fontSize = "40px"; combined.style.color = anyLow ? "#ffa62b" : "#e94560";
    select(Math.min(selected, segs.length - 1));
  }
  function predict() {
    if (busy) { dirty = true; return; }
    var segs = grab();
    if (!segs.length) { reset(); return; }
    busy = true; err.textContent = "";
    post("/predict_batch", {images: segs.map(function (s) { return Array.from(s.px); })})
      .then(function (o) { render(segs, o.results); })
      .catch(function (e) { err.textContent = "Fehler: " + e.message; })
      .then(function () { busy = false; if (dirty) { dirty = false; predict(); } });
  }
  $("clear").onclick = reset; $("go").onclick = predict;
  document.addEventListener("keydown", function (e) {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || $("view-draw").classList.contains("hide")) return;
    if (e.key === "Enter") predict(); else if (e.key === "Escape" || e.key === "Delete" || e.key === "Backspace") reset();
  });

  function updOwn() { $("ownc").textContent = "Eigene Beispiele: " + ownCount; $("ownt").textContent = "Eigene Beispiele: " + ownCount; }
  $("save").onclick = function () {
    var r = shown[selected]; if (!r) { err.textContent = "Erst etwas zeichnen und eine Kachel wählen."; return; }
    post("/sample", {dataset: $("dsel").value, label: parseInt($("lblsel").value, 10),
                     pixels: Array.prototype.map.call(r.px, function (v) { return Math.round(v*255); })})
      .then(function (o) { ownCount = o.count; updOwn(); err.textContent = ""; refresh(); })
      .catch(function (e) { err.textContent = "Fehler: " + e.message; });
  };
  $("undo").onclick = function () {
    post("/sample_undo", {dataset: $("dsel").value}).then(function (o) { ownCount = o.count; updOwn(); refresh(); })
      .catch(function (e) { err.textContent = "Fehler: " + e.message; });
  };

  // ---------------- Tabs / Datensatz ----------------
  function tab(name) {
    $("view-draw").classList.toggle("hide", name !== "draw"); $("view-train").classList.toggle("hide", name !== "train");
    $("tab-draw").classList.toggle("on", name === "draw"); $("tab-train").classList.toggle("on", name === "train");
    if (name === "train") renderTrain();
  }
  $("tab-draw").onclick = function () { tab("draw"); }; $("tab-train").onclick = function () { tab("train"); };
  $("dsel").onchange = function () {
    post("/use", {dataset: this.value}).then(function () { return refresh(true); })
      .catch(function (e) { err.textContent = "Fehler: " + e.message; });
  };

  // ---------------- Diagramme ----------------
  function ema(pts, a) { var out = [], v = null; pts.forEach(function (p) { v = v === null ? p[1] : a*p[1] + (1-a)*v; out.push([p[0], v]); }); return out; }
  function plot(id, series, ymin, ymax, xmax) {
    var c = $(id), g = c.getContext("2d"), w = c.width, h = c.height, L = 44, R = 10, T = 10, B = 24;
    g.clearRect(0, 0, w, h); g.font = "11px sans-serif"; g.fillStyle = "#9aa4bf"; g.strokeStyle = "#26335a"; g.lineWidth = 1;
    for (var i = 0; i <= 4; i++) {
      var y = T + (h-T-B)*i/4, val = ymax - (ymax-ymin)*i/4;
      g.beginPath(); g.moveTo(L, y); g.lineTo(w-R, y); g.stroke(); g.fillText(val.toFixed(2), 4, y+4);
    }
    var X = function (x) { return L + (w-L-R) * Math.min(1, x / Math.max(1, xmax)); };
    var Y = function (v) { return T + (h-T-B) * (1 - (Math.min(ymax, Math.max(ymin, v)) - ymin) / (ymax-ymin)); };
    series.forEach(function (s) {
      if (!s.pts.length) return;
      g.strokeStyle = s.color; g.fillStyle = s.color; g.lineWidth = s.dots ? 1.5 : 2; g.beginPath();
      s.pts.forEach(function (p, k) { k ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])); }); g.stroke();
      if (s.dots) s.pts.forEach(function (p) { g.beginPath(); g.arc(X(p[0]), Y(p[1]), 4, 0, 7); g.fill(); });
    });
  }
  function confusion(m) {
    var c = $("c-conf"), g = c.getContext("2d"), n = m.length, cell = c.width / n, mx = 1, i, j;
    g.clearRect(0, 0, c.width, c.height);
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) if (i !== j) mx = Math.max(mx, m[i][j]);
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) {
      var v = m[i][j], rowsum = m[i].reduce(function (a, b) { return a + b; }, 0) || 1;
      if (i === j) g.fillStyle = "rgba(62,207,142," + (0.15 + 0.85*v/rowsum).toFixed(2) + ")";
      else g.fillStyle = v ? "rgba(233,69,96," + (0.25 + 0.75*Math.sqrt(v/mx)).toFixed(2) + ")" : "rgba(255,255,255,0.03)";
      g.fillRect(j*cell, i*cell, cell-1, cell-1);
      if (n <= 12) { g.fillStyle = "#fff"; g.font = "11px sans-serif"; g.textAlign = "center"; g.fillText(v, j*cell+cell/2, i*cell+cell/2+4); }
    }
  }
  function wrong(list) {
    var box = $("wrong"); box.innerHTML = "";
    list.forEach(function (e) {
      var d = document.createElement("div"); d.className = "ex";
      var c = document.createElement("canvas"); c.width = 28; c.height = 28;
      var im = c.getContext("2d").createImageData(28, 28);
      for (var i = 0; i < 784; i++) { im.data[i*4]=im.data[i*4+1]=im.data[i*4+2]=e.px[i]; im.data[i*4+3]=255; }
      c.getContext("2d").putImageData(im, 0, 0); d.appendChild(c);
      var t = document.createElement("div"); t.textContent = labels[e.true] + " → " + labels[e.pred] + " (" + Math.round(e.conf*100) + "%)"; d.appendChild(t);
      box.appendChild(d);
    });
  }

  // ---------------- Training-Ansicht ----------------
  function renderTrain() {
    if (!st) return; var t = st.train, running = ["loading","training","evaluating"].indexOf(t.state) >= 0;
    $("start").disabled = running || !st.can_train; $("ft").disabled = running || !st.can_finetune; $("stop").disabled = !running; $("dsel").disabled = running;
    $("prog").style.width = (t.steps_total ? Math.min(100, 100*t.step/t.steps_total) : (t.state === "done" ? 100 : 0)) + "%";
    var msg = t.message || (st.can_train ? "Bereit." : "Training nur mit dem CNN (ohne --mlp).");
    if (t.state === "training") msg = "Epoche " + Math.min(t.epoch+1, t.epochs) + " von " + t.epochs + " · Schritt " + t.step + " von " + t.steps_total;
    $("tmsg").textContent = msg; $("tmsg").style.color = t.state === "error" ? "#ffa62b" : "#fff";
    var xmax = t.steps_total || (t.batches.length ? t.batches[t.batches.length-1][0] : 1);
    var bl = ema(t.batches.map(function (b) { return [b[0], b[1]]; }), 0.2), ba = ema(t.batches.map(function (b) { return [b[0], b[2]]; }), 0.2);
    var lmax = Math.max(0.5, Math.ceil(Math.max.apply(null, bl.map(function (p) { return p[1]; }).concat([0.5]))*10)/10);
    plot("c-loss", [{pts: bl, color: "#e94560"}, {pts: t.history.map(function (h) { return [h.step, h.val_loss]; }), color: "#ffa62b", dots: true}], 0, lmax, xmax);
    var amin = ba.length && Math.min.apply(null, ba.map(function (p) { return p[1]; })) > 0.8 ? 0.8 : 0;
    plot("c-acc", [{pts: ba, color: "#3ecf8e"}, {pts: t.history.map(function (h) { return [h.step, h.val_acc]; }), color: "#ffa62b", dots: true}], amin, 1, xmax);
    $("res").classList.toggle("hide", !t.result);
    if (t.result) {
      $("accl").textContent = "· Testgenauigkeit " + (t.result.acc*100).toFixed(2) + " % (" + t.result.n_wrong + " von " + t.result.n_test + " falsch)";
      confusion(t.result.confusion); wrong(t.result.examples);
    }
  }
  var DS = {};
  $("start").onclick = function () {
    err.textContent = ""; post("/train", {dataset: $("dsel").value, epochs: parseInt($("epochs").value, 10) || 5})
      .then(function () { return refresh(); }).catch(function (e) { err.textContent = "Fehler: " + e.message; });
  };
  $("ft").onclick = function () {
    err.textContent = ""; post("/train", {dataset: $("dsel").value, epochs: Math.min(5, parseInt($("epochs").value, 10) || 3), mode: "finetune"})
      .then(function () { return refresh(); }).catch(function (e) { err.textContent = "Fehler: " + e.message; });
  };
  $("stop").onclick = function () { post("/stop").then(refresh); };

  // ---------------- Status holen ----------------
  var lastDs = null;
  function refresh(force) {
    return fetch("/status").then(function (r) { return r.json(); }).then(function (o) {
      st = o; DS = {};
      var sel = $("dsel");
      if (sel.options.length !== o.datasets.length) {
        sel.innerHTML = ""; o.datasets.forEach(function (d) { var op = document.createElement("option"); op.value = d.key; op.textContent = d.title; sel.appendChild(op); });
      }
      o.datasets.forEach(function (d) { DS[d.key] = d; });
      if (document.activeElement !== sel) sel.value = o.dataset;
      if (force || lastDs !== o.dataset || labels.length !== o.labels.length) { buildBars(o.labels); reset(); lastDs = o.dataset; }
      boxSize = o.box || 20; ownCount = o.own || 0; updOwn();
      $("model").textContent = "Modell: " + o.model_info + (o.engine_error ? " – " + o.engine_error : "");
      $("title").textContent = o.title;
      renderTrain();
      var running = ["loading","training","evaluating"].indexOf(o.train.state) >= 0;
      clearTimeout(pollTimer); pollTimer = setTimeout(refresh, running ? 600 : 3000);
    }).catch(function () { clearTimeout(pollTimer); pollTimer = setTimeout(refresh, 3000); });
  }
  buildBars(["0","1","2","3","4","5","6","7","8","9"]); reset(); refresh(true);
})();
if (typeof module !== "undefined") module.exports = { prepareDigit: prepareDigit, segmentDigits: segmentDigits, groupStrokes: groupStrokes };
</script></body></html>
"""


# =====================================================================
# Server
# =====================================================================

def make_handler(engine, trainer, samples):
    page = PAGE.encode("utf-8")

    def status():
        ds = []
        for k, d in DATASETS.items():
            p = os.path.join(HERE, d["model"])
            ds.append({"key": k, "title": d["title"], "labels": d["labels"], "has_model": os.path.exists(p)})
        own = samples.count(engine.key)
        has_model = os.path.exists(os.path.join(HERE, DATASETS[engine.key]["model"]))
        return {"dataset": engine.key, "labels": engine.labels, "datasets": ds, "box": engine.box,
                "title": ("Ziffern-Erkennung" if engine.key == "mnist" else DATASETS[engine.key]["title"]),
                "model_info": engine.model_info, "engine_error": engine.error,
                "own": own, "can_train": not engine.use_mlp,
                "can_finetune": (not engine.use_mlp) and has_model and own >= 5,
                "train": trainer.snapshot()}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            elif self.path == "/status":
                self._json(200, status())
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/predict":
                    px = np.asarray(body["pixels"], dtype=np.float32)
                    if px.shape != (784,):
                        raise ValueError("erwarte 784 Pixel")
                    probs = engine.predict(np.clip(px, 0.0, 1.0))
                    return self._json(200, {"probs": [float(p) for p in probs], "digit": int(np.argmax(probs))})
                if self.path == "/predict_batch":
                    px = np.asarray(body["images"], dtype=np.float32)
                    if px.ndim != 2 or px.shape[1] != 784 or not 1 <= len(px) <= 30:
                        raise ValueError("erwarte 1 bis 30 Bilder mit je 784 Pixeln")
                    probs = engine.predict_batch(np.clip(px, 0.0, 1.0))
                    return self._json(200, {"results": [
                        {"probs": [float(v) for v in p], "digit": int(np.argmax(p))} for p in probs]})
                if self.path == "/use":
                    if trainer.running():
                        raise RuntimeError("Waehrend des Trainings nicht umschaltbar")
                    key = body.get("dataset")
                    if key not in DATASETS:
                        raise ValueError("Unbekannter Datensatz")
                    engine.load(key)
                    return self._json(200, {"ok": True})
                if self.path == "/sample":
                    key = body.get("dataset", engine.key)
                    if key not in DATASETS:
                        raise ValueError("Unbekannter Datensatz")
                    px = np.asarray(body["pixels"], dtype=np.float32)
                    label = int(body["label"])
                    if px.shape != (784,) or not 0 <= label < len(DATASETS[key]["labels"]):
                        raise ValueError("ungueltiges Beispiel")
                    count = samples.add(key, np.clip(np.rint(px), 0, 255).astype(np.uint8), label)
                    return self._json(200, {"ok": True, "count": count})
                if self.path == "/sample_undo":
                    key = body.get("dataset", engine.key)
                    if key not in DATASETS:
                        raise ValueError("Unbekannter Datensatz")
                    return self._json(200, {"ok": True, "count": samples.undo(key)})
                if self.path == "/train":
                    key = body.get("dataset", "mnist")
                    epochs = max(1, min(50, int(body.get("epochs", 5))))
                    mode = "finetune" if body.get("mode") == "finetune" else "scratch"
                    trainer.start(key, epochs, mode)
                    return self._json(200, {"ok": True})
                if self.path == "/stop":
                    trainer.stop()
                    return self._json(200, {"ok": True})
                self._send(404, b"not found", "text/plain")
            except Exception as e:
                self._json(400, {"error": str(e)})

        def log_message(self, *a):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlp", action="store_true", help="MLP (weights.npz) statt CNN; nur Zeichnen")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    engine = Engine(args.mlp)
    samples = Samples()
    trainer = Trainer(engine, samples)
    print(f"Modell: {engine.model_info}\n  Ordner: {HERE}")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, trainer, samples))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Laeuft auf {url}  (Strg+C zum Beenden)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nBeendet.")


if __name__ == "__main__":
    main()
