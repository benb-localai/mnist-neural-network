#!/usr/bin/env python3
"""
Ziffern & Co. im Browser: zeichnen, testen und dem Training zusehen.

    python3 draw_web.py            # CNN (Keras): Tabs "Zeichnen" und "Training"
    python3 draw_web.py --mlp      # MLP (weights.npz): nur Zeichnen
    python3 draw_web.py --port 9000 --no-browser

Python liefert eine kleine Webseite und fuehrt Vorhersage und Training aus.
Tab "Zeichnen": Zeichnung wird MNIST-gerecht vorbereitet (ausschneiden, 20x20,
Schwerpunkt zentrieren) und live erkannt.
Tab "Training": Lernkurven live, danach Verwechslungsmatrix und falsch
erkannte Beispiele. Ein bestehendes Modell wird vor dem Ueberschreiben
als *_alt_<datum>.keras gesichert; bei "Stopp" wird nichts gespeichert.

Neue Datensaetze: einen Eintrag in DATASETS (unten) ergaenzen.
"""

import argparse
import json
import os
import shutil
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def file_info(path):
    """z. B. 'mnist_cnn.keras vom 21.12.2026 17:03' - zeigt, welches Training geladen ist."""
    return f"{os.path.basename(path)} vom {time.strftime('%d.%m.%Y %H:%M', time.localtime(os.path.getmtime(path)))}"


# =====================================================================
# Datensaetze (hier neue eintragen)
#   loader() -> (x_train, y_train), (x_test, y_test)
#   x: float32 (N, 28, 28, 1) in 0..1,  y: int (N,)
# =====================================================================

def _load_mnist():
    import keras_cnn
    return keras_cnn.load_data()


DATASETS = {
    "mnist": {
        "title": "MNIST (Ziffern)",
        "labels": [str(i) for i in range(10)],
        "loader": _load_mnist,
        "model": "mnist_cnn.keras",
    },
}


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
            self.key, self.predict_fn, self.error = key, None, ""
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
                    self.model_info = f"CNN (Keras) - {file_info(path)}"
            except Exception as e:
                self.error = f"Modell konnte nicht geladen werden: {e}"
                self.model_info = "Ladefehler"

    def predict(self, px):
        with self.lock:
            if self.predict_fn is None:
                raise RuntimeError(self.error or f"Kein Modell fuer {DATASETS[self.key]['title']} - im Tab Training trainieren")
            return self.predict_fn(px)


# =====================================================================
# Training (laeuft in eigenem Thread, Zustand wird per /status gelesen)
# =====================================================================

class Trainer:
    MAX_BATCH_POINTS = 1500

    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()
        self.stop_flag = False
        self.s = self._fresh()

    @staticmethod
    def _fresh(**kw):
        d = {"state": "idle", "dataset": "", "epochs": 0, "epoch": 0, "step": 0, "steps_total": 0,
             "batches": [], "history": [], "message": "", "result": None}
        d.update(kw)
        return d

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.s))

    def running(self):
        return self.s["state"] in ("loading", "training", "evaluating")

    def start(self, key, epochs):
        if self.engine.use_mlp:
            raise RuntimeError("Training im Browser nur fuer das CNN (ohne --mlp)")
        if key not in DATASETS:
            raise RuntimeError("Unbekannter Datensatz")
        with self.lock:
            if self.running():
                raise RuntimeError("Es laeuft schon ein Training")
            self.stop_flag = False
            self.s = self._fresh(state="loading", dataset=key, epochs=epochs, message="Lade Daten und TensorFlow ...")
        threading.Thread(target=self._run, args=(key, epochs), daemon=True).start()

    def stop(self):
        self.stop_flag = True

    def _set(self, **kw):
        with self.lock:
            self.s.update(kw)

    def _run(self, key, epochs):
        try:
            import tensorflow as tf
            import keras_cnn
            ds = DATASETS[key]
            (x_tr, y_tr), (x_te, y_te) = ds["loader"]()
            n_cls = len(ds["labels"])
            model = keras_cnn.build_model(n_cls)
            trainer = self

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

            model.fit(x_tr, y_tr, epochs=epochs, batch_size=128, validation_split=0.1,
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

            path = os.path.join(HERE, ds["model"])
            note = ""
            if os.path.exists(path):
                stem, ext = os.path.splitext(path)
                backup = f"{stem}_alt_{time.strftime('%Y%m%d-%H%M')}{ext}"
                shutil.copy2(path, backup)
                note = f" (altes Modell gesichert als {os.path.basename(backup)})"
            model.save(path)
            self.engine.load(key)
            self._set(state="done", message=f"Fertig: Testgenauigkeit {acc*100:.2f} %{note}",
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
  #draw { background:#000; border:2px solid #333; border-radius:8px; touch-action:none; cursor:crosshair; width:280px; height:280px; display:block; }
  .hint { font-size:13px; opacity:.6; margin-top:8px; text-align:center; }
  .btns { display:flex; gap:10px; margin-top:12px; justify-content:center; align-items:center; flex-wrap:wrap; }
  button { border:0; border-radius:8px; padding:10px 18px; font-size:15px; font-weight:600; color:#fff; cursor:pointer; }
  button:disabled { opacity:.4; cursor:default; }
  #clear, #stop { background:var(--red); } #go { background:var(--blue); } #start { background:var(--ok); color:#06210f; }
  .bars { width:300px; max-height:420px; overflow:auto; }
  .bar { display:flex; align-items:center; gap:8px; height:22px; font-size:13px; }
  .bar .lbl { width:22px; text-align:right; opacity:.85; }
  .bar .track { flex:1; background:#0e1730; border-radius:4px; height:14px; overflow:hidden; }
  .bar .fill { height:100%; width:0; background:var(--purple); transition:width .12s; }
  .bar.top .fill { background:var(--red); }
  .bar .pct { width:44px; text-align:right; font-variant-numeric:tabular-nums; opacity:.8; }
  #result { font-size:34px; font-weight:700; text-align:center; margin-top:10px; min-height:44px; }
  #seen { width:84px; height:84px; image-rendering:pixelated; border:1px solid #333; border-radius:4px; background:#000; }
  .seen { display:flex; align-items:center; gap:10px; font-size:12px; opacity:.7; margin-top:12px; }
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

  <div id="view-draw" class="row">
    <div class="card">
      <canvas id="draw" width="280" height="280"></canvas>
      <div class="btns"><button id="clear">Löschen</button><button id="go">Vorhersage</button></div>
      <div class="hint">Mit Maus oder Finger zeichnen &middot; Enter = raten &middot; Esc = löschen</div>
    </div>
    <div class="card">
      <div class="bars" id="bars"></div>
      <div id="result">Zeichne etwas …</div>
      <div class="seen"><canvas id="seen" width="28" height="28"></canvas><span>So sieht das Modell die Zeichnung<br>(zentriert, 28×28)</span></div>
    </div>
  </div>

  <div id="view-train" class="hide" style="width:100%;max-width:980px">
    <div class="card">
      <div class="btns" style="justify-content:flex-start;margin:0">
        <label>Epochen <input type="number" id="epochs" value="5" min="1" max="50" style="width:70px"></label>
        <button id="start">Training starten</button><button id="stop" disabled>Stopp</button>
        <span class="hint" style="margin:0">Datensatz oben wählen. Ein vorhandenes Modell wird vorher gesichert.</span>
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
// gray: Float32Array W*W (0..1). Gibt Float32Array(784) oder null (leer).
function prepareDigit(gray, W) {
  var thr = 0.1, x0 = W, y0 = W, x1 = -1, y1 = -1, x, y;
  for (y = 0; y < W; y++) for (x = 0; x < W; x++) if (gray[y*W+x] > thr) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  var w = x1 - x0 + 1, h = y1 - y0 + 1, s = 20 / Math.max(w, h);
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
// ---- Ende Vorverarbeitung ---------------------------------------------------

if (typeof document !== "undefined") (function () {
  var $ = function (id) { return document.getElementById(id); };
  var W = 280, cv = $("draw"), ctx = cv.getContext("2d");
  var seen = $("seen"), sctx = seen.getContext("2d");
  var bars = $("bars"), result = $("result"), err = $("err");
  var rows = [], labels = [], st = null, pollTimer = null;

  function post(url, obj) {
    return fetch(url, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(obj || {}) })
      .then(function (r) { return r.json(); })
      .then(function (o) { if (o.error) throw new Error(o.error); return o; });
  }
  function buildBars(l) {
    labels = l; bars.innerHTML = ""; rows = [];
    l.forEach(function (name) {
      var el = document.createElement("div"); el.className = "bar";
      el.innerHTML = '<span class="lbl"></span><div class="track"><div class="fill"></div></div><span class="pct">0%</span>';
      el.querySelector(".lbl").textContent = name; bars.appendChild(el); rows.push(el);
    });
  }

  // ---------------- Zeichnen ----------------
  function clearCanvas() { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, W); }
  function reset() {
    clearCanvas(); sctx.clearRect(0, 0, 28, 28); err.textContent = "";
    result.textContent = "Zeichne etwas …"; result.style.color = "#fff";
    rows.forEach(function (r) { r.className = "bar"; r.querySelector(".fill").style.width = "0"; r.querySelector(".pct").textContent = "0%"; });
  }
  ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 22;
  var drawing = false, last = null, timer = null, busy = false, dirty = false;
  function pos(e) { var r = cv.getBoundingClientRect(); return [(e.clientX-r.left)*W/r.width, (e.clientY-r.top)*W/r.height]; }
  cv.addEventListener("pointerdown", function (e) {
    cv.setPointerCapture(e.pointerId); drawing = true; last = pos(e);
    ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(last[0]+0.01, last[1]); ctx.stroke(); e.preventDefault();
  });
  cv.addEventListener("pointermove", function (e) {
    if (!drawing) return; var p = pos(e);
    ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(p[0], p[1]); ctx.stroke(); last = p;
    if (!timer) timer = setTimeout(function () { timer = null; predict(); }, 200);
  });
  function up() { if (drawing) { drawing = false; predict(); } }
  cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);

  function grab() {
    var data = ctx.getImageData(0, 0, W, W).data, g = new Float32Array(W*W);
    for (var i = 0; i < g.length; i++) g[i] = data[i*4] / 255;
    return prepareDigit(g, W);
  }
  function showSeen(px) {
    var im = sctx.createImageData(28, 28);
    for (var i = 0; i < 784; i++) { var v = Math.round(px[i]*255); im.data[i*4]=im.data[i*4+1]=im.data[i*4+2]=v; im.data[i*4+3]=255; }
    sctx.putImageData(im, 0, 0);
  }
  function predict() {
    if (busy) { dirty = true; return; }
    var px = grab(); if (!px) { reset(); return; }
    showSeen(px); busy = true; err.textContent = "";
    post("/predict", {pixels: Array.from(px)})
      .then(function (o) {
        var top = o.digit;
        rows.forEach(function (r, i) {
          r.className = "bar" + (i === top ? " top" : "");
          r.querySelector(".fill").style.width = (o.probs[i]*100).toFixed(1) + "%";
          r.querySelector(".pct").textContent = (o.probs[i]*100).toFixed(0) + "%";
        });
        result.textContent = labels[top] + "  (" + (o.probs[top]*100).toFixed(1) + "%)";
        result.style.color = o.probs[top] > 0.5 ? "#e94560" : "#ffa62b";
      })
      .catch(function (e) { err.textContent = "Fehler: " + e.message; })
      .then(function () { busy = false; if (dirty) { dirty = false; predict(); } });
  }
  $("clear").onclick = reset; $("go").onclick = predict;
  document.addEventListener("keydown", function (e) {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || $("view-draw").classList.contains("hide")) return;
    if (e.key === "Enter") predict(); else if (e.key === "Escape" || e.key === "Delete" || e.key === "Backspace") reset();
  });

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
    $("start").disabled = running || !st.can_train; $("stop").disabled = !running; $("dsel").disabled = running;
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
      $("model").textContent = "Modell: " + o.model_info + (o.engine_error ? " – " + o.engine_error : "");
      $("title").textContent = o.title;
      renderTrain();
      var running = ["loading","training","evaluating"].indexOf(o.train.state) >= 0;
      clearTimeout(pollTimer); pollTimer = setTimeout(refresh, running ? 600 : 3000);
    }).catch(function () { clearTimeout(pollTimer); pollTimer = setTimeout(refresh, 3000); });
  }
  buildBars(["0","1","2","3","4","5","6","7","8","9"]); reset(); refresh(true);
})();
if (typeof module !== "undefined") module.exports = { prepareDigit: prepareDigit };
</script></body></html>
"""


# =====================================================================
# Server
# =====================================================================

def make_handler(engine, trainer):
    page = PAGE.encode("utf-8")

    def status():
        ds = []
        for k, d in DATASETS.items():
            p = os.path.join(HERE, d["model"])
            ds.append({"key": k, "title": d["title"], "labels": d["labels"], "has_model": os.path.exists(p)})
        return {"dataset": engine.key, "labels": engine.labels, "datasets": ds,
                "title": ("Ziffern-Erkennung" if engine.key == "mnist" else DATASETS[engine.key]["title"]),
                "model_info": engine.model_info, "engine_error": engine.error,
                "can_train": not engine.use_mlp, "train": trainer.snapshot()}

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
                if self.path == "/use":
                    if trainer.running():
                        raise RuntimeError("Waehrend des Trainings nicht umschaltbar")
                    key = body.get("dataset")
                    if key not in DATASETS:
                        raise ValueError("Unbekannter Datensatz")
                    engine.load(key)
                    return self._json(200, {"ok": True})
                if self.path == "/train":
                    key = body.get("dataset", "mnist")
                    epochs = max(1, min(50, int(body.get("epochs", 5))))
                    trainer.start(key, epochs)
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
    trainer = Trainer(engine)
    print(f"Modell: {engine.model_info}\n  Ordner: {HERE}")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, trainer))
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
