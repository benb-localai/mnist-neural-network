#!/usr/bin/env python3
"""
Ziffern zeichnen im Browser — ohne Tkinter.

Python liefert nur eine kleine Webseite und fuehrt die Vorhersage aus.
Gezeichnet wird in einem HTML-Canvas, das auf jedem Mac/PC gleich laeuft.

    python3 draw_web.py            # CNN (mnist_cnn.keras)
    python3 draw_web.py --mlp      # MLP (weights.npz)
    python3 draw_web.py --port 9000 --no-browser

Die Seite macht das Bild "MNIST-gerecht": Ziffer ausschneiden, auf 20x20
skalieren und ueber den Schwerpunkt in ein 28x28-Bild zentrieren. Das ist
genau so, wie die MNIST-Trainingsbilder entstanden sind.
"""

import argparse
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def file_info(path):
    """z. B. 'mnist_cnn.keras vom 21.12.2026 17:03' - damit man sieht, welches Training geladen ist."""
    return f"{os.path.basename(path)} vom {time.strftime('%d.%m.%Y %H:%M', time.localtime(os.path.getmtime(path)))}"


# =====================================================================
# Modell laden -> predict(pixels[784]) -> 10 Wahrscheinlichkeiten
# =====================================================================

def load_predictor(use_mlp):
    if use_mlp:
        sys.path.insert(0, HERE)
        from mnist_nn import NeuralNetwork
        path = os.path.join(HERE, "weights.npz")
        if not os.path.exists(path):
            sys.exit("weights.npz fehlt - erst 'python3 mnist_nn.py train' ausfuehren")
        nn = NeuralNetwork.load(path)
        name = f"MLP (numpy) - {file_info(path)}"

        def predict(px):
            return np.asarray(nn.predict(px), dtype=float)   # px ist schon 0..1
        return name, predict

    path = os.path.join(HERE, "mnist_cnn.keras")
    if not os.path.exists(path):
        sys.exit("mnist_cnn.keras fehlt - erst 'python3 keras_cnn.py train' ausfuehren")
    import tensorflow as tf
    model = tf.keras.models.load_model(path)

    def predict(px):
        x = px.reshape(1, 28, 28, 1).astype("float32")
        return model.predict(x, verbose=0)[0].astype(float)
    return f"CNN (Keras) - {file_info(path)}", predict


# =====================================================================
# Webseite
# =====================================================================

PAGE = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<title>Ziffern-Erkennung</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#1a1a2e; --panel:#16213e; --red:#e94560; --purple:#533483; --blue:#0f3460; --amber:#ffa62b; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:#fff; font-family:-apple-system,Helvetica,Arial,sans-serif;
         display:flex; flex-direction:column; align-items:center; padding:24px; gap:18px; }
  h1 { font-size:18px; font-weight:600; margin:0; opacity:.85; }
  .row { display:flex; gap:24px; flex-wrap:wrap; justify-content:center; }
  .card { background:var(--panel); border-radius:12px; padding:16px; }
  #draw { background:#000; border:2px solid #333; border-radius:8px; touch-action:none; cursor:crosshair;
          width:280px; height:280px; display:block; }
  .hint { font-size:13px; opacity:.6; margin-top:8px; text-align:center; }
  .btns { display:flex; gap:10px; margin-top:12px; justify-content:center; }
  button { border:0; border-radius:8px; padding:10px 18px; font-size:15px; font-weight:600; color:#fff; cursor:pointer; }
  #clear { background:var(--red); } #go { background:var(--blue); }
  .bars { width:300px; }
  .bar { display:flex; align-items:center; gap:8px; height:24px; font-size:14px; }
  .bar .lbl { width:14px; text-align:right; opacity:.85; }
  .bar .track { flex:1; background:#0e1730; border-radius:4px; height:16px; overflow:hidden; }
  .bar .fill { height:100%; width:0; background:var(--purple); transition:width .12s; }
  .bar.top .fill { background:var(--red); }
  .bar .pct { width:48px; text-align:right; font-variant-numeric:tabular-nums; opacity:.8; }
  #result { font-size:34px; font-weight:700; text-align:center; margin-top:10px; min-height:44px; }
  #seen { width:84px; height:84px; image-rendering:pixelated; border:1px solid #333; border-radius:4px; background:#000; }
  .seen { display:flex; align-items:center; gap:10px; font-size:12px; opacity:.7; margin-top:12px; }
  #err { color:var(--amber); font-size:13px; min-height:18px; }
</style></head>
<body>
  <h1>Ziffern-Erkennung &mdash; __MODEL__</h1>
  <div class="row">
    <div class="card">
      <canvas id="draw" width="280" height="280"></canvas>
      <div class="btns"><button id="clear">Löschen</button><button id="go">Vorhersage</button></div>
      <div class="hint">Mit Maus oder Finger zeichnen &middot; Enter = raten &middot; Esc = löschen</div>
    </div>
    <div class="card">
      <div class="bars" id="bars"></div>
      <div id="result">Zeichne eine Ziffer …</div>
      <div class="seen"><canvas id="seen" width="28" height="28"></canvas><span>So sieht das Modell die Zeichnung<br>(zentriert, 28×28)</span></div>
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
  // Box-Filter-Verkleinerung der Ausschnitts auf nw x nh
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
  // zunaechst mittig einsetzen, dann Schwerpunkt auf (14,14) schieben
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
  var W = 280, cv = document.getElementById("draw"), ctx = cv.getContext("2d");
  var seen = document.getElementById("seen"), sctx = seen.getContext("2d");
  var bars = document.getElementById("bars"), result = document.getElementById("result"), err = document.getElementById("err");
  var rows = [];
  for (var d = 0; d < 10; d++) {
    var el = document.createElement("div"); el.className = "bar";
    el.innerHTML = '<span class="lbl">'+d+'</span><div class="track"><div class="fill"></div></div><span class="pct">0%</span>';
    bars.appendChild(el); rows.push(el);
  }
  function clearCanvas() { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, W); }
  function reset() {
    clearCanvas(); sctx.clearRect(0, 0, 28, 28); err.textContent = "";
    result.textContent = "Zeichne eine Ziffer …"; result.style.color = "#fff";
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
    if (!timer) timer = setTimeout(function () { timer = null; predict(); }, 200);   // live waehrend des Zeichnens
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
    fetch("/predict", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({pixels: Array.from(px)}) })
      .then(function (r) { return r.json(); })
      .then(function (o) {
        if (o.error) throw new Error(o.error);
        var top = o.digit;
        rows.forEach(function (r, i) {
          r.className = "bar" + (i === top ? " top" : "");
          r.querySelector(".fill").style.width = (o.probs[i]*100).toFixed(1) + "%";
          r.querySelector(".pct").textContent = (o.probs[i]*100).toFixed(0) + "%";
        });
        result.textContent = top + "  (" + (o.probs[top]*100).toFixed(1) + "%)";
        result.style.color = o.probs[top] > 0.5 ? "#e94560" : "#ffa62b";
      })
      .catch(function (e) { err.textContent = "Fehler: " + e.message; })
      .then(function () { busy = false; if (dirty) { dirty = false; predict(); } });
  }
  document.getElementById("clear").onclick = reset;
  document.getElementById("go").onclick = predict;
  document.addEventListener("keydown", function (e) {
    if (e.key === "Enter") predict(); else if (e.key === "Escape" || e.key === "Delete" || e.key === "Backspace") reset();
  });
  reset();
})();
if (typeof module !== "undefined") module.exports = { prepareDigit: prepareDigit };
</script></body></html>
"""


# =====================================================================
# Server
# =====================================================================

def make_handler(model_name, predict):
    page = PAGE.replace("__MODEL__", model_name).encode("utf-8")
    lock = threading.Lock()   # Keras/numpy-Modell nie parallel benutzen

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                px = np.asarray(json.loads(self.rfile.read(n))["pixels"], dtype=np.float32)
                if px.shape != (784,):
                    raise ValueError("erwarte 784 Pixel")
                px = np.clip(px, 0.0, 1.0)
                with lock:
                    probs = predict(px)
                out = {"probs": [float(p) for p in probs], "digit": int(np.argmax(probs))}
                self._send(200, json.dumps(out).encode(), "application/json")
            except Exception as e:                      # Fehler sichtbar in der Seite zeigen
                self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")

        def log_message(self, *a):                      # ruhig bleiben
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlp", action="store_true", help="MLP (weights.npz) statt CNN")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    name, predict = load_predictor(args.mlp)
    print(f"Modell: {name}\n  Pfad: {HERE}")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(name, predict))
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
