#!/usr/bin/env python3
"""
lidar_steer.py - kleines Lenk-Netz fuer das RC-Car (nur Lenkung, erste Stufe)

Das Netz sieht einen kleinen Ausschnitt um das Auto (1,5 m Durchmesser, oben = vorn,
Auto in der Mitte, 64x64 Pixel) und eine Zielrichtung (Winkel zum naechsten Wegpunkt).
Es gibt die Lenkrichtung zurueck: Winkel -180..180 (0 = geradeaus, 180 = zurueck).

Kanal 1 = Lidar-Punkte, Kanal 2 = Strahl in Zielrichtung.
Ausgabe = 36 Winkelstufen (je 10 Grad, Stufe 0 ist "geradeaus").

Lehrer (nur zum Beschriften): von allen freien Richtungen die, die der Zielrichtung am
naechsten ist. Keine freie Richtung = 180 (zurueck). Der Lehrer arbeitet NUR auf dem Bild,
also auch auf gemalten oder echten Bildern.

Start:   python3 lidar_steer.py            (Browser oeffnet sich, 127.0.0.1:8778)
Daten:   Zufallsszenen werden selbst erzeugt - echte Scans koennen spaeter ueber /scan
         (Liste von 360 Abstaenden in Metern, Index = Grad, 0 = vorn, im Uhrzeigersinn)
         eingespeist werden.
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

S = 64                      # Bildgroesse in Pixeln
R = 0.75                    # Radius des Ausschnitts in Metern (1,5 m Durchmesser)
M = 2 * R / S               # Meter pro Pixel
NB = 36                     # Winkelstufen (je 10 Grad)
W = 360.0 / NB              # Grad pro Stufe

# Lehrer: Korridor in Fahrtrichtung, der frei sein muss
T_NEAR, T_FAR, T_HALF = 0.06, 0.45, 0.12
CAND = np.arange(-180, 180, 5)
CA = np.deg2rad(CAND)
ANG = np.deg2rad(np.arange(360))
DIR = np.stack([np.cos(ANG), np.sin(ANG)], 1)          # (vorn, rechts)


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def bin_of(angle):
    return int(round(angle / W)) % NB


def angle_of(k):
    return float((k if k <= NB // 2 else k - NB) * W)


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


def _seg_dist0(x1, y1, x2, y2):
    ex, ey = x2 - x1, y2 - y1
    t = np.clip(-(x1 * ex + y1 * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
    return float(np.hypot(x1 + t * ex, y1 + t * ey))


def random_scene(rng):
    segs, circs = [], []
    for _ in range(int(rng.integers(0, 4))):
        for _try in range(10):
            cx, cy = rng.uniform(-1, 1, 2)
            L, th = rng.uniform(0.3, 2.0), rng.uniform(0, np.pi)
            s = (cx - L / 2 * np.cos(th), cy - L / 2 * np.sin(th), cx + L / 2 * np.cos(th), cy + L / 2 * np.sin(th))
            if _seg_dist0(*s) > 0.1:
                segs.append(s)
                break
    for _ in range(int(rng.integers(0, 4))):
        d, a = rng.uniform(0.15, 0.9), rng.uniform(0, 2 * np.pi)
        r = min(rng.uniform(0.04, 0.2), d - 0.1)
        if r >= 0.03:
            circs.append((d * np.cos(a), d * np.sin(a), r))
    ranges = cast(segs, circs)
    ranges = ranges + rng.normal(0, 0.01, 360)                  # Messrauschen
    ranges[rng.random(360) < 0.03] = np.inf                     # ausgefallene Strahlen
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


def stack(img, goal):
    return np.stack([img, goal_channel(goal)], -1)


# ----------------------------------------------------------------- Lehrer
def free_mask(img):
    """Fuer jede Kandidaten-Richtung: ist der Korridor davor frei?"""
    ys, xs = np.nonzero(img > 0)
    f, r = (S / 2 - ys) * M, (xs - S / 2) * M
    c, s = np.cos(CA)[:, None], np.sin(CA)[:, None]
    d = f[None] * c + r[None] * s
    l = -f[None] * s + r[None] * c
    blocked = ((d > T_NEAR) & (d < T_FAR) & (np.abs(l) < T_HALF)).any(1)
    return ~blocked


def teacher(img, goal, free=None):
    free = free_mask(img) if free is None else free
    if not free.any():
        return 180.0
    diff = np.abs(wrap(CAND - goal)).astype(float)
    diff[~free] = np.inf
    return float(CAND[int(np.argmin(diff))])


def is_free(free, angle):
    return bool(free[int(np.argmin(np.abs(wrap(CAND - angle))))])


def make_dataset(n_scenes, per_scene=3, seed=0, progress=None):
    rng = np.random.default_rng(seed)
    X, Y, G = [], [], []
    for i in range(n_scenes):
        img = render(random_scene(rng))
        free = free_mask(img)
        for _ in range(per_scene):
            goal = rng.uniform(-60, 60) if rng.random() < 0.5 else rng.uniform(-180, 180)
            X.append(stack(img, goal))
            Y.append(bin_of(teacher(img, goal, free)))
            G.append(goal)
        if progress and i % 250 == 0:
            progress(i, n_scenes)
    return np.array(X, np.uint8), np.array(Y, np.int32), np.array(G, np.float32)


# ----------------------------------------------------------------- Modell
def build_model():
    from tensorflow import keras
    from tensorflow.keras import layers
    m = keras.Sequential([
        layers.Input((S, S, 2)),
        layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"), layers.Dropout(0.2),
        layers.Dense(NB, activation="softmax"),
    ])
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


class Engine:
    def __init__(self):
        self.model = None
        self.meta = {}
        self.load()

    def load(self):
        if not os.path.exists(MODEL_PATH):
            return
        from tensorflow import keras
        self.model = keras.models.load_model(MODEL_PATH)
        try:
            with open(META_PATH) as fh:
                self.meta = json.load(fh)
        except Exception:
            self.meta = {}

    def probs(self, img, goal):
        if self.model is None:
            return None
        return self.model.predict(stack(img, goal)[None], verbose=0)[0]


class Trainer:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()
        self.state = {"running": False, "phase": "", "epoch": 0, "epochs": 0, "history": [], "message": "", "result": None}
        self.stop_flag = False

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.state))

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def start(self, scenes, epochs):
        if self.state["running"]:
            return False
        self.stop_flag = False
        self._set(running=True, phase="Daten", epoch=0, epochs=epochs, history=[], message="Szenen werden erzeugt ...", result=None)
        threading.Thread(target=self._run, args=(scenes, epochs), daemon=True).start()
        return True

    def _run(self, scenes, epochs):
        try:
            from tensorflow import keras
            X, Y, _ = make_dataset(scenes, 3, 1, lambda i, n: self._set(message=f"Szenen {i}/{n}"))
            nval = int(len(X) * 0.1) // 3 * 3                    # Validierung = ganze Szenen am Ende
            Xt, Yt, Xv, Yv = X[:-nval], Y[:-nval], X[-nval:], Y[-nval:]
            counts = np.bincount(Yt, minlength=NB)
            self._set(phase="Training", message=f"{len(Xt)} Trainings-, {len(Xv)} Pruefbilder", counts=counts.tolist())
            model = build_model()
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
                self._set(running=False, phase="Abgebrochen", message="Abgebrochen - nichts gespeichert")
                return
            pred = model.predict(Xv, verbose=0).argmax(1)
            exact = float((pred == Yv).mean())
            d = np.abs(((pred - Yv + NB // 2) % NB) - NB // 2)
            near = float((d <= 1).mean())
            safe = 0
            for x, p in zip(Xv, pred):
                safe += is_free(free_mask(x[..., 0]), angle_of(int(p))) or angle_of(int(p)) == 180.0
            safe = safe / len(Xv)
            res = {"exact": exact, "within1": near, "free": safe, "val_n": int(len(Xv))}
            model.save(MODEL_PATH)
            with open(META_PATH, "w") as fh:
                json.dump(res, fh)
            self.engine.model, self.engine.meta = model, res
            self._set(running=False, phase="Fertig", result=res,
                      message=f"Fertig. Genau: {exact:.1%} | maximal 1 Stufe daneben: {near:.1%} | Richtung frei: {safe:.1%}")
        except Exception as e:                                   # noqa: BLE001
            self._set(running=False, phase="Fehler", message=f"Fehler: {e}")


# ----------------------------------------------------------------- Seite
PAGE = r"""<!doctype html><html lang="de"><meta charset="utf-8"><title>Lidar-Lenkung</title>
<style>
body{margin:0;background:#0b0e12;color:#cfd8e3;font:14px system-ui,sans-serif}
header{padding:10px 16px;border-bottom:1px solid #1f2a36;font-weight:600}
main{display:flex;gap:18px;padding:16px;flex-wrap:wrap}
canvas{background:#05080b;border:1px solid #1f2a36;cursor:crosshair;touch-action:none}
.p{min-width:300px;max-width:420px}
button{background:#17212c;color:#cfd8e3;border:1px solid #2b3a4a;padding:6px 12px;border-radius:6px;cursor:pointer;margin:0 6px 6px 0}
button:hover{background:#1f2e3d}
.k{color:#7ee787}.b{color:#58a6ff}.g{color:#8b949e}.o{color:#ffa657}
input[type=range]{width:300px}
#bars{display:flex;gap:2px;align-items:flex-end;height:70px;margin-top:6px}
#bars div{flex:1;background:#264b73;min-height:1px}
#bars div.top{background:#58a6ff}
#lbl{display:flex;gap:2px;font-size:9px;color:#6b7785}#lbl span{flex:1;text-align:center}
#st{white-space:pre-wrap;color:#8b949e;margin-top:6px}
</style>
<header>Lidar-Lenkung &ndash; Ausschnitt 1,5 m um das Auto, oben = vorn</header>
<main>
 <div>
  <canvas id="cv" width="512" height="512"></canvas>
  <div id="bars"></div><div id="lbl"></div>
 </div>
 <div class="p">
  <p><span class="k">gruen</span> Hindernis (malen, Shift/Rechtsklick = radieren) &middot;
     <span class="o">orange</span> Zielrichtung &middot; <span class="b">blau</span> Netz &middot; <span class="g">grau</span> Lehrer</p>
  <button id="clr">Leeren</button><button id="rnd">Zufallsszene</button>
  <p>Zielrichtung: <b id="gv">0</b>&deg;<br><input id="goal" type="range" min="-180" max="180" value="0"></p>
  <p id="res" style="font-size:16px"></p>
  <hr style="border-color:#1f2a36">
  <p>Szenen <input id="n" type="number" value="5000" style="width:70px"> Epochen <input id="ep" type="number" value="8" style="width:50px">
  <button id="train">Trainieren</button><button id="stop">Stopp</button></p>
  <div id="st"></div><canvas id="hc" width="300" height="110" style="cursor:default"></canvas>
 </div>
</main>
<script>
var S=64,SC=8,NB=__NB__,img=new Uint8Array(S*S),goal=0,pred=null,tmr=null;
var cv=document.getElementById('cv'),c=cv.getContext('2d');
function ang(k){return (k<=NB/2?k:k-NB)*(360/NB)}
function draw(){
  c.fillStyle='#05080b';c.fillRect(0,0,512,512);
  c.strokeStyle='#14202b';c.lineWidth=1;c.beginPath();c.arc(256,256,256-1,0,7);c.stroke();
  c.beginPath();c.arc(256,256,256*0.45/0.75,0,7);c.stroke();
  c.fillStyle='#3fb950';
  for(var y=0;y<S;y++)for(var x=0;x<S;x++)if(img[y*S+x])c.fillRect(x*SC,y*SC,SC,SC);
  function arrow(a,col,len,w,dash){var r=a*Math.PI/180,x=256+Math.sin(r)*len,y=256-Math.cos(r)*len;
    c.strokeStyle=col;c.lineWidth=w;c.setLineDash(dash||[]);c.beginPath();c.moveTo(256,256);c.lineTo(x,y);c.stroke();c.setLineDash([]);
    c.beginPath();c.arc(x,y,4,0,7);c.fillStyle=col;c.fill();}
  arrow(goal,'#ffa657',250,1,[4,4]);
  if(pred){arrow(pred.teacher,'#8b949e',150,3);arrow(pred.angle,'#58a6ff',190,4);}
  c.fillStyle='#e6edf3';c.fillRect(256-8,256-14,16,28);c.fillStyle='#f85149';c.fillRect(256-8,256-14,16,5);
}
function bars(){
  var b=document.getElementById('bars'),l=document.getElementById('lbl');
  if(!b.children.length){var order=[];for(var k=0;k<NB;k++)order.push(k);
    order.sort(function(a,b){return ang(a)-ang(b)});window.order=order;
    order.forEach(function(k){b.appendChild(document.createElement('div'));var s=document.createElement('span');s.textContent=Math.round(ang(k));l.appendChild(s);});}
  var mx=pred?Math.max.apply(null,pred.probs):0;
  window.order.forEach(function(k,i){var d=b.children[i];d.style.height=(pred?pred.probs[k]*70:0)+'px';d.className=(pred&&pred.probs[k]==mx)?'top':'';});
}
function post(u,o,cb){var x=new XMLHttpRequest();x.open('POST',u);x.setRequestHeader('Content-Type','application/json');
  x.onload=function(){try{cb(JSON.parse(x.responseText))}catch(e){}};x.send(JSON.stringify(o));}
function ask(){
  post('/predict',{img:Array.prototype.slice.call(img),goal:goal},function(r){
    pred=r.error?null:r;draw();bars();
    document.getElementById('res').innerHTML=r.error?r.error:
      'Netz: <b class="b">'+r.angle+'&deg;</b> &middot; Lehrer: <b>'+r.teacher+'&deg;</b> &middot; Richtung '+(r.free?'<span class="k">frei</span>':'<b style="color:#f85149">BLOCKIERT</b>');});
}
function later(){clearTimeout(tmr);tmr=setTimeout(ask,70)}
var down=false,erase=false;
function paint(e){var r=cv.getBoundingClientRect(),x=Math.floor((e.clientX-r.left)/r.width*S),y=Math.floor((e.clientY-r.top)/r.height*S);
  for(var dy=-1;dy<=1;dy++)for(var dx=-1;dx<=1;dx++){var xx=x+dx,yy=y+dy;if(xx>=0&&xx<S&&yy>=0&&yy<S)img[yy*S+xx]=erase?0:1;}
  draw();later();}
cv.addEventListener('pointerdown',function(e){down=true;erase=e.shiftKey||e.button==2;cv.setPointerCapture(e.pointerId);paint(e)});
cv.addEventListener('pointermove',function(e){if(down)paint(e)});
cv.addEventListener('pointerup',function(){down=false});
cv.addEventListener('contextmenu',function(e){e.preventDefault()});
document.getElementById('goal').oninput=function(){goal=+this.value;document.getElementById('gv').textContent=goal;draw();later()};
document.getElementById('clr').onclick=function(){img.fill(0);draw();ask()};
document.getElementById('rnd').onclick=function(){post('/scene',{},function(r){img=Uint8Array.from(r.img);draw();ask()})};
document.getElementById('train').onclick=function(){post('/train',{scenes:+document.getElementById('n').value,epochs:+document.getElementById('ep').value},function(){poll()})};
document.getElementById('stop').onclick=function(){post('/stop',{},function(){})};
var hc=document.getElementById('hc').getContext('2d');
function hist(h){hc.fillStyle='#05080b';hc.fillRect(0,0,300,110);if(!h.length)return;
  function line(key,col,max){hc.strokeStyle=col;hc.beginPath();h.forEach(function(p,i){var x=i/Math.max(1,h.length-1)*290+5,y=105-Math.min(1,p[key]/max)*100;i?hc.lineTo(x,y):hc.moveTo(x,y)});hc.stroke();}
  line('loss','#f85149',Math.max.apply(null,h.map(function(p){return p.loss})));line('val_accuracy','#58a6ff',1);line('accuracy','#3fb950',1);}
function poll(){var x=new XMLHttpRequest();x.open('GET','/status');x.onload=function(){var s=JSON.parse(x.responseText);
  document.getElementById('st').textContent=s.phase+' '+(s.epochs?s.epoch+'/'+s.epochs:'')+'\n'+s.message;hist(s.history||[]);
  if(s.running)setTimeout(poll,800);else if(s.phase=='Fertig')ask();};x.send();}
draw();bars();ask();poll();
</script></html>"""


# ----------------------------------------------------------------- Server
def make_handler(engine, trainer):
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
                self._send(PAGE.replace("__NB__", str(NB)), ctype="text/html")
            elif self.path == "/status":
                s = trainer.snapshot()
                s["model"] = engine.model is not None
                s["meta"] = engine.meta
                self._send(s)
            else:
                self._send({"error": "nicht gefunden"}, 404)

        def _predict(self, img, goal):
            if engine.model is None:
                return {"error": "Noch kein Modell - rechts auf Trainieren klicken", "teacher": teacher(img, goal)}
            free = free_mask(img)
            p = engine.probs(img, goal)
            k = int(np.argmax(p))
            a = angle_of(k)
            return {"probs": [float(v) for v in p], "angle": round(a, 1), "teacher": teacher(img, goal, free),
                    "free": a == 180.0 or is_free(free, a)}

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                d = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/predict":
                    img = np.array(d["img"], np.uint8).reshape(S, S)
                    self._send(self._predict(img, float(d["goal"])))
                elif self.path == "/scan":                       # echte Lidar-Daten: 360 Abstaende in m
                    rg = np.array([np.inf if v is None else v for v in d["ranges"]], float)
                    img = render(rg)
                    out = self._predict(img, float(d.get("goal", 0)))
                    out["img"] = img.flatten().tolist()
                    self._send(out)
                elif self.path == "/scene":
                    img = render(random_scene(np.random.default_rng()))
                    self._send({"img": img.flatten().tolist()})
                elif self.path == "/train":
                    ok = trainer.start(max(500, min(int(d.get("scenes", 5000)), 40000)), max(1, min(int(d.get("epochs", 8)), 60)))
                    self._send({"started": ok})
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
    engine = Engine()
    trainer = Trainer(engine)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(engine, trainer))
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
