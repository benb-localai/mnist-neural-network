#!/usr/bin/env python3
"""
Interaktive Ziffern-Erkennung mit matplotlib.

Zwei Modi:
    1. CNN (Keras)    — zeichnet mit der Maus, CNN sagt die Zahl
    2. MLP (numpy)    — dito, handgebautes Netz

Zusätzlich:
    3. Visualisierung — Training live animieren + Netzwerk-Gewichte zeigen

Benutzung:
    python3 draw_predict.py draw              # CNN: Maus-Zeichnung
    python3 draw_predict.py draw --mlp        # MLP: Maus-Zeichnung
    python3 draw_predict.py visualize         # Training + Netzwerk animieren
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import FancyArrowPatch
import matplotlib.gridspec as gridspec

# =====================================================================
# Zeichen-Canvas
# =====================================================================

class DrawingCanvas:
    """28x28-Zeichenflaeche mit Maus."""

    def __init__(self, ax, size=28):
        self.size = size
        self.ax = ax
        self.canvas = np.zeros((size, size), dtype=np.float32)
        self.fig = ax.figure
        self.drawing = False
        self.last_pos = None

        # Hintergrund schwarz
        ax.set_facecolor("black")
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])

        # Display-Image — zorder=5 damit es ueber allem liegt
        self.display = ax.imshow(
            self.canvas, cmap="gray", vmin=0, vmax=1,
            interpolation="nearest", origin="upper", zorder=5,
        )

        # Maus-Events
        self.cid_press = self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.cid_release = self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.cid_move = self.fig.canvas.mpl_connect("motion_notify_event", self._on_move)

    def _on_press(self, event):
        if event.inaxes != self.ax:
            return
        self.drawing = True
        self.last_pos = (event.xdata, event.ydata)
        self._draw_dot(event.xdata, event.ydata)

    def _on_release(self, event):
        self.drawing = False
        self.last_pos = None

    def _on_move(self, event):
        if not self.drawing or event.inaxes != self.ax:
            return
        if self.last_pos is not None:
            self._draw_line(self.last_pos[0], self.last_pos[1],
                            event.xdata, event.ydata)
        self.last_pos = (event.xdata, event.ydata)

    def _draw_dot(self, x, y):
        """Zeichnet einen weichen Pinselstrich."""
        r = 2
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    py, px = int(y) + dy, int(x) + dx
                    if 0 <= py < self.size and 0 <= px < self.size:
                        dist = np.sqrt(dx * dx + dy * dy)
                        val = max(0.0, 1.0 - dist / (r + 1))
                        self.canvas[py, px] = max(self.canvas[py, px], val)
        self.display.set_data(self.canvas)
        self.fig.canvas.draw_idle()

    def _draw_line(self, x0, y0, x1, y1):
        """Interpolierte Linie zwischen zwei Punkten."""
        steps = max(int(np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)) * 2, 1)
        for t in np.linspace(0, 1, steps):
            self._draw_dot(x0 + t * (x1 - x0), y0 + t * (y1 - y0))

    def clear(self):
        self.canvas.fill(0)
        self.display.set_data(self.canvas)
        self.fig.canvas.draw_idle()

    def to_28x28(self) -> np.ndarray:
        """Gibt das Bild als (28, 28)-Array zurueck."""
        return self.canvas.copy()


# =====================================================================
# Vorhersage auf gezeichnetem Bild
# =====================================================================

def predict_cnn(img_28x28: np.ndarray):
    """CNN-Vorhersage."""
    import tensorflow as tf
    model_path = "mnist_cnn.keras"
    if not os.path.exists(model_path):
        print("  mnist_cnn.keras nicht gefunden - erst 'python3 keras_cnn.py train' ausfuehren")
        return None, None
    model = tf.keras.models.load_model(model_path)
    x = img_28x28.reshape(1, 28, 28, 1).astype("float32")
    pred = model.predict(x, verbose=0)[0]
    return int(np.argmax(pred)), pred


def predict_mlp(img_28x28: np.ndarray):
    """MLP-Vorhersage."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mnist_nn import NeuralNetwork, arr_to_num
    weights_path = "weights.npz"
    if not os.path.exists(weights_path):
        print("  weights.npz nicht gefunden - erst 'python3 mnist_nn.py train' ausfuehren")
        return None, None
    nn = NeuralNetwork.load(weights_path)
    flat = img_28x28.flatten() / 255.0
    out = nn.predict(flat)
    return arr_to_num(out), out


# =====================================================================
# Hauptfenster: Zeichnen + Vorhersage
# =====================================================================

def cmd_draw(use_mlp=False):
    """Zeichen-Canvas mit Live-Vorhersage."""
    model_name = "MLP (numpy)" if use_mlp else "CNN (Keras)"
    print(f"Modus: {model_name}")

    fig = plt.figure(figsize=(11, 7))
    fig.patch.set_facecolor("#1a1a2e")
    fig.canvas.manager.set_window_title(f"Ziffern-Erkennung - {model_name}")

    # --- Zeichen-Canvas (links, gross) ---
    ax_draw = fig.add_axes([0.05, 0.12, 0.42, 0.80])
    canvas = DrawingCanvas(ax_draw)
    ax_draw.set_title("Zeichne eine Ziffer (0-9)\nLinks ziehen = malen",
                      color="white", fontsize=13, pad=10)

    # --- Vorhersage-Balken (rechts oben) ---
    ax_pred = fig.add_axes([0.55, 0.35, 0.40, 0.55])
    ax_pred.set_facecolor("#16213e")
    ax_pred.set_title("Vorhersage", color="white", fontsize=13, pad=10)
    bars = ax_pred.barh(range(10), [0] * 10, color="#e94560", alpha=0.8)
    ax_pred.set_yticks(range(10))
    ax_pred.set_yticklabels([str(i) for i in range(10)], color="white", fontsize=11)
    ax_pred.set_xlim(0, 1)
    ax_pred.set_xlabel("Konfidenz", color="white")
    ax_pred.tick_params(colors="white")
    for spine in ax_pred.spines.values():
        spine.set_color("#333")

    # --- Ergebnis-Text (rechts unten) ---
    ax_result = fig.add_axes([0.55, 0.12, 0.40, 0.20])
    ax_result.set_facecolor("#16213e")
    ax_result.axis("off")
    result_text = ax_result.text(0.5, 0.5, "Zeichne eine Ziffer ...",
                                  ha="center", va="center", fontsize=18,
                                  color="white", transform=ax_result.transAxes)

    # --- Buttons ---
    ax_clear = fig.add_axes([0.05, 0.02, 0.18, 0.06])
    btn_clear = Button(ax_clear, "Loeschen", color="#e94560", hovercolor="#c81e45")

    ax_predict = fig.add_axes([0.27, 0.02, 0.20, 0.06])
    btn_predict = Button(ax_predict, "Vorhersage", color="#0f3460", hovercolor="#16213e")

    # State
    state = {"prediction": None, "probs": None}

    def do_predict(event=None):
        img = canvas.to_28x28()
        if use_mlp:
            digit, probs = predict_mlp(img * 255)
        else:
            digit, probs = predict_cnn(img * 255)
        if digit is None:
            return
        state["prediction"] = digit
        state["probs"] = probs

        # Balkendiagramm aktualisieren
        for i, bar in enumerate(bars):
            bar.set_width(probs[i])
            bar.set_color("#e94560" if i == digit else "#533483")

        # Ergebnis-Text
        result_text.set_text(f"  {digit}  ")
        result_text.set_fontsize(48)
        result_text.set_color("#e94560" if probs[digit] > 0.5 else "#ffa62b")
        fig.canvas.draw_idle()

    def do_clear(event=None):
        canvas.clear()
        state["prediction"] = None
        state["probs"] = None
        for bar in bars:
            bar.set_width(0)
            bar.set_color("#e94560")
        result_text.set_text("Zeichne eine Ziffer ...")
        result_text.set_fontsize(18)
        result_text.set_color("white")
        fig.canvas.draw_idle()

    btn_clear.on_clicked(do_clear)
    btn_predict.on_clicked(do_predict)

    # Enter-Taste = Vorhersage
    fig.canvas.mpl_connect("key_press_event",
                           lambda e: do_predict() if e.key in ("enter", "return") else None)

    fig.suptitle(f"Ziffern-Erkennung - {model_name}", color="white", fontsize=15, y=0.98)
    print("Fenster geoeffnet. Zeichne eine Ziffer und druecke Enter!")
    plt.show()


# =====================================================================
# Visualisierung: Training live + Netzwerk-Gewichte
# =====================================================================

def cmd_visualize():
    """Zeigt das CNN-Training live + Netzwerk-Architektur + Gewichte."""
    print("Lade MNIST-Daten ...")
    import tensorflow as tf
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28 -1)

    # Modell
 …(gekürzt)