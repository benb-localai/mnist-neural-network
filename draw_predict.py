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
from matplotlib.widgets import Button, TextBox
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec

# =====================================================================
# Zeichen-Canvas
# =====================================================================

class DrawingCanvas:
    """28×28-Zeichenfläche mit Maus."""

    def __init__(self, ax, size=28):
        self.size = size
        self.ax = ax
        self.canvas = np.zeros((size, size), dtype=np.float32)
        self.fig = ax.figure
        self.drawing = False
        self.last_pos = None

        # Hintergrund
        ax.set_facecolor("black")
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])

        # Gitter
        for i in range(size + 1):
            ax.axhline(i, color="#222222", lw=0.5)
            ax.axvline(i, color="#222222", lw=0.5)

        # Display-Image
        self.display = ax.imshow(
            self.canvas, cmap="gray", vmin=0, vmax=1,
            interpolation="nearest", origin="upper",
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
        """Gibt das Bild als (28, 28)-Array zurück."""
        return self.canvas.copy()


# =====================================================================
# Vorhersage auf gezeichnetem Bild
# =====================================================================

def predict_cnn(img_28x28: np.ndarray):
    """CNN-Vorhersage."""
    import tensorflow as tf
    model_path = "mnist_cnn.keras"
    if not os.path.exists(model_path):
        print("  ✗ mnist_cnn.keras nicht gefunden — erst 'python3 keras_cnn.py train' ausführen")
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
        print("  ✗ weights.npz nicht gefunden — erst 'python3 mnist_nn.py train' ausführen")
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

    fig = plt.figure(figsize=(10, 6))
    fig.patch.set_facecolor("#1a1a2e")

    gs = gridspec.GridSpec(2, 2, width_ratios=[1, 1], height_ratios=[3, 1],
                           hspace=0.3, wspace=0.3)

    # Zeichen-Canvas
    ax_draw = fig.add_subplot(gs[:, 0])
    canvas = DrawingCanvas(ax_draw)
    ax_draw.set_title("✏️  Zeichne eine Ziffer (0–9)\nLinks ziehen = malen",
                       color="white", fontsize=13, pad=10)

    # Vorhersage-Balken
    ax_pred = fig.add_subplot(gs[0, 1])
    ax_pred.set_facecolor("#16213e")
    ax_pred.set_title("Vorhersage", color="white", fontsize=13, pad=10)
    bars = ax_pred.barh(range(10), [0] * 10, color="#e94560", alpha=0.8)
    ax_pred.set_yticks(range(10))
    ax_pred.set_yticklabels([str(i) for i in range(10)], color="white", fontsize=11)
    ax_pred.set_xlim(0, 1)
    ax_pred.set_xlabel("Konfidenz", color="white")
    ax_pred.tick_params(colors="white")
    ax_pred.spines[:].set_color("#333")
    for label in ax_pred.get_yticklabels():
        label.set_color("white")

    # Ergebnis-Text
    ax_result = fig.add_subplot(gs[1, 1])
    ax_result.set_facecolor("#16213e")
    ax_result.axis("off")
    result_text = ax_result.text(0.5, 0.5, "Zeichne eine Ziffer ...",
                                  ha="center", va="center", fontsize=20,
                                  color="white", transform=ax_result.transAxes)

    # Buttons
    ax_clear = fig.add_axes([0.55, 0.02, 0.15, 0.06])
    btn_clear = Button(ax_clear, "🗑  Löschen", color="#e94560", hovercolor="#c81e45")

    ax_predict = fig.add_axes([0.73, 0.02, 0.18, 0.06])
    btn_predict = Button(ax_predict, "🔮  Vorhersage", color="#0f3460", hovercolor="#16213e")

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
        result_text.set_fontsize(20)
        result_text.set_color("white")
        fig.canvas.draw_idle()

    btn_clear.on_clicked(do_clear)
    btn_predict.on_clicked(do_predict)

    # Enter-Taste = Vorhersage
    fig.canvas.mpl_connect("key_press_event",
                           lambda e: do_predict() if e.key in ("enter", "return") else None)

    fig.suptitle(f"Ziffern-Erkennung — {model_name}", color="white", fontsize=15, y=0.98)
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.show()


# =====================================================================
# Visualisierung: Training + Netzwerk-Gewichte
# =====================================================================

def cmd_visualize():
    """Zeigt das CNN-Training live + Netzwerk-Gewichte."""
    print("Lade MNIST-Daten ...")
    import tensorflow as tf
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, -1)

    # Modell bauen
    from tensorflow.keras import layers, models
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Conv2D(64, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=1),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # --- Figure 1: Training live ---
    fig_train = plt.figure(figsize=(14, 7))
    fig_train.patch.set_facecolor("#1a1a2e")

    gs1 = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # Loss-Chart
    ax_loss = fig_train.add_subplot(gs1[0, 0])
    ax_acc = fig_train.add_subplot(gs1[0, 1])
    ax_val = fig_train.add_subplot(gs1[0, 2])

    for ax, title, color in [(ax_loss, "Loss", "#e94560"),
                              (ax_acc, "Accuracy", "#0f3460"),
                              (ax_val, "Val Accuracy", "#ffa62b")]:
        ax.set_facecolor("#16213e")
        ax.set_title(title, color="white", fontsize=12)
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#333")

    # Beispielbilder unten
    sample_indices = np.random.choice(len(x_train), 6, replace=False)
    ax_imgs = []
    for i in range(6):
        ax = fig_train.add_subplot(gs1[1, i])
        ax.set_facecolor("black")
        ax.axis("off")
        ax.imshow(x_train[sample_indices[i]].reshape(28, 28), cmap="gray")
        ax.set_title(f"Label: {y_train[sample_indices[i]]}", color="white", fontsize=10)
        ax_imgs.append(ax)

    fig_train.suptitle("CNN Training — Live", color="white", fontsize=15)

    # --- Figure 2: Netzwerk-Gewichte ---
    fig_net = plt.figure(figsize=(14, 8))
    fig_net.patch.set_facecolor("#1a1a2e")
    ax_net = fig_net.add_subplot(111)
    ax_net.set_facecolor("#1a1a2e")
    ax_net.axis("off")
    ax_net.set_title("Netzwerk-Architektur & Gewichte", color="white", fontsize=15)

    # --- Callback: nach jeder Epoche ---
    history = {"loss": [], "acc": [], "val_acc": []}

    def on_epoch_end(epoch, logs):
        history["loss"].append(logs.get("loss", 0))
        history["acc"].append(logs.get("accuracy", 0))
        history["val_acc"].append(logs.get("val_accuracy", 0))

        epochs = range(1, len(history["loss"]) + 1)

        ax_loss.clear()
        ax_loss.set_facecolor("#16213e")
        ax_loss.plot(epochs, history["loss"], "o-", color="#e94560", lw=2)
        ax_loss.set_title("Loss", color="white")
        ax_loss.tick_params(colors="white")

        ax_acc.clear()
        ax_acc.set_facecolor("#16213e")
        ax_acc.plot(epochs, history["acc"], "o-", color="#0f3460", lw=2)
        ax_acc.set_title("Train Accuracy", color="white")
        ax_acc.tick_params(colors="white")

        ax_val.clear()
        ax_val.set_facecolor("#16213e")
        ax_val.plot(epochs, history["val_acc"], "o-", color="#ffa62b", lw=2)
        ax_val.set_title("Val Accuracy", color="white")
        ax_val.tick_params(colors="white")

        fig_train.canvas.draw_idle()
        fig_net.canvas.draw_idle()

    # --- Netzwerk-Gewichte zeichnen ---
    def draw_network():
        ax_net.clear()
        ax_net.set_facecolor("#1a1a2e")
        ax_net.set_xlim(0, 10)
        ax_net.set_ylim(0, 8)
        ax_net.axis("off")

        # Layer-Definitionen: (x, name, anzahl_nodes, farbe)
        layer_defs = [
            (0.5, "Input\n28×28", 28, "#4a9eff"),
            (2.5, "Conv2D\n32 Filter", 16, "#e94560"),
            (4.5, "Conv2D\n64 Filter", 16, "#ffa62b"),
            (6.5, "Dense\n64", 20, "#0f3460"),
            (8.5, "Output\n10", 10, "#53d769"),
        ]

        node_positions = {}

        for li, (x, name, n_nodes, color) in enumerate(layer_defs):
            # Nodes zeichnen
            spacing = min(6.0 / n_nodes, 0.4)
            start_y = 4.0 - (n_nodes * spacing) / 2
            positions = []
            for ni in range(n_nodes):
                y = start_y + ni * spacing
                circle = plt.Circle((x, y), spacing * 0.35,
                                     facecolor=color, edgecolor="white", lw=0.5, alpha=0.8)
                ax_net.add_patch(circle)
                positions.append((x, y))

            node_positions[li] = positions

            # Label
            ax_net.text(x, 7.3, name, ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")

        # Verbindungen zeichnen (vereinfacht)
        for li in range(len(layer_defs) - 1):
            x1 = layer_defs[li][0]
            x2 = layer_defs[li + 1][0]
            pos1 = node_positions[li]
            pos2 = node_positions[li + 1]

            # Nicht alle Verbindungen (zu viele) — stichprobenartig
            n_show = min(8, len(pos1), len(pos2))
            for i in range(n_show):
                for j in range(n_show):
                    p1 = pos1[int(i * len(pos1) / n_show)]
                    p2 = pos2[int(j * len(pos2) / n_show)]
                    arrow = FancyArrowPatch(
                        p1, p2,
                        arrowstyle="-",
                        connectionstyle="arc3,rad=0.1",
                        color="#ffffff",
                        alpha=0.08,
                        lw=0.5,
                    )
                    ax_net.add_patch(arrow)

        # Gewichte-Heatmap der Conv2D-Layer
        weights = model.layers[0].get_weights()[0]  # (3, 3, 1, 32)
        if weights.ndim == 4:
            # Erste 8 Filter als Heatmap
            n_filters = min(8, weights.shape[-1])
            for fi in range(n_filters):
                f = weights[:, :, :, fi]
                if f.ndim == 3:
                    f = f[:, :, 0]
                ax_ins = fig_net.add_axes([0.5 + fi * 0.06, 0.02, 0.05, 0.12])
                ax_ins.imshow(f, cmap="RdBu", vmin=-1, vmax=1)
                ax_ins.set_title(f"F{fi}", color="white", fontsize=7)
                ax_ins.tick_params(labelsize=5, colors="white")

    draw_network()

    # --- Training starten ---
    print("Training (5 Epochen) — Fenster öffnet sich ...")
    model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1,
        callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=on_epoch_end)],
    )

    # Nach Training: Netzwerk nochmal zeichnen
    draw_network()
    fig_net.canvas.draw_idle()

    print("\nFertig! Schließe die Fenster zum Beenden.")
    plt.show()


# =====================================================================
# Main
# =====================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "draw":
        use_mlp = "--mlp" in sys.argv
        cmd_draw(use_mlp)
    elif cmd == "visualize":
        cmd_visualize()
    else:
        print(f"Unbekannter Befehl: {cmd}")
        print(__doc__)