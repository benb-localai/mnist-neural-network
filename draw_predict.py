#!/usr/bin/env python3
"""
Interaktive Ziffern-Erkennung.

Zwei Modi:
    1. CNN (Keras)    — zeichnet mit der Maus, CNN sagt die Zahl
    2. MLP (numpy)    — dito, handgebautes Netz

Zusätzlich:
    3. Visualisierung — Training live animieren + Netzwerk-Gewichte zeigen

Benutzung:
    python3 draw_predict.py draw              # CNN: Maus-Zeichnung
    python3 draw_predict.py draw --mlp        # MLP: Maus-Zeichnung
    python3 draw_predict.py visualize         # Training + Netzwerk-Gewichte
"""

import sys
import os
import numpy as np

SIZE = 28  # 28x28-Zeichenraster


# =====================================================================
# Zeichen-App (Tkinter + matplotlib eingebettet)
# =====================================================================

def cmd_draw(use_mlp=False):
    """Eigenes Tkinter-Fenster: links zeichnen, rechts Vorhersage."""
    import tkinter as tk
    from tkinter import messagebox
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    model_name = "MLP (numpy)" if use_mlp else "CNN (Keras)"
    print(f"Modus: {model_name}")

    # --- Modell laden ---
    model = None
    nn = None
    if use_mlp:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from mnist_nn import NeuralNetwork, arr_to_num
        weights_path = "weights.npz"
        if not os.path.exists(weights_path):
            print("  weights.npz nicht gefunden - erst 'python3 mnist_nn.py train' ausfuehren")
            return
        nn = NeuralNetwork.load(weights_path)
    else:
        import tensorflow as tf
        model_path = "mnist_cnn.keras"
        if not os.path.exists(model_path):
            print("  mnist_cnn.keras nicht gefunden - erst 'python3 keras_cnn.py train' ausfuehren")
            return
        model = tf.keras.models.load_model(model_path)

    # --- Zeichen-Canvas (28x28) ---
    canvas_data = np.zeros((SIZE, SIZE), dtype=np.float32)
    drawing = [False]
    last_cell = [None]

    # --- Tkinter-Fenster ---
    root = tk.Tk()
    root.title(f"Ziffern-Erkennung - {model_name}")
    root.configure(bg="#1a1a2e")
    root.resizable(False, False)

    # Pixelgroesse: 400x400 fuer 28x28 Zellen
    PX = 400 // SIZE  # 14 Pixel pro Zelle
    CANVAS_PX = PX * SIZE  # 392

    # --- Linke Seite: Zeichen-Canvas ---
    left_frame = tk.Frame(root, bg="#1a1a2e")
    left_frame.grid(row=0, column=0, padx=(15, 5), pady=(15, 5))

    tk.Label(left_frame, text="Zeichne eine Ziffer (0-9)",
             font=("Helvetica", 14, "bold"), fg="white", bg="#1a1a2e").pack(pady=(0, 5))

    draw_canvas = tk.Canvas(left_frame, width=CANVAS_PX, height=CANVAS_PX,
                            bg="black", highlightthickness=2,
                            highlightbackground="#333")
    draw_canvas.pack()

    # --- Rechte Seite: matplotlib Balkendiagramm ---
    right_frame = tk.Frame(root, bg="#16213e")
    right_frame.grid(row=0, column=1, padx=(5, 15), pady=(15, 5), sticky="nsew")

    fig = Figure(figsize=(4.5, 4.5), dpi=100, facecolor="#16213e")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#16213e")
    bars = ax.barh(range(10), [0] * 10, color="#e94560", alpha=0.85)
    ax.set_yticks(range(10))
    ax.set_yticklabels([str(i) for i in range(10)], color="white", fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Konfidenz", color="white", fontsize=11)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#333")
    ax.set_title("Vorhersage", color="white", fontsize=13, pad=10)

    mpl_canvas = FigureCanvasTkAgg(fig, master=right_frame)
    mpl_canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)

    # --- Ergebnis-Label unter dem Diagramm ---
    result_label = tk.Label(right_frame, text="Zeichne eine Ziffer ...",
                            font=("Helvetica", 28, "bold"), fg="white", bg="#16213e")
    result_label.pack(pady=(0, 10))

    # --- Buttons ---
    btn_frame = tk.Frame(root, bg="#1a1a2e")
    btn_frame.grid(row=1, column=0, columnspan=2, pady=(5, 15))

    def do_clear():
        canvas_data.fill(0)
        draw_canvas.delete("all")
        for bar in bars:
            bar.set_width(0)
            bar.set_color("#e94560")
        result_label.config(text="Zeichne eine Ziffer ...", fg="white")
        fig.canvas.draw_idle()

    def do_predict():
        img = canvas_data.copy()
        if use_mlp:
            from mnist_nn import arr_to_num
            flat = img.flatten() / 255.0
            probs = nn.predict(flat)
            digit = arr_to_num(probs)
        else:
            x = img.reshape(1, SIZE, SIZE, 1).astype("float32")
            probs = model.predict(x, verbose=0)[0]
            digit = int(np.argmax(probs))

        for i, bar in enumerate(bars):
            bar.set_width(probs[i])
            bar.set_color("#e94560" if i == digit else "#533483")

        conf = probs[digit]
        result_label.config(
            text=f"  {digit}  ({conf:.1%})",
            fg="#e94560" if conf > 0.5 else "#ffa62b"
        )
        fig.canvas.draw_idle()

    btn_clear = tk.Button(btn_frame, text="Loeschen", command=do_clear,
                          bg="#e94560", fg="white", font=("Helvetica", 13, "bold"),
                          width=12, relief="flat", cursor="hand2")
    btn_clear.pack(side="left", padx=8)

    btn_predict = tk.Button(btn_frame, text="Vorhersage", command=do_predict,
                            bg="#0f3460", fg="white", font=("Helvetica", 13, "bold"),
                            width=12, relief="flat", cursor="hand2")
    btn_predict.pack(side="left", padx=8)

    # --- Maus-Events auf dem Zeichen-Canvas ---
    def cell_from_event(event):
        """Tkinter-Pixel -> (row, col) in 28x28."""
        col = int(event.x / PX)
        row = int(event.y / PX)
        return max(0, min(SIZE - 1, row)), max(0, min(SIZE - 1, col))

    def draw_dot(row, col):
        """Weicher Pinselstrich um (row, col)."""
        r = 2
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    py, px = row + dy, col + dx
                    if 0 <= py < SIZE and 0 <= px < SIZE:
                        dist = np.sqrt(dx * dx + dy * dy)
                        val = max(0.0, 1.0 - dist / (r + 1))
                        canvas_data[py, px] = max(canvas_data[py, px], val)

    def draw_line(p0, p1):
        """Interpolierte Linie zwischen zwei Zellen."""
        steps = max(int(np.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2)) * 3, 1)
        for t in np.linspace(0, 1, steps):
            r = int(p0[0] + t * (p1[0] - p0[0]))
            c = int(p0[1] + t * (p1[1] - p0[1]))
            draw_dot(r, c)

    def refresh_canvas():
        """Zeichnet canvas_data als Pixel-Rechtecke."""
        draw_canvas.delete("all")
        for r in range(SIZE):
            for c in range(SIZE):
                v = canvas_data[r, c]
                if v > 0.03:
                    gray = int(v * 255)
                    color = f"#{gray:02x}{gray:02x}{gray:02x}"
                    x0, y0 = c * PX, r * PX
                    draw_canvas.create_rectangle(
                        x0, y0, x0 + PX, y0 + PX,
                        fill=color, outline=color)

    def on_press(event):
        drawing[0] = True
        last_cell[0] = cell_from_event(event)
        draw_dot(*last_cell[0])
        refresh_canvas()

    def on_move(event):
        if not drawing[0]:
            return
        cur = cell_from_event(event)
        if last_cell[0] is not None:
            draw_line(last_cell[0], cur)
        last_cell[0] = cur
        refresh_canvas()

    def on_release(event):
        drawing[0] = False
        last_cell[0] = None

    draw_canvas.bind("<ButtonPress-1>", on_press)
    draw_canvas.bind("<B1-Motion>", on_move)
    draw_canvas.bind("<ButtonRelease-1>", on_release)

    # Enter-Taste = Vorhersage
    root.bind("<Return>", lambda e: do_predict())

    print("Fenster geoeffnet. Zeichne eine Ziffer und druecke Enter!")
    root.mainloop()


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
    x_test = x_test.reshape(-1, 28, 28 - 1)

    # Modell bauen (ohne Input-Layer)
    from tensorflow.keras import layers, models
    model = models.Sequential()
    model.add(layers.Conv2D(32, kernel_size=3, activation="relu", input_shape=(28, 28, 1)))
    model.add(layers.MaxPooling2D(pool_size=2))
    model.add(layers.Conv2D(64, kernel_size=3, activation="relu"))
    model.add(layers.MaxPooling2D(pool_size=1))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.2))
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # --- Figure 1: Training live ---
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import FancyArrowPatch

    fig_train = plt.figure(figsize=(14, 7))
    fig_train.patch.set_facecolor("#1a1a2e")
    fig_train.canvas.manager.set_window_title("CNN Training - Live")

    gs1 = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    ax_loss = fig_train.add_subplot(gs1[0, 0])
    ax_acc = fig_train.add_subplot(gs1[0, 1])
    ax_val = fig_train.add_subplot(gs1[0, 2])

    for ax, title in [(ax_loss, "Loss"), (ax_acc, "Accuracy"), (ax_val, "Val Accuracy")]:
        ax.set_facecolor("#16213e")
        ax.set_title(title, color="white", fontsize=12)
        ax.tick_params(colors="white")

    # Beispielbilder unten — 3 Bilder
    sample_indices = np.random.choice(len(x_train), 3, replace=False)
    for i in range(3):
        ax = fig_train.add_subplot(gs1[1, i])
        ax.set_facecolor("black")
        ax.axis("off")
        ax.imshow(x_train[sample_indices[i]].reshape(28, 28), cmap="gray")
        ax.set_title(f"Label: {y_train[sample_indices[i]]}", color="white", fontsize=10)

    fig_train.suptitle("CNN Training - Live", color="white", fontsize=15)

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

        layer_defs = [
            (0.5, "Input\n28x28", 28, "#4a9eff"),
            (2.5, "Conv2D\n32 Filter", 16, "#e94560"),
            (4.5, "Conv2D\n64 Filter", 16, "#ffa62b"),
            (6.5, "Dense\n64", 20, "#0f3460"),
            (8.5, "Output\n10", 10, "#53d769"),
        ]

        node_positions = {}

        for li, (x, name, n_nodes, color) in enumerate(layer_defs):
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
            ax_net.text(x, 7.3, name, ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")

        # Verbindungen (stichprobenartig)
        for li in range(len(layer_defs) - 1):
            pos1 = node_positions[li]
            pos2 = node_positions[li + 1]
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
        weights = model.layers[0].get_weights()[0]
        if weights.ndim == 4:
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
    print("Training (5 Epochen) - Fenster oeffnet sich ...")
    model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1,
        callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=on_epoch_end)],
    )

    draw_network()
    fig_net.canvas.draw_idle()

    print("\nFertig! Schliesse die Fenster zum Beenden.")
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