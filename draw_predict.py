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
    python3 draw_predict.py visualize         # Training + Netzwerk

Abhängigkeiten: numpy, matplotlib, tensorflow (für CNN), tkinter (in Python dabei)
"""

import sys
import os
import numpy as np

SIZE = 28  # 28x28-Zeichenraster


# =====================================================================
# Zeichen-App (Tkinter-Fenster)
# =====================================================================

def cmd_draw(use_mlp=False):
    """Eigenes Tkinter-Fenster: links zeichnen, rechts Vorhersage."""
    import tkinter as tk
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
            print("  weights.npz nicht gefunden — erst 'python3 mnist_nn.py train' ausfuehren")
            return
        nn = NeuralNetwork.load(weights_path)
    else:
        import tensorflow as tf
        model_path = "mnist_cnn.keras"
        if not os.path.exists(model_path):
            print("  mnist_cnn.keras nicht gefunden — erst 'python3 keras_cnn.py train' ausfuehren")
            return
        model = tf.keras.models.load_model(model_path)

    # --- Zeichen-Canvas (28x28) ---
    canvas_data = np.zeros((SIZE, SIZE), dtype=np.float32)
    drawing = [False]
    last_cell = [None]

    # --- Tkinter-Fenster ---
    root = tk.Tk()
    root.title(f"Ziffern-Erkennung — {model_name}")
    root.configure(bg="#1a1a2e")
    root.resizable(False, False)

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

    # --- Ergebnis-Label ---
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
            flat = img.flatten()  # canvas_data ist schon 0..1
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
            text=f" {digit} ({conf:.1%})",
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

    # --- Maus-Events ---
    def cell_from_event(event):
        col = int(event.x / PX)
        row = int(event.y / PX)
        return max(0, min(SIZE - 1, row)), max(0, min(SIZE - 1, col))

    def draw_dot(row, col):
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
        steps = max(int(np.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2)) * 3, 1)
        for t in np.linspace(0, 1, steps):
            r = int(p0[0] + t * (p1[0] - p0[0]))
            c = int(p0[1] + t * (p1[1] - p0[1]))
            draw_dot(r, c)

    def refresh_canvas():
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
    x_test = x_test.reshape(-1, 28, 28, 1)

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
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # --- Fenster 1: Training live ---
    import matplotlib.pyplot as plt

    fig_train = plt.figure(figsize=(14, 7))
    fig_train.suptitle("CNN Training — Live", fontsize=16, fontweight="bold")

    gs1 = fig_train.add_gridspec(2, 3, height_ratios=[2, 1], hspace=0.35, wspace=0.3)
    ax_loss = fig_train.add_subplot(gs1[0, 0])
    ax_acc = fig_train.add_subplot(gs1[0, 1])
    ax_val = fig_train.add_subplot(gs1[0, 2])

    # 3 Beispielbilder
    sample_indices = [0, 1, 2]
    for i, idx in enumerate(sample_indices):
        ax_img = fig_train.add_subplot(gs1[1, i])
        ax_img.imshow(x_test[idx].reshape(28, 28), cmap="gray")
        ax_img.set_title(f"Testbild: {y_test[idx]}", fontsize=11)
        ax_img.axis("off")

    loss_hist = []
    acc_hist = []
    val_acc_hist = []

    def on_epoch_end(epoch, logs):
        loss_hist.append(logs.get("loss", 0))
        acc_hist.append(logs.get("accuracy", 0))
        val_acc_hist.append(logs.get("val_accuracy", 0))

        for ax, data, title, color in [
            (ax_loss, loss_hist, "Loss", "#e94560"),
            (ax_acc, acc_hist, "Accuracy", "#0f3460"),
            (ax_val, val_acc_hist, "Val Accuracy", "#ffa62b"),
        ]:
            ax.clear()
            ax.plot(range(1, len(data) + 1), data, "o-", color=color, linewidth=2)
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoche")
            ax.grid(True, alpha=0.3)
            if title == "Val Accuracy":
                ax.set_ylim(0.9, 1.0)

        fig_train.canvas.draw_idle()
        fig_train.canvas.flush_events()

    model.fit(x_train, y_train, epochs=5, batch_size=128,
              validation_split=0.1, callbacks=[tf.keras.callbacks.LambdaCallback(
                  on_epoch_end=on_epoch_end)], verbose=1)

    print("\nFertig! Schliesse die Fenster zum Beenden.")

    # --- Fenster 2: Netzwerk-Architektur ---
    fig_net = plt.figure(figsize=(14, 6))
    fig_net.suptitle("Netzwerk-Architektur & Gewichte", fontsize=16, fontweight="bold")

    ax_arch = fig_net.add_subplot(1, 2, 1)
    ax_arch.set_xlim(0, 10)
    ax_arch.set_ylim(0, 10)
    ax_arch.axis("off")

    layers_info = [
        ("Input\n(28x28)", 0.5, 5, 4),
        ("Conv2D\n(32)", 2.5, 5, 3),
        ("MaxPool", 4.0, 5, 2),
        ("Conv2D\n(64)", 5.5, 5, 3),
        ("MaxPool", 7.0, 5, 2),
        ("Dense\n(64)", 8.5, 5, 3),
        ("Output\n(10)", 9.5, 5, 2),
    ]

    for name, x, y, size in layers_info:
        circle = plt.Circle((x, y), size * 0.4, fill=True,
                            facecolor="#0f3460", edgecolor="#e94560", linewidth=2)
        ax_arch.add_patch(circle)
        ax_arch.text(x, y, name, ha="center", va="center",
                     fontsize=7, fontweight="bold", color="white")

    for i in range(len(layers_info) - 1):
        x0 = layers_info[i][1] + layers_info[i][3] * 0.4
        x1 = layers_info[i + 1][1] - layers_info[i + 1][3] * 0.4
        ax_arch.annotate("", xy=(x1, 5), xytext=(x0, 5),
                         arrowprops=dict(arrowstyle="->", color="#e94560", lw=2))

    ax_heat = fig_net.add_subplot(1, 2, 2)
    conv_weights = model.layers[0].get_weights()[0]
    n_filters = conv_weights.shape[-1]
    grid_size = int(np.ceil(np.sqrt(n_filters)))
    for i in range(min(grid_size * grid_size, n_filters)):
        row, col = divmod(i, grid_size)
        ax_heat.imshow(conv_weights[:, :, 0, i], cmap="RdBu", vmin=-1, vmax=1)
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])
        ax_heat.text(col * 6 + 2.5, -0.5, f"F{i+1}", ha="center", fontsize=7)

    ax_heat.set_title("Conv2D Filter (erste 32)", fontsize=12, fontweight="bold")
    fig_net.tight_layout()
    plt.show()


# =====================================================================
# Main
# =====================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]
    use_mlp = "--mlp" in sys.argv

    if cmd == "draw":
        cmd_draw(use_mlp)
    elif cmd == "visualize":
        cmd_visualize()
    else:
        print(f"Unbekannter Befehl: {cmd}")
        print(__doc__)