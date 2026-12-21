#!/usr/bin/env python3
"""
MNIST CNN — Keras/TensorFlow

Convolutional Neural Network für Ziffern-Erkennung.
Architektur: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(64) → Dense(10)

Benutzung:
    python3 keras_cnn.py train              # trainiert und speichert mnist_cnn.keras
    python3 keras_cnn.py test               # lädt Modell und testet
    python3 keras_cnn.py predict [--index N] # vorhersage eines Testbildes
"""

import sys
import os
import numpy as np

MODEL_FILE = "mnist_cnn.keras"


def load_data():
    """Lädt MNIST über TensorFlow/Keras."""
    import tensorflow as tf
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    # Channel-Dimension für Conv2D: (N, 28, 28, 1)
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32")
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32")
    return (x_train, y_train), (x_test, y_test)


def build_model(num_classes: int = 10):
    """Baut das CNN (ohne Input-Layer, damit load_model nicht meckert)."""
    from tensorflow.keras import layers, models
    model = models.Sequential()
    model.add(layers.Conv2D(32, kernel_size=3, activation="relu", input_shape=(28, 28, 1)))
    model.add(layers.MaxPooling2D(pool_size=2))
    model.add(layers.Conv2D(64, kernel_size=3, activation="relu"))
    model.add(layers.MaxPooling2D(pool_size=1))
    model.add(layers.Flatten())
    model.add(layers.Dense(128 if num_classes > 10 else 64, activation="relu"))
    model.add(layers.Dropout(0.2))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def display_image(img: np.ndarray, width: int = 280):
    """ASCII-Darstellung eines 28×28-Bildes im Terminal."""
    pix_w = width // 28
    for y in range(28):
        line = ""
        for x in range(28):
            val = img[y, x]
            if val > 0.5:
                line += "█" * pix_w
            elif val > 0.2:
                line += "▒" * pix_w
            else:
                line += " " * pix_w
        print(line)


def cmd_train():
    """Trainiert das CNN und speichert das Modell."""
    print("Lade MNIST-Daten ...")
    (x_train, y_train), (x_test, y_test) = load_data()
    print(f"  Trainingsbilder: {len(x_train)}")
    print(f"  Testbilder:      {len(x_test)}")

    model = build_model()
    model.summary()

    print("\nTraining (5 Epochen) ...")
    model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1,
    )

    print("\nTestauswertung ...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Testgenauigkeit: {test_acc:.4f} ({test_acc*100:.2f}%)")

    model.save(MODEL_FILE)
    print(f"Modell gespeichert: {MODEL_FILE}")


def cmd_test():
    """Lädt das gespeicherte Modell und testet."""
    import tensorflow as tf
    print("Lade Modell ...")
    model = tf.keras.models.load_model(MODEL_FILE)

    print("Lade Testdaten ...")
    (x_train, y_train), (x_test, y_test) = load_data()

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Testgenauigkeit: {test_acc:.4f} ({test_acc*100:.2f}%)")


def cmd_predict():
    """Lädt das Modell und sagt die Ziffer eines Testbildes voraus."""
    import tensorflow as tf
    print("Lade Modell ...")
    model = tf.keras.models.load_model(MODEL_FILE)

    (x_train, y_train), (x_test, y_test) = load_data()

    idx = 0
    if len(sys.argv) >= 4 and sys.argv[2] == "--index":
        idx = int(sys.argv[3])

    img = x_test[idx]
    display_image(img.reshape(28, 28))

    pred = model.predict(img.reshape(1, 28, 28, 1), verbose=0)
    predicted = int(np.argmax(pred[0]))
    print(f"\nVorhergesagt: {predicted}  |  Tatsächlich: {y_test[idx]}")
    print(f"Konfidenz: {pred[0][predicted]:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "train":
        cmd_train()
    elif cmd == "test":
        cmd_test()
    elif cmd == "predict":
        cmd_predict()
    else:
        print(f"Unbekannter Befehl: {cmd}")
        print(__doc__)