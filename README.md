# MNIST Neural Network

Digit recognition on the MNIST dataset — **two approaches**, both with weight saving/loading, plus **interaktive Zeichen-Erkennung** und **Training-Visualisierung**.

| Approach | File | Accuracy | Dependencies |
|---|---|---|---|
| **MLP** (hand-built) | `mnist_nn.py` | ~85 % | numpy only |
| **CNN** (Keras) | `keras_cnn.py` | ~99 % | tensorflow |
| **Zeichnen + Vorhersage** | `draw_predict.py` | — | matplotlib, tensorflow |

## Quick Start

```bash
# 1. MNIST-Daten herunterladen (~11 MB)
python3 download_mnist.py

# 2a. MLP trainieren + Gewichte speichern
python3 mnist_nn.py train

# 2b. CNN trainieren + Modell speichern
python3 keras_cnn.py train

# Testen
python3 mnist_nn.py test
python3 keras_cnn.py test

# Einzelnes Bild vorhersagen
python3 mnist_nn.py predict --index 42
python3 keras_cnn.py predict --index 42
```

## ✏️ Interaktive Zeichen-Erkennung

Zahl mit der Maus zeichnen und live vorhersagen lassen:

```bash
# CNN-Vorhersage (schneller, genauer)
python3 draw_predict.py draw

# MLP-Vorhersage (handgebautes Netz)
python3 draw_predict.py draw --mlp
```

- **Links ziehen** = malen
- **Enter** oder **"Vorhersage"** = Zahl erraten
- **"Löschen"** = Canvas leeren

### Zeichnen im Browser (ohne Tkinter)

Falls das Tkinter-Fenster leer bleibt (z. B. auf neueren macOS-Versionen), gibt es `draw_web.py`:
Python startet einen lokalen Server, gezeichnet wird in einer Webseite. Die Zeichnung wird wie bei
MNIST ausgeschnitten, auf 20x20 skaliert und über den Schwerpunkt zentriert.

```bash
python3 draw_web.py          # CNN
python3 draw_web.py --mlp    # MLP
```

## 🎨 Training visualisieren

Zeigt das CNN-Training live: Loss/Accuracy-Charts, Beispielbilder und die Netzwerk-Architektur mit Gewichten:

```bash
python3 draw_predict.py visualize
```

## MLP — `mnist_nn.py`

Port von [LukasKuppers/MNIST-neural-network](https://github.com/LukasKuppers/MNIST-neural-network) (Processing → Python).

- Architektur: **784 → 300 → 50 → 10**, Sigmoid, Backpropagation
- Gewichte speichern/laden als `.npz`
- Lädt MNIST im IDX-Format (selbst gelesen, kein torchvision)
- Nur numpy nötig

## CNN — `keras_cnn.py`

Convolutional Neural Network mit TensorFlow/Keras.

- Architektur: **Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(64) → Dense(10)**
- Trainiert auf 60.000 Bildern, 5 Epochen
- Modell speichern/laden als `.keras`
- MNIST wird automatisch via `tf.keras.datasets.mnist` geladen

## Daten

`download_mnist.py` lädt die vier IDX-Dateien in `mnist_data/`:

```
mnist_data/
├── train-images.idx3-ubyte   (~10 MB)
├── train-labels.idx1-ubyte   (~1 MB)
├── t10k-images.idx3-ubyte    (~1.7 MB)
└── t10k-labels.idx1-ubyte    (~65 KB)
```

## Lizenz

MIT (Code), MNIST-Daten gehören [Yann LeCun / CVDF](http://yann.lecun.com/exdb/mnist/).